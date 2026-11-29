# ============================================================
# EXP-02 | STEP 2: Static Bytecode & Selector Models (Deployment-Time t = 0)
#   - ALL TF-IDF vocabularies & SVD fitted strictly INSIDE each train fold
#   - EXP-02A: Logistic Regression on opcode 1-3-grams + selectors TF-IDF
#   - EXP-02B: Calibrated Linear SVM on opcode 1-3-grams + selectors TF-IDF
#   - EXP-02C: CatBoost on 102 dense static + 256 hist + per-fold SVD(64)
#   - EXP-02D: Selector-Only model (4-byte function interface alone)
#   - EXP-02E: Static 3-Model Blend (02A + 02B + 02C)
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# Reload cached EXP-02 static tables if needed
EXP02_DIR = "/kaggle/working/exp02"
EXP02_CACHE = os.path.join(EXP02_DIR, "cache")
EXP02_RESULTS = os.path.join(EXP02_DIR, "results")
os.makedirs(EXP02_CACHE, exist_ok=True)
os.makedirs(EXP02_RESULTS, exist_ok=True)

if "static_df" not in globals():
    static_df = pd.read_csv(os.path.join(EXP02_CACHE, "tabular_static_I.csv"))
    STATIC_COLS = list(static_df.columns)
    STATIC_LOG_COLS = [
        c for c in STATIC_COLS
        if np.min(static_df[c].to_numpy(dtype=np.float64)) >= 0
        and abs(float(pd.Series(static_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
    ]
    OPCODE_HIST = np.load(os.path.join(EXP02_CACHE, "opcode_hist.npy"))
    corpus_df = pd.read_csv(os.path.join(EXP02_CACHE, "static_corpus.csv"))

check_no_forbidden(STATIC_COLS)
X_static_dense = static_df[STATIC_COLS].to_numpy(dtype=np.float64)
OP_TEXT = corpus_df["op_seq"].fillna("").astype(str).tolist()
SEL_TEXT = corpus_df["sel_seq"].fillna("").astype(str).tolist()


# Helper: build per-fold sparse TF-IDF matrices (fit ONLY on train fold!)
def fit_transform_tfidf_fold(tr, va, te, use_opcodes=True, use_selectors=True):
    tr_parts, va_parts, te_parts = [], [], []

    if use_opcodes:
        vec_op = TfidfVectorizer(
            token_pattern=r"\S+",
            ngram_range=(1, 3),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )
        tr_parts.append(vec_op.fit_transform([OP_TEXT[i] for i in tr]))
        va_parts.append(vec_op.transform([OP_TEXT[i] for i in va]))
        te_parts.append(vec_op.transform([OP_TEXT[i] for i in te]))

    if use_selectors:
        vec_sel = TfidfVectorizer(
            token_pattern=r"\S+",
            ngram_range=(1, 1),
            min_df=2,
            max_features=10000,
            binary=True,
            sublinear_tf=False,
        )
        tr_parts.append(vec_sel.fit_transform([SEL_TEXT[i] for i in tr]))
        va_parts.append(vec_sel.transform([SEL_TEXT[i] for i in va]))
        te_parts.append(vec_sel.transform([SEL_TEXT[i] for i in te]))

    if len(tr_parts) == 1:
        return tr_parts[0], va_parts[0], te_parts[0]
    return hstack(tr_parts).tocsr(), hstack(va_parts).tocsr(), hstack(te_parts).tocsr()


# 1. EXP-02A: Logistic Regression (C tuned on inner val per label)
def fit_predict_tfidf_logreg(tr, va, te):
    X_tr, X_va, X_te = fit_transform_tfidf_fold(tr, va, te, use_opcodes=True, use_selectors=True)
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        y_va = Y7[va, j]
        if y_tr.sum() == 0:
            continue
        best_c = 2.0
        best_score = -1.0
        best_pva = None
        best_pte = None

        for c_val in [0.5, 2.0, 8.0, 25.0]:
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=SEED + j)
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            sc = f1_score(y_va, (p_va >= 0.5).astype(int), zero_division=0) if y_va.sum() > 0 else 0.0
            if sc > best_score:
                best_score = sc
                best_c = c_val
                best_pva = p_va
                best_pte = clf.predict_proba(X_te)[:, 1]

        P7_va[:, j] = best_pva
        P7_te[:, j] = best_pte
    return P7_va, P7_te


# 2. EXP-02B: Calibrated Linear SVM on opcode 1-3-grams + selectors TF-IDF
def fit_predict_tfidf_svm(tr, va, te):
    X_tr, X_va, X_te = fit_transform_tfidf_fold(tr, va, te, use_opcodes=True, use_selectors=True)
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue

        base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED + j)
        cv_k = min(3, pos, neg)
        if cv_k >= 2:
            clf = CalibratedClassifierCV(base_svm, method="sigmoid", cv=cv_k)
            clf.fit(X_tr, y_tr)
            P7_va[:, j] = clf.predict_proba(X_va)[:, 1]
            P7_te[:, j] = clf.predict_proba(X_te)[:, 1]
        else:
            base_svm.fit(X_tr, y_tr)
            P7_va[:, j] = 1.0 / (1.0 + np.exp(-base_svm.decision_function(X_va)))
            P7_te[:, j] = 1.0 / (1.0 + np.exp(-base_svm.decision_function(X_te)))
    return P7_va, P7_te


# 3. EXP-02C: CatBoost on dense static stats + 256 opcode hist + per-fold SVD(64)
def fit_predict_static_catboost(tr, va, te):
    # Dense static features (fold-safe log1p + median fill)
    Xs_tr, Xs_va, Xs_te = preprocess_fold(
        X_static_dense[tr], X_static_dense[va], X_static_dense[te],
        col_names=STATIC_COLS, log_cols=STATIC_LOG_COLS, scale=False,
    )
    # Per-fold TF-IDF -> TruncatedSVD(64) fitted strictly on train fold
    T_tr, T_va, T_te = fit_transform_tfidf_fold(tr, va, te, use_opcodes=True, use_selectors=True)
    n_comp = min(64, T_tr.shape[1] - 1, len(tr) - 2)
    svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
    S_tr = svd.fit_transform(T_tr)
    S_va = svd.transform(T_va)
    S_te = svd.transform(T_te)

    X_tr = np.hstack([Xs_tr, OPCODE_HIST[tr], S_tr])
    X_va = np.hstack([Xs_va, OPCODE_HIST[va], S_va])
    X_te = np.hstack([Xs_te, OPCODE_HIST[te], S_te])

    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        y_va = Y7[va, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1),
            loss_function="Logloss",
            eval_metric="Logloss",
            task_type="CPU",
            random_seed=SEED + j,
            verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(X_tr, y_tr, verbose=False)

        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 4. EXP-02D: Selector-Only Model (4-byte function interface alone, ZERO opcodes)
def fit_predict_selector_only(tr, va, te):
    X_tr, X_va, X_te = fit_transform_tfidf_fold(tr, va, te, use_opcodes=False, use_selectors=True)
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        if y_tr.sum() == 0:
            continue
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=SEED + j)
        clf.fit(X_tr, y_tr)
        P7_va[:, j] = clf.predict_proba(X_va)[:, 1]
        P7_te[:, j] = clf.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


def wrap_store_s2(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        key = (len(tr), len(va), int(te[0]))
        store_dict[key] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-02 STEP 2 ----------------
st_lr, st_svm, st_cat = {}, {}, {}

res_02a = run_cv("exp02a_tfidf_logreg", wrap_store_s2(fit_predict_tfidf_logreg, st_lr), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp02a_tfidf_logreg", "grouped_cv_t0", "logreg_tfidf_static", res_02a)
np.save(os.path.join(EXP02_CACHE, "oof_exp02a_logreg.npy"), res_02a["oof_P7"])

res_02b = run_cv("exp02b_tfidf_svm", wrap_store_s2(fit_predict_tfidf_svm, st_svm), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp02b_tfidf_svm", "grouped_cv_t0", "svm_tfidf_static", res_02b)
np.save(os.path.join(EXP02_CACHE, "oof_exp02b_svm.npy"), res_02b["oof_P7"])

res_02c = run_cv("exp02c_static_catboost", wrap_store_s2(fit_predict_static_catboost, st_cat), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp02c_static_catboost", "grouped_cv_t0", "catboost_static_svd", res_02c)
np.save(os.path.join(EXP02_CACHE, "oof_exp02c_catboost.npy"), res_02c["oof_P7"])

res_02d = run_cv("exp02d_selector_only", fit_predict_selector_only, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp02d_selector_only", "grouped_cv_t0", "logreg_selectors_only", res_02d)
np.save(os.path.join(EXP02_CACHE, "oof_exp02d_selector.npy"), res_02d["oof_P7"])


def fit_predict_static_blend(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    p_va = (st_lr[key][0] + st_svm[key][0] + st_cat[key][0]) / 3.0
    p_te = (st_lr[key][1] + st_svm[key][1] + st_cat[key][1]) / 3.0
    return p_va, p_te


res_02e = run_cv("exp02e_static_blend", fit_predict_static_blend, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp02e_static_blend", "grouped_cv_t0", "blend3_static_t0", res_02e)
np.save(os.path.join(EXP02_CACHE, "oof_exp02e_blend.npy"), res_02e["oof_P7"])

# Summary table
runs_02 = [
    ("exp02a_tfidf_logreg", res_02a),
    ("exp02b_tfidf_svm", res_02b),
    ("exp02c_static_catboost", res_02c),
    ("exp02d_selector_only", res_02d),
    ("exp02e_static_blend", res_02e),
]
rows_02 = []
for name, r in runs_02:
    p = r["pooled"]
    rows_02.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "macro_f1_att7": p["macro_f1_attack7"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

sum02_df = pd.DataFrame(rows_02)
sum02_df.to_csv(os.path.join(EXP02_RESULTS, "exp02_static_comparison.csv"), index=False)
print("=== EXP-02: DEPLOYMENT-TIME (t = 0) STATIC BYTECODE MODELS (HONEST GROUPED CV) ===")
print(sum02_df.to_string(index=False))

# Per-class F1 breakdown (comparing static t=0 vs EXP-01 behavioral!)
cls02_rows = []
for lbl in LABELS8:
    row_d = {
        "class": lbl,
        "logreg_f1": res_02a["pooled"]["per_label"][lbl]["f1"],
        "svm_f1": res_02b["pooled"]["per_label"][lbl]["f1"],
        "cat_f1": res_02c["pooled"]["per_label"][lbl]["f1"],
        "sel_only": res_02d["pooled"]["per_label"][lbl]["f1"],
        "static_blend": res_02e["pooled"]["per_label"][lbl]["f1"],
    }
    if "res_blend" in globals():
        row_d["exp01_behav"] = res_blend["pooled"]["per_label"][lbl]["f1"]
    cls02_rows.append(row_d)

cls02_df = pd.DataFrame(cls02_rows)
cls02_df.to_csv(os.path.join(EXP02_RESULTS, "exp02_per_class_f1.csv"), index=False)
print("\n=== PER-CLASS F1: STATIC (t = 0) vs BEHAVIORAL (EXP-01) ===")
print(cls02_df.to_string(index=False))
print("\nEXP-02 Step 2 OK!")
