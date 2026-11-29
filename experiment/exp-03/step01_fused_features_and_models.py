# ============================================================
# EXP-03 | STEP 1: Behavioral + Static Fusion Models (Honest Grouped CV)
#   - Combines 78 behavioral features (EXP-01) + compact high-signal
#     static features (EXP-02) + per-fold SVD(16) — avoids 422-dim overfit
#   - EXP-03A: LightGBM on Behavioral + Compact Static + SVD(16)
#   - EXP-03B: XGBoost (GPU) on Behavioral + Compact Static + SVD(16)
#   - EXP-03C: CatBoost on Behavioral + Compact Static + SVD(16)
#   - EXP-03D: Nested Static-SVM probs + Behavioral + Compact Static (CatBoost)
#   - EXP-03E: Multimodal Classical Blend (03A + 03B + 03C + 03D + 02B SVM)
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

EXP03_DIR = "/kaggle/working/exp03"
EXP03_CACHE = os.path.join(EXP03_DIR, "cache")
EXP03_RESULTS = os.path.join(EXP03_DIR, "results")
os.makedirs(EXP03_CACHE, exist_ok=True)
os.makedirs(EXP03_RESULTS, exist_ok=True)

# 1. Select compact, high-signal static features (no 256 noisy sparse hist bins)
COMPACT_STATIC_CANDIDATES = [
    "clean_code_bytes", "n_opcodes", "n_unique_opcodes", "opcode_entropy",
    "push_ratio", "log_ratio", "arith_ratio", "n_basic_blocks", "mean_block_len",
    "branch_density", "sstore_sload_ratio", "code_is_empty", "code_from_impl",
    "is_eip1167_bytecode", "has_delegatecall_op", "has_selfdestruct_op",
    "has_create2_op", "has_tx_origin_op",
    "n_disp_selectors", "n_push4_constants", "n_called_only_selectors",
    "op_call_cnt", "op_delegatecall_cnt", "op_staticcall_cnt",
    "op_sload_cnt", "op_sstore_cnt", "op_revert_cnt", "op_sha3_cnt",
] + [c for c in STATIC_COLS if c.startswith("disp_") or c.startswith("call_")]

COMPACT_STATIC_COLS = [c for c in COMPACT_STATIC_CANDIDATES if c in static_df.columns]
check_no_forbidden(BEHAV_COLS + COMPACT_STATIC_COLS)

fused_base_df = pd.concat(
    [behav_df[BEHAV_COLS].reset_index(drop=True), static_df[COMPACT_STATIC_COLS].reset_index(drop=True)],
    axis=1,
)
FUSED_COLS = list(fused_base_df.columns)
FUSED_LOG_COLS = [
    c for c in FUSED_COLS
    if np.min(fused_base_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(fused_base_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]
X_fused_raw = fused_base_df.to_numpy(dtype=np.float64)
print(f"Fused dense base: {len(BEHAV_COLS)} behavioral + {len(COMPACT_STATIC_COLS)} compact static = {len(FUSED_COLS)} features (0 forbidden)")


# Helper: per-fold TF-IDF -> SVD(16) + Static SVM probs (strictly inside train fold!)
def build_fold_static_views(tr, va, te, need_nested_svm=False):
    vec_op = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=10000, binary=True)

    T_tr = hstack([vec_op.fit_transform([OP_TEXT[i] for i in tr]), vec_sel.fit_transform([SEL_TEXT[i] for i in tr])]).tocsr()
    T_va = hstack([vec_op.transform([OP_TEXT[i] for i in va]), vec_sel.transform([SEL_TEXT[i] for i in va])]).tocsr()
    T_te = hstack([vec_op.transform([OP_TEXT[i] for i in te]), vec_sel.transform([SEL_TEXT[i] for i in te])]).tocsr()

    # Compact SVD(16) fitted strictly on train
    svd = TruncatedSVD(n_components=16, random_state=SEED)
    S_tr = svd.fit_transform(T_tr)
    S_va = svd.transform(T_va)
    S_te = svd.transform(T_te)

    if not need_nested_svm:
        return S_tr, S_va, S_te, None, None, None

    # Nested 3-fold OOF static SVM probabilities on train (zero leakage into train!)
    svm_tr = np.zeros((len(tr), 7), dtype=float)
    svm_va = np.zeros((len(va), 7), dtype=float)
    svm_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue

        # Inner OOF predictions for train rows
        n_in = min(3, pos, neg)
        if n_in >= 2:
            skf = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=SEED + j)
            for itr, iva in skf.split(np.zeros(len(tr)), y_tr):
                sub_pos = int(y_tr[itr].sum())
                base = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED + j)
                cv_k = min(3, sub_pos, len(itr) - sub_pos)
                if cv_k >= 2:
                    clf_in = CalibratedClassifierCV(base, method="sigmoid", cv=cv_k)
                    clf_in.fit(T_tr[itr], y_tr[itr])
                    svm_tr[iva, j] = clf_in.predict_proba(T_tr[iva])[:, 1]
                else:
                    base.fit(T_tr[itr], y_tr[itr])
                    svm_tr[iva, j] = 1.0 / (1.0 + np.exp(-base.decision_function(T_tr[iva])))

        # Full train-fold static SVM for val & test
        base_full = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED + j)
        cv_k = min(3, pos, neg)
        if cv_k >= 2:
            clf = CalibratedClassifierCV(base_full, method="sigmoid", cv=cv_k)
            clf.fit(T_tr, y_tr)
            svm_va[:, j] = clf.predict_proba(T_va)[:, 1]
            svm_te[:, j] = clf.predict_proba(T_te)[:, 1]
        else:
            base_full.fit(T_tr, y_tr)
            svm_va[:, j] = 1.0 / (1.0 + np.exp(-base_full.decision_function(T_va)))
            svm_te[:, j] = 1.0 / (1.0 + np.exp(-base_full.decision_function(T_te)))

    return S_tr, S_va, S_te, svm_tr, svm_va, svm_te


# Cache fold views once across all EXP-03 models (exact same folds, faster & cleaner)
FOLD_VIEWS = {}
for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))
    Xd_tr, Xd_va, Xd_te = preprocess_fold(
        X_fused_raw[tr], X_fused_raw[va], X_fused_raw[te],
        col_names=FUSED_COLS, log_cols=FUSED_LOG_COLS, scale=False,
    )
    S_tr, S_va, S_te, svm_tr, svm_va, svm_te = build_fold_static_views(tr, va, te, need_nested_svm=True)
    FOLD_VIEWS[key] = {
        "compact": (np.hstack([Xd_tr, S_tr]), np.hstack([Xd_va, S_va]), np.hstack([Xd_te, S_te])),
        "nested": (np.hstack([Xd_tr, S_tr, svm_tr]), np.hstack([Xd_va, S_va, svm_va]), np.hstack([Xd_te, S_te, svm_te])),
        "svm_probs": (svm_va, svm_te),
    }

print("Built leakage-free per-fold fused views (compact + nested static SVM) for all 5 folds.")


# 1. EXP-03A: LightGBM on Behavioral + Compact Static + SVD(16)
def fit_predict_03a_lgbm(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    X_tr, X_va, X_te = FOLD_VIEWS[key]["compact"]
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)
    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.04, num_leaves=15, max_depth=5,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=0.1, reg_lambda=1.5, scale_pos_weight=neg / max(pos, 1),
            random_state=SEED + j, n_jobs=-1, verbose=-1,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            model.fit(X_tr, y_tr)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 2. EXP-03B: XGBoost GPU on Behavioral + Compact Static + SVD(16)
def fit_predict_03b_xgb(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    X_tr, X_va, X_te = FOLD_VIEWS[key]["compact"]
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)
    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = XGBClassifier(
            n_estimators=450, learning_rate=0.04, max_depth=4, min_child_weight=2,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.5,
            scale_pos_weight=neg / max(pos, 1), tree_method="hist", device=dev,
            eval_metric="logloss", early_stopping_rounds=50, random_state=SEED + j, verbosity=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model.set_params(early_stopping_rounds=None)
            model.fit(X_tr, y_tr, verbose=False)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 3. EXP-03C: CatBoost on Behavioral + Compact Static + SVD(16)
def fit_predict_03c_cat(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    X_tr, X_va, X_te = FOLD_VIEWS[key]["compact"]
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)
    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = CatBoostClassifier(
            iterations=550, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + j, verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(X_tr, y_tr, verbose=False)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 4. EXP-03D: Nested Static-SVM Probs + Behavioral + Compact Static (CatBoost)
def fit_predict_03d_nested_cat(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    X_tr, X_va, X_te = FOLD_VIEWS[key]["nested"]
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)
    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = CatBoostClassifier(
            iterations=550, learning_rate=0.04, depth=5, l2_leaf_reg=4.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + j, verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(X_tr, y_tr, verbose=False)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


def wrap_store_s3(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        key = (len(tr), len(va), int(te[0]))
        store_dict[key] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-03 STEP 1 ----------------
st_03a, st_03b, st_03c, st_03d = {}, {}, {}, {}

res_03a = run_cv("exp03a_fused_lgbm", wrap_store_s3(fit_predict_03a_lgbm, st_03a), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03a_fused_lgbm", "grouped_cv", "lgbm_behav_static", res_03a)
np.save(os.path.join(EXP03_CACHE, "oof_exp03a_lgbm.npy"), res_03a["oof_P7"])

res_03b = run_cv("exp03b_fused_xgb", wrap_store_s3(fit_predict_03b_xgb, st_03b), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03b_fused_xgb", "grouped_cv", "xgb_behav_static", res_03b)
np.save(os.path.join(EXP03_CACHE, "oof_exp03b_xgb.npy"), res_03b["oof_P7"])

res_03c = run_cv("exp03c_fused_catboost", wrap_store_s3(fit_predict_03c_cat, st_03c), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03c_fused_catboost", "grouped_cv", "catboost_behav_static", res_03c)
np.save(os.path.join(EXP03_CACHE, "oof_exp03c_catboost.npy"), res_03c["oof_P7"])

res_03d = run_cv("exp03d_nested_svm_catboost", wrap_store_s3(fit_predict_03d_nested_cat, st_03d), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03d_nested_svm_catboost", "grouped_cv", "catboost_nested_svm", res_03d)
np.save(os.path.join(EXP03_CACHE, "oof_exp03d_nested_cat.npy"), res_03d["oof_P7"])


# 5. EXP-03E: Multimodal Classical Blend (Fused GBDTs + Direct Static SVM)
def fit_predict_03e_blend(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    svm_va, svm_te = FOLD_VIEWS[key]["svm_probs"]
    p_va = 0.20 * st_03a[key][0] + 0.25 * st_03b[key][0] + 0.25 * st_03c[key][0] + 0.20 * st_03d[key][0] + 0.10 * svm_va
    p_te = 0.20 * st_03a[key][1] + 0.25 * st_03b[key][1] + 0.25 * st_03c[key][1] + 0.20 * st_03d[key][1] + 0.10 * svm_te
    return p_va, p_te


res_03e = run_cv("exp03e_multimodal_blend", fit_predict_03e_blend, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03e_multimodal_blend", "grouped_cv", "blend_behav_static_svm", res_03e)
np.save(os.path.join(EXP03_CACHE, "oof_exp03e_blend.npy"), res_03e["oof_P7"])

runs_03 = [
    ("exp03a_fused_lgbm", res_03a),
    ("exp03b_fused_xgb", res_03b),
    ("exp03c_fused_catboost", res_03c),
    ("exp03d_nested_svm_catboost", res_03d),
    ("exp03e_multimodal_blend", res_03e),
]
rows_03 = []
for name, r in runs_03:
    p = r["pooled"]
    rows_03.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "vs_exp01_best": round(p["macro_f1_8"] - 0.7826, 4),
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

sum03_df = pd.DataFrame(rows_03)
sum03_df.to_csv(os.path.join(EXP03_RESULTS, "exp03_fusion_comparison.csv"), index=False)
print("\n=== EXP-03: BEHAVIORAL + STATIC MULTIMODAL MODELS (HONEST GROUPED CV) ===")
print(sum03_df.to_string(index=False))

cls03_rows = []
for lbl in LABELS8:
    d = {
        "class": lbl,
        "lgbm": res_03a["pooled"]["per_label"][lbl]["f1"],
        "xgb": res_03b["pooled"]["per_label"][lbl]["f1"],
        "cat": res_03c["pooled"]["per_label"][lbl]["f1"],
        "nested_cat": res_03d["pooled"]["per_label"][lbl]["f1"],
        "blend": res_03e["pooled"]["per_label"][lbl]["f1"],
        "blend_ap": res_03e["pooled"]["per_label"][lbl]["ap"],
    }
    if "res_blend" in globals():
        d["exp01_behav"] = res_blend["pooled"]["per_label"][lbl]["f1"]
    if "res_02b" in globals():
        d["exp02_static"] = res_02b["pooled"]["per_label"][lbl]["f1"]
    cls03_rows.append(d)

cls03_df = pd.DataFrame(cls03_rows)
cls03_df.to_csv(os.path.join(EXP03_RESULTS, "exp03_per_class_f1.csv"), index=False)
print("\n=== PER-CLASS F1: EXP-03 MULTIMODAL vs EXP-01 (BEHAV) & EXP-02 (STATIC) ===")
print(cls03_df.to_string(index=False))
print("\nEXP-03 Step 1 OK!")
