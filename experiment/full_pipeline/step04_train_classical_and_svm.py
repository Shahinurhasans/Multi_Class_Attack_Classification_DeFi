# ============================================================
# FULL PIPELINE | STEP 4: Classical GBDTs + Sparse Static SVM (GPU/Multi-Core)
#   - Resumable per (seed, fold) checkpoint saved to cache/preds_classical/
#   - Uses Nested 4-Fold Clone-Grouped Inner OOF over 100% of trainval
#   - Models trained per fold:
#       1. CatBoost (auto-GPU for full dataset >=5000 rows, CPU on demo)
#       2. XGBoost (GPU cuda:0)
#       3. LightGBM (all CPU cores)
#       4. Sparse Static TF-IDF Calibrated Linear SVM (opcodes + selectors)
#       5. Stage-1 Benign-vs-Attack Detector (CatBoost + XGBoost)
# ============================================================

import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

PRED_CLS_DIR = os.path.join(CACHE_DIR, "preds_classical")
os.makedirs(PRED_CLS_DIR, exist_ok=True)

X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
X_BD_110 = feat_df[BD_110_COLS].to_numpy(dtype=np.float64)
LOG_110 = [c for c in BD_110_COLS if c in LOG1P_COLS]

OP_TEXT = corpus_df["op_seq"].fillna("").astype(str).tolist()
SEL_TEXT = corpus_df["sel_seq"].fillna("").astype(str).tolist()

DEVICE_STR = "cuda:0" if torch.cuda.is_available() else "cpu"


def fit_predict_classical_fold(tr_idx, te_idx, seed=42):
    # Use 132 features on full dataset (plenty of samples!), 110 on small demo
    if IS_FULL_DATASET:
        X_mat, cols, lcols = X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS
        n_est_cb, n_est_xgb, n_est_lgb = 900, 700, 700
        max_op_f, max_sel_f = 80000, 30000
    else:
        X_mat, cols, lcols = X_BD_110, BD_110_COLS, LOG_110
        n_est_cb, n_est_xgb, n_est_lgb = 360, 300, 280
        max_op_f, max_sel_f = 20000, 10000

    X_tr, X_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=cols, log_cols=lcols, scale=False)
    cb_task = "GPU" if (len(tr_idx) >= 5000 and torch.cuda.is_available()) else "CPU"

    # Per-fold Sparse Static TF-IDF (fit strictly on tr_idx!)
    vec_op = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=max_op_f, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=max_sel_f, binary=True)
    T_tr = hstack([vec_op.fit_transform([OP_TEXT[i] for i in tr_idx]), vec_sel.fit_transform([SEL_TEXT[i] for i in tr_idx])]).tocsr()
    T_te = hstack([vec_op.transform([OP_TEXT[i] for i in te_idx]), vec_sel.transform([SEL_TEXT[i] for i in te_idx])]).tocsr()

    P_cb, P_xgb, P_lgb, P_svm = [np.zeros((len(te_idx), 7), dtype=np.float32) for _ in range(4)]

    for j in range(7):
        y_tr = Y7[tr_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        spw = float(np.sqrt(neg / max(pos, 1)))

        cb = CatBoostClassifier(
            iterations=n_est_cb, learning_rate=0.04, depth=6 if IS_FULL_DATASET else 5,
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type=cb_task, random_seed=seed + j, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
        P_cb[:, j] = cb.predict_proba(X_te)[:, 1]

        xgb = XGBClassifier(
            n_estimators=n_est_xgb, learning_rate=0.04, max_depth=6 if IS_FULL_DATASET else 4,
            min_child_weight=3 if IS_FULL_DATASET else 2, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=0.1, reg_lambda=2.0, scale_pos_weight=spw, tree_method="hist",
            device=DEVICE_STR, eval_metric="logloss", random_state=seed + j, verbosity=0,
        )
        xgb.fit(X_tr, y_tr, verbose=False)
        P_xgb[:, j] = xgb.predict_proba(X_te)[:, 1]

        lgbm = lgb.LGBMClassifier(
            n_estimators=n_est_lgb, learning_rate=0.04, num_leaves=63 if IS_FULL_DATASET else 15,
            max_depth=8 if IS_FULL_DATASET else 5, min_child_samples=20 if IS_FULL_DATASET else 8,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=2.0,
            scale_pos_weight=spw, random_state=seed + j, n_jobs=-1, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        P_lgb[:, j] = lgbm.predict_proba(X_te)[:, 1]

        base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed + j)
        cv_k = min(3, pos, neg)
        if cv_k >= 2:
            clf_s = CalibratedClassifierCV(base_svm, method="sigmoid", cv=cv_k)
            clf_s.fit(T_tr, y_tr)
            P_svm[:, j] = clf_s.predict_proba(T_te)[:, 1]
        else:
            base_svm.fit(T_tr, y_tr)
            P_svm[:, j] = 1.0 / (1.0 + np.exp(-base_svm.decision_function(T_te)))

    # Stage-1 Benign-vs-Attack Detector
    y_att = (Y8[tr_idx, 0] == 0).astype(int)
    spw1 = float(np.sqrt(int((y_att == 0).sum()) / max(int(y_att.sum()), 1)))
    cb1 = CatBoostClassifier(
        iterations=n_est_cb, learning_rate=0.04, depth=6 if IS_FULL_DATASET else 5,
        l2_leaf_reg=3.5, scale_pos_weight=spw1, loss_function="Logloss",
        task_type=cb_task, random_seed=seed, verbose=0,
    )
    cb1.fit(X_tr, y_att, verbose=False)
    xgb1 = XGBClassifier(
        n_estimators=n_est_xgb, learning_rate=0.04, max_depth=6 if IS_FULL_DATASET else 4,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=2.0, scale_pos_weight=spw1,
        tree_method="hist", device=DEVICE_STR, eval_metric="logloss", random_state=seed, verbosity=0,
    )
    xgb1.fit(X_tr, y_att, verbose=False)
    p_att = (0.6 * cb1.predict_proba(X_te)[:, 1] + 0.4 * xgb1.predict_proba(X_te)[:, 1]).astype(np.float32)

    P_gbdt = expit(0.42 * safe_logit(P_cb) + 0.33 * safe_logit(P_xgb) + 0.25 * safe_logit(P_lgb)).astype(np.float32)
    return P_gbdt, P_svm, p_att


# ---------------- RUN STEP 4 (RESUMABLE PER FOLD) ----------------
t0 = time.time()
for seed in SEEDS:
    for f in ALL_SEED_FOLDS[seed]:
        f_num = f["fold"]
        out_npz = os.path.join(PRED_CLS_DIR, f"seed{seed}_fold{f_num}.npz")
        if os.path.exists(out_npz):
            print(f"  [SKIP cached] Classical seed={seed} fold={f_num}")
            continue

        tv, te = f["trainval"], f["test"]
        inner_splits = make_inner_grouped_splits(tv, Y8, GROUPS, n_splits=4, seed=seed + f_num * 13)
        tv_gbdt = np.zeros((len(tv), 7), dtype=np.float32)
        tv_svm = np.zeros((len(tv), 7), dtype=np.float32)
        tv_patt = np.zeros(len(tv), dtype=np.float32)

        for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
            pg, ps, pa = fit_predict_classical_fold(itr, iva, seed=seed + f_num * 10 + s_idx)
            tv_gbdt[loc_va], tv_svm[loc_va], tv_patt[loc_va] = pg, ps, pa

        te_gbdt, te_svm, te_patt = fit_predict_classical_fold(tv, te, seed=seed + f_num * 10)
        np.savez(
            out_npz,
            tv_idx=np.array(tv, dtype=np.int32),
            te_idx=np.array(te, dtype=np.int32),
            tv_gbdt=tv_gbdt, tv_svm=tv_svm, tv_patt=tv_patt,
            te_gbdt=te_gbdt, te_svm=te_svm, te_patt=te_patt,
        )
        print(f"  Saved Classical seed={seed} fold={f_num}/{N_FOLDS - 1} ({time.time() - t0:.1f}s)")

print("Full Pipeline Step 4 (Classical + Static SVM) OK!")
