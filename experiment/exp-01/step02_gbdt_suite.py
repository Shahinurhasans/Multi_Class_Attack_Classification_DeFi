# ============================================================
# EXP-01 | STEP 2: GBDT Suite on 78 Behavioral Features (Groups A-H)
#   - EXP-01A: LightGBM (Binary Relevance)
#   - EXP-01B: XGBoost (GPU cuda:0, Binary Relevance)
#   - EXP-01C: CatBoost (Binary Relevance)
#   - EXP-01D: 3-GBDT Average Blend (thresholds tuned on inner val only)
#   - Saves OOF probabilities to EXP01_CACHE for EXP-11 ensembling
#   - Compares directly against EXP-00C baseline (Macro-F1 = 0.6469)
# ============================================================

import json
import os
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)

# Reload from cache if needed
EXP01_DIR = "/kaggle/working/exp01"
EXP01_CACHE = os.path.join(EXP01_DIR, "cache")
EXP01_RESULTS = os.path.join(EXP01_DIR, "results")
os.makedirs(EXP01_CACHE, exist_ok=True)
os.makedirs(EXP01_RESULTS, exist_ok=True)

if "behav_df" not in globals():
    behav_df = pd.read_csv(os.path.join(EXP01_CACHE, "tabular_behavioral_AH.csv"))
    BEHAV_COLS = list(behav_df.columns)
    BEHAV_LOG_COLS = [
        c for c in BEHAV_COLS
        if np.min(behav_df[c].to_numpy(dtype=np.float64)) >= 0
        and abs(float(pd.Series(behav_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
    ]

check_no_forbidden(BEHAV_COLS)
X_behav = behav_df[BEHAV_COLS].to_numpy(dtype=np.float64)


# 1. LightGBM Binary Relevance
def fit_predict_lgbm(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        y_va = Y7[va, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue
        if neg == 0:
            P7_va[:, j] = 1.0
            P7_te[:, j] = 1.0
            continue

        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=5,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=neg / max(pos, 1),
            random_state=SEED + j,
            n_jobs=-1,
            verbose=-1,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            model.fit(X_tr, y_tr)

        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 2. XGBoost GPU Binary Relevance
def fit_predict_xgb_behav(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        y_va = Y7[va, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue
        if neg == 0:
            P7_va[:, j] = 1.0
            P7_te[:, j] = 1.0
            continue

        model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=neg / max(pos, 1),
            tree_method="hist",
            device=dev,
            eval_metric="logloss",
            early_stopping_rounds=50,
            random_state=SEED + j,
            verbosity=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model.set_params(early_stopping_rounds=None)
            model.fit(X_tr, y_tr, verbose=False)

        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


# 3. CatBoost Binary Relevance (CPU for fast demo, GPU auto-enabled for full >=5000 rows)
def fit_predict_catboost(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    use_gpu = (len(X_tr) >= 5000) and torch.cuda.is_available()
    task_type = "GPU" if use_gpu else "CPU"
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr, j]
        y_va = Y7[va, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            continue
        if neg == 0:
            P7_va[:, j] = 1.0
            P7_te[:, j] = 1.0
            continue

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1),
            loss_function="Logloss",
            eval_metric="Logloss",
            task_type=task_type,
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


# Helper that records per-fold val & test probs for honest inner-val blending
def wrap_store_preds(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        key = (len(tr), len(va), int(te[0]))
        store_dict[key] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-01 STEP 2 ----------------
stored_lgb = {}
stored_xgb = {}
stored_cat = {}

res_lgb = run_cv("exp01a_lgbm_behav", wrap_store_preds(fit_predict_lgbm, stored_lgb), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp01a_lgbm_behav", "grouped_cv", "lgbm_behav_78", res_lgb)
np.save(os.path.join(EXP01_CACHE, "oof_exp01a_lgbm.npy"), res_lgb["oof_P7"])

res_xgb = run_cv("exp01b_xgb_behav", wrap_store_preds(fit_predict_xgb_behav, stored_xgb), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp01b_xgb_behav", "grouped_cv", "xgb_behav_78", res_xgb)
np.save(os.path.join(EXP01_CACHE, "oof_exp01b_xgb.npy"), res_xgb["oof_P7"])

res_cat = run_cv("exp01c_catboost_behav", wrap_store_preds(fit_predict_catboost, stored_cat), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp01c_catboost_behav", "grouped_cv", "catboost_behav_78", res_cat)
np.save(os.path.join(EXP01_CACHE, "oof_exp01c_catboost.npy"), res_cat["oof_P7"])


# 4. Honest 3-GBDT Average Blend (thresholds tuned on inner-val blended probs ONLY!)
def fit_predict_blend(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    p_va = (stored_lgb[key][0] + stored_xgb[key][0] + stored_cat[key][0]) / 3.0
    p_te = (stored_lgb[key][1] + stored_xgb[key][1] + stored_cat[key][1]) / 3.0
    return p_va, p_te


res_blend = run_cv("exp01d_gbdt_blend_behav", fit_predict_blend, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp01d_gbdt_blend_behav", "grouped_cv", "blend3_behav_78", res_blend)
np.save(os.path.join(EXP01_CACHE, "oof_exp01d_blend.npy"), res_blend["oof_P7"])

# 5. Summary comparison table
runs = [
    ("exp01a_lgbm_behav", res_lgb),
    ("exp01b_xgb_behav", res_xgb),
    ("exp01c_catboost_behav", res_cat),
    ("exp01d_gbdt_blend_behav", res_blend),
]

rows_sum = []
for name, r in runs:
    p = r["pooled"]
    rows_sum.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "vs_exp00c": round(p["macro_f1_8"] - 0.6469, 4),
        "ci95": r["ci95"],
        "macro_f1_att7": p["macro_f1_attack7"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

sum_df = pd.DataFrame(rows_sum)
sum_df.to_csv(os.path.join(EXP01_RESULTS, "exp01_gbdt_comparison.csv"), index=False)
print("=== EXP-01: GBDT SUITE ON 78 BEHAVIORAL FEATURES (HONEST GROUPED 5-FOLD CV) ===")
print(sum_df.to_string(index=False))

# 6. Per-class F1 breakdown across all 4 runs
cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "lgbm_f1": res_lgb["pooled"]["per_label"][lbl]["f1"],
        "xgb_f1": res_xgb["pooled"]["per_label"][lbl]["f1"],
        "cat_f1": res_cat["pooled"]["per_label"][lbl]["f1"],
        "blend_f1": res_blend["pooled"]["per_label"][lbl]["f1"],
        "blend_ap": res_blend["pooled"]["per_label"][lbl]["ap"],
    })

cls_df = pd.DataFrame(cls_rows)
cls_df.to_csv(os.path.join(EXP01_RESULTS, "exp01_per_class_f1.csv"), index=False)
print("\n=== PER-CLASS F1 BREAKDOWN (HONEST GROUPED CV) ===")
print(cls_df.to_string(index=False))
print("\nEXP-01 Step 2 OK!")
