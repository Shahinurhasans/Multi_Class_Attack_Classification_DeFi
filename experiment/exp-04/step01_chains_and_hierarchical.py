# ============================================================
# EXP-04 | STEP 1: Label-Correlation & Hierarchical Models
#   - EXP-04A: ClassifierChainEnsemble (8 random label orders, LightGBM)
#              captures co-occurrence (honeypot|rug_pull, phishing|honeypot)
#   - EXP-04B: Two-Stage Hierarchical Detector
#              Stage 1: benign vs attack (CatBoost + XGBoost)
#              Stage 2: 7-class attack model trained ONLY on attack rows
#              Joint prob: P(attack) * P(label_j | attack)
#   - EXP-04B2: Blend of EXP-03G Late Fusion + EXP-04A Chains + EXP-04B Hier
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

EXP04_DIR = "/kaggle/working/exp04"
EXP04_CACHE = os.path.join(EXP04_DIR, "cache")
EXP04_RESULTS = os.path.join(EXP04_DIR, "results")
os.makedirs(EXP04_CACHE, exist_ok=True)
os.makedirs(EXP04_RESULTS, exist_ok=True)

check_no_forbidden(BEHAV_COLS)
X_behav = behav_df[BEHAV_COLS].to_numpy(dtype=np.float64)


# 1. EXP-04A: ClassifierChainEnsemble (8 random label orders)
def fit_predict_04a_chains(tr, va, te, n_chains=8):
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    rng = np.random.default_rng(SEED + len(te))
    P7_va_sum = np.zeros((len(va), 7), dtype=float)
    P7_te_sum = np.zeros((len(te), 7), dtype=float)

    for c_idx in range(n_chains):
        order = rng.permutation(7).tolist()
        X_tr_cur = X_tr.copy()
        X_va_cur = X_va.copy()
        X_te_cur = X_te.copy()

        p_va_chain = np.zeros((len(va), 7), dtype=float)
        p_te_chain = np.zeros((len(te), 7), dtype=float)

        for j in order:
            y_tr, y_va = Y7[tr, j], Y7[va, j]
            pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
            if pos == 0:
                pv = np.zeros(len(va), dtype=float)
                pt = np.zeros(len(te), dtype=float)
            else:
                model = lgb.LGBMClassifier(
                    n_estimators=350, learning_rate=0.04, num_leaves=15, max_depth=5,
                    min_child_samples=8, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=0.1, reg_lambda=1.5, scale_pos_weight=neg / max(pos, 1),
                    random_state=SEED + c_idx * 17 + j, n_jobs=-1, verbose=-1,
                )
                if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
                    model.fit(
                        X_tr_cur, y_tr,
                        eval_set=[(X_va_cur, y_va)],
                        callbacks=[lgb.early_stopping(40, verbose=False)],
                    )
                else:
                    model.fit(X_tr_cur, y_tr)
                pv = model.predict_proba(X_va_cur)[:, 1]
                pt = model.predict_proba(X_te_cur)[:, 1]

            p_va_chain[:, j] = pv
            p_te_chain[:, j] = pt

            # Pass label along chain: true y on train, predicted probs on val/test
            X_tr_cur = np.column_stack([X_tr_cur, y_tr.astype(float)])
            X_va_cur = np.column_stack([X_va_cur, pv])
            X_te_cur = np.column_stack([X_te_cur, pt])

        P7_va_sum += p_va_chain
        P7_te_sum += p_te_chain

    return P7_va_sum / n_chains, P7_te_sum / n_chains


# 2. EXP-04B: Two-Stage Hierarchical Detector
#    Stage 1: Dedicated benign-vs-attack classifier (CatBoost + XGBoost)
#    Stage 2: 7-class attack classifier trained ONLY on true attack contracts
def fit_predict_04b_hierarchical(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Stage 1: y_att = 1 if attack, 0 if benign
    y_att_tr = (Y8[tr, 0] == 0).astype(int)
    y_att_va = (Y8[va, 0] == 0).astype(int)
    pos1 = int(y_att_tr.sum())
    neg1 = int(len(y_att_tr) - pos1)

    cb1 = CatBoostClassifier(
        iterations=500, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
        scale_pos_weight=neg1 / max(pos1, 1), loss_function="Logloss",
        eval_metric="Logloss", task_type="CPU", random_seed=SEED, verbose=0,
    )
    cb1.fit(X_tr, y_att_tr, eval_set=(X_va, y_att_va), early_stopping_rounds=50, verbose=False)

    xgb1 = XGBClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=4, min_child_weight=2,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.5,
        scale_pos_weight=neg1 / max(pos1, 1), tree_method="hist", device=dev,
        eval_metric="logloss", early_stopping_rounds=50, random_state=SEED, verbosity=0,
    )
    xgb1.fit(X_tr, y_att_tr, eval_set=[(X_va, y_att_va)], verbose=False)

    p_att_va = 0.6 * cb1.predict_proba(X_va)[:, 1] + 0.4 * xgb1.predict_proba(X_va)[:, 1]
    p_att_te = 0.6 * cb1.predict_proba(X_te)[:, 1] + 0.4 * xgb1.predict_proba(X_te)[:, 1]

    # Stage 2: Train ONLY on true attack rows (benign excluded!)
    att_tr_mask = y_att_tr == 1
    att_va_mask = y_att_va == 1
    X_tr_att = X_tr[att_tr_mask]
    Y7_tr_att = Y7[tr][att_tr_mask]
    X_va_att = X_va[att_va_mask]
    Y7_va_att = Y7[va][att_va_mask]

    P7_cond_va = np.zeros((len(va), 7), dtype=float)
    P7_cond_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        yj_tr = Y7_tr_att[:, j]
        yj_va = Y7_va_att[:, j]
        pos = int(yj_tr.sum())
        neg = int(len(yj_tr) - pos)
        if pos == 0:
            continue
        cb2 = CatBoostClassifier(
            iterations=500, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + 100 + j, verbose=0,
        )
        if yj_va.sum() > 0 and (len(yj_va) - yj_va.sum()) > 0:
            cb2.fit(X_tr_att, yj_tr, eval_set=(X_va_att, yj_va), early_stopping_rounds=50, verbose=False)
        else:
            cb2.fit(X_tr_att, yj_tr, verbose=False)
        P7_cond_va[:, j] = cb2.predict_proba(X_va)[:, 1]
        P7_cond_te[:, j] = cb2.predict_proba(X_te)[:, 1]

    # Joint probability: P(attack) * P(label_j | attack)
    P7_va = p_att_va[:, None] * P7_cond_va
    P7_te = p_att_te[:, None] * P7_cond_te
    return P7_va, P7_te


def wrap_store_s4(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        store_dict[(len(tr), len(va), int(te[0]))] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-04 STEP 1 ----------------
st_04a, st_04b = {}, {}

res_04a = run_cv("exp04a_classifier_chains", wrap_store_s4(fit_predict_04a_chains, st_04a), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp04a_classifier_chains", "grouped_cv", "chains8_lgbm_behav", res_04a)
np.save(os.path.join(EXP04_CACHE, "oof_exp04a_chains.npy"), res_04a["oof_P7"])

res_04b = run_cv("exp04b_two_stage_hier", wrap_store_s4(fit_predict_04b_hierarchical, st_04b), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp04b_two_stage_hier", "grouped_cv", "hier2stage_cb_xgb", res_04b)
np.save(os.path.join(EXP04_CACHE, "oof_exp04b_hier.npy"), res_04b["oof_P7"])

runs_04 = [
    ("exp01d_gbdt_blend_behav (ref)", res_blend),
    ("exp03g_expert_late_fusion (ref)", res_03g),
    ("exp04a_classifier_chains", res_04a),
    ("exp04b_two_stage_hier", res_04b),
]
rows_04 = []
for name, r in runs_04:
    p = r["pooled"]
    rows_04.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "benign_f1": p["per_label"]["benign"]["f1"],
        "honeypot_f1": p["per_label"]["honeypot"]["f1"],
        "rug_pull_f1": p["per_label"]["rug_pull"]["f1"],
        "phishing_f1": p["per_label"]["phishing"]["f1"],
    })

df04 = pd.DataFrame(rows_04)
df04.to_csv(os.path.join(EXP04_RESULTS, "exp04_step1_comparison.csv"), index=False)
print("=== EXP-04 STEP 1: CLASSIFIER CHAINS & TWO-STAGE HIERARCHICAL ===")
print(df04.to_string(index=False))

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "exp03g_ref": res_03g["pooled"]["per_label"][lbl]["f1"],
        "04a_chains": res_04a["pooled"]["per_label"][lbl]["f1"],
        "04b_hier": res_04b["pooled"]["per_label"][lbl]["f1"],
        "04b_ap": res_04b["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 BREAKDOWN ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-04 Step 1 OK!")
