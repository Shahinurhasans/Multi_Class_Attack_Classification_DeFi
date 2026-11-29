# ============================================================
# EXP-03 | STEP 2: Per-Label Feature Selection & Clean Late Fusion
#   - Diagnosed from Step 1: 148 raw features on N=183 overfit benign/phishing
#   - EXP-03F: Per-label gain-based Top-35 Feature Selection (fit on train ONLY!)
#              on 132 (behavioral + compact static) -> CatBoost + XGBoost
#   - EXP-03G: Clean Late Fusion of Specialized Experts:
#              EXP-01 Behavioral Blend + EXP-02B Static SVM + EXP-03F Selected Fused
#              (per-label weights & thresholds tuned strictly on inner validation!)
#   - Saves OOF probabilities, top selected static+behavioral features & summary
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

TOP_K_FEATS = 35
SELECTED_COUNTS = {lbl: {} for lbl in ATTACK_LABELS}


# 1. EXP-03F: Per-Label Feature Selection (Top-35 on train fold ONLY) -> CatBoost + XGB blend
def fit_predict_03f_selected(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_fused_raw[tr], X_fused_raw[va], X_fused_raw[te],
        col_names=FUSED_COLS, log_cols=FUSED_LOG_COLS, scale=False,
    )
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)

    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue

        # Step A: Fast LightGBM selector fitted strictly on train fold
        sel_model = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=15, max_depth=4,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg / max(pos, 1), random_state=SEED + j, n_jobs=-1, verbose=-1,
        )
        sel_model.fit(X_tr, y_tr)
        gains = sel_model.booster_.feature_importance(importance_type="gain")
        top_idx = np.argsort(gains)[::-1][:TOP_K_FEATS]
        # Keep only features with positive gain (fallback to top 15 if sparse)
        pos_idx = [int(i) for i in top_idx if gains[i] > 0]
        if len(pos_idx) < 15:
            pos_idx = [int(i) for i in top_idx[:15]]

        lbl = ATTACK_LABELS[j]
        for idx in pos_idx:
            fname = FUSED_COLS[idx]
            SELECTED_COUNTS[lbl][fname] = SELECTED_COUNTS[lbl].get(fname, 0) + 1

        Xtr_s = X_tr[:, pos_idx]
        Xva_s = X_va[:, pos_idx]
        Xte_s = X_te[:, pos_idx]

        # Step B: CatBoost on selected features
        cb = CatBoostClassifier(
            iterations=550, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + j, verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            cb.fit(Xtr_s, y_tr, eval_set=(Xva_s, y_va), early_stopping_rounds=50, verbose=False)
        else:
            cb.fit(Xtr_s, y_tr, verbose=False)
        p_va_cb = cb.predict_proba(Xva_s)[:, 1]
        p_te_cb = cb.predict_proba(Xte_s)[:, 1]

        # Step C: XGBoost GPU on selected features
        xgb = XGBClassifier(
            n_estimators=450, learning_rate=0.04, max_depth=4, min_child_weight=2,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.5,
            scale_pos_weight=neg / max(pos, 1), tree_method="hist", device=dev,
            eval_metric="logloss", early_stopping_rounds=50, random_state=SEED + j, verbosity=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            xgb.fit(Xtr_s, y_tr, eval_set=[(Xva_s, y_va)], verbose=False)
        else:
            xgb.set_params(early_stopping_rounds=None)
            xgb.fit(Xtr_s, y_tr, verbose=False)
        p_va_xgb = xgb.predict_proba(Xva_s)[:, 1]
        p_te_xgb = xgb.predict_proba(Xte_s)[:, 1]

        P7_va[:, j] = 0.6 * p_va_cb + 0.4 * p_va_xgb
        P7_te[:, j] = 0.6 * p_te_cb + 0.4 * p_te_xgb

    return P7_va, P7_te


st_03f = {}
res_03f = run_cv("exp03f_selected_fused_gbdt", wrap_store_s3(fit_predict_03f_selected, st_03f), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03f_selected_fused_gbdt", "grouped_cv", "cb_xgb_top35_fused", res_03f)
np.save(os.path.join(EXP03_CACHE, "oof_exp03f_selected.npy"), res_03f["oof_P7"])


# 2. EXP-03G: Clean Late Fusion of 3 Specialized Experts (inner-val weight tuning!)
#    Expert 1: EXP-01 Behavioral 3-GBDT Blend (stored_lgb, stored_xgb, stored_cat)
#    Expert 2: EXP-02B Static t=0 Calibrated SVM (st_svm)
#    Expert 3: EXP-03F Per-Label Selected Fused GBDT (st_03f)
LEARNED_WEIGHTS = []

def fit_predict_03g_late_fusion(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    # Behavioral expert probs
    p1_va = (stored_lgb[key][0] + stored_xgb[key][0] + stored_cat[key][0]) / 3.0
    p1_te = (stored_lgb[key][1] + stored_xgb[key][1] + stored_cat[key][1]) / 3.0
    # Static SVM expert probs
    p2_va, p2_te = st_svm[key]
    # Selected fused expert probs
    p3_va, p3_te = st_03f[key]

    P7_va = np.zeros((len(va), 7), dtype=float)
    P7_te = np.zeros((len(te), 7), dtype=float)
    fold_w = []

    # Candidate convex weight triples (w_behav, w_static_svm, w_selected_fused)
    candidates = [
        (0.50, 0.00, 0.50),
        (0.45, 0.15, 0.40),
        (0.40, 0.25, 0.35),
        (0.30, 0.35, 0.35),
        (0.60, 0.15, 0.25),
        (0.25, 0.25, 0.50),
        (0.35, 0.10, 0.55),
    ]

    for j in range(7):
        y_va = Y7[va, j]
        best_w = (0.45, 0.15, 0.40)
        best_ap = -1.0
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            for w1, w2, w3 in candidates:
                pv = w1 * p1_va[:, j] + w2 * p2_va[:, j] + w3 * p3_va[:, j]
                ap = average_precision_score(y_va, pv)
                if ap > best_ap:
                    best_ap = ap
                    best_w = (w1, w2, w3)
        w1, w2, w3 = best_w
        fold_w.append(best_w)
        P7_va[:, j] = w1 * p1_va[:, j] + w2 * p2_va[:, j] + w3 * p3_va[:, j]
        P7_te[:, j] = w1 * p1_te[:, j] + w2 * p2_te[:, j] + w3 * p3_te[:, j]

    LEARNED_WEIGHTS.append(fold_w)
    return P7_va, P7_te


res_03g = run_cv("exp03g_expert_late_fusion", fit_predict_03g_late_fusion, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp03g_expert_late_fusion", "grouped_cv", "fusion_behav_static_sel", res_03g)
np.save(os.path.join(EXP03_CACHE, "oof_exp03g_late_fusion.npy"), res_03g["oof_P7"])

# 3. Print Progression Table (EXP-00C -> EXP-02B -> EXP-01D -> EXP-03F -> EXP-03G)
prog = [
    ("EXP-00C Baseline (17 safe)", 0.6469, 0.7686, 0.4765, "[0.5804, 0.7022]"),
    ("EXP-02B Static t=0 SVM", res_02b["pooled"]["macro_f1_8"], res_02b["pooled"]["mAP_8"], res_02b["pooled"]["subset_acc"], str(res_02b["ci95"])),
    ("EXP-01D Behavioral Blend", res_blend["pooled"]["macro_f1_8"], res_blend["pooled"]["mAP_8"], res_blend["pooled"]["subset_acc"], str(res_blend["ci95"])),
    ("EXP-03F Top-35 Selected Fused", res_03f["pooled"]["macro_f1_8"], res_03f["pooled"]["mAP_8"], res_03f["pooled"]["subset_acc"], str(res_03f["ci95"])),
    ("EXP-03G Expert Late Fusion", res_03g["pooled"]["macro_f1_8"], res_03g["pooled"]["mAP_8"], res_03g["pooled"]["subset_acc"], str(res_03g["ci95"])),
]
prog_df = pd.DataFrame(prog, columns=["stage", "macro_f1_8", "mAP_8", "subset_acc", "ci95"])
prog_df.to_csv(os.path.join(EXP03_RESULTS, "exp03_progression.csv"), index=False)
print("=== HONEST GROUPED 5-FOLD CV PROGRESSION (EXP-00 -> EXP-03) ===")
print(prog_df.to_string(index=False))

# 4. Per-class comparison
cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "exp02_static": res_02b["pooled"]["per_label"][lbl]["f1"],
        "exp01_behav": res_blend["pooled"]["per_label"][lbl]["f1"],
        "exp03f_sel35": res_03f["pooled"]["per_label"][lbl]["f1"],
        "exp03g_fusion": res_03g["pooled"]["per_label"][lbl]["f1"],
        "fusion_ap": res_03g["pooled"]["per_label"][lbl]["ap"],
        "gain_vs_exp01": round(res_03g["pooled"]["per_label"][lbl]["f1"] - res_blend["pooled"]["per_label"][lbl]["f1"], 4),
    })
cls_df = pd.DataFrame(cls_rows)
cls_df.to_csv(os.path.join(EXP03_RESULTS, "exp03_final_per_class.csv"), index=False)
print("\n=== PER-CLASS F1: STATIC vs BEHAVIORAL vs EXP-03 SELECTED & FUSION ===")
print(cls_df.to_string(index=False))

# 5. Show which STATIC features were consistently selected (>=4/5 folds) per attack class
static_set = set(COMPACT_STATIC_COLS)
print("\n=== STATIC FEATURES SELECTED IN >=4/5 FOLDS BY PER-LABEL SELECTOR ===")
for lbl in ATTACK_LABELS:
    kept_static = [f"{k}({v}/5)" for k, v in sorted(SELECTED_COUNTS[lbl].items(), key=lambda x: -x[1]) if k in static_set and v >= 4]
    kept_behav = [f"{k}({v}/5)" for k, v in sorted(SELECTED_COUNTS[lbl].items(), key=lambda x: -x[1]) if k not in static_set and v >= 4][:4]
    print(f"  {lbl:25s} | Static: {', '.join(kept_static[:5]) or 'none'}")
    print(f"  {'':25s} | Behav : {', '.join(kept_behav)}")

# 6. Plot progression & per-class fusion gain
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
stages = ["EXP-00C\nBasic", "EXP-02B\nStatic t=0", "EXP-01D\nBehav", "EXP-03F\nTop-35 Sel", "EXP-03G\nLate Fusion"]
f1_vals = prog_df["macro_f1_8"].tolist()
map_vals = prog_df["mAP_8"].tolist()
x = np.arange(len(stages))
ax.bar(x - 0.18, f1_vals, width=0.35, label="Macro-F1 (8-class)", color="#2563eb")
ax.bar(x + 0.18, map_vals, width=0.35, label="mAP (8-class)", color="#10b981")
for i, (f1v, mpv) in enumerate(zip(f1_vals, map_vals)):
    ax.text(i - 0.18, f1v + 0.015, f"{f1v:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, mpv + 0.015, f"{mpv:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_title("Honest Grouped 5-Fold CV Progression")
ax.legend()

ax = axes[1]
short_names = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]
x2 = np.arange(len(short_names))
ax.bar(x2 - 0.18, cls_df["exp01_behav"], width=0.35, label="EXP-01 Behavioral", color="#94a3b8")
ax.bar(x2 + 0.18, cls_df["exp03g_fusion"], width=0.35, label="EXP-03G Fusion", color="#2563eb")
ax.set_xticks(x2)
ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_ylabel("F1 Score")
ax.set_title("Per-Class F1: EXP-01 Behavioral vs EXP-03G Fusion")
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(EXP03_RESULTS, "exp03_fusion_results.png"), dpi=150)
plt.show()

print("\nEXP-03 Step 2 OK! EXP-03 COMPLETE!")
