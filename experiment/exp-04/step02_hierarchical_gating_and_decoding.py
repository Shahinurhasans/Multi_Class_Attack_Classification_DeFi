# ============================================================
# EXP-04 | STEP 2: Hierarchical Stage-1 Gating, Cross-Label Blending & Decoding
#   - Insight from Step 1:
#       * Stage-1 benign-vs-attack hit 0.9072 benign F1 (+11.9 pts!)
#       * EXP-04A chains hit 0.9351 on address_poisoning
#       * EXP-04B hier hit 0.9698 AP on flash_loan_attack & 0.9302 on MEV
#       * EXP-03G fusion led on phishing (0.6800), honeypot (0.7379), spam
#   - EXP-04C: Multimodal Multi-Expert Blend (EXP-01 + EXP-02 SVM + EXP-03F
#              + EXP-04A Chains + EXP-04B Hier) with standard decoding
#   - EXP-04D: Same Multi-Expert Blend + Stage-1 Benign-vs-Attack Gated Decoding
#              (thr7 + gate_thr tuned strictly on inner validation ONLY!)
#   - EXP-04E: Cross-Label Regularized Meta-Stacker (each label sees all 7 probs)
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

# 1. Fit Stage-1 dedicated benign-vs-attack detector per fold (~2s total)
STAGE1_PROBS = {}
dev = "cuda:0" if torch.cuda.is_available() else "cpu"

for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))
    X_tr, X_va, X_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=False,
    )
    y_att_tr = (Y8[tr, 0] == 0).astype(int)
    y_att_va = (Y8[va, 0] == 0).astype(int)
    pos1, neg1 = int(y_att_tr.sum()), int(len(y_att_tr) - y_att_tr.sum())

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
    STAGE1_PROBS[key] = (p_att_va, p_att_te)

print("Trained dedicated Stage-1 benign-vs-attack gate across all 5 folds.")


# 2. EXP-04C: Multi-Expert Multimodal Blend (standard threshold decoding)
#    Combines all 5 complementary classical families:
#      1. EXP-01 Behavioral 3-GBDT Blend
#      2. EXP-02B Static t=0 Calibrated SVM
#      3. EXP-03F Per-Label Selected Fused GBDT
#      4. EXP-04A Classifier Chains
#      5. EXP-04B Two-Stage Hierarchical
def get_multi_expert_probs(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    p_beh_va = (stored_lgb[key][0] + stored_xgb[key][0] + stored_cat[key][0]) / 3.0
    p_beh_te = (stored_lgb[key][1] + stored_xgb[key][1] + stored_cat[key][1]) / 3.0
    p_svm_va, p_svm_te = st_svm[key]
    p_sel_va, p_sel_te = st_03f[key]
    p_chn_va, p_chn_te = st_04a[key]
    p_hie_va, p_hie_te = st_04b[key]

    p_va = 0.25 * p_beh_va + 0.15 * p_svm_va + 0.25 * p_sel_va + 0.10 * p_chn_va + 0.25 * p_hie_va
    p_te = 0.25 * p_beh_te + 0.15 * p_svm_te + 0.25 * p_sel_te + 0.10 * p_chn_te + 0.25 * p_hie_te
    return p_va, p_te


res_04c = run_cv("exp04c_multi_expert_blend", get_multi_expert_probs, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp04c_multi_expert_blend", "grouped_cv", "blend5_multimodal_hier", res_04c)
np.save(os.path.join(EXP04_CACHE, "oof_exp04c_multi_expert.npy"), res_04c["oof_P7"])


# 3. EXP-04D: Stage-1 Benign-vs-Attack Gated Decoding (tuned strictly on inner val!)
def decode_with_stage1_gate(P7, p_att, thr7, gate_thr):
    Y7_hat = (P7 >= thr7[None, :]).astype(int)
    for i in range(len(P7)):
        if p_att[i] < gate_thr:
            # Stage-1 confidently calls benign -> suppress false attack triggers
            Y7_hat[i, :] = 0
        elif Y7_hat[i].sum() == 0:
            # Stage-1 confidently calls attack -> pick highest-probability attack
            Y7_hat[i, int(np.argmax(P7[i]))] = 1
    benign_hat = (Y7_hat.sum(axis=1) == 0).astype(int)
    return np.column_stack([benign_hat, Y7_hat])


def run_cv_stage1_gated(exp_name, prob_fn, folds, Y8, groups):
    t0 = time.time()
    n = len(Y8)
    oof_P7 = np.zeros((n, 7), dtype=float)
    oof_P_att = np.zeros(n, dtype=float)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    fold_reports = []
    fold_thrs = []
    fold_gates = []

    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        key = (len(tr), len(va), int(te[0]))
        P7_va, P7_te = prob_fn(tr, va, te)
        p_att_va, p_att_te = STAGE1_PROBS[key]

        # Step A: tune per-label thresholds on inner validation ONLY
        thr7 = tune_thresholds(P7_va, Y8[va, 1:])

        # Step B: tune Stage-1 gate_thr on inner validation ONLY (maximizes 8-class Macro-F1)
        best_gate = 0.50
        best_f1 = -1.0
        for g in np.linspace(0.25, 0.75, 21):
            y8_va_hat = decode_with_stage1_gate(P7_va, p_att_va, thr7, float(g))
            f1s = [f1_score(Y8[va, j], y8_va_hat[:, j], zero_division=0) for j in range(8)]
            mf1 = float(np.mean(f1s))
            if mf1 > best_f1:
                best_f1 = mf1
                best_gate = float(g)

        Y8_te_hat = decode_with_stage1_gate(P7_te, p_att_te, thr7, best_gate)
        oof_P7[te] = P7_te
        oof_P_att[te] = p_att_te
        oof_Y8_hat[te] = Y8_te_hat
        fold_thrs.append(thr7.tolist())
        fold_gates.append(round(best_gate, 3))

        # Use Stage-1 (1 - p_att) as benign probability for honest AP
        P8_te = np.column_stack([1.0 - p_att_te, P7_te])
        fr = compute_report(Y8[te], Y8_te_hat, P8_te)
        fr["fold"] = f["fold"]
        fold_reports.append(fr)

    P8_oof = np.column_stack([1.0 - oof_P_att, oof_P7])
    pooled = compute_report(Y8, oof_Y8_hat, P8_oof)
    ci_lo, ci_hi = group_bootstrap_ci(Y8, oof_Y8_hat, groups, n_boot=1000, seed=SEED)
    fold_f1s = [fr["macro_f1_8"] for fr in fold_reports]

    return {
        "exp_name": exp_name,
        "pooled": pooled,
        "fold_macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_f1s)), 4),
        "ci95": [ci_lo, ci_hi],
        "elapsed_sec": round(time.time() - t0, 2),
        "fold_reports": fold_reports,
        "thresholds": fold_thrs,
        "gate_thresholds": fold_gates,
        "oof_P7": oof_P7,
        "oof_Y8_hat": oof_Y8_hat,
    }


res_04d = run_cv_stage1_gated("exp04d_stage1_gated_fusion", get_multi_expert_probs, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp04d_stage1_gated_fusion", "grouped_cv", "blend5_stage1_gated", res_04d)
np.save(os.path.join(EXP04_CACHE, "oof_exp04d_gated.npy"), res_04d["oof_P7"])
print("Learned Stage-1 inner-val gate thresholds per fold:", res_04d["gate_thresholds"])


# 4. EXP-04E: Cross-Label Meta-Calibrator (each label sees all 7 probabilities!)
#    Strictly nested inside va (3-fold inner OOF for threshold tuning; fit on full va for te)
def fit_predict_04e_cross_label(tr, va, te):
    P7_va_raw, P7_te_raw = get_multi_expert_probs(tr, va, te)
    P7_va_meta = np.zeros_like(P7_va_raw)
    P7_te_meta = np.zeros_like(P7_te_raw)

    for j in range(7):
        y_va = Y7[va, j]
        pos = int(y_va.sum())
        neg = int(len(y_va) - pos)
        if pos < 2 or neg < 2:
            P7_va_meta[:, j] = P7_va_raw[:, j]
            P7_te_meta[:, j] = P7_te_raw[:, j]
            continue

        n_in = min(3, pos, neg)
        skf = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=SEED + j)
        for itr, iva in skf.split(P7_va_raw, y_va):
            meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
            meta.fit(P7_va_raw[itr], y_va[itr])
            P7_va_meta[iva, j] = meta.predict_proba(P7_va_raw[iva])[:, 1]

        meta_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        meta_full.fit(P7_va_raw, y_va)
        P7_te_meta[:, j] = meta_full.predict_proba(P7_te_raw)[:, 1]

    # Shrink 50/50 with raw calibrated probabilities for stability on small va
    return 0.5 * P7_va_raw + 0.5 * P7_va_meta, 0.5 * P7_te_raw + 0.5 * P7_te_meta


res_04e = run_cv_stage1_gated("exp04e_cross_label_gated", fit_predict_04e_cross_label, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp04e_cross_label_gated", "grouped_cv", "crosslabel_stage1_gated", res_04e)
np.save(os.path.join(EXP04_CACHE, "oof_exp04e_cross_gated.npy"), res_04e["oof_P7"])

# 5. Print Full Classical Progression Table
prog_rows = [
    ("EXP-00C Basic Safe (17)", 0.6469, 0.7686, 0.4765, "[0.5804, 0.7022]"),
    ("EXP-02B Static t=0 SVM", res_02b["pooled"]["macro_f1_8"], res_02b["pooled"]["mAP_8"], res_02b["pooled"]["subset_acc"], str(res_02b["ci95"])),
    ("EXP-01D Behavioral Blend", res_blend["pooled"]["macro_f1_8"], res_blend["pooled"]["mAP_8"], res_blend["pooled"]["subset_acc"], str(res_blend["ci95"])),
    ("EXP-03G Expert Late Fusion", res_03g["pooled"]["macro_f1_8"], res_03g["pooled"]["mAP_8"], res_03g["pooled"]["subset_acc"], str(res_03g["ci95"])),
    ("EXP-04C 5-Expert Blend", res_04c["pooled"]["macro_f1_8"], res_04c["pooled"]["mAP_8"], res_04c["pooled"]["subset_acc"], str(res_04c["ci95"])),
    ("EXP-04D Stage-1 Gated Blend", res_04d["pooled"]["macro_f1_8"], res_04d["pooled"]["mAP_8"], res_04d["pooled"]["subset_acc"], str(res_04d["ci95"])),
    ("EXP-04E Cross-Label + Gated", res_04e["pooled"]["macro_f1_8"], res_04e["pooled"]["mAP_8"], res_04e["pooled"]["subset_acc"], str(res_04e["ci95"])),
]
prog_df = pd.DataFrame(prog_rows, columns=["experiment", "macro_f1_8", "mAP_8", "subset_acc", "ci95"])
prog_df.to_csv(os.path.join(EXP04_RESULTS, "exp04_final_progression.csv"), index=False)
print("\n=== HONEST GROUPED 5-FOLD CV PROGRESSION (EXP-00 -> EXP-04) ===")
print(prog_df.to_string(index=False))

best_04 = max([res_04c, res_04d, res_04e], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nBest EXP-04 Model: {best_04['exp_name']} | Macro-F1 = {best_04['pooled']['macro_f1_8']:.4f} | mAP = {best_04['pooled']['mAP_8']:.4f} | Subset Acc = {best_04['pooled']['subset_acc']:.4f}")

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "exp03g": res_03g["pooled"]["per_label"][lbl]["f1"],
        "04c_blend": res_04c["pooled"]["per_label"][lbl]["f1"],
        "04d_gated": res_04d["pooled"]["per_label"][lbl]["f1"],
        "04e_xlbl": res_04e["pooled"]["per_label"][lbl]["f1"],
        "best_ap": best_04["pooled"]["per_label"][lbl]["ap"],
    })
cls_df = pd.DataFrame(cls_rows)
cls_df.to_csv(os.path.join(EXP04_RESULTS, "exp04_final_per_class.csv"), index=False)
print("\n=== PER-CLASS F1: EXP-03G vs EXP-04C / 04D / 04E ===")
print(cls_df.to_string(index=False))

# Plot EXP-00 -> EXP-04 progression
fig, ax = plt.subplots(figsize=(10.5, 4.8))
names = ["EXP-00C\nBasic", "EXP-02B\nStatic t=0", "EXP-01D\nBehav", "EXP-03G\nFusion", "EXP-04C\n5-Expert", "EXP-04D\nS1-Gated", "EXP-04E\nX-Label"]
f1s = prog_df["macro_f1_8"].tolist()
maps = prog_df["mAP_8"].tolist()
x = np.arange(len(names))
ax.bar(x - 0.18, f1s, width=0.35, label="Macro-F1 (8-class)", color="#2563eb")
ax.bar(x + 0.18, maps, width=0.35, label="mAP (8-class)", color="#10b981")
for i, (f1v, mpv) in enumerate(zip(f1s, maps)):
    ax.text(i - 0.18, f1v + 0.012, f"{f1v:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, mpv + 0.012, f"{mpv:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0, 1.06)
ax.set_title("Classical Benchmark Progression (Honest Clone-Grouped 5-Fold CV)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(EXP04_RESULTS, "exp04_progression.png"), dpi=150)
plt.show()

print("\nEXP-04 Step 2 OK! EXP-04 COMPLETE!")
