# ============================================================
# FULL PIPELINE | STEP 6: Grand Multimodal Ensemble, Calibration
#                         & Q1 Publication Report
#   - Combines cached per-(seed, fold) predictions from Steps 4 & 5:
#       * GBDT Suite (CatBoost + XGBoost GPU + LightGBM)
#       * Sparse Static TF-IDF Calibrated Linear SVM
#       * Deep Event BiGRU + TabularMLP + Bytecode Conv1D (GPU)
#   - Logit-space fusion + Clone-Grouped Cross-Label Meta-Calibrator
#     + Max-Margin Midpoint Thresholding + Multimodal Stage-1 Gate
#     (ALL tuned strictly on nested inner OOF — ZERO test leakage!)
#   - Reports 3-seed mean +/- std, pooled OOF, 95% group-bootstrap CI,
#     and per-class Precision / Recall / F1 / AP tables + plots
# ============================================================

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold


def apply_cross_label_calibrator(tv_P7, tv_Y7, te_P7, tv_groups, seed=42):
    tv_meta = np.zeros_like(tv_P7)
    te_meta = np.zeros_like(te_P7)
    tv_Z = safe_logit(tv_P7)
    te_Z = safe_logit(te_P7)

    uniq_g = np.unique(tv_groups)
    g_to_loc = {}
    g_Y7 = np.zeros((len(uniq_g), 7), dtype=int)
    for gi, gid in enumerate(uniq_g):
        loc = np.where(tv_groups == gid)[0].tolist()
        g_to_loc[gi] = loc
        g_Y7[gi] = (tv_Y7[loc].sum(axis=0) > 0).astype(int)

    mskf = MultilabelStratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    meta_splits = [
        (sorted([i for gi in gtr for i in g_to_loc[gi]]), sorted([i for gi in gva for i in g_to_loc[gi]]))
        for gtr, gva in mskf.split(np.zeros(len(uniq_g)), g_Y7)
    ]

    for j in range(7):
        y = tv_Y7[:, j]
        if y.sum() < 3:
            tv_meta[:, j], te_meta[:, j] = tv_P7[:, j], te_P7[:, j]
            continue
        for ltr, lva in meta_splits:
            if y[ltr].sum() == 0:
                tv_meta[lva, j] = tv_P7[lva, j]
                continue
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
            clf.fit(tv_Z[ltr], y[ltr])
            tv_meta[lva, j] = clf.predict_proba(tv_Z[lva])[:, 1]

        clf_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        clf_full.fit(tv_Z, y)
        te_meta[:, j] = clf_full.predict_proba(te_Z)[:, 1]

    return (
        expit(0.65 * safe_logit(tv_P7) + 0.35 * safe_logit(tv_meta)),
        expit(0.65 * safe_logit(te_P7) + 0.35 * safe_logit(te_meta)),
    )


W3_GRID = [
    (0.55, 0.10, 0.35), (0.65, 0.10, 0.25), (0.45, 0.25, 0.30), (0.35, 0.35, 0.30),
    (0.40, 0.15, 0.45), (0.75, 0.05, 0.20), (0.50, 0.20, 0.30), (0.30, 0.20, 0.50),
]

seed_reports = {}
seed_f1s = {"gbdt_svm": [], "deep_gpu": [], "grand_fused": [], "grand_xlabel": []}
seed_maps = {"gbdt_svm": [], "deep_gpu": [], "grand_fused": [], "grand_xlabel": []}
seed_accs = {"gbdt_svm": [], "deep_gpu": [], "grand_fused": [], "grand_xlabel": []}

n = len(Y8)

for seed in SEEDS:
    oof_cls_P7, oof_cls_Patt, oof_cls_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
    oof_deep_P7, oof_deep_Y8 = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
    oof_fus_P7, oof_fus_Patt, oof_fus_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
    oof_xl_P7, oof_xl_Patt, oof_xl_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)

    for f in ALL_SEED_FOLDS[seed]:
        f_num = f["fold"]
        c_data = np.load(os.path.join(PRED_CLS_DIR, f"seed{seed}_fold{f_num}.npz"))
        d_data = np.load(os.path.join(PRED_DEEP_DIR, f"seed{seed}_fold{f_num}.npz"))

        tv, te = c_data["tv_idx"], c_data["te_idx"]
        tv_gbdt, tv_svm, tv_patt_c = c_data["tv_gbdt"], c_data["tv_svm"], c_data["tv_patt"]
        te_gbdt, te_svm, te_patt_c = c_data["te_gbdt"], c_data["te_svm"], c_data["te_patt"]
        tv_deep, te_deep = d_data["tv_deep"], d_data["te_deep"]

        # 1. Classical GBDT + Static SVM baseline
        tv_cs = expit(0.80 * safe_logit(tv_gbdt) + 0.20 * safe_logit(tv_svm))
        te_cs = expit(0.80 * safe_logit(te_gbdt) + 0.20 * safe_logit(te_svm))
        thr_cs = tune_thresholds_maxmargin(tv_cs, Y8[tv, 1:])
        gate_cs = tune_stage1_gate_maxmargin(tv_cs, tv_patt_c, Y8[tv], thr_cs)
        oof_cls_P7[te], oof_cls_Patt[te] = te_cs, te_patt_c
        oof_cls_Y8[te] = decode_with_stage1_gate(te_cs, te_patt_c, thr_cs, gate_cs)

        # 2. Deep GPU model alone
        thr_dp = tune_thresholds_maxmargin(tv_deep, Y8[tv, 1:])
        y7_dp = (te_deep >= thr_dp[None, :]).astype(int)
        oof_deep_P7[te] = te_deep
        oof_deep_Y8[te] = np.column_stack([(y7_dp.sum(axis=1) == 0).astype(int), y7_dp])

        # 3. Grand Multimodal Fusion (per-label inner-OOF optimal convex weights!)
        tv_fus, te_fus = np.zeros((len(tv), 7)), np.zeros((len(te), 7))
        for j in range(7):
            yj = Y8[tv, 1 + j]
            best_w, best_ap = W3_GRID[0], -1.0
            for w1, w2, w3 in W3_GRID:
                pv = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
                ap = average_precision_score(yj, pv)
                if ap > best_ap:
                    best_ap, best_w = ap, (w1, w2, w3)
            w1, w2, w3 = best_w
            tv_fus[:, j] = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
            te_fus[:, j] = expit(w1 * safe_logit(te_gbdt[:, j]) + w2 * safe_logit(te_svm[:, j]) + w3 * safe_logit(te_deep[:, j]))

        tv_patt_d = 1.0 - np.prod(1.0 - np.clip(tv_deep, 0.0, 1.0), axis=1)
        te_patt_d = 1.0 - np.prod(1.0 - np.clip(te_deep, 0.0, 1.0), axis=1)
        tv_patt = 0.60 * tv_patt_c + 0.40 * tv_patt_d
        te_patt = 0.60 * te_patt_c + 0.40 * te_patt_d

        thr_f = tune_thresholds_maxmargin(tv_fus, Y8[tv, 1:])
        gate_f = tune_stage1_gate_maxmargin(tv_fus, tv_patt, Y8[tv], thr_f)
        oof_fus_P7[te], oof_fus_Patt[te] = te_fus, te_patt
        oof_fus_Y8[te] = decode_with_stage1_gate(te_fus, te_patt, thr_f, gate_f)

        # 4. Grand Multimodal Fusion + Cross-Label Meta-Calibrator
        tv_xl, te_xl = apply_cross_label_calibrator(tv_fus, Y8[tv, 1:], te_fus, GROUPS[tv], seed=seed + f_num)
        thr_x = tune_thresholds_maxmargin(tv_xl, Y8[tv, 1:])
        gate_x = tune_stage1_gate_maxmargin(tv_xl, tv_patt, Y8[tv], thr_x)
        oof_xl_P7[te], oof_xl_Patt[te] = te_xl, te_patt
        oof_xl_Y8[te] = decode_with_stage1_gate(te_xl, te_patt, thr_x, gate_x)

    rep_cls = compute_report(Y8, oof_cls_Y8, np.column_stack([1.0 - oof_cls_Patt, oof_cls_P7]))
    rep_dp = compute_report(Y8, oof_deep_Y8, np.column_stack([np.prod(1.0 - np.clip(oof_deep_P7, 0.0, 1.0), axis=1), oof_deep_P7]))
    rep_fus = compute_report(Y8, oof_fus_Y8, np.column_stack([1.0 - oof_fus_Patt, oof_fus_P7]))
    rep_xl = compute_report(Y8, oof_xl_Y8, np.column_stack([1.0 - oof_xl_Patt, oof_xl_P7]))

    for k, rep in [("gbdt_svm", rep_cls), ("deep_gpu", rep_dp), ("grand_fused", rep_fus), ("grand_xlabel", rep_xl)]:
        seed_f1s[k].append(rep["macro_f1_8"])
        seed_maps[k].append(rep["mAP_8"])
        seed_accs[k].append(rep["subset_acc"])

    if seed == SEEDS[0]:
        ci_fus = group_bootstrap_ci(Y8, oof_fus_Y8, GROUPS, n_boot=1000, seed=seed)
        ci_xl = group_bootstrap_ci(Y8, oof_xl_Y8, GROUPS, n_boot=1000, seed=seed)
        seed_reports["primary"] = {
            "gbdt_svm": rep_cls, "deep_gpu": rep_dp,
            "grand_fused": rep_fus, "grand_xlabel": rep_xl,
            "ci_fused": ci_fus, "ci_xlabel": ci_xl,
        }
        np.savez(
            os.path.join(RESULT_DIR, f"oof_grand_seed{seed}.npz"),
            P7_fused=oof_fus_P7, Y8_fused=oof_fus_Y8,
            P7_xlabel=oof_xl_P7, Y8_xlabel=oof_xl_Y8,
        )

# Print & save final multi-seed Q1 summary table
sum_rows = []
for key, title in [
    ("gbdt_svm", "Classical GBDT + Static SVM"),
    ("deep_gpu", "Deep Event BiGRU+MLP+BC (GPU)"),
    ("grand_fused", "Grand Multimodal Fusion"),
    ("grand_xlabel", "Grand Fusion + Cross-Label"),
]:
    sum_rows.append({
        "model": title,
        "macro_f1_mean": round(float(np.mean(seed_f1s[key])), 4),
        "macro_f1_std": round(float(np.std(seed_f1s[key])), 4),
        "mAP_mean": round(float(np.mean(seed_maps[key])), 4),
        "subset_acc_mean": round(float(np.mean(seed_accs[key])), 4),
    })

sum_df = pd.DataFrame(sum_rows)
sum_df.to_csv(os.path.join(RESULT_DIR, "final_full_benchmark.csv"), index=False)
print(f"\n=== FINAL FULL PIPELINE BENCHMARK (N = {len(Y8):,}, {len(SEEDS)} seed(s) x {N_FOLDS}-Fold Clone-Grouped CV) ===")
print(sum_df.to_string(index=False))

best_key = "grand_xlabel" if np.mean(seed_f1s["grand_xlabel"]) >= np.mean(seed_f1s["grand_fused"]) else "grand_fused"
best_rep = seed_reports["primary"][best_key]
best_ci = seed_reports["primary"]["ci_xlabel" if best_key == "grand_xlabel" else "ci_fused"]

per_cls_df = pd.DataFrame(best_rep["per_label"]).T
per_cls_df.index.name = "class"
per_cls_df.to_csv(os.path.join(RESULT_DIR, "final_per_class_report.csv"))
print(f"\nCHAMPION ({best_key}): Macro-F1 = {best_rep['macro_f1_8']:.4f} (95% CI: {best_ci}) | mAP = {best_rep['mAP_8']:.4f} | Subset Acc = {best_rep['subset_acc']:.4f}")
print("\n=== PER-CLASS PUBLICATION TABLE ===")
print(per_cls_df.to_string())

with open(os.path.join(RESULT_DIR, "final_report.json"), "w", encoding="utf-8") as f:
    json.dump({"seeds": SEEDS, "n_contracts": int(len(Y8)), "summary": sum_rows, "champion": best_rep}, f, indent=2)

# Save publication figure
fig, ax = plt.subplots(figsize=(10.5, 4.8))
short = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]
x = np.arange(len(short))
f1s = [best_rep["per_label"][c]["f1"] for c in LABELS8]
aps = [best_rep["per_label"][c]["ap"] for c in LABELS8]
ax.bar(x - 0.18, f1s, width=0.35, label=f"F1 (Macro={best_rep['macro_f1_8']:.4f})", color="#2563eb")
ax.bar(x + 0.18, aps, width=0.35, label=f"AP (mAP={best_rep['mAP_8']:.4f})", color="#10b981")
for i, (fv, av) in enumerate(zip(f1s, aps)):
    ax.text(i - 0.18, fv + 0.015, f"{fv:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, av + 0.015, f"{av:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(short, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.09)
ax.set_ylabel("Score (Honest Clone-Grouped CV)")
ax.set_title(f"Full Pipeline Champion Per-Class Performance (N = {len(Y8):,})")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "final_per_class_performance.png"), dpi=150)
plt.show()

print(f"\nAll final tables & figures saved to: {RESULT_DIR}")
print("FULL PIPELINE COMPLETE!")
