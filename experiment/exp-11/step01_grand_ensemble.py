# ============================================================
# EXP-11 | STEP 1: Grand Deep + Classical Ensemble & Calibration
#   - Combines 4 truly diverse model families (zero retraining, all
#     strictly leakage-free per-fold predictions on GROUPED_FOLDS):
#       F1: Classical Behavioral + Selected + Chains + Hier (EXP-01/03/04)
#       F2: Classical Sparse Static t=0 Linear SVM (EXP-02B)
#       F3: Deep Event Sequence Models — Transformer & BiGRU+MLP (EXP-06A/C)
#       F4: Deep 4-Modality HybridNet — Indep & Query2Label (EXP-08A/B)
#   - EXP-11A: Equal Deep + Classical Average (standard decoding)
#   - EXP-11B: Per-Label Inner-Val Optimal Convex Weights (standard decoding)
#   - EXP-11C: EXP-11B + Multimodal Deep+Classical Stage-1 Benign Gate
#   - EXP-11D: EXP-11C + Nested Cross-Label Calibrator (Grand Champion)
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

EXP11_DIR = "/kaggle/working/exp11"
EXP11_CACHE = os.path.join(EXP11_DIR, "cache")
EXP11_RESULTS = os.path.join(EXP11_DIR, "results")
os.makedirs(EXP11_CACHE, exist_ok=True)
os.makedirs(EXP11_RESULTS, exist_ok=True)


# Helper: extract the 4 clean super-family (P7_va, P7_te) tensors for a fold
def get_4_family_probs(tr, va, te):
    key = (len(tr), len(va), int(te[0]))

    # F1: Classical Behavioral + Selected + Chains + Hier
    p_beh_va = (stored_lgb[key][0] + stored_xgb[key][0] + stored_cat[key][0]) / 3.0
    p_beh_te = (stored_lgb[key][1] + stored_xgb[key][1] + stored_cat[key][1]) / 3.0
    f1_va = 0.30 * p_beh_va + 0.30 * st_03f[key][0] + 0.15 * st_04a[key][0] + 0.25 * st_04b[key][0]
    f1_te = 0.30 * p_beh_te + 0.30 * st_03f[key][1] + 0.15 * st_04a[key][1] + 0.25 * st_04b[key][1]

    # F2: Classical Sparse Static t=0 SVM
    f2_va, f2_te = st_svm[key]

    # F3: Deep Event-Sequence Models (EXP-06C BiGRU+MLP + EXP-06A Transformer)
    f3_va = 0.75 * st_06c[key][0] + 0.25 * st_06a[key][0]
    f3_te = 0.75 * st_06c[key][1] + 0.25 * st_06a[key][1]

    # F4: Deep 4-Modality HybridNet (EXP-08A Indep + EXP-08B Q2L)
    f4_va = 0.65 * st_08a[key][0] + 0.35 * st_08b[key][0]
    f4_te = 0.65 * st_08a[key][1] + 0.35 * st_08b[key][1]

    return (f1_va, f2_va, f3_va, f4_va), (f1_te, f2_te, f3_te, f4_te)


# Multimodal Stage-1 Benign-vs-Attack Probability:
# Combines Classical Stage-1 Gate (0.931 AP) + Deep EXP-06C Attack Prob (0.970 benign AP!)
MULTIMODAL_STAGE1 = {}
for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))
    p_att_cls_va, p_att_cls_te = STAGE1_PROBS[key]
    p_att_deep_va = 1.0 - np.prod(1.0 - np.clip(st_06c[key][0], 0.0, 1.0), axis=1)
    p_att_deep_te = 1.0 - np.prod(1.0 - np.clip(st_06c[key][1], 0.0, 1.0), axis=1)
    MULTIMODAL_STAGE1[key] = (
        0.55 * p_att_cls_va + 0.45 * p_att_deep_va,
        0.55 * p_att_cls_te + 0.45 * p_att_deep_te,
    )


# 1. EXP-11A: Simple 50/50 Deep + Classical Average (standard decoding)
def fit_predict_11a_equal(tr, va, te):
    (f1_v, f2_v, f3_v, f4_v), (f1_t, f2_t, f3_t, f4_t) = get_4_family_probs(tr, va, te)
    cls_va = 0.80 * f1_v + 0.20 * f2_v
    cls_te = 0.80 * f1_t + 0.20 * f2_t
    deep_va = 0.65 * f3_v + 0.35 * f4_v
    deep_te = 0.65 * f3_t + 0.35 * f4_t
    return 0.50 * cls_va + 0.50 * deep_va, 0.50 * cls_te + 0.50 * deep_te


res_11a = run_cv("exp11a_equal_deep_classical", fit_predict_11a_equal, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp11a_equal_deep_classical", "grouped_cv", "equal_deep_classical", res_11a)
np.save(os.path.join(EXP11_CACHE, "oof_exp11a_equal.npy"), res_11a["oof_P7"])


# 2. EXP-11B: Per-Label Inner-Val Optimal Convex Weights across the 4 families
#    (strictly tuned on inner validation AP ONLY!)
WEIGHT_GRID = [
    (0.40, 0.10, 0.35, 0.15),  # balanced default
    (0.55, 0.10, 0.25, 0.10),  # classical-heavy
    (0.30, 0.20, 0.30, 0.20),  # static+deep heavy
    (0.25, 0.05, 0.50, 0.20),  # deep-event heavy (phishing!)
    (0.25, 0.15, 0.25, 0.35),  # hybridnet heavy (honeypot/spam!)
    (0.45, 0.15, 0.20, 0.20),  # static+classical
    (0.35, 0.05, 0.45, 0.15),  # event+classical
    (0.50, 0.05, 0.30, 0.15),  # strong general
]

EXP11B_WEIGHTS_LOG = []

def fit_predict_11b_weighted(tr, va, te):
    (f1_v, f2_v, f3_v, f4_v), (f1_t, f2_t, f3_t, f4_t) = get_4_family_probs(tr, va, te)
    P7_va = np.zeros_like(f1_v)
    P7_te = np.zeros_like(f1_t)
    fold_w = []

    for j in range(7):
        y_va = Y7[va, j]
        best_w, best_ap = WEIGHT_GRID[0], -1.0
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            for w1, w2, w3, w4 in WEIGHT_GRID:
                pv = w1 * f1_v[:, j] + w2 * f2_v[:, j] + w3 * f3_v[:, j] + w4 * f4_v[:, j]
                ap = average_precision_score(y_va, pv)
                if ap > best_ap:
                    best_ap = ap
                    best_w = (w1, w2, w3, w4)
        w1, w2, w3, w4 = best_w
        fold_w.append(best_w)
        P7_va[:, j] = w1 * f1_v[:, j] + w2 * f2_v[:, j] + w3 * f3_v[:, j] + w4 * f4_v[:, j]
        P7_te[:, j] = w1 * f1_t[:, j] + w2 * f2_t[:, j] + w3 * f3_t[:, j] + w4 * f4_t[:, j]

    EXP11B_WEIGHTS_LOG.append(fold_w)
    return P7_va, P7_te


res_11b = run_cv("exp11b_weighted_deep_classical", fit_predict_11b_weighted, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp11b_weighted_deep_classical", "grouped_cv", "weighted4_deep_classical", res_11b)
np.save(os.path.join(EXP11_CACHE, "oof_exp11b_weighted.npy"), res_11b["oof_P7"])


# 3. Runner with Multimodal Stage-1 Benign-vs-Attack Gate (all thresholds tuned on inner val ONLY)
def run_cv_mm_gated(exp_name, prob_fn, folds, Y8, groups):
    t0 = time.time()
    n = len(Y8)
    oof_P7 = np.zeros((n, 7), dtype=float)
    oof_P_att = np.zeros(n, dtype=float)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    fold_reports, fold_thrs, fold_gates = [], [], []

    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        key = (len(tr), len(va), int(te[0]))
        P7_va, P7_te = prob_fn(tr, va, te)
        p_att_va, p_att_te = MULTIMODAL_STAGE1[key]

        thr7 = tune_thresholds(P7_va, Y8[va, 1:])
        best_gate, best_f1 = 0.50, -1.0
        for g in np.linspace(0.25, 0.80, 23):
            y8_va_hat = decode_with_stage1_gate(P7_va, p_att_va, thr7, float(g))
            mf1 = float(np.mean([f1_score(Y8[va, j], y8_va_hat[:, j], zero_division=0) for j in range(8)]))
            if mf1 > best_f1:
                best_f1 = mf1
                best_gate = float(g)

        Y8_te_hat = decode_with_stage1_gate(P7_te, p_att_te, thr7, best_gate)
        oof_P7[te] = P7_te
        oof_P_att[te] = p_att_te
        oof_Y8_hat[te] = Y8_te_hat
        fold_thrs.append(thr7.tolist())
        fold_gates.append(round(best_gate, 3))

        fr = compute_report(Y8[te], Y8_te_hat, np.column_stack([1.0 - p_att_te, P7_te]))
        fr["fold"] = f["fold"]
        fold_reports.append(fr)

    pooled = compute_report(Y8, oof_Y8_hat, np.column_stack([1.0 - oof_P_att, oof_P7]))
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


# EXP-11C: Weighted 4-Family Ensemble + Multimodal Stage-1 Gate
res_11c = run_cv_mm_gated("exp11c_mm_gated_ensemble", fit_predict_11b_weighted, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp11c_mm_gated_ensemble", "grouped_cv", "weighted4_mm_gated", res_11c)
np.save(os.path.join(EXP11_CACHE, "oof_exp11c_mm_gated.npy"), res_11c["oof_P7"])


# 4. EXP-11D: Grand Cross-Label Calibrated Ensemble + Multimodal Stage-1 Gate
def fit_predict_11d_grand(tr, va, te):
    P7_va_raw, P7_te_raw = fit_predict_11b_weighted(tr, va, te)
    P7_va_meta = np.zeros_like(P7_va_raw)
    P7_te_meta = np.zeros_like(P7_te_raw)

    for j in range(7):
        y_va = Y7[va, j]
        pos, neg = int(y_va.sum()), int(len(y_va) - y_va.sum())
        if pos < 2 or neg < 2:
            P7_va_meta[:, j] = P7_va_raw[:, j]
            P7_te_meta[:, j] = P7_te_raw[:, j]
            continue

        skf = StratifiedKFold(n_splits=min(3, pos, neg), shuffle=True, random_state=SEED + j)
        for itr, iva in skf.split(P7_va_raw, y_va):
            meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
            meta.fit(P7_va_raw[itr], y_va[itr])
            P7_va_meta[iva, j] = meta.predict_proba(P7_va_raw[iva])[:, 1]

        meta_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        meta_full.fit(P7_va_raw, y_va)
        P7_te_meta[:, j] = meta_full.predict_proba(P7_te_raw)[:, 1]

    return 0.55 * P7_va_raw + 0.45 * P7_va_meta, 0.55 * P7_te_raw + 0.45 * P7_te_meta


res_11d = run_cv_mm_gated("exp11d_grand_ensemble", fit_predict_11d_grand, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp11d_grand_ensemble", "grouped_cv", "grand_deep_classical", res_11d)
np.save(os.path.join(EXP11_CACHE, "oof_exp11d_grand.npy"), res_11d["oof_P7"])

# 5. Master Comparison Table (Full Project Progression EXP-00 -> EXP-11)
master_rows = [
    ("EXP-00A Trivial Prior", 0.1410, 0.1388, 0.1011, "[0.1060, 0.1719]"),
    ("EXP-00B Forbidden Leakage Probe", 0.4129, 0.4520, 0.2202, "[0.3577, 0.4651]"),
    ("EXP-00C Basic Safe (17 feats)", 0.6469, 0.7686, 0.4765, "[0.5804, 0.7022]"),
    ("EXP-02B Static t=0 SVM", res_02b["pooled"]["macro_f1_8"], res_02b["pooled"]["mAP_8"], res_02b["pooled"]["subset_acc"], str(res_02b["ci95"])),
    ("EXP-01D Behavioral 3-GBDT", res_blend["pooled"]["macro_f1_8"], res_blend["pooled"]["mAP_8"], res_blend["pooled"]["subset_acc"], str(res_blend["ci95"])),
    ("EXP-06C Deep BiGRU+MLP (GPU)", res_06c["pooled"]["macro_f1_8"], res_06c["pooled"]["mAP_8"], res_06c["pooled"]["subset_acc"], str(res_06c["ci95"])),
    ("EXP-08A HybridNet 4-Mod (GPU)", res_08a["pooled"]["macro_f1_8"], res_08a["pooled"]["mAP_8"], res_08a["pooled"]["subset_acc"], str(res_08a["ci95"])),
    ("EXP-04E Classical Champion", res_04e["pooled"]["macro_f1_8"], res_04e["pooled"]["mAP_8"], res_04e["pooled"]["subset_acc"], str(res_04e["ci95"])),
    ("EXP-11A Equal Deep+Classical", res_11a["pooled"]["macro_f1_8"], res_11a["pooled"]["mAP_8"], res_11a["pooled"]["subset_acc"], str(res_11a["ci95"])),
    ("EXP-11B Weighted 4-Family", res_11b["pooled"]["macro_f1_8"], res_11b["pooled"]["mAP_8"], res_11b["pooled"]["subset_acc"], str(res_11b["ci95"])),
    ("EXP-11C Weighted + MM Gate", res_11c["pooled"]["macro_f1_8"], res_11c["pooled"]["mAP_8"], res_11c["pooled"]["subset_acc"], str(res_11c["ci95"])),
    ("EXP-11D Grand Ensemble", res_11d["pooled"]["macro_f1_8"], res_11d["pooled"]["mAP_8"], res_11d["pooled"]["subset_acc"], str(res_11d["ci95"])),
]
master_df = pd.DataFrame(master_rows, columns=["stage", "macro_f1_8", "mAP_8", "subset_acc", "ci95"])
master_df.to_csv(os.path.join(EXP11_RESULTS, "exp11_master_progression.csv"), index=False)
print("=== MASTER PROGRESSION: EXP-00 -> EXP-11 (HONEST CLONE-GROUPED 5-FOLD CV) ===")
print(master_df.to_string(index=False))

best_11 = max([res_11a, res_11b, res_11c, res_11d], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nGRAND CHAMPION: {best_11['exp_name']} | Macro-F1 = {best_11['pooled']['macro_f1_8']:.4f} (95% CI: {best_11['ci95']}) | mAP = {best_11['pooled']['mAP_8']:.4f} | Subset Acc = {best_11['pooled']['subset_acc']:.4f}")

# Per-class comparison: Best Classical vs Best Deep vs Grand Ensemble
cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "04e_classical": res_04e["pooled"]["per_label"][lbl]["f1"],
        "06c_deep_seq": res_06c["pooled"]["per_label"][lbl]["f1"],
        "08a_hybridnet": res_08a["pooled"]["per_label"][lbl]["f1"],
        "11a_equal": res_11a["pooled"]["per_label"][lbl]["f1"],
        "11c_mm_gate": res_11c["pooled"]["per_label"][lbl]["f1"],
        "11d_grand": res_11d["pooled"]["per_label"][lbl]["f1"],
        "grand_ap": best_11["pooled"]["per_label"][lbl]["ap"],
    })
cls11_df = pd.DataFrame(cls_rows)
cls11_df.to_csv(os.path.join(EXP11_RESULTS, "exp11_per_class_champions.csv"), index=False)
print("\n=== PER-CLASS F1: CLASSICAL vs DEEP vs GRAND ENSEMBLE ===")
print(cls11_df.to_string(index=False))

# Plot Grand Benchmark Progression
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

ax = axes[0]
plot_stages = ["EXP-00C\nBasic", "EXP-02B\nStatic t=0", "EXP-01D\nBehav", "EXP-08A\nHybridNet", "EXP-06C\nBiGRU+MLP", "EXP-04E\nClassical", "EXP-11\nGrand Best"]
f1_pts = [
    0.6469, res_02b["pooled"]["macro_f1_8"], res_blend["pooled"]["macro_f1_8"],
    res_08a["pooled"]["macro_f1_8"], res_06c["pooled"]["macro_f1_8"],
    res_04e["pooled"]["macro_f1_8"], best_11["pooled"]["macro_f1_8"],
]
map_pts = [
    0.7686, res_02b["pooled"]["mAP_8"], res_blend["pooled"]["mAP_8"],
    res_08a["pooled"]["mAP_8"], res_06c["pooled"]["mAP_8"],
    res_04e["pooled"]["mAP_8"], best_11["pooled"]["mAP_8"],
]
x = np.arange(len(plot_stages))
ax.bar(x - 0.18, f1_pts, width=0.35, label="Macro-F1 (8-class)", color="#2563eb")
ax.bar(x + 0.18, map_pts, width=0.35, label="mAP (8-class)", color="#10b981")
for i, (f1v, mpv) in enumerate(zip(f1_pts, map_pts)):
    ax.text(i - 0.18, f1v + 0.012, f"{f1v:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, mpv + 0.012, f"{mpv:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(plot_stages, fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_title("Full Benchmark Progression (Honest Clone-Grouped CV)")
ax.legend()

ax = axes[1]
short_names = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]
x2 = np.arange(len(short_names))
w = 0.26
ax.bar(x2 - w, cls11_df["04e_classical"], width=w, label="EXP-04E Classical", color="#94a3b8")
ax.bar(x2, cls11_df["06c_deep_seq"], width=w, label="EXP-06C Deep BiGRU", color="#f59e0b")
ax.bar(x2 + w, [best_11["pooled"]["per_label"][c]["f1"] for c in LABELS8], width=w, label=f"Grand Best ({best_11['pooled']['macro_f1_8']:.4f})", color="#2563eb")
ax.set_xticks(x2)
ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_ylabel("F1 Score")
ax.set_title("Per-Class F1: Classical vs Deep vs Grand Ensemble")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(EXP11_RESULTS, "exp11_grand_ensemble.png"), dpi=150)
plt.show()

print("\nEXP-11 OK! GRAND ENSEMBLE COMPLETE!")
