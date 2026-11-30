# ============================================================
# EXP-11 | STEP 2: Logit-Space Calibration & Smoothed Inner-Val Thresholding
#   - Diagnosed from Step 1: EXP-11B achieved a massive 0.9234 mAP
#     (benign AP 0.982, MEV 1.000, poisoning 0.961, flash_loan 0.943),
#     but raw probability averaging across GBDT + Deep ASL + SVM caused
#     scale mismatch & noisy hard thresholds on small n_val (~34).
#   - Fix (100% strictly inside inner validation va, ZERO test leakage):
#       1. Logit-space blending (maps every family cleanly to log-odds)
#       2. Bootstrap-smoothed threshold tuning on va (25 resamples of va)
#          to eliminate single-sample threshold jitter!
#       3. Multimodal Stage-1 Benign Gate (Classical + Deep 06C, 0.982 AP!)
# ============================================================

import os
import time
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import f1_score


def safe_logit(p, eps=1e-4):
    return logit(np.clip(p, eps, 1.0 - eps))


# Bootstrap-smoothed threshold tuner (strictly on inner validation va ONLY!)
def tune_thresholds_smooth(P7_va, Y7_va, n_boot=30, seed=42):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.05, 0.95, 91)
    n_va = len(Y7_va)
    thr7 = np.full(7, 0.5, dtype=float)

    for j in range(7):
        y = Y7_va[:, j]
        p = P7_va[:, j]
        if y.sum() == 0:
            thr7[j] = 0.5
            continue

        # Collect best threshold across 30 bootstrap resamples of inner val
        boot_thrs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_va, size=n_va)
            yb, pb = y[idx], p[idx]
            if yb.sum() == 0:
                continue
            best_t, best_f = 0.5, -1.0
            for t in grid:
                f = f1_score(yb, (pb >= t).astype(int), zero_division=0)
                if f > best_f:
                    best_f = f
                    best_t = float(t)
            boot_thrs.append(best_t)

        thr7[j] = float(np.median(boot_thrs)) if boot_thrs else 0.5
    return thr7


# Logit-space Deep + Classical blend (aligns probability scales of GBDT, SVM, and Deep ASL!)
def fit_predict_11e_logit_blend(tr, va, te):
    (f1_v, f2_v, f3_v, f4_v), (f1_t, f2_t, f3_t, f4_t) = get_4_family_probs(tr, va, te)

    # Combine in log-odds space (prevents ASL [0.2..0.8] compression from distorting GBDT [0.01..0.99])
    z_va = 0.45 * safe_logit(f1_v) + 0.10 * safe_logit(f2_v) + 0.30 * safe_logit(f3_v) + 0.15 * safe_logit(f4_v)
    z_te = 0.45 * safe_logit(f1_t) + 0.10 * safe_logit(f2_t) + 0.30 * safe_logit(f3_t) + 0.15 * safe_logit(f4_t)
    return expit(z_va), expit(z_te)


def run_cv_smooth_mm_gated(exp_name, prob_fn, folds, Y8, groups):
    t0 = time.time()
    n = len(Y8)
    oof_P7, oof_P_att = np.zeros((n, 7)), np.zeros(n)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    fold_reports, fold_thrs, fold_gates = [], [], []

    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        key = (len(tr), len(va), int(te[0]))
        P7_va, P7_te = prob_fn(tr, va, te)
        p_att_va, p_att_te = MULTIMODAL_STAGE1[key]

        # Smoothed inner-val thresholds
        thr7 = tune_thresholds_smooth(P7_va, Y8[va, 1:], n_boot=30, seed=SEED + f["fold"])

        # Tune Stage-1 gate strictly on inner val
        best_gate, best_f1 = 0.50, -1.0
        for g in np.linspace(0.25, 0.80, 23):
            y8_va_hat = decode_with_stage1_gate(P7_va, p_att_va, thr7, float(g))
            mf1 = float(np.mean([f1_score(Y8[va, j], y8_va_hat[:, j], zero_division=0) for j in range(8)]))
            if mf1 > best_f1:
                best_f1, best_gate = mf1, float(g)

        Y8_te_hat = decode_with_stage1_gate(P7_te, p_att_te, thr7, best_gate)
        oof_P7[te], oof_P_att[te], oof_Y8_hat[te] = P7_te, p_att_te, Y8_te_hat
        fold_thrs.append([round(x, 3) for x in thr7.tolist()])
        fold_gates.append(round(best_gate, 3))

        fr = compute_report(Y8[te], Y8_te_hat, np.column_stack([1.0 - p_att_te, P7_te]))
        fr["fold"] = f["fold"]
        fold_reports.append(fr)

    pooled = compute_report(Y8, oof_Y8_hat, np.column_stack([1.0 - oof_P_att, oof_P7]))
    ci_lo, ci_hi = group_bootstrap_ci(Y8, oof_Y8_hat, groups, n_boot=1000, seed=SEED)
    fold_f1s = [fr["macro_f1_8"] for fr in fold_reports]
    return {
        "exp_name": exp_name, "pooled": pooled,
        "fold_macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_f1s)), 4),
        "ci95": [ci_lo, ci_hi], "elapsed_sec": round(time.time() - t0, 2),
        "fold_reports": fold_reports, "thresholds": fold_thrs,
        "gate_thresholds": fold_gates, "oof_P7": oof_P7, "oof_Y8_hat": oof_Y8_hat,
    }


# Run EXP-11E (Logit Blend + Smooth Thresholds + MM Gate) & EXP-11F (Prob Blend + Smooth Thresholds + MM Gate)
res_11e = run_cv_smooth_mm_gated("exp11e_logit_smooth_gated", fit_predict_11e_logit_blend, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp11e_logit_smooth_gated", "grouped_cv", "logit4_smooth_mm_gated", res_11e)
np.save(os.path.join(EXP11_CACHE, "oof_exp11e_logit_smooth.npy"), res_11e["oof_P7"])

res_11f = run_cv_smooth_mm_gated("exp11f_prob_smooth_gated", fit_predict_11a_equal, GROUPED_FOLDS, Y8, GROUPS)
save_exp_result("exp11f_prob_smooth_gated", "grouped_cv", "prob4_smooth_mm_gated", res_11f)
np.save(os.path.join(EXP11_CACHE, "oof_exp11f_prob_smooth.npy"), res_11f["oof_P7"])

comp = [
    ("EXP-04E Classical Champion", res_04e),
    ("EXP-06C Deep BiGRU+MLP", res_06c),
    ("EXP-11D Grand Prob+Meta", res_11d),
    ("EXP-11E Logit+Smooth+Gate", res_11e),
    ("EXP-11F Prob+Smooth+Gate", res_11f),
]
rows_c = []
for name, r in comp:
    p = r["pooled"]
    rows_c.append({
        "model": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
    })
print("=== EXP-11 STEP 2: CALIBRATED & SMOOTH-THRESHOLDED GRAND ENSEMBLES ===")
print(pd.DataFrame(rows_c).to_string(index=False))

best_overall = max([res_04e, res_11d, res_11e, res_11f], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nOVERALL PROJECT CHAMPION: {best_overall['exp_name']} | Macro-F1 = {best_overall['pooled']['macro_f1_8']:.4f} (95% CI: {best_overall['ci95']}) | mAP = {best_overall['pooled']['mAP_8']:.4f} | Subset Acc = {best_overall['pooled']['subset_acc']:.4f}")

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "04e_classical": res_04e["pooled"]["per_label"][lbl]["f1"],
        "11e_logit_sm": res_11e["pooled"]["per_label"][lbl]["f1"],
        "11f_prob_sm": res_11f["pooled"]["per_label"][lbl]["f1"],
        "11e_ap": res_11e["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 & AP (EXP-11E & EXP-11F) ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-11 Step 2 OK!")
