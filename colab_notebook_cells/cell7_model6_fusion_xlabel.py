# ============================================================================
# CELL 7 -- MODEL 6 / 6: Grand Multimodal Fusion + Cross-Label Meta-Calibrator
#   Same per-label AP-optimal convex logit fusion (GBDT + SVM + Deep) and
#   multimodal Stage-1 gate as Model 5, followed by a clone-grouped 4-fold
#   cross-label logistic meta-calibrator over the 7 fused attack logits
#   (residual logit blend: 0.65 * fused + 0.35 * meta) to capture inter-class
#   correlations. Thresholds + Stage-1 gate are re-tuned on calibrated tv-OOF.
#
# seed=42, 5-fold clone-grouped OOF. No training -- post-processing only.
# Runs in ~2-3 min on CPU. Depends on variables set by cell1_setup_load_cache.py.
# ============================================================================

import os, time, json
import numpy as np, pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

W3_GRID = [
    (0.55, 0.10, 0.35),
    (0.65, 0.10, 0.25),
    (0.45, 0.25, 0.30),
    (0.35, 0.35, 0.30),
    (0.40, 0.15, 0.45),
    (0.75, 0.05, 0.20),
    (0.50, 0.20, 0.30),
    (0.30, 0.20, 0.50),
]

GATE_W_CLS, GATE_W_DEEP = 0.60, 0.40
META_W_BASE, META_W_CAL = 0.65, 0.35


def safe_logit(p, eps=1e-4):
    return logit(np.clip(p, eps, 1.0 - eps))


def fuse_logits(p_gbdt, p_svm, p_deep, w_g, w_s, w_d):
    return expit(w_g * safe_logit(p_gbdt) + w_s * safe_logit(p_svm)
                 + w_d * safe_logit(p_deep))


def noisy_or_patt(p_deep):
    return 1.0 - np.prod(1.0 - np.clip(p_deep, 0.0, 1.0), axis=1)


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

    n_sp = min(4, len(uniq_g))
    mskf = MultilabelStratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed)
    meta_splits = [
        (sorted([i for gi in gtr for i in g_to_loc[gi]]),
         sorted([i for gi in gva for i in g_to_loc[gi]]))
        for gtr, gva in mskf.split(np.zeros(len(uniq_g)), g_Y7)
    ]

    for j in range(7):
        y = tv_Y7[:, j]
        pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos < 3 or neg < 3:
            tv_meta[:, j], te_meta[:, j] = tv_P7[:, j], te_P7[:, j]
            continue
        for ltr, lva in meta_splits:
            if y[ltr].sum() == 0 or y[ltr].sum() == len(ltr):
                tv_meta[lva, j] = tv_P7[lva, j]
                continue
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
            clf.fit(tv_Z[ltr], y[ltr])
            tv_meta[lva, j] = clf.predict_proba(tv_Z[lva])[:, 1]

        clf_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        clf_full.fit(tv_Z, y)
        te_meta[:, j] = clf_full.predict_proba(te_Z)[:, 1]

    return (
        expit(META_W_BASE * safe_logit(tv_P7) + META_W_CAL * safe_logit(tv_meta)),
        expit(META_W_BASE * safe_logit(te_P7) + META_W_CAL * safe_logit(te_meta)),
    )


def tune_thresholds_maxmargin(P7_val, Y7_val, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    thr7 = np.full(7, 0.5, dtype=float)
    for j in range(7):
        y, p = Y7_val[:, j], P7_val[:, j]
        if y.sum() == 0:
            thr7[j] = 1.01
            continue
        scores = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
        thr7[j] = float(np.median(grid[scores >= float(scores.max()) - 1e-4]))
    return thr7


def decode_with_stage1_gate(P7, p_att, thr7, gate_thr, has_benign=True):
    Y7_hat = (P7 >= thr7[None, :]).astype(int)
    if has_benign:
        for i in range(len(P7)):
            if p_att[i] < gate_thr:
                Y7_hat[i, :] = 0
            elif Y7_hat[i].sum() == 0:
                Y7_hat[i, int(np.argmax(P7[i]))] = 1
    else:
        for i in range(len(P7)):
            if Y7_hat[i].sum() == 0:
                Y7_hat[i, int(np.argmax(P7[i]))] = 1
    return np.column_stack([(Y7_hat.sum(axis=1) == 0).astype(int), Y7_hat])


def tune_stage1_gate_maxmargin(P7_val, p_att_val, Y8_val, thr7):
    if int(Y8_val[:, 0].sum()) == 0:
        return 0.0
    active_j = [j for j in range(8) if Y8_val[:, j].sum() > 0]
    grid = np.linspace(0.15, 0.85, 71)
    scores = np.array([
        float(np.mean([
            f1_score(Y8_val[:, j],
                     decode_with_stage1_gate(P7_val, p_att_val, thr7, float(g), True)[:, j],
                     zero_division=0)
            for j in active_j
        ]))
        for g in grid
    ])
    return float(np.median(grid[scores >= float(scores.max()) - 1e-4]))


def compute_report(Y_true8, Y_pred8, P8):
    per_label, f1_all, f1_present, aps = {}, [], [], []
    for j, name in enumerate(LABELS8):
        yt, yp, pr = Y_true8[:, j], Y_pred8[:, j], P8[:, j]
        sup = int(yt.sum())
        f1v = float(f1_score(yt, yp, zero_division=0)) if sup > 0 else 0.0
        apv = float(average_precision_score(yt, pr)) if (0 < sup < len(yt)) else 0.0
        per_label[name] = {
            "f1": round(f1v, 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4) if sup > 0 else 0.0,
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4) if sup > 0 else 0.0,
            "ap": round(apv, 4),
            "support": sup,
        }
        f1_all.append(f1v)
        if sup > 0:
            f1_present.append(f1v)
            if sup < len(yt):
                aps.append(apv)
    return {
        "macro_f1_present": round(float(np.mean(f1_present)) if f1_present else 0.0, 4),
        "macro_f1_8":       round(float(np.mean(f1_all)), 4),
        "micro_f1":         round(float(f1_score(Y_true8, Y_pred8, average="micro", zero_division=0)), 4),
        "mAP_present":      round(float(np.mean(aps)) if aps else 0.0, 4),
        "subset_acc":       round(float(np.all(Y_true8 == Y_pred8, axis=1).mean()), 4),
        "hamming_loss":     round(float(hamming_loss(Y_true8, Y_pred8)), 4),
        "n_present_classes": len(f1_present),
        "per_label": per_label,
    }


# ----------------------------- run -----------------------------------------
seed = SEED
print(f"[MODEL 6 -- Grand Multimodal Fusion + Cross-Label Meta-Calibrator]  "
      f"seed={seed}, {N_FOLDS}-fold OOF")
print(f"  W3_GRID: {len(W3_GRID)} candidate triples | "
      f"meta blend: {META_W_BASE:.2f} fused + {META_W_CAL:.2f} meta")
print(f"  gate: {GATE_W_CLS:.2f} * classical_patt + {GATE_W_DEEP:.2f} * noisy_or(deep)\n")

oof_P7   = np.zeros((N, 7), dtype=np.float32)
oof_Patt = np.zeros(N, dtype=np.float32)
oof_Y8   = np.zeros((N, 8), dtype=int)
t0 = time.time()

for f in FOLDS:
    f_num = f["fold"]
    c = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")
    d = np.load(f"{PRED_DEEP_DIR}/seed{seed}_fold{f_num}.npz")
    tv, te           = c["tv_idx"], c["te_idx"]
    tv_gbdt, te_gbdt = c["tv_gbdt"], c["te_gbdt"]
    tv_svm,  te_svm  = c["tv_svm"],  c["te_svm"]
    tv_patt, te_patt = c["tv_patt"], c["te_patt"]
    tv_deep, te_deep = d["tv_deep"], d["te_deep"]

    # --- 1. Per-label AP-optimal convex logit fusion on tv ---
    tv_fused = np.zeros_like(tv_gbdt)
    te_fused = np.zeros_like(te_gbdt)
    for j in range(7):
        y_j = Y8[tv, j + 1]
        best_triple = W3_GRID[0]
        if 0 < int(y_j.sum()) < len(y_j):
            best_ap = -1.0
            for wg, ws, wd in W3_GRID:
                fused = fuse_logits(tv_gbdt[:, j], tv_svm[:, j], tv_deep[:, j], wg, ws, wd)
                ap = float(average_precision_score(y_j, fused))
                if ap > best_ap:
                    best_ap, best_triple = ap, (wg, ws, wd)
        wg, ws, wd = best_triple
        tv_fused[:, j] = fuse_logits(tv_gbdt[:, j], tv_svm[:, j], tv_deep[:, j], wg, ws, wd)
        te_fused[:, j] = fuse_logits(te_gbdt[:, j], te_svm[:, j], te_deep[:, j], wg, ws, wd)

    # --- 2. Clone-grouped cross-label meta-calibrator ---
    tv_xl, te_xl = apply_cross_label_calibrator(
        tv_fused, Y8[tv, 1:], te_fused, GROUPS[tv], seed=seed + f_num
    )

    # --- 3. Combined multimodal Stage-1 gate + threshold tuning ---
    tv_patt_combined = GATE_W_CLS * tv_patt + GATE_W_DEEP * noisy_or_patt(tv_deep)
    te_patt_combined = GATE_W_CLS * te_patt + GATE_W_DEEP * noisy_or_patt(te_deep)

    thr  = tune_thresholds_maxmargin(tv_xl, Y8[tv, 1:])
    gate = tune_stage1_gate_maxmargin(tv_xl, tv_patt_combined, Y8[tv], thr)
    y8_hat = decode_with_stage1_gate(te_xl, te_patt_combined, thr, gate, HAS_BENIGN)

    oof_P7[te]   = te_xl
    oof_Patt[te] = te_patt_combined
    oof_Y8[te]   = y8_hat

    f1_fold = [f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
               for j in range(8) if int(Y8[te, j].sum()) > 0]
    thr_str = " ".join(f"{t:.2f}" for t in thr)
    print(f"  [fold {f_num+1}/{N_FOLDS}] n_test={len(te):5d} | "
          f"macro_F1={float(np.mean(f1_fold)):.4f} | gate={gate:.2f} | "
          f"thr=[{thr_str}] | cum_time={time.time()-t0:.1f}s", flush=True)

P8_for_ap = np.column_stack([1.0 - oof_Patt, oof_P7])
rep = compute_report(Y8, oof_Y8, P8_for_ap)

os.makedirs(RESULT_DIR, exist_ok=True)
np.savez(f"{RESULT_DIR}/model6_fusion_xlabel_oof.npz", P7=oof_P7, Patt=oof_Patt, Y8=oof_Y8)
with open(f"{RESULT_DIR}/model6_fusion_xlabel_report.json", "w") as fp:
    json.dump(rep, fp, indent=2)
per_cls = pd.DataFrame(rep["per_label"]).T
per_cls.index.name = "class"
per_cls.to_csv(f"{RESULT_DIR}/model6_fusion_xlabel_per_class.csv")

print("\n" + "=" * 78)
print(f"MODEL 6 RESULTS -- Grand Fusion + Cross-Label Calibrator  seed={seed}, N={N:,}")
print("=" * 78)
print(f"  Macro-F1 (present classes) : {rep['macro_f1_present']:.4f}")
print(f"  Macro-F1 (all 8)           : {rep['macro_f1_8']:.4f}")
print(f"  Micro-F1                   : {rep['micro_f1']:.4f}")
print(f"  mAP (present)              : {rep['mAP_present']:.4f}")
print(f"  Subset Accuracy            : {rep['subset_acc']:.4f}")
print(f"  Hamming Loss               : {rep['hamming_loss']:.4f}")
print(f"  Present classes            : {rep['n_present_classes']}/8")

print("\n  PER-CLASS (F1 / Precision / Recall / AP / support)")
for name in LABELS8:
    d = rep["per_label"][name]
    print(f"    {name:26s}  F1={d['f1']:.3f}  P={d['precision']:.3f}  "
          f"R={d['recall']:.3f}  AP={d['ap']:.3f}  support={d['support']:>5d}")

print(f"\n  wall-time: {time.time()-t0:.1f}s")
print(f"  saved: {RESULT_DIR}/model6_fusion_xlabel_report.json")
print(f"         {RESULT_DIR}/model6_fusion_xlabel_per_class.csv")
print(f"         {RESULT_DIR}/model6_fusion_xlabel_oof.npz")
print("\n[OK] MODEL 6 DONE.")
