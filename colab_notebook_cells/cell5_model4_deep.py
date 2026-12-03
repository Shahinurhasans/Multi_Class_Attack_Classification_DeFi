# ============================================================================
# CELL 5 -- MODEL 4 / 6: DeepEventTabNet alone
#   5-stream event BiGRU + tabular MLP + bytecode Conv1D, trained with
#   asymmetric multi-label loss under bf16 AMP on the L4 GPU.
# seed=42, 5-fold clone-grouped OOF. No Stage-1 gate (benign = no class fires);
# noisy-OR 1 - prod(1 - P_j) serves as the benign-ranking probability.
#
# No training. Uses cached tv_deep/te_deep from PRED_DEEP_DIR (Stage 5).
# Fold index metadata (tv_idx / te_idx) is re-used from the classical .npz,
# since both stages share the same clone-grouped splits.
#
# Runs in ~45-60 s on CPU.
# ============================================================================

import os, time, json
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)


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


seed = SEED
print(f"[MODEL 4 -- Deep Event BiGRU + Tabular MLP + Bytecode Conv1D (alone)]  "
      f"seed={seed}, {N_FOLDS}-fold OOF")
print(f"  source: {PRED_DEEP_DIR}/seed{seed}_fold*.npz  (tv_deep / te_deep)\n")

oof_P7 = np.zeros((N, 7), dtype=np.float32)
oof_Y8 = np.zeros((N, 8), dtype=int)
t0 = time.time()

for f in FOLDS:
    f_num = f["fold"]
    c = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")   # for tv_idx / te_idx
    d = np.load(f"{PRED_DEEP_DIR}/seed{seed}_fold{f_num}.npz")
    tv, te           = c["tv_idx"], c["te_idx"]
    tv_deep, te_deep = d["tv_deep"], d["te_deep"]

    thr = tune_thresholds_maxmargin(tv_deep, Y8[tv, 1:])
    y7_hat = (te_deep >= thr[None, :]).astype(int)
    y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])

    oof_P7[te] = te_deep
    oof_Y8[te] = y8_hat

    f1_fold = [f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
               for j in range(8) if int(Y8[te, j].sum()) > 0]
    patt_mean = float(np.mean(1.0 - np.prod(1.0 - np.clip(te_deep, 0.0, 1.0), axis=1)))
    thr_str = " ".join(f"{t:.2f}" for t in thr)
    print(f"  [fold {f_num+1}/{N_FOLDS}] n_test={len(te):5d} | "
          f"macro_F1={float(np.mean(f1_fold)):.4f} | mean(p_att_noisyOR)={patt_mean:.3f} | "
          f"thr=[{thr_str}] | cum_time={time.time()-t0:.1f}s", flush=True)

P8_for_ap = np.column_stack([np.prod(1.0 - np.clip(oof_P7, 0.0, 1.0), axis=1), oof_P7])
rep = compute_report(Y8, oof_Y8, P8_for_ap)

os.makedirs(RESULT_DIR, exist_ok=True)
np.savez(f"{RESULT_DIR}/model4_deep_oof.npz", P7=oof_P7, Y8=oof_Y8)
with open(f"{RESULT_DIR}/model4_deep_report.json", "w") as fp:
    json.dump(rep, fp, indent=2)
per_cls = pd.DataFrame(rep["per_label"]).T
per_cls.index.name = "class"
per_cls.to_csv(f"{RESULT_DIR}/model4_deep_per_class.csv")

print("\n" + "=" * 78)
print(f"MODEL 4 RESULTS -- DeepEventTabNet alone  seed={seed}, N={N:,}")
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
print(f"  saved: {RESULT_DIR}/model4_deep_report.json")
print(f"         {RESULT_DIR}/model4_deep_per_class.csv")
print(f"         {RESULT_DIR}/model4_deep_oof.npz")
print("\n[OK] MODEL 4 DONE.")
