# ============================================================================
# CELL 3 -- MODEL 2 / 6: GBDT Suite (CatBoost + XGBoost + LightGBM logit-avg)
# seed=42, 5-fold clone-grouped OOF + Stage-1 benign-vs-attack gate.
#
# The GBDT trio was trained during Stage 4 of the main pipeline; its per-fold
# logit-averaged predictions and the Stage-1 gate's p_att are cached in
# PRED_CLS_DIR as tv_gbdt/te_gbdt and tv_patt/te_patt. This cell:
#   1. Tunes per-class max-margin thresholds on inner-OOF tv_gbdt.
#   2. Tunes the Stage-1 gate threshold on tv_patt to maximise mean active F1.
#   3. Decodes the test fold with gate + thresholds (benign if gate shuts).
#   4. Aggregates OOF predictions across folds and writes the final report.
#
# Runs in ~1-2 min on CPU. Depends on variables set by cell1_setup_load_cache.py.
# ============================================================================

import os, time, json
import numpy as np, pandas as pd
from scipy.special import logit
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)


def safe_logit(p, eps=1e-4):
    return logit(np.clip(p, eps, 1.0 - eps))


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
print(f"[MODEL 2 -- GBDT Suite (CatBoost + XGBoost + LightGBM)]  seed={seed}, {N_FOLDS}-fold OOF")
print(f"  source: {PRED_CLS_DIR}/seed{seed}_fold*.npz  (tv_gbdt / te_gbdt / tv_patt / te_patt)\n")

oof_P7   = np.zeros((N, 7), dtype=np.float32)
oof_Patt = np.zeros(N, dtype=np.float32)
oof_Y8   = np.zeros((N, 8), dtype=int)
t0 = time.time()

for f in FOLDS:
    f_num = f["fold"]
    c = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")
    tv, te  = c["tv_idx"], c["te_idx"]
    tv_gbdt = c["tv_gbdt"]
    te_gbdt = c["te_gbdt"]
    tv_patt = c["tv_patt"]
    te_patt = c["te_patt"]

    thr  = tune_thresholds_maxmargin(tv_gbdt, Y8[tv, 1:])
    gate = tune_stage1_gate_maxmargin(tv_gbdt, tv_patt, Y8[tv], thr)
    y8_hat = decode_with_stage1_gate(te_gbdt, te_patt, thr, gate, HAS_BENIGN)

    oof_P7[te]   = te_gbdt
    oof_Patt[te] = te_patt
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
np.savez(f"{RESULT_DIR}/model2_gbdt_oof.npz", P7=oof_P7, Patt=oof_Patt, Y8=oof_Y8)
with open(f"{RESULT_DIR}/model2_gbdt_report.json", "w") as fp:
    json.dump(rep, fp, indent=2)
per_cls = pd.DataFrame(rep["per_label"]).T
per_cls.index.name = "class"
per_cls.to_csv(f"{RESULT_DIR}/model2_gbdt_per_class.csv")

print("\n" + "=" * 78)
print(f"MODEL 2 RESULTS -- GBDT Suite (CB+XGB+LGB)  seed={seed}, N={N:,}")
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
print(f"  saved: {RESULT_DIR}/model2_gbdt_report.json")
print(f"         {RESULT_DIR}/model2_gbdt_per_class.csv")
print(f"         {RESULT_DIR}/model2_gbdt_oof.npz")
print("\n[OK] MODEL 2 DONE.")
