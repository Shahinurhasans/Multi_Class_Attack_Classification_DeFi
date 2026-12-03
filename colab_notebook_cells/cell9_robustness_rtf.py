# ============================================================================
# CELL 9 -- STAGE 7a: Q1 ROBUSTNESS STRESS-TEST SUITE (PROTOCOLS R, T, F)
#   Protocol R : Rule-Proxy Circularity Ablation (drops 11 rule-proxy cols,
#                5-fold clone-grouped CV)
#   Protocol T : Temporal Concept-Drift Split (Train <=2022 -> Test >=2023,
#                zero clone-group overlap)
#   Protocol F : Leave-Largest-Clone-Families-Out (Test = clone groups size>=3)
#
# Trains fresh CatBoost models (GPU with CPU fallback). Runs in ~3-5 min on L4.
# Depends on variables set by cell1_setup_load_cache.py.
# ============================================================================

import os, time, json
import numpy as np, pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)


def preprocess_fold(X_tr, X_te, col_names, log_cols=None, scale=False):
    X_tr = np.array(X_tr, dtype=np.float64, copy=True)
    X_te = np.array(X_te, dtype=np.float64, copy=True)
    for arr in (X_tr, X_te):
        arr[~np.isfinite(arr)] = np.nan
    for j in range(X_tr.shape[1]):
        valid = X_tr[:, j][~np.isnan(X_tr[:, j])]
        med = float(np.median(valid)) if len(valid) > 0 else 0.0
        for arr in (X_tr, X_te):
            bad = np.isnan(arr[:, j])
            if np.any(bad):
                arr[bad, j] = med
    if log_cols:
        lset = set(log_cols)
        for j, name in enumerate(col_names):
            if name in lset:
                X_tr[:, j] = np.log1p(np.clip(X_tr[:, j], 0.0, None))
                X_te[:, j] = np.log1p(np.clip(X_te[:, j], 0.0, None))
    if scale:
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd[sd < 1e-6] = 1.0
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd
    return X_tr, X_te


def _fit_catboost_safe(X_tr, y_tr, X_eval, iterations, depth, spw, seed, prefer_gpu=True):
    cb_task = "GPU" if (prefer_gpu and len(X_tr) >= 2000 and torch.cuda.is_available()) else "CPU"
    gpu_kwargs = (
        {"devices": "0", "gpu_ram_part": 0.85, "boosting_type": "Plain"}
        if cb_task == "GPU" else {"thread_count": -1}
    )
    try:
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=depth,
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type=cb_task, random_seed=seed, verbose=0, **gpu_kwargs,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=min(depth, 5),
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type="CPU", thread_count=-1, random_seed=seed, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    if isinstance(X_eval, (tuple, list)):
        return tuple(cb.predict_proba(x)[:, 1] for x in X_eval)
    return cb.predict_proba(X_eval)[:, 1]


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


def eval_catboost_split(X_mat, col_names, log_cols, tr_idx, va_idx, te_idx, seed=42):
    X_tr, X_va = preprocess_fold(X_mat[tr_idx], X_mat[va_idx], col_names=col_names, log_cols=log_cols, scale=False)
    _,    X_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=col_names, log_cols=log_cols, scale=False)
    P7_va = np.zeros((len(va_idx), 7), dtype=np.float32)
    P7_te = np.zeros((len(te_idx), 7), dtype=np.float32)
    n_it = 700 if len(tr_idx) >= 3000 else 400
    depth = 6 if IS_FULL_DATASET else 5
    for j in range(7):
        y_tr = Y7[tr_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        if neg == 0:
            P7_va[:, j] = P7_te[:, j] = 1.0
            continue
        spw = float(np.sqrt(neg / max(pos, 1)))
        P7_va[:, j], P7_te[:, j] = _fit_catboost_safe(X_tr, y_tr, (X_va, X_te), n_it, depth, spw, seed + j)
    thr7 = tune_thresholds_maxmargin(P7_va, Y8[va_idx, 1:])
    y7_hat = (P7_te >= thr7[None, :]).astype(int)
    Y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
    P8 = np.column_stack([np.prod(1.0 - np.clip(P7_te, 0.0, 1.0), axis=1), P7_te])
    return compute_report(Y8[te_idx], Y8_hat, P8)


# ----------------------------- run -----------------------------------------
t0 = time.time()
seed = SEED
X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
print(f"[STAGE 7a -- Q1 ROBUSTNESS PROTOCOLS R, T, F]  seed={seed}, N={N:,}, "
      f"GPU={'YES' if torch.cuda.is_available() else 'NO'}\n")

# --- Protocol R: Rule-Proxy Circularity Ablation (5-Fold Clone-Grouped CV) ---
RULE_PROXY_DROP = {
    "active_span_secs", "n_active_days", "frac_events_first_hour", "frac_events_first_day",
    "n_unique_senders", "n_unique_counterparties", "n_normal", "n_total_events",
    "erc20_seller_buyer_ratio", "erc20_zero_val_ratio", "erc20_dust_ratio",
}
NO_PROXY_COLS = [c for c in ALL_FEAT_COLS if c not in RULE_PROXY_DROP]
NO_PROXY_LOG  = [c for c in NO_PROXY_COLS if c in LOG1P_COLS]
X_NOPROXY     = feat_df[NO_PROXY_COLS].to_numpy(dtype=np.float64)

oof_12r_P7 = np.zeros((N, 7), dtype=np.float32)
oof_12r_Y8 = np.zeros((N, 8), dtype=int)
for f in FOLDS:
    f_num = f["fold"]
    tv = np.array(f["trainval"], dtype=int)
    te = np.array(f["test"], dtype=int)
    rng_r = np.random.default_rng(seed + f_num)
    tv_grps = np.unique(GROUPS[tv])
    rng_r.shuffle(tv_grps)
    va_g = set(tv_grps[:max(1, int(0.18 * len(tv_grps)))].tolist())
    itr = np.array([i for i in tv if GROUPS[i] not in va_g], dtype=int)
    iva = np.array([i for i in tv if GROUPS[i] in va_g], dtype=int)

    X_tr, X_va = preprocess_fold(X_NOPROXY[itr], X_NOPROXY[iva], NO_PROXY_COLS, NO_PROXY_LOG, scale=False)
    _,    X_te = preprocess_fold(X_NOPROXY[itr], X_NOPROXY[te],  NO_PROXY_COLS, NO_PROXY_LOG, scale=False)
    p_va = np.zeros((len(iva), 7), dtype=np.float32)
    p_te = np.zeros((len(te), 7), dtype=np.float32)
    for j in range(7):
        y_tr = Y7[itr, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        if neg == 0:
            p_va[:, j] = p_te[:, j] = 1.0
            continue
        spw = float(np.sqrt(neg / max(pos, 1)))
        p_va[:, j], p_te[:, j] = _fit_catboost_safe(
            X_tr, y_tr, (X_va, X_te),
            700 if IS_FULL_DATASET else 400, 6 if IS_FULL_DATASET else 5,
            spw, seed + j,
        )
    thr_r = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
    y7_r = (p_te >= thr_r[None, :]).astype(int)
    oof_12r_P7[te] = p_te
    oof_12r_Y8[te] = np.column_stack([(y7_r.sum(axis=1) == 0).astype(int), y7_r])
    print(f"  [Protocol R fold {f_num+1}/{N_FOLDS}] cum_time={time.time()-t0:.1f}s", flush=True)

rep_12r = compute_report(
    Y8, oof_12r_Y8,
    np.column_stack([np.prod(1.0 - np.clip(oof_12r_P7, 0.0, 1.0), axis=1), oof_12r_P7]),
)
print(f"\n[Protocol R] No-Rule-Proxy ({len(NO_PROXY_COLS)} cols): "
      f"Macro-F1={rep_12r['macro_f1_present']:.4f} | mAP={rep_12r['mAP_present']:.4f} | "
      f"Subset Acc={rep_12r['subset_acc']:.4f}")

# --- Protocol T: Temporal Concept-Drift Split (Train <=2022 -> Test >=2023) ---
years = pd.to_numeric(meta_df["creation_year"], errors="coerce")
if "candidate_year" in meta_df.columns:
    years = years.fillna(pd.to_numeric(meta_df["candidate_year"], errors="coerce"))
years = years.fillna(2022).to_numpy(dtype=int)

te_idx_t = np.where(years >= 2023)[0]
te_groups_t = set(GROUPS[te_idx_t].tolist())
tv_idx_t = np.array([i for i in range(N) if (years[i] < 2023) and (GROUPS[i] not in te_groups_t)], dtype=int)

rep_12t = None
if len(te_idx_t) >= 20 and len(tv_idx_t) >= 40:
    rng_t = np.random.default_rng(seed)
    tv_grps_t = np.unique(GROUPS[tv_idx_t])
    rng_t.shuffle(tv_grps_t)
    va_gt = set(tv_grps_t[:max(1, int(0.18 * len(tv_grps_t)))].tolist())
    tr_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] not in va_gt], dtype=int)
    va_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] in va_gt], dtype=int)
    rep_12t = eval_catboost_split(X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, tr_idx_t, va_idx_t, te_idx_t, seed=seed)
    print(f"[Protocol T] Temporal <=2022 -> >=2023 (tr={len(tr_idx_t):,}, te={len(te_idx_t):,}): "
          f"Macro-F1={rep_12t['macro_f1_present']:.4f} | mAP={rep_12t['mAP_present']:.4f} | "
          f"Classes={rep_12t['n_present_classes']}/8")
else:
    print(f"[Protocol T] Skipped (<=2022={len(tv_idx_t)}, >=2023={len(te_idx_t)})")

# --- Protocol F: Leave-Largest-Clone-Families-Out (size >= 3 unseen test) ---
grp_size_map = pd.Series(GROUPS).value_counts().to_dict()
fam_te_idx = np.array([i for i in range(N) if grp_size_map[GROUPS[i]] >= 3], dtype=int)
fam_tv_idx = np.array([i for i in range(N) if grp_size_map[GROUPS[i]] < 3], dtype=int)

rep_12f = None
if len(fam_te_idx) >= 20 and len(fam_tv_idx) >= 40:
    rng_f = np.random.default_rng(seed + 7)
    fam_grps = np.unique(GROUPS[fam_tv_idx])
    rng_f.shuffle(fam_grps)
    va_gf = set(fam_grps[:max(1, int(0.18 * len(fam_grps)))].tolist())
    tr_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] not in va_gf], dtype=int)
    va_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] in va_gf], dtype=int)
    rep_12f = eval_catboost_split(X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, tr_idx_f, va_idx_f, fam_te_idx, seed=seed + 7)
    print(f"[Protocol F] Unseen Clone Families size>=3 (tr={len(tr_idx_f):,}, te={len(fam_te_idx):,}): "
          f"Macro-F1={rep_12f['macro_f1_present']:.4f} | mAP={rep_12f['mAP_present']:.4f} | "
          f"Classes={rep_12f['n_present_classes']}/8")
else:
    print(f"[Protocol F] Skipped (size>=3={len(fam_te_idx)}, size<3={len(fam_tv_idx)})")

os.makedirs(RESULT_DIR, exist_ok=True)
rtf_path = f"{RESULT_DIR}/exp12_rtf_report.json"
with open(rtf_path, "w") as fp:
    json.dump({
        "protocol_R_noproxy": rep_12r,
        "protocol_T_temporal": rep_12t,
        "protocol_F_unseen_families": rep_12f,
    }, fp, indent=2)

print(f"\n  wall-time: {time.time()-t0:.1f}s")
print(f"  saved: {rtf_path}")
print("\n[OK] CELL 9 (PROTOCOLS R, T, F) DONE.")
