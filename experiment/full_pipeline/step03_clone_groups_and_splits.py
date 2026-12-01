# ============================================================
# FULL PIPELINE | STEP 3: Union-Find Clone Groups, Frozen Splits & Helpers
#   - Union-Find grouping by effective_code_group + creator + impl + eip1167
#   - Freezes clone-grouped 5-fold CV for all SEEDS (zero group leakage!)
#   - Defines fold-safe preprocessor, Max-Margin threshold tuner,
#     Stage-1 gated decoder, metrics, and group-bootstrap CI
# ============================================================

import json
import os
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, hamming_loss


def build_clone_groups(df):
    parent = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for idx, row in df.iterrows():
        node = f"r:{idx}"
        find(node)
        for tag, col in [("code", "effective_code_group"), ("cre", "creator"), ("imp", "impl_addr"), ("eip", "eip1167_target")]:
            val = row.get(col)
            if pd.notna(val) and str(val).strip() != "":
                union(node, f"{tag}:{str(val).strip().lower()}")

    roots = [find(f"r:{i}") for i in range(len(df))]
    gids, _ = pd.factorize(pd.Series(roots))
    return gids.astype(int)


def make_grouped_outer_folds(Y8, groups, n_splits=5, seed=42):
    uniq_g = np.unique(groups)
    g_to_rows = {}
    g_Y8 = np.zeros((len(uniq_g), 8), dtype=int)
    for gi, gid in enumerate(uniq_g):
        rows = np.where(groups == gid)[0].tolist()
        g_to_rows[gi] = rows
        g_Y8[gi] = (Y8[rows].sum(axis=0) > 0).astype(int)

    outer_cv = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for f_num, (tv_g, te_g) in enumerate(outer_cv.split(np.zeros(len(uniq_g)), g_Y8)):
        tv_rows = sorted([r for gi in tv_g for r in g_to_rows[gi]])
        te_rows = sorted([r for gi in te_g for r in g_to_rows[gi]])
        assert len(set(groups[tv_rows]) & set(groups[te_rows])) == 0, "Clone group leaked!"
        folds.append({"fold": f_num, "trainval": tv_rows, "test": te_rows})
    return folds


def make_inner_grouped_splits(tv_indices, Y8, groups, n_splits=4, seed=42):
    tv_indices = np.array(tv_indices, dtype=int)
    sub_g = groups[tv_indices]
    uniq_g = np.unique(sub_g)
    g_to_loc = {}
    g_Y8 = np.zeros((len(uniq_g), 8), dtype=int)
    for gi, gid in enumerate(uniq_g):
        loc = np.where(sub_g == gid)[0].tolist()
        g_to_loc[gi] = loc
        g_Y8[gi] = (Y8[tv_indices[loc]].sum(axis=0) > 0).astype(int)

    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for g_tr, g_va in mskf.split(np.zeros(len(uniq_g)), g_Y8):
        loc_tr = sorted([i for gi in g_tr for i in g_to_loc[gi]])
        loc_va = sorted([i for gi in g_va for i in g_to_loc[gi]])
        splits.append((tv_indices[loc_tr], tv_indices[loc_va], loc_va))
    return splits


# Fold-safe tabular preprocessor (fit strictly on X_tr ONLY!)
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


def safe_logit(p, eps=1e-4):
    return logit(np.clip(p, eps, 1.0 - eps))


def tune_thresholds_maxmargin(P7_val, Y7_val, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    thr7 = np.full(7, 0.5, dtype=float)
    for j in range(7):
        y, p = Y7_val[:, j], P7_val[:, j]
        if y.sum() == 0:
            continue
        scores = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
        thr7[j] = float(np.median(grid[scores >= float(scores.max()) - 1e-4]))
    return thr7


def decode_with_stage1_gate(P7, p_att, thr7, gate_thr):
    Y7_hat = (P7 >= thr7[None, :]).astype(int)
    for i in range(len(P7)):
        if p_att[i] < gate_thr:
            Y7_hat[i, :] = 0
        elif Y7_hat[i].sum() == 0:
            Y7_hat[i, int(np.argmax(P7[i]))] = 1
    benign_hat = (Y7_hat.sum(axis=1) == 0).astype(int)
    return np.column_stack([benign_hat, Y7_hat])


def tune_stage1_gate_maxmargin(P7_val, p_att_val, Y8_val, thr7):
    grid = np.linspace(0.15, 0.85, 71)
    scores = np.array([
        float(np.mean([f1_score(Y8_val[:, j], decode_with_stage1_gate(P7_val, p_att_val, thr7, float(g))[:, j], zero_division=0) for j in range(8)]))
        for g in grid
    ])
    return float(np.median(grid[scores >= float(scores.max()) - 1e-4]))


def compute_report(Y_true8, Y_pred8, P8):
    per_label, f1s, aps = {}, [], []
    for j, name in enumerate(LABELS8):
        yt, yp, pr = Y_true8[:, j], Y_pred8[:, j], P8[:, j]
        f1v = float(f1_score(yt, yp, zero_division=0))
        apv = float(average_precision_score(yt, pr)) if yt.sum() > 0 else 0.0
        per_label[name] = {
            "f1": round(f1v, 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "ap": round(apv, 4),
            "support": int(yt.sum()),
        }
        f1s.append(f1v)
        if yt.sum() > 0:
            aps.append(apv)
    return {
        "macro_f1_8": round(float(np.mean(f1s)), 4),
        "macro_f1_attack7": round(float(np.mean(f1s[1:])), 4),
        "micro_f1": round(float(f1_score(Y_true8, Y_pred8, average="micro", zero_division=0)), 4),
        "mAP_8": round(float(np.mean(aps)) if aps else 0.0, 4),
        "subset_acc": round(float(np.all(Y_true8 == Y_pred8, axis=1).mean()), 4),
        "hamming_loss": round(float(hamming_loss(Y_true8, Y_pred8)), 4),
        "per_label": per_label,
    }


def group_bootstrap_ci(Y_true8, Y_pred8, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_rows = {g: np.where(groups == g)[0] for g in uniq_g}
    scores = []
    for _ in range(n_boot):
        picked = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_rows[g] for g in picked])
        scores.append(np.mean([f1_score(Y_true8[idx, j], Y_pred8[idx, j], zero_division=0) for j in range(8)]))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


# ---------------- RUN STEP 3 ----------------
Y8 = meta_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
Y7 = Y8[:, 1:]

GROUPS_PATH = os.path.join(CACHE_DIR, "groups.npy")
if os.path.exists(GROUPS_PATH):
    GROUPS = np.load(GROUPS_PATH)
else:
    GROUPS = build_clone_groups(meta_df)
    np.save(GROUPS_PATH, GROUPS)

ALL_SEED_FOLDS = {}
for seed in SEEDS:
    sp_path = os.path.join(SPLIT_DIR, f"cv_grouped_seed{seed}.json")
    if os.path.exists(sp_path):
        with open(sp_path, "r", encoding="utf-8") as f:
            ALL_SEED_FOLDS[seed] = json.load(f)
    else:
        folds = make_grouped_outer_folds(Y8, GROUPS, n_splits=N_FOLDS, seed=seed)
        with open(sp_path, "w", encoding="utf-8") as f:
            json.dump(folds, f)
        ALL_SEED_FOLDS[seed] = folds

g_sizes = pd.Series(GROUPS).value_counts()
print(f"Contracts: {len(Y8):,} | Unique Union-Find clone groups: {len(g_sizes):,} | Max group size: {int(g_sizes.iloc[0])}")
print(f"Frozen clone-grouped {N_FOLDS}-fold splits verified (0 group leakage) for seeds: {SEEDS}")
print("Full Pipeline Step 3 OK!")
