# ============================================================
# EXP-00 | STEP 4: Feature Registry, Clone Grouping & Frozen Splits
#   - Defines FORBIDDEN vs SAFE_EXP00_FEATURES + guard function
#   - Union-Find grouping by code_group + creator + proxy target
#   - Freezes honest grouped 5-fold CV + leaky random 5-fold CV
# ============================================================

import json
import os
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

# 1. Anti-leakage feature registry (shared across all experiments)
FORBIDDEN_FEATURES = {
    "address", "addr_leading_zeros", "addr_trailing_zeros",
    "has_source", "contract_name", "contract_name_is_null", "n_source_files",
    "compiler_version", "source_language", "is_proxy", "implementation_found_by",
    "candidate_year", "candidate_evidence", "candidate_priority",
    "class_name", "label", "labels", "num_labels",
    "data_is_partial", "window_end_block", "collected_at_utc",
    "balance_eth", "balance_wei",
    "first_tx_timestamp", "last_tx_timestamp", "creation_ts", "creation_year",
    "account_age_days", "mean_gas_price_gwei",
    "cbor_meta_len", "has_push0_opcode",
    "code_group", "effective_code_group", "creator", "impl_addr", "eip1167_target",
    "tokenName", "tokenSymbol",
}

RULE_PROXY_FEATURES = {
    "active_span_days",
    "unique_senders_count",
    "total_tx_count",
}

SAFE_EXP00_FEATURES = [
    "bytecode_size",
    "effective_code_size",
    "opcode_count",
    "unique_opcode_count",
    "total_tx_count",
    "failed_tx_count",
    "failed_tx_ratio",
    "internal_tx_count",
    "erc20_tx_count",
    "erc721_tx_count",
    "erc1155_tx_count",
    "unique_senders_count",
    "unique_receivers_count",
    "unique_method_ids_count",
    "approval_count",
    "zero_value_tx_count",
    "total_value_in_eth",
    "total_value_out_eth",
    "active_span_days",
]


def check_no_forbidden(feature_names):
    """Stop immediately if any forbidden or label column enters a safe model."""
    bad = []
    for name in feature_names:
        if name in FORBIDDEN_FEATURES or name.startswith("y_"):
            bad.append(name)
    if len(bad) > 0:
        raise ValueError(f"Forbidden leakage features detected: {bad}")


# 2. Union-Find grouping by bytecode family + deployer + proxy implementation
def build_groups(df):
    parent = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[ra] = rb

    for idx, row in df.iterrows():
        node = f"row:{idx}"
        find(node)
        keys = [
            ("code", row.get("effective_code_group")),
            ("creator", row.get("creator")),
            ("impl", row.get("impl_addr")),
            ("eip1167", row.get("eip1167_target")),
        ]
        for tag, val in keys:
            if pd.notna(val) and str(val).strip() != "":
                union(node, f"{tag}:{str(val).strip().lower()}")

    roots = [find(f"row:{idx}") for idx in range(len(df))]
    group_ids, _ = pd.factorize(pd.Series(roots))
    return group_ids.astype(int)


# 3. Build grouped multi-label 5-fold CV (outer test + inner val, zero group overlap)
def make_grouped_folds(Y8, groups, n_splits=5, seed=42):
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    # Map each group to its row indices and OR-ed label vector
    group_to_rows = {}
    group_Y8 = np.zeros((n_groups, Y8.shape[1]), dtype=int)
    for g_idx, g_id in enumerate(unique_groups):
        rows = np.where(groups == g_id)[0].tolist()
        group_to_rows[g_idx] = rows
        group_Y8[g_idx] = (Y8[rows].sum(axis=0) > 0).astype(int)

    outer_cv = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    for fold_num, (tv_g_idx, test_g_idx) in enumerate(outer_cv.split(np.zeros(n_groups), group_Y8)):
        # Inner split on trainval groups (~16.7% validation)
        inner_cv = MultilabelStratifiedKFold(n_splits=6, shuffle=True, random_state=seed + fold_num)
        tr_rel, va_rel = next(inner_cv.split(np.zeros(len(tv_g_idx)), group_Y8[tv_g_idx]))
        tr_g_idx = tv_g_idx[tr_rel]
        va_g_idx = tv_g_idx[va_rel]

        train_rows = []
        val_rows = []
        test_rows = []
        for gi in tr_g_idx:
            train_rows.extend(group_to_rows[gi])
        for gi in va_g_idx:
            val_rows.extend(group_to_rows[gi])
        for gi in test_g_idx:
            test_rows.extend(group_to_rows[gi])

        folds.append({
            "fold": fold_num,
            "train": sorted(train_rows),
            "val": sorted(val_rows),
            "test": sorted(test_rows),
        })
    return folds


# 4. Build leaky random 5-fold CV (ignores groups — ONLY for Step 8 inflation probe)
def make_random_folds(Y8, n_splits=5, seed=42):
    n = len(Y8)
    outer_cv = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    for fold_num, (tv_idx, test_idx) in enumerate(outer_cv.split(np.zeros(n), Y8)):
        inner_cv = MultilabelStratifiedKFold(n_splits=6, shuffle=True, random_state=seed + fold_num)
        tr_rel, va_rel = next(inner_cv.split(np.zeros(len(tv_idx)), Y8[tv_idx]))
        folds.append({
            "fold": fold_num,
            "train": sorted(tv_idx[tr_rel].tolist()),
            "val": sorted(tv_idx[va_rel].tolist()),
            "test": sorted(test_idx.tolist()),
        })
    return folds


# 5. Verify split integrity
def verify_splits(folds, groups, Y8, require_no_group_overlap=True):
    n = len(Y8)
    seen_test = []
    for f in folds:
        tr = set(f["train"])
        va = set(f["val"])
        te = set(f["test"])
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0, "Row overlap!"
        assert len(tr) + len(va) + len(te) == n, "Missing rows in fold!"
        seen_test.extend(f["test"])

        if require_no_group_overlap:
            g_tr = set(groups[f["train"]].tolist())
            g_va = set(groups[f["val"]].tolist())
            g_te = set(groups[f["test"]].tolist())
            assert len(g_tr & g_te) == 0, f"Fold {f['fold']} leaked group between train and test!"
            assert len(g_va & g_te) == 0, f"Fold {f['fold']} leaked group between val and test!"
            assert len(g_tr & g_va) == 0, f"Fold {f['fold']} leaked group between train and val!"

    assert sorted(seen_test) == list(range(n)), "Not every row tested exactly once!"


# ---------------- RUN STEP 4 ----------------
check_no_forbidden(SAFE_EXP00_FEATURES)

work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
Y8_COLS = ["y_" + c for c in LABELS8]
Y8 = work_df[Y8_COLS].to_numpy(dtype=int)
Y7 = Y8[:, 1:]

GROUPS = build_groups(work_df)
work_df["group_id"] = GROUPS
work_df.to_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), index=False)
np.save(os.path.join(CACHE_DIR, "groups.npy"), GROUPS)

GROUPED_FOLDS = make_grouped_folds(Y8, GROUPS, n_splits=N_FOLDS, seed=SEED)
RANDOM_FOLDS = make_random_folds(Y8, n_splits=N_FOLDS, seed=SEED)

verify_splits(GROUPED_FOLDS, GROUPS, Y8, require_no_group_overlap=True)
verify_splits(RANDOM_FOLDS, GROUPS, Y8, require_no_group_overlap=False)

with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "w", encoding="utf-8") as f:
    json.dump(GROUPED_FOLDS, f, indent=2)
with open(os.path.join(SPLIT_DIR, "cv_random_seed42.json"), "w", encoding="utf-8") as f:
    json.dump(RANDOM_FOLDS, f, indent=2)

# Print group summary & per-fold test positive counts
group_sizes = pd.Series(GROUPS).value_counts()
print(f"Total contracts: {len(work_df)}  |  Unique Union-Find groups: {len(group_sizes)}  |  Largest group: {int(group_sizes.iloc[0])}")

fold_table = []
for f in GROUPED_FOLDS:
    row_info = {"fold": f["fold"], "n_train": len(f["train"]), "n_val": len(f["val"]), "n_test": len(f["test"])}
    for j, name in enumerate(LABELS8):
        row_info[name[:10]] = int(Y8[f["test"], j].sum())
    fold_table.append(row_info)

print("\nHonest Grouped 5-Fold CV — test positives per fold (ZERO group leakage verified):")
print(pd.DataFrame(fold_table).to_string(index=False))

# Count how many groups leak in the random split (just to preview Step 8)
leaked_counts = []
for f in RANDOM_FOLDS:
    g_tr = set(GROUPS[f["train"]].tolist())
    g_te = set(GROUPS[f["test"]].tolist())
    leaked_counts.append(len(g_tr & g_te))
print(f"\nLeaky Random Split — groups shared between train & test per fold: {leaked_counts}")
print("\nStep 4 OK!")
