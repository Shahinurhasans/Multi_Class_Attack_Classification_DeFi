# ============================================================
# EXP-00 | STEP 2: Build Workable 8-Class Multi-Label Dataset
#   - Drops exploit_contract (class 8)
#   - Joins multi-label y_* columns from etherscan_candidates.csv
#   - Keeps max 50 for the largest class while matching the FULL ratio
#   - Saves a clean standalone workable dataset in WORKABLE_DIR
# ============================================================

import os
import shutil
import numpy as np
import pandas as pd

MAX_PER_CLASS = 50
COPY_FILES = True   # copies selected contract JSONs into WORKABLE_DIR
WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")
if COPY_FILES and os.path.exists(WORKABLE_DIR):
    shutil.rmtree(WORKABLE_DIR)
os.makedirs(WORKABLE_DIR, exist_ok=True)


# 1. Load demo master CSV and drop exploit_contract
def load_and_join_labels(master_csv, candidates_csv):
    df = pd.read_csv(master_csv, low_memory=False)
    df["address"] = df["address"].astype(str).str.strip().str.lower()
    df["class_name"] = df["class_name"].astype(str).str.strip().str.lower()

    # Drop exploit_contract (label 8)
    before = len(df)
    df = df[(df["class_name"] != "exploit_contract") & (df["label"] != 8)].copy()
    print(f"Loaded {before} rows -> dropped {before - len(df)} exploit_contract rows -> {len(df)} left")

    y_cols = ["y_" + c for c in ATTACK_LABELS]

    # If etherscan_candidates.csv is attached, join fresh y_* columns from it.
    # Otherwise, use the y_* columns already saved inside master_demo_dataset.csv.
    if candidates_csv is not None and os.path.exists(candidates_csv):
        drop_cols = ["labels", "num_labels", "y_benign", "y_exploit_contract"] + y_cols
        for col in drop_cols:
            if col in df.columns:
                df = df.drop(columns=[col])

        cands = pd.read_csv(candidates_csv, low_memory=False)
        cands["address"] = cands["address"].astype(str).str.strip().str.lower()
        cands_small = cands[["address"] + y_cols].drop_duplicates("address")

        df = df.merge(cands_small, on="address", how="left")
        missing = int(df[y_cols[0]].isna().sum())
        if missing > 0:
            raise ValueError(f"{missing} demo addresses were not found in etherscan_candidates.csv!")
    else:
        for col in ["y_exploit_contract"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        missing_cols = [col for col in y_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing {missing_cols} in master CSV — attach etherscan_candidates.csv!")

    for col in y_cols:
        df[col] = df[col].astype(int)

    # Compute y_benign (1 iff all 7 attack labels are 0), num_labels, and labels string
    attack_sum = df[y_cols].sum(axis=1)
    df["y_benign"] = (attack_sum == 0).astype(int)
    df["num_labels"] = attack_sum.astype(int)

    label_strings = []
    for _, row in df.iterrows():
        active = []
        for c in ATTACK_LABELS:
            if row["y_" + c] == 1:
                active.append(c)
        if len(active) == 0:
            label_strings.append("benign")
        else:
            label_strings.append("|".join(active))
    df["labels"] = label_strings

    # Basic sanity checks
    assert df["address"].is_unique, "Duplicate addresses found!"
    assert int(df[df["class_name"] == "benign"]["num_labels"].sum()) == 0, "Benign row has attack label!"
    assert int((df[df["class_name"] != "benign"]["num_labels"] == 0).sum()) == 0, "Attack row has 0 labels!"

    return df.reset_index(drop=True)


# 2. Compute exact targets (max 50, preserving full-dataset class ratio)
def get_ratio_targets(df, full_counts, max_per_class):
    max_full = max(full_counts.values())
    scale = max_per_class / max_full

    # Never exceed what is actually available in the demo dataset
    for c in LABELS8:
        avail = int((df["class_name"] == c).sum())
        if avail / full_counts[c] < scale:
            scale = avail / full_counts[c]

    targets = {}
    for c in LABELS8:
        targets[c] = max(1, int(round(full_counts[c] * scale)))
    return targets, scale


# 3. Sample rows per class, picking distinct code_groups first (good for 5-fold grouped CV)
def sample_balanced_groups(df, targets, seed=42):
    rng = np.random.default_rng(seed)
    picked_indices = []

    for c in LABELS8:
        sub = df[df["class_name"] == c]
        need = targets[c]
        if need >= len(sub):
            picked_indices.extend(sub.index.tolist())
            continue

        # Group row indices by code_group
        group_to_rows = {}
        for idx, row in sub.iterrows():
            g = str(row["code_group"]) if pd.notna(row["code_group"]) else f"none_{idx}"
            if g not in group_to_rows:
                group_to_rows[g] = []
            group_to_rows[g].append(idx)

        # Shuffle groups and shuffle rows inside each group
        group_keys = list(group_to_rows.keys())
        rng.shuffle(group_keys)
        for g in group_keys:
            rng.shuffle(group_to_rows[g])

        # Round-robin across distinct groups so rare classes get maximum code_group diversity
        chosen = []
        while len(chosen) < need:
            added_any = False
            for g in group_keys:
                if len(group_to_rows[g]) > 0 and len(chosen) < need:
                    chosen.append(group_to_rows[g].pop(0))
                    added_any = True
            if not added_any:
                break

        picked_indices.extend(chosen)

    out = df.loc[picked_indices].sort_values(["label", "address"]).reset_index(drop=True)
    return out


# 4. Copy selected contract files into WORKABLE_DIR
def copy_workable_files(work_df, src_root, dst_root):
    sub_json_dirs = [
        "transactions",
        "internal_transactions",
        "failed_transactions",
        os.path.join("token", "erc-20"),
        os.path.join("token", "erc-721"),
        os.path.join("token", "erc-1155"),
        "bytecode",
        "address",
    ]
    copied = 0
    for _, row in work_df.iterrows():
        cls = row["class_name"]
        addr = row["address"]
        for sub in sub_json_dirs:
            src_file = os.path.join(src_root, cls, sub, addr + ".json")
            if os.path.exists(src_file):
                dst_dir = os.path.join(dst_root, cls, sub)
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(src_file, os.path.join(dst_dir, addr + ".json"))
                copied += 1

        # Copy optional source folder if it exists
        src_code_dir = os.path.join(src_root, cls, "source", addr)
        if os.path.isdir(src_code_dir):
            dst_code_dir = os.path.join(dst_root, cls, "source", addr)
            if os.path.exists(dst_code_dir):
                shutil.rmtree(dst_code_dir)
            shutil.copytree(src_code_dir, dst_code_dir)

    return copied


# ---------------- RUN STEP 2 ----------------
df_all = load_and_join_labels(MASTER_CSV, CANDIDATES_CSV)
df_all.to_csv(os.path.join(CACHE_DIR, "labels_all_8class.csv"), index=False)

TARGETS, SCALE = get_ratio_targets(df_all, FULL_COUNTS, MAX_PER_CLASS)
work_df = sample_balanced_groups(df_all, TARGETS, seed=SEED)

WORKABLE_CSV = os.path.join(WORKABLE_DIR, "workable_master.csv")
work_df.to_csv(WORKABLE_CSV, index=False)
work_df.to_csv(os.path.join(CACHE_DIR, "workable_master.csv"), index=False)

if COPY_FILES:
    n_files = copy_workable_files(work_df, DEMO_DIR, WORKABLE_DIR)
    print(f"Copied {n_files:,} JSON files into {WORKABLE_DIR}")

# Print verification table: Full ratio vs Workable Demo ratio
total_full = sum(FULL_COUNTS.values())
total_kept = len(work_df)
rows_summary = []
for c in LABELS8:
    full_n = FULL_COUNTS[c]
    avail_n = int((df_all["class_name"] == c).sum())
    kept_sub = work_df[work_df["class_name"] == c]
    kept_n = len(kept_sub)
    pos_n = int(work_df["y_" + c].sum())
    uniq_g = int(kept_sub["code_group"].nunique(dropna=True))
    rows_summary.append({
        "class_name": c,
        "full_n": full_n,
        "full_%": round(100.0 * full_n / total_full, 2),
        "demo_avail": avail_n,
        "kept_n": kept_n,
        "kept_%": round(100.0 * kept_n / total_kept, 2),
        "multilabel_pos": pos_n,
        "unique_groups": uniq_g,
    })

summary_df = pd.DataFrame(rows_summary)
summary_df.to_csv(os.path.join(RESULT_DIR, "step02_imbalance_table.csv"), index=False)

print(f"\nScale factor used: {SCALE:.6f}  |  Total workable contracts: {total_kept}")
print(summary_df.to_string(index=False))

print("\nMulti-label combinations in workable dataset:")
combos = work_df[work_df["num_labels"] > 1]["labels"].value_counts()
print(combos.to_string() if len(combos) > 0 else "  (none)")
print("\nStep 2 OK!")
