# ============================================================
# FULL PIPELINE | STEP 1: Config, GPU Detection & 8-Class Labels
#   - Works on BOTH Full Dataset (41,837+ contracts on H100/A100)
#     and Demo Dataset (on Kaggle T4) automatically!
#   - Drops exploit_contract (class 8); enforces 8-class multi-label
#   - Sets anti-leakage FORBIDDEN_FEATURES registry & guard function
# ============================================================

import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import torch

# 1. Install only missing lightweight packages (keep prebuilt CUDA wheels)
for pkg in ["iterative-stratification", "catboost", "ijson"]:
    mod = "iterstrat" if pkg == "iterative-stratification" else pkg
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

# 2. Fixed 8-Class Multi-Label Taxonomy (exploit_contract DROPPED)
LABELS8 = [
    "benign",
    "phishing",
    "honeypot",
    "rug_pull",
    "address_poisoning",
    "malicious_mev",
    "flash_loan_attack",
    "spam_impersonation_token",
]
ATTACK_LABELS = LABELS8[1:]  # benign = 1 iff all 7 attack labels are 0

# 3. Anti-Leakage Forbidden Feature Registry (shared across all stages)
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


def check_no_forbidden(feature_names):
    bad = [n for n in feature_names if n in FORBIDDEN_FEATURES or n.startswith("y_")]
    if bad:
        raise ValueError(f"Forbidden leakage features detected: {bad}")


# 4. Auto-detect dataset paths (override RAW_DATA_DIR / CANDIDATES_CSV if needed)
RAW_DATA_DIR = os.environ.get("DEFI_RAW_DIR", "")
CANDIDATES_CSV = os.environ.get("DEFI_CANDIDATES_CSV", "")
WORK_DIR = os.environ.get("DEFI_WORK_DIR", "/kaggle/working/defi_full_pipeline")


def find_file(names, roots):
    for root_dir in roots:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for fname in names:
            direct = os.path.join(root_dir, fname)
            if os.path.exists(direct):
                return direct
        for root, _, files in os.walk(root_dir):
            for fname in names:
                if fname in files:
                    return os.path.join(root, fname)
    return None


SEARCH_ROOTS = [RAW_DATA_DIR, "/kaggle/input", "/content", "/workspace", "."]
MASTER_CSV = find_file(["master_full_dataset.csv", "master_dataset.csv", "master_demo_dataset.csv"], SEARCH_ROOTS)
if not CANDIDATES_CSV or not os.path.exists(CANDIDATES_CSV):
    CANDIDATES_CSV = find_file(["etherscan_candidates.csv"], SEARCH_ROOTS)

if MASTER_CSV is None:
    raise FileNotFoundError("Could not find master_full_dataset.csv or master_demo_dataset.csv! Set DEFI_RAW_DIR.")

DATA_DIR = os.path.dirname(MASTER_CSV)
CACHE_DIR = os.path.join(WORK_DIR, "cache")
SPLIT_DIR = os.path.join(CACHE_DIR, "splits")
RESULT_DIR = os.path.join(WORK_DIR, "results")
os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 5. Load master CSV, drop exploit_contract, join/verify 8-class multi-labels
df = pd.read_csv(MASTER_CSV, low_memory=False)
df["address"] = df["address"].astype(str).str.strip().str.lower()
df["class_name"] = df["class_name"].astype(str).str.strip().str.lower()

before_n = len(df)
df = df[(df["class_name"] != "exploit_contract") & (df.get("label", 0) != 8)].copy()
df = df.drop_duplicates("address").reset_index(drop=True)

y_cols = ["y_" + c for c in ATTACK_LABELS]
if CANDIDATES_CSV and os.path.exists(CANDIDATES_CSV):
    drop_old = ["labels", "num_labels", "y_benign", "y_exploit_contract"] + y_cols
    df = df.drop(columns=[c for c in drop_old if c in df.columns])
    cands = pd.read_csv(CANDIDATES_CSV, low_memory=False)
    cands["address"] = cands["address"].astype(str).str.strip().str.lower()
    df = df.merge(cands[["address"] + y_cols].drop_duplicates("address"), on="address", how="left")
    if df[y_cols[0]].isna().any():
        raise ValueError(f"{int(df[y_cols[0]].isna().sum())} addresses missing from etherscan_candidates.csv!")
else:
    missing = [c for c in y_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {missing} in master CSV — provide etherscan_candidates.csv!")

for c in y_cols:
    df[c] = df[c].astype(int)

attack_sum = df[y_cols].sum(axis=1)
df["y_benign"] = (attack_sum == 0).astype(int)
df["num_labels"] = attack_sum.astype(int)
df["labels"] = [
    "|".join([c for c in ATTACK_LABELS if row["y_" + c] == 1]) or "benign"
    for _, row in df.iterrows()
]

assert df["address"].is_unique, "Duplicate addresses!"
assert int(df[df["class_name"] == "benign"]["num_labels"].sum()) == 0, "Benign row has attack label!"
assert int((df[df["class_name"] != "benign"]["num_labels"] == 0).sum()) == 0, "Attack row has 0 labels!"

# 6. Auto-scale compute profile based on dataset size & GPU capability
IS_FULL_DATASET = len(df) >= 5000
SEEDS = [42, 1337, 2024] if IS_FULL_DATASET else [42]
N_FOLDS = 5
MAX_OP_LEN = 4096 if IS_FULL_DATASET else 2048
MAX_EVENTS = 512 if IS_FULL_DATASET else 256
BATCH_SIZE = 128 if IS_FULL_DATASET else 32
N_WORKERS = max(1, min(16, (os.cpu_count() or 2)))

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

LABELS_CSV = os.path.join(CACHE_DIR, "labels_8class.csv")
df.to_csv(LABELS_CSV, index=False)

print(f"Loaded {before_n:,} rows -> kept {len(df):,} clean 8-class contracts (IS_FULL_DATASET={IS_FULL_DATASET})")
print(f"Hardware  : {GPU_NAME} | CPU workers={N_WORKERS} | AMP={AMP_DTYPE} | Seeds={SEEDS}")
print(f"Paths     : DATA_DIR={DATA_DIR} | WORK_DIR={WORK_DIR}")
print("\nClass positive counts (multi-label):")
for c in LABELS8:
    cnt = int(df["y_" + c].sum())
    print(f"  {c:26s}: {cnt:6,d} ({100.0 * cnt / len(df):5.2f}%)")
print("\nFull Pipeline Step 1 OK!")
