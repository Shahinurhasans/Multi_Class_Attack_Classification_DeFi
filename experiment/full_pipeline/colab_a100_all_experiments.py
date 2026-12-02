# ==============================================================================
# DEFI SMART-CONTRACT MULTI-LABEL ATTACK CLASSIFICATION
# SINGLE-FILE COLAB A100 HIGH-RAM COMPLETE EXPERIMENT RUNNER
# ==============================================================================
# Copy & paste this ENTIRE file into ONE Google Colab cell (A100 GPU + High RAM)
# and run. No local run needed!
#
# What this script does automatically:
#   STAGE 0: Mounts Google Drive, reads DIRECTLY (READ-ONLY — zero copying!)
#            from /content/drive/MyDrive/DEFI_DATASET/dataset_full, and saves
#            all caches, checkpoints, tables, reports & plots to a separate
#            output folder (/content/drive/MyDrive/DEFI_EXPERIMENTS_A100).
#   STAGE 1: Installs only missing lightweight packages, merges ALL collected
#            master_label*.csv (works seamlessly on partial OR full data!),
#            drops exploit_contract (class 8), verifies 8-class multi-labels,
#            and enforces the anti-leakage FORBIDDEN_FEATURES guard.
#   STAGE 2: Multi-core parallel extraction of 132 zero-leakage features
#            (78 behavioral + 32 domain + 22 static), opcode/selector TF-IDF
#            corpora, [N, MAX_OP_LEN] opcode tensors, and 5-stream chronological
#            event tensors (runs BEFORE CUDA init to prevent fork deadlocks).
#   STAGE 3: Union-Find clone grouping (code_group + creator + impl + eip1167)
#            and frozen 5-fold clone-grouped CV splits (0 group overlap).
#   STAGE 4: Nested 4-Fold Clone-Grouped OOF training of Classical Suite:
#              - CatBoost (A100 GPU)
#              - XGBoost  (A100 GPU)
#              - LightGBM (All High-RAM CPU cores)
#              - Sparse Static TF-IDF Calibrated Linear SVM (opcodes + selectors)
#              - Stage-1 Benign-vs-Attack Gate
#   STAGE 5: Deep Multimodal GPU training (A100 bf16 AMP + TF32 + Asymmetric Loss)
#            of DeepEventTabNet (5-Stream Event BiGRU + TabularMLP + Bytecode Conv1D).
#   STAGE 6: Grand Multimodal Logit Fusion + Clone-Grouped Cross-Label
#            Meta-Calibrator + Max-Margin Midpoint Thresholding + Multimodal
#            Stage-1 Gate + 95% Group-Bootstrap CI + Publication Tables & Plots.
#   STAGE 7: Q1 Robustness & Reviewer Stress-Test Suite (EXP-12):
#              - Protocol R: Rule-Proxy Circularity Ablation
#              - Protocol T: Temporal Concept-Drift Split (<=2022 -> >=2023)
#              - Protocol F: Leave-Largest-Clone-Families-Out (size >= 3)
#              - Protocol E: Early-Detection Curve (K = 0, 1, 5, 10, 25, 50, All)
#
# All checkpoints, tables, JSON reports, and PNG figures are continuously synced
# to Google Drive (/content/drive/MyDrive/DEFI_EXPERIMENTS_A100/) so if Colab
# disconnects, re-running this exact cell resumes right where it left off.
# ==============================================================================

import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

# ==============================================================================
# USER CONFIGURATION (No edits needed unless you rename your Drive folders)
# ==============================================================================
# Live folder where your collector saves data (READ-ONLY here — never modified)
SOURCE_DRIVE_PROJECT = "/content/drive/MyDrive/DEFI_DATASET"
SOURCE_DATASET_DIR   = os.path.join(SOURCE_DRIVE_PROJECT, "dataset_full")

# Separate Drive folder for ALL experiment caches, checkpoints, tables & plots
# Tip: When you collect more data later, change this name (e.g. ..._RUN2) to
# keep previous results intact, OR set FORCE_REEXTRACT = True.
EXP_DRIVE_DIR   = "/content/drive/MyDrive/DEFI_EXPERIMENTS_A100"

FORCE_REEXTRACT      = False  # True = re-read master_label*.csv & re-extract features from scratch
RUN_ROBUSTNESS_SUITE = True   # True = run EXP-12 Protocols R, T, F, E after main benchmark
SEEDS_OVERRIDE       = None   # None = auto ([42, 1337, 2024] if N>=5000 else [42]); e.g. [42] for fast run
N_FOLDS              = 5

# ==============================================================================
# STAGE 0: MOUNT GOOGLE DRIVE & CONFIGURE SEPARATE OUTPUT FOLDERS (NO COPYING!)
# ==============================================================================
t_global_start = time.time()
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

# Install only missing lightweight packages (NEVER touch Colab's CUDA PyTorch!)
for pkg, mod in [
    ("iterative-stratification", "iterstrat"),
    ("catboost", "catboost"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("scikit-learn", "sklearn"),
]:
    try:
        __import__(mod)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from scipy.special import expit, logit
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

DRIVE_CACHE_DIR  = os.path.join(EXP_DRIVE_DIR, "cache")
DRIVE_RESULT_DIR = os.path.join(EXP_DRIVE_DIR, "results")

# Fast local Colab NVMe SSD workspace for numpy arrays & per-fold checkpoints (synced to Drive!)
LOCAL_BASE_DIR   = "/content/local_defi_a100" if IN_COLAB else os.path.join(EXP_DRIVE_DIR, "_local")
LOCAL_CACHE_DIR  = os.path.join(LOCAL_BASE_DIR, "cache")
LOCAL_RESULT_DIR = os.path.join(LOCAL_BASE_DIR, "results")

for d in [
    EXP_DRIVE_DIR, DRIVE_CACHE_DIR, DRIVE_RESULT_DIR,
    LOCAL_BASE_DIR, LOCAL_CACHE_DIR, LOCAL_RESULT_DIR,
]:
    os.makedirs(d, exist_ok=True)


def sync_dir(src, dst, desc="Syncing"):
    """Resumable, safe directory sync for compact cache/result folders."""
    os.makedirs(dst, exist_ok=True)
    src_slash = src.rstrip("/") + "/"
    dst_slash = dst.rstrip("/") + "/"
    t0 = time.time()
    print(f"[SYNC] {desc}: {src} -> {dst}", flush=True)
    if shutil.which("rsync"):
        cmd = ["rsync", "-a", "--no-perms", "--no-owner", "--no-group", src_slash, dst_slash]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"  Done in {time.time() - t0:.1f}s", flush=True)


def sync_file_to_drive(local_path, drive_root, local_root):
    """Immediately persist a single checkpoint/result file to Google Drive."""
    rel = os.path.relpath(local_path, local_root)
    dst = os.path.join(drive_root, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(local_path, dst)


if not os.path.exists(SOURCE_DATASET_DIR):
    raise FileNotFoundError(
        f"Source dataset folder not found: {SOURCE_DATASET_DIR}\n"
        "Check SOURCE_DATASET_DIR at the top of the script."
    )

if FORCE_REEXTRACT:
    for stale in [DRIVE_CACHE_DIR, LOCAL_CACHE_DIR]:
        if os.path.exists(stale):
            shutil.rmtree(stale)
            os.makedirs(stale, exist_ok=True)
    print("Cleared cache because FORCE_REEXTRACT=True.", flush=True)
elif os.path.exists(DRIVE_CACHE_DIR) and any(os.scandir(DRIVE_CACHE_DIR)):
    sync_dir(DRIVE_CACHE_DIR, LOCAL_CACHE_DIR, desc="Restoring cached features/checkpoints from Drive -> local SSD")

# Read directly from the actual dataset on Drive (100% READ-ONLY — zero copying!)
DATA_DIR   = SOURCE_DATASET_DIR
CACHE_DIR  = LOCAL_CACHE_DIR
SPLIT_DIR  = os.path.join(CACHE_DIR, "splits")
RESULT_DIR = LOCAL_RESULT_DIR
os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
print(f"[READY] Reading directly (READ-ONLY) from: {DATA_DIR}", flush=True)
print(f"[READY] Saving all outputs to Drive      : {EXP_DRIVE_DIR}", flush=True)


# ==============================================================================
# STAGE 1: 8-CLASS LABELS, PARTIAL/FULL CSV MERGER & ANTI-LEAKAGE GUARD
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 1: LOADING SNAPSHOT DATASET & VERIFYING 8-CLASS MULTI-LABELS")
print("=" * 78)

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
CLASS_ID_TO_NAME = {i: name for i, name in enumerate(LABELS8)}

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


LABELS_CSV = os.path.join(CACHE_DIR, "labels_8class.csv")
y_cols = ["y_" + c for c in ATTACK_LABELS]

if os.path.exists(LABELS_CSV) and not FORCE_REEXTRACT:
    print(f"Resuming with frozen labels manifest: {LABELS_CSV}", flush=True)
    df = pd.read_csv(LABELS_CSV, low_memory=False)
    before_n = len(df)
else:
    # Merge all master_label*.csv directly from DATA_DIR (READ-ONLY; captures mid-class progress!)
    label_csvs = sorted([
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.startswith("master_label") and f.endswith(".csv")
    ])
    if label_csvs:
        print(f"Found {len(label_csvs)} per-class master CSVs: {[os.path.basename(p) for p in label_csvs]}", flush=True)
        dfs = []
        for p in label_csvs:
            try:
                d = pd.read_csv(p, low_memory=False)
                if len(d) > 0:
                    dfs.append(d)
            except Exception as e:
                print(f"  Warning: could not read {p}: {e}", flush=True)
        df = pd.concat(dfs, ignore_index=True)
    else:
        fallback_csv = None
        for fname in ["master_full_dataset.csv", "master_dataset.csv", "master_demo_dataset.csv"]:
            p = os.path.join(DATA_DIR, fname)
            if os.path.exists(p):
                fallback_csv = p
                break
        if fallback_csv is None:
            raise FileNotFoundError(f"No master_label*.csv or master_full_dataset.csv found in {DATA_DIR}!")
        print(f"Loading fallback master CSV: {fallback_csv}", flush=True)
        df = pd.read_csv(fallback_csv, low_memory=False)

    before_n = len(df)
    df["address"] = df["address"].astype(str).str.strip().str.lower()
    df["class_name"] = df["class_name"].astype(str).str.strip().str.lower()
    df = df[df["address"].str.startswith("0x")].copy()
    df = df[(df["class_name"] != "exploit_contract") & (pd.to_numeric(df.get("label", 0), errors="coerce").fillna(0) != 8)].copy()
    df = df.drop_duplicates("address", keep="last").reset_index(drop=True)

    # Locate etherscan_candidates.csv directly (READ-ONLY)
    CANDIDATES_CSV = None
    for p in [
        os.path.join(SOURCE_DRIVE_PROJECT, "etherscan_candidates.csv"),
        "/content/drive/MyDrive/etherscan_candidates.csv",
        "/content/etherscan_candidates.csv",
    ]:
        if os.path.exists(p):
            CANDIDATES_CSV = p
            break

    if CANDIDATES_CSV:
        cands = pd.read_csv(CANDIDATES_CSV, low_memory=False)
        cands["address"] = cands["address"].astype(str).str.strip().str.lower()
        if all(c in cands.columns for c in y_cols):
            drop_old = ["labels", "num_labels", "y_benign", "y_exploit_contract"] + y_cols
            df = df.drop(columns=[c for c in drop_old if c in df.columns])
            df = df.merge(cands[["address"] + y_cols].drop_duplicates("address"), on="address", how="left")
            for c in ATTACK_LABELS:
                col = "y_" + c
                na_mask = df[col].isna()
                if na_mask.any():
                    df.loc[na_mask, col] = (df.loc[na_mask, "class_name"] == c).astype(int)
            print(f"Joined canonical multi-label targets from {CANDIDATES_CSV}.", flush=True)
        else:
            print("etherscan_candidates.csv has no y_* columns; using collector y_* / class_name labels.", flush=True)

    for c in ATTACK_LABELS:
        col = "y_" + c
        if col not in df.columns:
            df[col] = (df["class_name"] == c).astype(int)
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Guarantee benign rows have 0 attack flags
    benign_mask = df["class_name"] == "benign"
    df.loc[benign_mask, y_cols] = 0

    attack_sum = df[y_cols].sum(axis=1)
    df["y_benign"] = (attack_sum == 0).astype(int)
    df["num_labels"] = attack_sum.astype(int)
    df["labels"] = [
        "|".join([c for c in ATTACK_LABELS if row["y_" + c] == 1]) or "benign"
        for _, row in df.iterrows()
    ]
    df.to_csv(LABELS_CSV, index=False)
    sync_file_to_drive(LABELS_CSV, DRIVE_CACHE_DIR, CACHE_DIR)

assert df["address"].is_unique, "Duplicate addresses!"

# Auto-scale compute profile based on collected dataset size
N_SAMPLES       = len(df)
IS_FULL_DATASET = N_SAMPLES >= 5000
SEEDS           = SEEDS_OVERRIDE if SEEDS_OVERRIDE is not None else ([42, 1337, 2024] if IS_FULL_DATASET else [42])
MAX_OP_LEN      = 4096 if IS_FULL_DATASET else 2048
MAX_EVENTS      = 512  if IS_FULL_DATASET else 256
BATCH_SIZE      = 256  if N_SAMPLES >= 5000 else (128 if N_SAMPLES >= 1000 else 32)
N_WORKERS       = max(1, min(16, (os.cpu_count() or 2)))

PRESENT_LABELS = [c for c in LABELS8 if int(df["y_" + c].sum()) > 0]
MISSING_LABELS = [c for c in LABELS8 if int(df["y_" + c].sum()) == 0]

print(f"Loaded {before_n:,} raw rows -> {N_SAMPLES:,} unique clean contracts (IS_FULL_DATASET={IS_FULL_DATASET})")
print(f"CPU workers={N_WORKERS} | Seeds={SEEDS} | MAX_OP_LEN={MAX_OP_LEN} | MAX_EVENTS={MAX_EVENTS} | BATCH_SIZE={BATCH_SIZE}")
print("\nClass positive counts (multi-label):")
for c in LABELS8:
    cnt = int(df["y_" + c].sum())
    tag = "" if cnt > 0 else "  [NOT YET COLLECTED]"
    print(f"  {c:26s}: {cnt:6,d} ({100.0 * cnt / max(N_SAMPLES, 1):5.2f}%){tag}")

if len(PRESENT_LABELS) < 2:
    raise RuntimeError(
        f"Need at least 2 classes with collected data to run classification experiments! "
        f"Currently only present: {PRESENT_LABELS}"
    )

# ==============================================================================
# STAGE 2: MULTI-CORE PARALLEL FEATURE & TENSOR EXTRACTION (PRE-CUDA!)
#   IMPORTANT: Runs BEFORE importing/initializing PyTorch CUDA to prevent any
#   Linux fork() + CUDA context deadlock inside Colab cells!
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 2: PARALLEL EXTRACTION OF 132 FEATURES + BYTECODE & 5-STREAM TENSORS")
print("=" * 78)

ZERO_ADDR            = "0x0000000000000000000000000000000000000000"
SEL_APPROVE          = "0x095ea7b3"
SEL_TRANSFER         = "0xa9059cbb"
SEL_TRANSFER_FROM    = "0x23b872dd"
SEL_SET_APPROVAL_ALL = "0xa22cb465"
SEL_PERMIT_SET       = {"0xd505accf", "0x8fcbaf0c", "0x2b67b570", "0x30f28b7a"}
SEL_MULTICALL_SET    = {"0xac9650d8", "0x5ae401dc", "0x1f0464d1", "0x252dba42"}
TRIVIAL_PUSH4        = {"0x00000000", "0xffffffff", "0x00000001"}
BLOCK_END_OPS        = {0x00, 0x56, 0x57, 0xF3, 0xFD, 0xFE, 0xFF}

METHOD_BUCKETS = 1024
N_EVENT_NUM    = 12

SELECTOR_GROUPS = {
    "erc20_core": {"0xa9059cbb", "0x23b872dd", "0x095ea7b3", "0x70a08231", "0x18160ddd", "0xdd62ed3e"},
    "pausable_blacklist": {"0x8456cb59", "0x3f4ba83a", "0x5c975abb", "0x44337ea1", "0xf9f92be4", "0xfe575a87", "0x0ecb93c0", "0xe47d6060", "0x404e5129"},
    "uniswap_router": {"0x791ac947", "0x18cbafe5", "0x7ff36ab5", "0x38ed1739", "0xf305d719", "0xe8e33700", "0xc9c65396", "0x022c0d9f", "0x0902f1ac"},
    "flash_callbacks": {"0x10d1e85c", "0xfa461e33", "0x920f5c84", "0x1b11d0ff", "0xf04f2707", "0x23e30c8b", "0x8b418713", "0x5cffe9de", "0xab9c4b5d"},
    "fee_tax_limits": {"0x69fe0e2d", "0x751039fc", "0x8f9a55c0", "0x7d1db4a5", "0xc9567bf9", "0x8a8c523c", "0x0faee56f"},
}


def _safe_int(val, default=0):
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _hex_to_bytes(h):
    if not isinstance(h, str):
        return b""
    h = h.strip()
    if h.startswith("0x"):
        h = h[2:]
    if len(h) == 0 or len(h) % 2 != 0:
        return b""
    try:
        return bytes.fromhex(h)
    except ValueError:
        return b""


def _load_json_safe(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        return default


def _load_tx_list(path):
    data = _load_json_safe(path, [])
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("result"), list):
        return data["result"]
    return []


def _shannon_entropy(counts_dict):
    total = sum(counts_dict.values())
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts_dict.values() if c > 0)


def _gini(counts_dict):
    vals = sorted(counts_dict.values())
    n = len(vals)
    total = sum(vals)
    if n <= 1 or total <= 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(vals))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def _hash_method(mid):
    if not mid or len(mid) < 10:
        return 0
    digest = hashlib.md5(mid[:10].lower().encode("utf-8")).digest()
    return 1 + (int.from_bytes(digest[:4], "big") % (METHOD_BUCKETS - 1))


def process_single_contract(args):
    data_dir, cls_name, addr, max_op_len, max_events = args
    addr = str(addr).strip().lower()
    base = os.path.join(data_dir, cls_name)

    # ---------------- 1. BYTECODE & STATIC EXTRACTION ----------------
    bc_path = os.path.join(base, "bytecode", addr + ".json")
    creator, creation_ts, impl_addr, eip1167_target = "", None, "", ""
    clean_code = b""
    bc = _load_json_safe(bc_path, {})
    if isinstance(bc, dict) and bc:
        runtime = _hex_to_bytes(bc.get("bytecode", ""))
        impl = _hex_to_bytes(bc.get("implementation_bytecode", ""))
        cre_obj = bc.get("creation") or {}
        creation_code = _hex_to_bytes(cre_obj.get("creationBytecode", ""))
        creator = (cre_obj.get("contractCreator") or "").lower()
        c_ts = cre_obj.get("timestamp")
        creation_ts = _safe_int(c_ts, 0) if c_ts else None
        impl_addr = (bc.get("implementation") or "").lower()
        if runtime.startswith(bytes.fromhex("363d3d373d3d3d363d73")) and len(runtime) >= 45:
            eip1167_target = "0x" + runtime[10:30].hex()
        eff = impl if len(impl) > 0 else (runtime if len(runtime) > 0 else creation_code)
        clean_code = eff
        if len(eff) >= 4:
            mlen = int.from_bytes(eff[-2:], "big")
            if 10 <= mlen <= 120 and len(eff) > mlen + 2 and eff[-(mlen + 2)] in (0xA1, 0xA2, 0xA3):
                clean_code = eff[:-(mlen + 2)]

    insts = []
    i, n_b = 0, len(clean_code)
    while i < n_b:
        op = clean_code[i]
        if 0x60 <= op <= 0x7F:
            plen = op - 0x5F
            insts.append((op, clean_code[i + 1 : i + 1 + plen]))
            i += 1 + plen
        else:
            insts.append((op, b""))
            i += 1

    n_ops = len(insts)
    denom_op = max(n_ops, 1)
    op_counts = np.zeros(256, dtype=np.float32)
    op_tokens = []
    block_lens, cur_blk = [], 0
    for op, _ in insts:
        op_counts[op] += 1.0
        op_tokens.append("P" if 0x60 <= op <= 0x7F else f"{op:02x}")
        cur_blk += 1
        if op in BLOCK_END_OPS:
            block_lens.append(cur_blk)
            cur_blk = 0
        elif op == 0x5B and cur_blk > 1:
            block_lens.append(cur_blk - 1)
            cur_blk = 1
    if cur_blk > 0:
        block_lens.append(cur_blk)

    eff_code_group = hashlib.sha256(" ".join(op_tokens).encode()).hexdigest() if n_ops > 0 else ""

    disp_sels, all_push4 = set(), set()
    for idx_op, (op, pdata) in enumerate(insts):
        if op == 0x63 and len(pdata) == 4:
            sel = "0x" + pdata.hex()
            if sel in TRIVIAL_PUSH4:
                continue
            all_push4.add(sel)
            for k in range(idx_op + 1, min(n_ops, idx_op + 4)):
                if insts[k][0] == 0x14:
                    disp_sels.add(sel)
                    break
    called_only = all_push4 - disp_sels
    sel_tokens = sorted(["D_" + s for s in disp_sels]) + sorted(["C_" + s for s in called_only])

    raw_op_ids = [op + 1 for op, _ in insts]
    if len(raw_op_ids) > max_op_len:
        h_op = int(max_op_len * 0.75)
        raw_op_ids = raw_op_ids[:h_op] + raw_op_ids[-(max_op_len - h_op):]
    op_seq_arr = np.zeros(max_op_len, dtype=np.uint16)
    if raw_op_ids:
        op_seq_arr[:len(raw_op_ids)] = raw_op_ids

    op_ent = -sum((float(c) / denom_op) * math.log2(float(c) / denom_op) for c in op_counts if c > 0)

    # ---------------- 2. FIVE CLEAN TRANSACTION / TOKEN STREAMS ----------------
    normal_tx   = _load_tx_list(os.path.join(base, "transactions", addr + ".json"))
    internal_tx = _load_tx_list(os.path.join(base, "internal_transactions", addr + ".json"))
    erc20_tx    = _load_tx_list(os.path.join(base, "token", "erc-20", addr + ".json"))
    erc721_tx   = _load_tx_list(os.path.join(base, "token", "erc-721", addr + ".json"))
    erc1155_tx  = _load_tx_list(os.path.join(base, "token", "erc-1155", addr + ".json"))

    n_normal, n_internal = len(normal_tx), len(internal_tx)
    n_erc20, n_erc721, n_erc1155 = len(erc20_tx), len(erc721_tx), len(erc1155_tx)
    n_total = n_normal + n_internal + n_erc20 + n_erc721 + n_erc1155
    denom_tot, denom_norm, denom_int, denom_20 = max(n_total, 1), max(n_normal, 1), max(n_internal, 1), max(n_erc20, 1)

    norm_sorted = sorted(normal_tx, key=lambda t: (_safe_int(t.get("timeStamp"), 0), _safe_int(t.get("blockNumber"), 0)))
    sender_counts, failed_senders, all_cp, method_counts = {}, set(), set(), {}
    gas_all, gas_fail, inp_all, fail_flags, norm_hashes = [], [], [], [], set()
    eth_in_wei, max_single_in, zero_val_norm, creator_calls, n_failed = 0, 0, 0, 0, 0
    tx_in_by_hash = {}
    approve_cnt = transfer_cnt = transferfrom_cnt = permit_cnt = multicall_cnt = set_app_all_cnt = 0
    first_approve_idx = -1
    all_ts, block_counts, raw_events = [], {}, []

    for idx_t, tx in enumerate(norm_sorted):
        f_addr, t_addr = (tx.get("from") or "").lower(), (tx.get("to") or "").lower()
        val = _safe_int(tx.get("value"), 0)
        is_err = str(tx.get("isError") or "0") == "1"
        g_used = _safe_int(tx.get("gasUsed"), 0)
        ts = _safe_int(tx.get("timeStamp"), 0)
        blk = _safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if txh:
            norm_hashes.add(txh)
        fail_flags.append(1 if is_err else 0)
        if is_err:
            n_failed += 1
            gas_fail.append(g_used)
        gas_all.append(g_used)
        if f_addr and f_addr != addr:
            sender_counts[f_addr] = sender_counts.get(f_addr, 0) + 1
            all_cp.add(f_addr)
            if is_err:
                failed_senders.add(f_addr)
            if creator and f_addr == creator:
                creator_calls += 1
        if val == 0:
            zero_val_norm += 1
        else:
            eth_in_wei += val
            if val > max_single_in:
                max_single_in = val
            if txh:
                tx_in_by_hash[txh] = tx_in_by_hash.get(txh, 0) + val

        inp = tx.get("input") or "0x"
        ib = max(0, (len(inp) - 2) // 2) if inp.startswith("0x") else 0
        inp_all.append(ib)
        if len(inp) >= 10:
            mid = inp[:10].lower()
            method_counts[mid] = method_counts.get(mid, 0) + 1
            if mid == SEL_APPROVE:
                approve_cnt += 1
                if first_approve_idx < 0:
                    first_approve_idx = idx_t
            elif mid == SEL_TRANSFER:
                transfer_cnt += 1
            elif mid == SEL_TRANSFER_FROM:
                transferfrom_cnt += 1
            elif mid == SEL_SET_APPROVAL_ALL:
                set_app_all_cnt += 1
            elif mid in SEL_PERMIT_SET:
                permit_cnt += 1
            elif mid in SEL_MULTICALL_SET:
                multicall_cnt += 1

        if ts > 0:
            all_ts.append(ts)
        if blk > 0:
            block_counts[blk] = block_counts.get(blk, 0) + 1

        dir_in = 1.0 if t_addr == addr else 0.0
        dir_out = 1.0 if f_addr == addr else 0.0
        cp = f_addr if dir_in == 1.0 else (t_addr if dir_out == 1.0 else f_addr)
        raw_events.append((ts, blk, 1, _hash_method(inp), val / 1e18, 1.0 if val == 0 else 0.0, g_used, 1.0 if is_err else 0.0, dir_in, dir_out, ib, cp, 1.0 if (creator and cp == creator) else 0.0))

    int_receivers, int_per_tx, out_recv_wei, int_hashes, tx_out_by_hash = set(), {}, {}, set(), {}
    eth_out_int_wei = int_eth_in_wei = out_to_creator_wei = 0
    int_call_cnt = int_create_cnt = int_err_cnt = int_val_tx_cnt = 0

    for tx in internal_tx:
        f_addr, t_addr = (tx.get("from") or "").lower(), (tx.get("to") or "").lower()
        val = _safe_int(tx.get("value"), 0)
        ctype = (tx.get("type") or "").lower()
        is_err = str(tx.get("isError") or "0") == "1"
        g_used = _safe_int(tx.get("gasUsed"), 0)
        ts = _safe_int(tx.get("timeStamp"), 0)
        blk = _safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if txh:
            int_hashes.add(txh)
            int_per_tx[txh] = int_per_tx.get(txh, 0) + 1
        if is_err:
            int_err_cnt += 1
        if ctype == "call":
            int_call_cnt += 1
        elif ctype in ("create", "create2"):
            int_create_cnt += 1
        if val > 0:
            int_val_tx_cnt += 1

        if f_addr == addr:
            eth_out_int_wei += val
            if t_addr and t_addr != addr:
                int_receivers.add(t_addr)
                all_cp.add(t_addr)
            if val > 0 and t_addr:
                out_recv_wei[t_addr] = out_recv_wei.get(t_addr, 0) + val
                if creator and t_addr == creator:
                    out_to_creator_wei += val
            if txh and val > 0:
                tx_out_by_hash[txh] = tx_out_by_hash.get(txh, 0) + val
        elif t_addr == addr:
            int_eth_in_wei += val
            if f_addr and f_addr != addr:
                all_cp.add(f_addr)
        if ts > 0:
            all_ts.append(ts)
        if blk > 0:
            block_counts[blk] = block_counts.get(blk, 0) + 1

        dir_in = 1.0 if t_addr == addr else 0.0
        dir_out = 1.0 if f_addr == addr else 0.0
        cp = f_addr if dir_in == 1.0 else (t_addr if dir_out == 1.0 else f_addr)
        raw_events.append((ts, blk, 2, 0, val / 1e18, 1.0 if val == 0 else 0.0, g_used, 1.0 if is_err else 0.0, dir_in, dir_out, 0, cp, 1.0 if (creator and cp == creator) else 0.0))

    same_tx_fwd = sum(min(v, tx_out_by_hash[h]) for h, v in tx_in_by_hash.items() if h in tx_out_by_hash)

    tokens_20, erc20_from_set, erc20_to_set, buyers, sellers = set(), set(), set(), set(), set()
    seller_counts, in_from_set, out_to_set = {}, set(), set()
    erc20_per_block, erc20_per_tx, tokens_per_tx = {}, {}, {}
    tx_in_tokens, tx_out_tokens, amount_counts, erc20_hashes = {}, {}, {}, set()
    erc20_pos_vals = []
    erc20_in = erc20_out = erc20_mint = erc20_burn = erc20_self = erc20_zero = 0
    total_non_mint = creator_sells = total_pos_amt = 0

    for tx in erc20_tx:
        tc = (tx.get("contractAddress") or "").lower()
        f_addr, t_addr = (tx.get("from") or "").lower(), (tx.get("to") or "").lower()
        raw_v = _safe_int(tx.get("value"), 0)
        dec = _safe_int(tx.get("tokenDecimal"), 18)
        dec = dec if 0 <= dec <= 36 else 18
        ts = _safe_int(tx.get("timeStamp"), 0)
        blk = _safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if tc:
            tokens_20.add(tc)
            if tc == addr:
                erc20_self += 1
        if t_addr == addr:
            erc20_in += 1
        if f_addr == addr:
            erc20_out += 1
        if f_addr == ZERO_ADDR:
            erc20_mint += 1
        if t_addr == ZERO_ADDR:
            erc20_burn += 1
        if f_addr and f_addr != ZERO_ADDR:
            erc20_from_set.add(f_addr)
            if f_addr != addr:
                all_cp.add(f_addr)
                sellers.add(f_addr)
                seller_counts[f_addr] = seller_counts.get(f_addr, 0) + 1
                total_non_mint += 1
                if creator and f_addr == creator:
                    creator_sells += 1
        if t_addr and t_addr != ZERO_ADDR:
            erc20_to_set.add(t_addr)
            if t_addr != addr:
                all_cp.add(t_addr)
                buyers.add(t_addr)
        if t_addr == addr and f_addr and f_addr != ZERO_ADDR:
            in_from_set.add(f_addr)
            if txh and tc:
                tx_in_tokens.setdefault(txh, set()).add(tc)
        if f_addr == addr and t_addr and t_addr != ZERO_ADDR:
            out_to_set.add(t_addr)
            if txh and tc:
                tx_out_tokens.setdefault(txh, set()).add(tc)
        if blk > 0:
            erc20_per_block[blk] = erc20_per_block.get(blk, 0) + 1
            block_counts[blk] = block_counts.get(blk, 0) + 1
        if txh:
            erc20_hashes.add(txh)
            erc20_per_tx[txh] = erc20_per_tx.get(txh, 0) + 1
            if tc:
                tokens_per_tx.setdefault(txh, set()).add(tc)
        if raw_v == 0:
            erc20_zero += 1
            val_norm = 0.0
        else:
            val_norm = raw_v / (10.0 ** dec)
            erc20_pos_vals.append(val_norm)
            total_pos_amt += 1
            amount_counts[raw_v] = amount_counts.get(raw_v, 0) + 1
        if ts > 0:
            all_ts.append(ts)

        dir_in = 1.0 if t_addr == addr else 0.0
        dir_out = 1.0 if f_addr == addr else 0.0
        cp = f_addr if dir_in == 1.0 else (t_addr if dir_out == 1.0 else f_addr)
        raw_events.append((ts, blk, 3, 0, val_norm, 1.0 if raw_v == 0 else 0.0, 0, 0.0, dir_in, dir_out, 0, cp, 1.0 if (creator and cp == creator) else 0.0))

    dust_cnt = 0
    if len(erc20_pos_vals) >= 3:
        med_tok = float(np.median(erc20_pos_vals))
        if med_tok > 0:
            dust_cnt = sum(1 for v in erc20_pos_vals if v < 1e-6 * med_tok)

    tokens_721, tokens_1155 = set(), set()
    for s_id, tlist, tset in [(4, erc721_tx, tokens_721), (5, erc1155_tx, tokens_1155)]:
        for tx in tlist:
            tc = (tx.get("contractAddress") or "").lower()
            if tc:
                tset.add(tc)
            ts, blk = _safe_int(tx.get("timeStamp"), 0), _safe_int(tx.get("blockNumber"), 0)
            f_addr, t_addr = (tx.get("from") or "").lower(), (tx.get("to") or "").lower()
            if ts > 0:
                all_ts.append(ts)
            dir_in, dir_out = (1.0 if t_addr == addr else 0.0), (1.0 if f_addr == addr else 0.0)
            cp = f_addr if dir_in == 1.0 else (t_addr if dir_out == 1.0 else f_addr)
            raw_events.append((ts, blk, s_id, 0, 1.0, 0.0, 0, 0.0, dir_in, dir_out, 0, cp, 1.0 if (creator and cp == creator) else 0.0))

    # ---------------- 3. BUILD EVENT SEQUENCE TENSOR ----------------
    raw_events.sort(key=lambda e: (e[0], e[1], e[2]))
    if len(raw_events) > max_events:
        h_ev = int(max_events * 0.75)
        raw_events = raw_events[:h_ev] + raw_events[-(max_events - h_ev):]
    ev_stream = np.zeros(max_events, dtype=np.uint8)
    ev_method = np.zeros(max_events, dtype=np.uint16)
    ev_num = np.zeros((max_events, N_EVENT_NUM), dtype=np.float32)
    if raw_events:
        t0_ev = raw_events[0][0]
        prev_ts, prev_blk, seen_cp = t0_ev, -1, set()
        for idx_e, ev in enumerate(raw_events):
            ts, blk, s_id, mb, vn, iz, gu, ie, di, do, ib, cp, cpic = ev
            ev_stream[idx_e] = s_id
            ev_method[idx_e] = mb
            ev_num[idx_e, 0] = math.log1p(max(0, ts - t0_ev))
            ev_num[idx_e, 1] = math.log1p(max(0, ts - prev_ts))
            ev_num[idx_e, 2] = math.log1p(min(max(vn, 0.0), 1e12))
            ev_num[idx_e, 3] = iz
            ev_num[idx_e, 4] = math.log1p(max(gu, 0))
            ev_num[idx_e, 5] = ie
            ev_num[idx_e, 6] = di
            ev_num[idx_e, 7] = do
            ev_num[idx_e, 8] = math.log1p(max(ib, 0))
            ev_num[idx_e, 9] = 1.0 if (blk > 0 and blk == prev_blk) else 0.0
            ev_num[idx_e, 10] = cpic
            ev_num[idx_e, 11] = 1.0 if (cp and cp in seen_cp) else 0.0
            if cp:
                seen_cp.add(cp)
            prev_ts, prev_blk = ts, blk

    # ---------------- 4. ASSEMBLE 132 CLEAN TABULAR FEATURES ----------------
    sorted_s = sorted(sender_counts.values(), reverse=True)
    n_uniq_s = len(sender_counts)
    sorted_m = sorted(method_counts.values(), reverse=True)
    if all_ts:
        all_ts.sort()
        t0, t_end = all_ts[0], all_ts[-1]
        span = float(max(0, t_end - t0))
        n_act_days = len(set(t // 86400 for t in all_ts))
        f_hr = sum(1 for t in all_ts if (t - t0) <= 3600) / len(all_ts)
        f_day = sum(1 for t in all_ts if (t - t0) <= 86400) / len(all_ts)
        ev_per_day = len(all_ts) / max(n_act_days, 1)
        if len(all_ts) >= 2:
            gaps = np.diff(np.array(all_ts, dtype=np.float64))
            ia_mean, ia_med, ia_std, ia_p90 = float(np.mean(gaps)), float(np.median(gaps)), float(np.std(gaps)), float(np.percentile(gaps, 90))
            burst = (ia_std - ia_mean) / (ia_std + ia_mean) if (ia_std + ia_mean) > 0 else 0.0
        else:
            ia_mean = ia_med = ia_std = ia_p90 = burst = 0.0
    else:
        span = ia_mean = ia_med = ia_std = ia_p90 = burst = f_hr = f_day = ev_per_day = 0.0
        n_act_days = 0

    total_eth_in = (eth_in_wei + int_eth_in_wei) / 1e18
    total_eth_out = eth_out_int_wei / 1e18
    gas_mean = float(np.mean(gas_all)) if gas_all else 0.0
    gas_med = float(np.median(gas_all)) if gas_all else 0.0
    inp_mean = float(np.mean(inp_all)) if inp_all else 0.0
    self_tok_r = erc20_self / denom_20 if n_erc20 > 0 else 0.0
    atomic_repay_txs = sum(1 for txh, it in tx_in_tokens.items() if txh in tx_out_tokens and len(it & tx_out_tokens[txh]) > 0)
    max_erc20_same_tx = max(erc20_per_tx.values()) if erc20_per_tx else 0
    disp_erc20_cnt = len(disp_sels & SELECTOR_GROUPS["erc20_core"])
    call_uni_cnt = len(all_push4 & SELECTOR_GROUPS["uniswap_router"])

    feats = {
        # 78 Behavioral (Groups A-H)
        "n_normal": n_normal, "n_internal": n_internal, "n_erc20": n_erc20, "n_erc721": n_erc721, "n_erc1155": n_erc1155,
        "n_total_events": n_total, "n_failed": n_failed, "failed_ratio": n_failed / denom_norm,
        "share_normal": n_normal / denom_tot, "share_internal": n_internal / denom_tot,
        "share_erc20": n_erc20 / denom_tot, "share_nft": (n_erc721 + n_erc1155) / denom_tot,
        "n_unique_senders": n_uniq_s, "n_unique_receivers_int": len(int_receivers), "n_unique_counterparties": len(all_cp),
        "top1_sender_share": sorted_s[0] / denom_norm if sorted_s else 0.0,
        "top5_sender_share": sum(sorted_s[:5]) / denom_norm if sorted_s else 0.0,
        "sender_entropy": _shannon_entropy(sender_counts), "sender_gini": _gini(sender_counts),
        "creator_call_share": creator_calls / denom_norm,
        "repeat_sender_ratio": sum(1 for c in sender_counts.values() if c >= 2) / max(n_uniq_s, 1),
        "new_counterparty_rate": len(all_cp) / denom_tot, "sender_to_tx_ratio": n_uniq_s / denom_norm,
        "eth_in_total": total_eth_in, "eth_out_total_int": total_eth_out,
        "eth_out_in_ratio": total_eth_out / (total_eth_in + 1e-9) if total_eth_out > 0 else 0.0,
        "zero_value_tx_ratio": zero_val_norm / denom_norm,
        "max_single_in_share": max_single_in / eth_in_wei if eth_in_wei > 0 else 0.0,
        "eth_in_mean": (eth_in_wei / 1e18) / denom_norm, "eth_out_mean_int": total_eth_out / denom_int,
        "pct_value_forwarded_same_tx": same_tx_fwd / eth_in_wei if eth_in_wei > 0 else 0.0,
        "n_unique_tokens_20": len(tokens_20), "n_unique_tokens_721": len(tokens_721), "n_unique_tokens_1155": len(tokens_1155),
        "erc20_in_count": erc20_in, "erc20_out_count": erc20_out,
        "erc20_out_in_ratio": erc20_out / max(erc20_in, 1) if erc20_out > 0 else 0.0,
        "erc20_mint_count": erc20_mint, "erc20_burn_count": erc20_burn, "erc20_self_token_ratio": self_tok_r,
        "erc20_unique_from": len(erc20_from_set), "erc20_unique_to": len(erc20_to_set),
        "erc20_seller_buyer_ratio": len(erc20_from_set) / max(len(erc20_to_set), 1) if n_erc20 > 0 else 0.0,
        "erc20_transfers_per_receiver": n_erc20 / max(len(erc20_to_set), 1) if n_erc20 > 0 else 0.0,
        "erc20_zero_val_ratio": erc20_zero / denom_20 if n_erc20 > 0 else 0.0,
        "erc20_dust_ratio": dust_cnt / denom_20 if n_erc20 > 0 else 0.0,
        "n_unique_methods": len(method_counts), "top1_method_share": sorted_m[0] / denom_norm if sorted_m else 0.0,
        "method_entropy": _shannon_entropy(method_counts), "approve_count": approve_cnt,
        "approve_ratio": approve_cnt / denom_norm, "transfer_count": transfer_cnt,
        "transferfrom_count": transferfrom_cnt, "permit_count": permit_cnt, "multicall_count": multicall_cnt,
        "active_span_secs": span, "interarrival_mean": ia_mean, "interarrival_median": ia_med,
        "interarrival_std": ia_std, "interarrival_p90": ia_p90, "burstiness": burst,
        "n_active_days": n_act_days, "frac_events_first_hour": f_hr, "frac_events_first_day": f_day,
        "max_events_same_block": max(block_counts.values()) if block_counts else 0, "events_per_active_day": ev_per_day,
        "gas_used_mean": gas_mean, "gas_used_median": gas_med,
        "gas_used_std": float(np.std(gas_all)) if gas_all else 0.0,
        "gas_used_max": float(np.max(gas_all)) if gas_all else 0.0,
        "gas_used_failed_mean": float(np.mean(gas_fail)) if gas_fail else 0.0,
        "input_bytes_mean": inp_mean, "input_bytes_max": float(np.max(inp_all)) if inp_all else 0.0,
        "int_call_share": int_call_cnt / denom_int if n_internal > 0 else 0.0,
        "int_create_share": int_create_cnt / denom_int if n_internal > 0 else 0.0,
        "int_error_ratio": int_err_cnt / denom_int if n_internal > 0 else 0.0,
        "int_value_tx_share": int_val_tx_cnt / denom_int if n_internal > 0 else 0.0,
        "int_per_normal_ratio": n_internal / denom_norm,
        # 32 Targeted Attack-Mechanic Domain Features
        "hp_buyers_never_sold_ratio": len(buyers - sellers) / max(len(buyers), 1) if buyers else 0.0,
        "hp_top1_seller_share": (max(seller_counts.values()) / total_non_mint) if (total_non_mint > 0 and seller_counts) else 0.0,
        "hp_creator_sell_share": (creator_sells / total_non_mint) if total_non_mint > 0 else 0.0,
        "hp_late_minus_early_fail": (float(np.mean(fail_flags[n_normal // 2:])) - float(np.mean(fail_flags[:n_normal // 2]))) if n_normal >= 4 else 0.0,
        "hp_fail_after_approve": float(np.mean(fail_flags[first_approve_idx + 1:])) if (first_approve_idx >= 0 and first_approve_idx + 1 < n_normal) else 0.0,
        "hp_dist_failed_senders_ratio": len(failed_senders) / max(n_uniq_s, 1),
        "hp_single_tx_senders_ratio": sum(1 for c in sender_counts.values() if c == 1) / max(n_uniq_s, 1),
        "hp_bc_caller_sload_prod": (float(op_counts[0x33]) / denom_op) * (float(op_counts[0x54]) / denom_op) * 1000.0,
        "hp_bc_revert_per_jumpi": float(op_counts[0xFD]) / max(float(op_counts[0x57]), 1.0),
        "ph_top1_out_recv_share": (max(out_recv_wei.values()) / eth_out_int_wei) if (eth_out_int_wei > 0 and out_recv_wei) else 0.0,
        "ph_out_to_creator_share": (out_to_creator_wei / eth_out_int_wei) if eth_out_int_wei > 0 else 0.0,
        "ph_erc20_fanin_to_sink": len(in_from_set) / max(len(out_to_set), 1) if in_from_set else 0.0,
        "ph_max_tokens_per_tx": max((len(s) for s in tokens_per_tx.values()), default=0),
        "ph_set_approval_all_cnt": set_app_all_cnt,
        "ph_multi_stream_tx_ratio": len(norm_hashes & (erc20_hashes | int_hashes)) / max(len(norm_hashes), 1) if norm_hashes else 0.0,
        "ph_input_per_bc_byte": inp_mean / max(len(clean_code), 1.0),
        "ph_erc20_not_self_ratio": (1.0 - self_tok_r) if n_erc20 > 0 else 0.0,
        "sp_max_erc20_same_block": max(erc20_per_block.values()) if erc20_per_block else 0,
        "sp_max_erc20_same_tx": max_erc20_same_tx,
        "sp_uniform_amount_ratio": (max(amount_counts.values()) / total_pos_amt) if (total_pos_amt >= 2 and amount_counts) else 0.0,
        "sp_zero_eth_and_zero_int": int(total_eth_in == 0.0 and total_eth_out == 0.0 and n_internal == 0),
        "sp_mint_to_erc20_ratio": erc20_mint / denom_20 if n_erc20 > 0 else 0.0,
        "sp_erc20_recv_per_norm_tx": len(buyers) / denom_norm,
        "sp_low_tx_self_token": int(self_tok_r > 0.5 and n_normal <= 15),
        "sp_no_router_erc20": int(disp_erc20_cnt >= 4 and call_uni_cnt == 0),
        "fl_max_int_per_tx": max(int_per_tx.values()) if int_per_tx else 0,
        "fl_single_tx_burst": int(n_normal <= 5 and max_erc20_same_tx >= 4),
        "fl_mean_erc20_per_norm_tx": n_erc20 / denom_norm,
        "fl_atomic_repay_ratio": atomic_repay_txs / max(len(erc20_hashes), 1) if erc20_hashes else 0.0,
        "fl_atomic_repay_cnt": atomic_repay_txs,
        "fl_gas_per_input_byte": gas_med / max(inp_mean, 1.0),
        "fl_eth_turnover_ratio": min(total_eth_in, total_eth_out) / max(total_eth_in, total_eth_out, 1e-9) if (total_eth_in > 0 or total_eth_out > 0) else 0.0,
        # 22 High-Signal Static Bytecode & Selector Features
        "clean_code_bytes": len(clean_code), "n_opcodes": n_ops, "n_unique_opcodes": int((op_counts > 0).sum()),
        "opcode_entropy": op_ent, "push_ratio": float(op_counts[0x60:0x80].sum()) / denom_op,
        "log_ratio": float(op_counts[0xA0:0xA5].sum()) / denom_op, "arith_ratio": float(op_counts[0x01:0x0C].sum()) / denom_op,
        "mean_block_len": float(np.mean(block_lens)) if block_lens else 0.0,
        "branch_density": float(op_counts[0x57]) / max(len(block_lens), 1),
        "sstore_sload_ratio": float(op_counts[0x55]) / max(float(op_counts[0x54]), 1.0),
        "n_disp_selectors": len(disp_sels), "n_called_only_selectors": len(called_only),
        "op_delegatecall_cnt": float(op_counts[0xF4]), "op_staticcall_cnt": float(op_counts[0xFA]),
        "op_sload_cnt": float(op_counts[0x54]), "op_sstore_cnt": float(op_counts[0x55]), "op_revert_cnt": float(op_counts[0xFD]),
        "disp_erc20_core": disp_erc20_cnt,
        "disp_pausable_blacklist": len(disp_sels & SELECTOR_GROUPS["pausable_blacklist"]),
        "disp_fee_tax_limits": len(disp_sels & SELECTOR_GROUPS["fee_tax_limits"]),
        "call_uniswap_router": call_uni_cnt,
        "call_flash_callbacks": len(all_push4 & SELECTOR_GROUPS["flash_callbacks"]),
    }

    c_year = int(pd.to_datetime(creation_ts, unit="s", utc=True).year) if creation_ts else np.nan
    meta = {
        "effective_code_group": eff_code_group,
        "creator": creator,
        "impl_addr": impl_addr,
        "eip1167_target": eip1167_target,
        "creation_year": c_year,
    }
    return feats, meta, " ".join(op_tokens), " ".join(sel_tokens), op_seq_arr, ev_stream, ev_method, ev_num


FEAT_CSV   = os.path.join(CACHE_DIR, "features_132.csv")
CORPUS_CSV = os.path.join(CACHE_DIR, "static_corpus.csv")
META_CSV   = os.path.join(CACHE_DIR, "meta_audited.csv")

if os.path.exists(FEAT_CSV) and os.path.exists(os.path.join(CACHE_DIR, "event_num.npy")):
    print("Loading cached Stage 2 features & tensors from:", CACHE_DIR)
    feat_df      = pd.read_csv(FEAT_CSV)
    corpus_df    = pd.read_csv(CORPUS_CSV)
    meta_df      = pd.read_csv(META_CSV, low_memory=False)
    OPCODE_SEQS  = np.load(os.path.join(CACHE_DIR, "opcode_seqs.npy"))
    EVENT_STREAM = np.load(os.path.join(CACHE_DIR, "event_stream.npy"))
    EVENT_METHOD = np.load(os.path.join(CACHE_DIR, "event_method.npy"))
    EVENT_NUM    = np.load(os.path.join(CACHE_DIR, "event_num.npy"))
    if len(feat_df) != len(df):
        raise RuntimeError(
            f"Cached features ({len(feat_df)}) != current dataset rows ({len(df)}). "
            "Set FORCE_REEXTRACT = True or use a new EXP_DRIVE_DIR!"
        )
else:
    t0 = time.time()
    meta_df = pd.read_csv(LABELS_CSV, low_memory=False)
    n = len(meta_df)
    tasks = [(DATA_DIR, row["class_name"], row["address"], MAX_OP_LEN, MAX_EVENTS) for _, row in meta_df.iterrows()]

    feat_rows, meta_rows, op_corp, sel_corp = [], [], [], []
    OPCODE_SEQS  = np.zeros((n, MAX_OP_LEN), dtype=np.uint16)
    EVENT_STREAM = np.zeros((n, MAX_EVENTS), dtype=np.uint8)
    EVENT_METHOD = np.zeros((n, MAX_EVENTS), dtype=np.uint16)
    EVENT_NUM    = np.zeros((n, MAX_EVENTS, N_EVENT_NUM), dtype=np.float32)

    print(f"Extracting 132 features + bytecode/event tensors for {n:,} contracts using {N_WORKERS} CPU workers...", flush=True)
    last_log = t0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        chunk = max(1, min(8, n // (N_WORKERS * 4) + 1))
        for idx, res in enumerate(ex.map(process_single_contract, tasks, chunksize=chunk)):
            fdict, mdict, op_s, sel_s, op_arr, es, em, en = res
            feat_rows.append(fdict)
            meta_rows.append(mdict)
            op_corp.append(op_s)
            sel_corp.append(sel_s)
            OPCODE_SEQS[idx]  = op_arr
            EVENT_STREAM[idx] = es
            EVENT_METHOD[idx] = em
            EVENT_NUM[idx]    = en
            done_n = idx + 1
            now_t = time.time()
            if done_n % 200 == 0 or (now_t - last_log) >= 15.0 or done_n == n:
                elapsed = max(now_t - t0, 1e-6)
                rate = done_n / elapsed
                eta_min = (n - done_n) / max(rate, 1e-6) / 60.0
                print(f"  [Stage 2] {done_n:,}/{n:,} ({100.0 * done_n / n:5.1f}%) | {rate:5.1f} contracts/s | elapsed {elapsed/60:.1f}m | ETA {eta_min:.1f}m", flush=True)
                last_log = now_t

    feat_df = pd.DataFrame(feat_rows)
    check_no_forbidden(list(feat_df.columns))
    for k in ["effective_code_group", "creator", "impl_addr", "eip1167_target", "creation_year"]:
        meta_df[k] = [m[k] for m in meta_rows]

    corpus_df = pd.DataFrame({"address": meta_df["address"].values, "op_seq": op_corp, "sel_seq": sel_corp})

    feat_df.to_csv(FEAT_CSV, index=False)
    meta_df.to_csv(META_CSV, index=False)
    corpus_df.to_csv(CORPUS_CSV, index=False)
    np.save(os.path.join(CACHE_DIR, "opcode_seqs.npy"), OPCODE_SEQS)
    np.save(os.path.join(CACHE_DIR, "event_stream.npy"), EVENT_STREAM)
    np.save(os.path.join(CACHE_DIR, "event_method.npy"), EVENT_METHOD)
    np.save(os.path.join(CACHE_DIR, "event_num.npy"), EVENT_NUM)

    # Persist extracted cache straight to Google Drive
    for fname in ["features_132.csv", "meta_audited.csv", "static_corpus.csv",
                  "opcode_seqs.npy", "event_stream.npy", "event_method.npy", "event_num.npy"]:
        sync_file_to_drive(os.path.join(CACHE_DIR, fname), DRIVE_CACHE_DIR, CACHE_DIR)
    print(f"  Synced Stage 2 feature cache -> {DRIVE_CACHE_DIR}")

ALL_FEAT_COLS = [c for c in feat_df.columns if feat_df[c].nunique(dropna=False) > 1]
feat_df = feat_df[ALL_FEAT_COLS].copy()
check_no_forbidden(ALL_FEAT_COLS)
LOG1P_COLS = [
    c for c in ALL_FEAT_COLS
    if np.min(feat_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(feat_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]

STATIC22_SET = {
    "clean_code_bytes", "n_opcodes", "n_unique_opcodes", "opcode_entropy", "push_ratio",
    "log_ratio", "arith_ratio", "mean_block_len", "branch_density", "sstore_sload_ratio",
    "n_disp_selectors", "n_called_only_selectors", "op_delegatecall_cnt", "op_staticcall_cnt",
    "op_sload_cnt", "op_sstore_cnt", "op_revert_cnt", "disp_erc20_core",
    "disp_pausable_blacklist", "disp_fee_tax_limits", "call_uniswap_router", "call_flash_callbacks",
}
BD_110_COLS = [c for c in ALL_FEAT_COLS if c not in STATIC22_SET]

print(f"Ready: {len(ALL_FEAT_COLS)} verified features ({len(BD_110_COLS)} behav+domain, {len(ALL_FEAT_COLS)-len(BD_110_COLS)} static) | NaNs={int(feat_df.isna().sum().sum())}")


# ==============================================================================
# NOW INITIALIZE PYTORCH + A100 GPU (AFTER ProcessPoolExecutor IS DONE!)
# ==============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

DEVICE     = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEVICE_STR = "cuda:0" if torch.cuda.is_available() else "cpu"
GPU_NAME   = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_AMP    = torch.cuda.is_available()
USE_BF16   = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
AMP_DTYPE  = torch.bfloat16 if USE_BF16 else torch.float16
VRAM_GB    = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0

print(f"\n[HARDWARE] Device: {GPU_NAME} ({VRAM_GB:.1f} GB VRAM) | AMP={AMP_DTYPE} | TF32={torch.cuda.is_available()}")


# ==============================================================================
# STAGE 3: UNION-FIND CLONE GROUPS, FROZEN SPLITS & EVALUATION HELPERS
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 3: UNION-FIND CLONE GROUPING & FROZEN 5-FOLD CV SPLITS")
print("=" * 78)


def build_clone_groups(df_in):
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

    for idx, row in df_in.iterrows():
        node = f"r:{idx}"
        find(node)
        for tag, col in [("code", "effective_code_group"), ("cre", "creator"), ("imp", "impl_addr"), ("eip", "eip1167_target")]:
            val = row.get(col)
            if pd.notna(val) and str(val).strip() != "":
                union(node, f"{tag}:{str(val).strip().lower()}")

    roots = [find(f"r:{i}") for i in range(len(df_in))]
    gids, _ = pd.factorize(pd.Series(roots))
    return gids.astype(int)


def make_grouped_outer_folds(Y8_in, groups, n_splits=5, seed=42):
    uniq_g = np.unique(groups)
    actual_splits = min(n_splits, len(uniq_g))
    g_to_rows = {}
    g_Y8 = np.zeros((len(uniq_g), 8), dtype=int)
    for gi, gid in enumerate(uniq_g):
        rows = np.where(groups == gid)[0].tolist()
        g_to_rows[gi] = rows
        g_Y8[gi] = (Y8_in[rows].sum(axis=0) > 0).astype(int)

    outer_cv = MultilabelStratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    folds = []
    for f_num, (tv_g, te_g) in enumerate(outer_cv.split(np.zeros(len(uniq_g)), g_Y8)):
        tv_rows = sorted([r for gi in tv_g for r in g_to_rows[gi]])
        te_rows = sorted([r for gi in te_g for r in g_to_rows[gi]])
        assert len(set(groups[tv_rows]) & set(groups[te_rows])) == 0, "Clone group leaked!"
        folds.append({"fold": f_num, "trainval": tv_rows, "test": te_rows})
    return folds


def make_inner_grouped_splits(tv_indices, Y8_in, groups, n_splits=4, seed=42):
    tv_indices = np.array(tv_indices, dtype=int)
    sub_g = groups[tv_indices]
    uniq_g = np.unique(sub_g)
    actual_splits = min(n_splits, len(uniq_g))
    g_to_loc = {}
    g_Y8 = np.zeros((len(uniq_g), 8), dtype=int)
    for gi, gid in enumerate(uniq_g):
        loc = np.where(sub_g == gid)[0].tolist()
        g_to_loc[gi] = loc
        g_Y8[gi] = (Y8_in[tv_indices[loc]].sum(axis=0) > 0).astype(int)

    mskf = MultilabelStratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    splits = []
    for g_tr, g_va in mskf.split(np.zeros(len(uniq_g)), g_Y8):
        loc_tr = sorted([i for gi in g_tr for i in g_to_loc[gi]])
        loc_va = sorted([i for gi in g_va for i in g_to_loc[gi]])
        splits.append((tv_indices[loc_tr], tv_indices[loc_va], loc_va))
    return splits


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
            thr7[j] = 1.01  # never trigger uncollected class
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
    benign_hat = (Y7_hat.sum(axis=1) == 0).astype(int)
    return np.column_stack([benign_hat, Y7_hat])


def tune_stage1_gate_maxmargin(P7_val, p_att_val, Y8_val, thr7):
    has_benign = int(Y8_val[:, 0].sum()) > 0
    if not has_benign:
        return 0.0
    active_j = [j for j in range(8) if Y8_val[:, j].sum() > 0]
    grid = np.linspace(0.15, 0.85, 71)
    scores = np.array([
        float(np.mean([
            f1_score(Y8_val[:, j], decode_with_stage1_gate(P7_val, p_att_val, thr7, float(g), True)[:, j], zero_division=0)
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
    att_present = [per_label[c]["f1"] for c in ATTACK_LABELS if per_label[c]["support"] > 0]
    return {
        "macro_f1_present": round(float(np.mean(f1_present)) if f1_present else 0.0, 4),
        "macro_f1_8": round(float(np.mean(f1_all)), 4),
        "macro_f1_attack_present": round(float(np.mean(att_present)) if att_present else 0.0, 4),
        "micro_f1": round(float(f1_score(Y_true8, Y_pred8, average="micro", zero_division=0)), 4),
        "mAP_present": round(float(np.mean(aps)) if aps else 0.0, 4),
        "subset_acc": round(float(np.all(Y_true8 == Y_pred8, axis=1).mean()), 4),
        "hamming_loss": round(float(hamming_loss(Y_true8, Y_pred8)), 4),
        "n_present_classes": len(f1_present),
        "per_label": per_label,
    }


def group_bootstrap_ci(Y_true8, Y_pred8, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_rows = {g: np.where(groups == g)[0] for g in uniq_g}
    active_j = [j for j in range(8) if Y_true8[:, j].sum() > 0]
    scores = []
    for _ in range(n_boot):
        picked = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_rows[g] for g in picked])
        scores.append(np.mean([f1_score(Y_true8[idx, j], Y_pred8[idx, j], zero_division=0) for j in active_j]))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


Y8 = meta_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
Y7 = Y8[:, 1:]
HAS_BENIGN = int(Y8[:, 0].sum()) > 0

GROUPS_PATH = os.path.join(CACHE_DIR, "groups.npy")
if os.path.exists(GROUPS_PATH):
    GROUPS = np.load(GROUPS_PATH)
else:
    GROUPS = build_clone_groups(meta_df)
    np.save(GROUPS_PATH, GROUPS)
    sync_file_to_drive(GROUPS_PATH, DRIVE_CACHE_DIR, CACHE_DIR)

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
        sync_file_to_drive(sp_path, DRIVE_CACHE_DIR, CACHE_DIR)
        ALL_SEED_FOLDS[seed] = folds

g_sizes = pd.Series(GROUPS).value_counts()
print(f"Contracts: {len(Y8):,} | Unique Union-Find clone groups: {len(g_sizes):,} | Max group size: {int(g_sizes.iloc[0])}")
print(f"Present classes ({len(PRESENT_LABELS)}/8): {PRESENT_LABELS}")
print(f"Frozen clone-grouped {N_FOLDS}-fold splits verified (0 group leakage) for seeds: {SEEDS}")


# ==============================================================================
# STAGE 4: CLASSICAL GBDT SUITE (A100 GPU) + SPARSE STATIC TF-IDF SVM
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 4: CLASSICAL GBDT SUITE (CatBoost/XGB GPU + LightGBM) + STATIC SVM")
print("=" * 78)

PRED_CLS_DIR = os.path.join(CACHE_DIR, "preds_classical")
os.makedirs(PRED_CLS_DIR, exist_ok=True)

X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
X_BD_110  = feat_df[BD_110_COLS].to_numpy(dtype=np.float64)
LOG_110   = [c for c in BD_110_COLS if c in LOG1P_COLS]

OP_TEXT  = corpus_df["op_seq"].fillna("").astype(str).tolist()
SEL_TEXT = corpus_df["sel_seq"].fillna("").astype(str).tolist()


def _fit_catboost_safe(X_tr, y_tr, X_eval, iterations, depth, spw, seed, prefer_gpu=True):
    """Fit CatBoost once (A100 GPU if large enough, CPU fallback) and predict on array or tuple of arrays."""
    cb_task = "GPU" if (prefer_gpu and len(X_tr) >= 2000 and torch.cuda.is_available()) else "CPU"
    try:
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=depth,
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type=cb_task, random_seed=seed, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    except Exception:
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=depth,
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type="CPU", thread_count=-1, random_seed=seed, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    if isinstance(X_eval, (tuple, list)):
        return tuple(cb.predict_proba(x)[:, 1] for x in X_eval)
    return cb.predict_proba(X_eval)[:, 1]


def fit_predict_classical_fold(tr_idx, te_idx, seed=42):
    if IS_FULL_DATASET:
        X_mat, cols, lcols = X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS
        n_est_cb, n_est_xgb, n_est_lgb = 900, 700, 700
        max_op_f, max_sel_f = 80000, 30000
    else:
        X_mat, cols, lcols = X_BD_110, BD_110_COLS, LOG_110
        n_est_cb, n_est_xgb, n_est_lgb = 450, 380, 350
        max_op_f, max_sel_f = 30000, 15000

    X_tr, X_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=cols, log_cols=lcols, scale=False)

    # Fold-safe Sparse Static TF-IDF (fit strictly on tr_idx)
    vec_op  = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=max_op_f, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=max_sel_f, binary=True)
    tr_op_t  = [OP_TEXT[i] for i in tr_idx]
    tr_sel_t = [SEL_TEXT[i] for i in tr_idx]
    te_op_t  = [OP_TEXT[i] for i in te_idx]
    te_sel_t = [SEL_TEXT[i] for i in te_idx]

    mats_tr, mats_te = [], []
    for vec, tr_t, te_t in [(vec_op, tr_op_t, te_op_t), (vec_sel, tr_sel_t, te_sel_t)]:
        try:
            mats_tr.append(vec.fit_transform(tr_t))
            mats_te.append(vec.transform(te_t))
        except ValueError:
            pass
    has_tfidf = len(mats_tr) > 0
    if has_tfidf:
        T_tr = hstack(mats_tr).tocsr()
        T_te = hstack(mats_te).tocsr()

    P_cb, P_xgb, P_lgb, P_svm = [np.zeros((len(te_idx), 7), dtype=np.float32) for _ in range(4)]

    for j in range(7):
        y_tr = Y7[tr_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        if neg == 0:
            P_cb[:, j] = P_xgb[:, j] = P_lgb[:, j] = P_svm[:, j] = 1.0
            continue
        spw = float(np.sqrt(neg / max(pos, 1)))

        P_cb[:, j] = _fit_catboost_safe(
            X_tr, y_tr, X_te,
            iterations=n_est_cb, depth=6 if IS_FULL_DATASET else 5,
            spw=spw, seed=seed + j, prefer_gpu=True,
        )

        xgb = XGBClassifier(
            n_estimators=n_est_xgb, learning_rate=0.04, max_depth=6 if IS_FULL_DATASET else 4,
            min_child_weight=3 if IS_FULL_DATASET else 2, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=0.1, reg_lambda=2.0, scale_pos_weight=spw, tree_method="hist",
            device=DEVICE_STR, eval_metric="logloss", random_state=seed + j, verbosity=0,
        )
        xgb.fit(X_tr, y_tr, verbose=False)
        P_xgb[:, j] = xgb.predict_proba(X_te)[:, 1]

        lgbm = lgb.LGBMClassifier(
            n_estimators=n_est_lgb, learning_rate=0.04, num_leaves=63 if IS_FULL_DATASET else 23,
            max_depth=8 if IS_FULL_DATASET else 5, min_child_samples=20 if IS_FULL_DATASET else 8,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=2.0,
            scale_pos_weight=spw, random_state=seed + j, n_jobs=-1, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        P_lgb[:, j] = lgbm.predict_proba(X_te)[:, 1]

        if has_tfidf:
            base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed + j)
            cv_k = min(3, pos, neg)
            if cv_k >= 2:
                clf_s = CalibratedClassifierCV(base_svm, method="sigmoid", cv=cv_k)
                clf_s.fit(T_tr, y_tr)
                P_svm[:, j] = clf_s.predict_proba(T_te)[:, 1]
            else:
                base_svm.fit(T_tr, y_tr)
                P_svm[:, j] = 1.0 / (1.0 + np.exp(-base_svm.decision_function(T_te)))

    # Stage-1 Benign-vs-Attack Detector
    y_att = (Y8[tr_idx, 0] == 0).astype(int)
    pos1, neg1 = int(y_att.sum()), int(len(y_att) - y_att.sum())
    if pos1 > 0 and neg1 > 0:
        spw1 = float(np.sqrt(neg1 / max(pos1, 1)))
        p_cb1 = _fit_catboost_safe(
            X_tr, y_att, X_te,
            iterations=n_est_cb, depth=6 if IS_FULL_DATASET else 5,
            spw=spw1, seed=seed, prefer_gpu=True,
        )
        xgb1 = XGBClassifier(
            n_estimators=n_est_xgb, learning_rate=0.04, max_depth=6 if IS_FULL_DATASET else 4,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=2.0, scale_pos_weight=spw1,
            tree_method="hist", device=DEVICE_STR, eval_metric="logloss", random_state=seed, verbosity=0,
        )
        xgb1.fit(X_tr, y_att, verbose=False)
        p_att = (0.6 * p_cb1 + 0.4 * xgb1.predict_proba(X_te)[:, 1]).astype(np.float32)
    else:
        p_att = np.full(len(te_idx), 1.0 if pos1 > 0 else 0.0, dtype=np.float32)

    P_gbdt = expit(0.42 * safe_logit(P_cb) + 0.33 * safe_logit(P_xgb) + 0.25 * safe_logit(P_lgb)).astype(np.float32)
    return P_gbdt, P_svm, p_att


t0 = time.time()
for seed in SEEDS:
    for f in ALL_SEED_FOLDS[seed]:
        f_num = f["fold"]
        out_npz = os.path.join(PRED_CLS_DIR, f"seed{seed}_fold{f_num}.npz")
        if os.path.exists(out_npz):
            print(f"  [SKIP cached] Classical seed={seed} fold={f_num}")
            continue

        tv, te = f["trainval"], f["test"]
        inner_splits = make_inner_grouped_splits(tv, Y8, GROUPS, n_splits=4, seed=seed + f_num * 13)
        tv_gbdt = np.zeros((len(tv), 7), dtype=np.float32)
        tv_svm  = np.zeros((len(tv), 7), dtype=np.float32)
        tv_patt = np.zeros(len(tv), dtype=np.float32)

        for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
            print(f"  [Stage 4] Classical seed={seed} fold={f_num} | inner {s_idx + 1}/{len(inner_splits)}...", flush=True)
            pg, ps, pa = fit_predict_classical_fold(itr, iva, seed=seed + f_num * 10 + s_idx)
            tv_gbdt[loc_va], tv_svm[loc_va], tv_patt[loc_va] = pg, ps, pa

        print(f"  [Stage 4] Classical seed={seed} fold={f_num} | full trainval -> test...", flush=True)
        te_gbdt, te_svm, te_patt = fit_predict_classical_fold(tv, te, seed=seed + f_num * 10)
        np.savez(
            out_npz,
            tv_idx=np.array(tv, dtype=np.int32),
            te_idx=np.array(te, dtype=np.int32),
            tv_gbdt=tv_gbdt, tv_svm=tv_svm, tv_patt=tv_patt,
            te_gbdt=te_gbdt, te_svm=te_svm, te_patt=te_patt,
        )
        sync_file_to_drive(out_npz, DRIVE_CACHE_DIR, CACHE_DIR)
        print(f"  [DONE] Saved & synced Classical seed={seed} fold={f_num}/{len(ALL_SEED_FOLDS[seed]) - 1} ({(time.time() - t0)/60:.1f}m)", flush=True)


# ==============================================================================
# STAGE 5: DEEP MULTIMODAL GPU TRAINING (A100 bf16 AMP + ASYMMETRIC LOSS)
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 5: DEEP MULTIMODAL GPU TRAINING (DeepEventTabNet on A100 bf16)")
print("=" * 78)

PRED_DEEP_DIR = os.path.join(CACHE_DIR, "preds_deep")
os.makedirs(PRED_DEEP_DIR, exist_ok=True)


def asymmetric_loss(logits, targets, pos_weight=None, gamma_neg=2.0, gamma_pos=0.0, clip=0.05):
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = (1.0 - probs + clip).clamp(max=1.0) if clip > 0 else (1.0 - probs)
    los_pos = targets * torch.log(xs_pos.clamp(min=1e-7))
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
    if pos_weight is not None:
        los_pos = los_pos * pos_weight
    pt = xs_pos * targets + xs_neg * (1.0 - targets)
    one_sided_gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
    return (-(los_pos + los_neg) * torch.pow(1.0 - pt, one_sided_gamma)).mean()


class DeepEventTabNet(nn.Module):
    def __init__(self, tab_dim, d_model=128, method_buckets=1024, n_num=12):
        super().__init__()
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj   = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.in_proj    = nn.Sequential(
            nn.Linear(16 + 32 + 48, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        self.gru       = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn_pool = nn.Linear(d_model, 1)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.30),
            nn.Linear(192, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.25),
        )
        self.op_emb = nn.Embedding(258, 32, padding_idx=0)
        self.bc_conv = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(64, 96, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(96, 96, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(96), nn.GELU(),
        )
        self.bc_attn = nn.Linear(96, 1)

        head_in = d_model * 3 + 96
        self.head = nn.Sequential(
            nn.LayerNorm(head_in), nn.Dropout(0.30),
            nn.Linear(head_in, 128), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(128, 7),
        )

    def forward(self, ev_s, ev_m, ev_n, tab_x, op_ids):
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True
        x = self.in_proj(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        x, _ = self.gru(x)
        scores = self.attn_pool(x).squeeze(-1).masked_fill(~safe_valid, -1e4)
        vec_attn = (x * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        vec_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        tab_vec = self.tab_mlp(tab_x)

        bx = self.bc_conv(self.op_emb(op_ids).transpose(1, 2)).transpose(1, 2)
        bc_vec = (bx * torch.softmax(self.bc_attn(bx), dim=1)).sum(dim=1)

        return self.head(torch.cat([vec_attn, vec_mean, tab_vec, bc_vec], dim=1))


def fit_predict_deep_fold(tr_idx, te_idx, seed=42):
    X_mat   = X_ALL_132 if IS_FULL_DATASET else X_BD_110
    cols    = ALL_FEAT_COLS if IS_FULL_DATASET else BD_110_COLS
    lcols   = LOG1P_COLS if IS_FULL_DATASET else LOG_110
    epochs  = 35 if IS_FULL_DATASET else 40
    d_model = 128 if IS_FULL_DATASET else 96

    Xt_tr, Xt_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=cols, log_cols=lcols, scale=True)

    en_tr, en_te = EVENT_NUM[tr_idx].copy(), EVENT_NUM[te_idx].copy()
    valid_tr = EVENT_STREAM[tr_idx] > 0
    if valid_tr.any():
        mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        en_tr = np.where(EVENT_STREAM[tr_idx][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
        en_te = np.where(EVENT_STREAM[te_idx][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    tr_ds = TensorDataset(
        torch.tensor(EVENT_STREAM[tr_idx].astype(np.int64)),
        torch.tensor(EVENT_METHOD[tr_idx].astype(np.int64)),
        torch.tensor(en_tr),
        torch.tensor(Xt_tr.astype(np.float32)),
        torch.tensor(OPCODE_SEQS[tr_idx].astype(np.int64)),
        torch.tensor(Y7[tr_idx].astype(np.float32)),
    )
    te_ds = TensorDataset(
        torch.tensor(EVENT_STREAM[te_idx].astype(np.int64)),
        torch.tensor(EVENT_METHOD[te_idx].astype(np.int64)),
        torch.tensor(en_te),
        torch.tensor(Xt_te.astype(np.float32)),
        torch.tensor(OPCODE_SEQS[te_idx].astype(np.int64)),
    )

    pos_cnt = Y7[tr_idx].sum(axis=0).astype(np.float32)
    neg_cnt = (len(tr_idx) - pos_cnt).astype(np.float32)
    pw_arr  = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 4.5), 1.0)
    pos_weight = torch.tensor(pw_arr, dtype=torch.float32, device=DEVICE)

    P_sum = np.zeros((len(te_idx), 7), dtype=np.float32)
    n_ens_seeds = 1 if IS_FULL_DATASET else 2

    for s_off in range(n_ens_seeds):
        torch.manual_seed(seed + s_off * 300)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + s_off * 300)

        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, pin_memory=USE_AMP)
        te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE * 2, shuffle=False, pin_memory=USE_AMP)

        model  = DeepEventTabNet(tab_dim=Xt_tr.shape[1], d_model=d_model).to(DEVICE)
        opt    = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched  = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=epochs, steps_per_epoch=max(1, len(tr_loader)))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        for ep in range(epochs):
            model.train()
            for bes, bem, ben, bxt, bop, by in tr_loader:
                bes = bes.to(DEVICE, non_blocking=True)
                bem = bem.to(DEVICE, non_blocking=True)
                ben = ben.to(DEVICE, non_blocking=True)
                bxt = bxt.to(DEVICE, non_blocking=True)
                bop = bop.to(DEVICE, non_blocking=True)
                by  = by.to(DEVICE, non_blocking=True)
                if ep < epochs - 5:
                    ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                    ev_drop[:, 0] = False
                    bes = bes.masked_fill(ev_drop, 0)
                    ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                    bem = bem.masked_fill((torch.rand_like(bem.float()) < 0.10) & (bem > 0), 0)
                    bop = bop.masked_fill((torch.rand_like(bop.float()) < 0.05) & (bop > 0), 257)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model(bes, bem, ben, bxt, bop), by, pos_weight=pos_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bes, bem, ben, bxt, bop in te_loader:
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = model(
                        bes.to(DEVICE, non_blocking=True),
                        bem.to(DEVICE, non_blocking=True),
                        ben.to(DEVICE, non_blocking=True),
                        bxt.to(DEVICE, non_blocking=True),
                        bop.to(DEVICE, non_blocking=True),
                    )
                preds.append(torch.sigmoid(logits).float().cpu().numpy())
        P_sum += np.vstack(preds)

        del model, opt, sched, scaler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return P_sum / float(n_ens_seeds)


t0 = time.time()
for seed in SEEDS:
    for f in ALL_SEED_FOLDS[seed]:
        f_num = f["fold"]
        out_npz = os.path.join(PRED_DEEP_DIR, f"seed{seed}_fold{f_num}.npz")
        if os.path.exists(out_npz):
            print(f"  [SKIP cached] Deep GPU seed={seed} fold={f_num}")
            continue

        tv, te = f["trainval"], f["test"]
        inner_splits = make_inner_grouped_splits(tv, Y8, GROUPS, n_splits=4, seed=seed + f_num * 13)
        tv_deep = np.zeros((len(tv), 7), dtype=np.float32)

        for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
            print(f"  [Stage 5] Deep A100 seed={seed} fold={f_num} | inner {s_idx + 1}/{len(inner_splits)}...", flush=True)
            tv_deep[loc_va] = fit_predict_deep_fold(itr, iva, seed=seed + f_num * 10 + s_idx)

        print(f"  [Stage 5] Deep A100 seed={seed} fold={f_num} | full trainval -> test...", flush=True)
        te_deep = fit_predict_deep_fold(tv, te, seed=seed + f_num * 10)
        np.savez(out_npz, tv_deep=tv_deep, te_deep=te_deep)
        sync_file_to_drive(out_npz, DRIVE_CACHE_DIR, CACHE_DIR)
        print(f"  [DONE] Saved & synced Deep GPU seed={seed} fold={f_num}/{len(ALL_SEED_FOLDS[seed]) - 1} ({(time.time() - t0)/60:.1f}m)", flush=True)


# ==============================================================================
# STAGE 6: GRAND MULTIMODAL ENSEMBLE, CALIBRATION & Q1 PUBLICATION REPORT
# ==============================================================================
print("\n" + "=" * 78)
print("STAGE 6: GRAND MULTIMODAL ENSEMBLE, CROSS-LABEL CALIBRATOR & Q1 REPORT")
print("=" * 78)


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
        (sorted([i for gi in gtr for i in g_to_loc[gi]]), sorted([i for gi in gva for i in g_to_loc[gi]]))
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
        expit(0.65 * safe_logit(tv_P7) + 0.35 * safe_logit(tv_meta)),
        expit(0.65 * safe_logit(te_P7) + 0.35 * safe_logit(te_meta)),
    )


W3_GRID = [
    (0.55, 0.10, 0.35), (0.65, 0.10, 0.25), (0.45, 0.25, 0.30), (0.35, 0.35, 0.30),
    (0.40, 0.15, 0.45), (0.75, 0.05, 0.20), (0.50, 0.20, 0.30), (0.30, 0.20, 0.50),
]

seed_reports = {}
seed_f1s  = {"gbdt_only": [], "svm_static": [], "gbdt_svm": [], "deep_gpu": [], "grand_fused": [], "grand_xlabel": []}
seed_maps = {k: [] for k in seed_f1s}
seed_accs = {k: [] for k in seed_f1s}

n = len(Y8)

for seed in SEEDS:
    oof_gbdt_P7, oof_gbdt_Y8 = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
    oof_svm_P7,  oof_svm_Y8  = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
    oof_cls_P7,  oof_cls_Patt, oof_cls_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
    oof_deep_P7, oof_deep_Y8 = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
    oof_fus_P7,  oof_fus_Patt, oof_fus_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
    oof_xl_P7,   oof_xl_Patt,  oof_xl_Y8  = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)

    for f in ALL_SEED_FOLDS[seed]:
        f_num  = f["fold"]
        c_data = np.load(os.path.join(PRED_CLS_DIR, f"seed{seed}_fold{f_num}.npz"))
        d_data = np.load(os.path.join(PRED_DEEP_DIR, f"seed{seed}_fold{f_num}.npz"))

        tv, te = c_data["tv_idx"], c_data["te_idx"]
        tv_gbdt, tv_svm, tv_patt_c = c_data["tv_gbdt"], c_data["tv_svm"], c_data["tv_patt"]
        te_gbdt, te_svm, te_patt_c = c_data["te_gbdt"], c_data["te_svm"], c_data["te_patt"]
        tv_deep, te_deep = d_data["tv_deep"], d_data["te_deep"]

        # 0a. GBDT Suite alone
        thr_g = tune_thresholds_maxmargin(tv_gbdt, Y8[tv, 1:])
        gate_g = tune_stage1_gate_maxmargin(tv_gbdt, tv_patt_c, Y8[tv], thr_g)
        oof_gbdt_P7[te] = te_gbdt
        oof_gbdt_Y8[te] = decode_with_stage1_gate(te_gbdt, te_patt_c, thr_g, gate_g, HAS_BENIGN)

        # 0b. Deployment-Time Static TF-IDF SVM alone (t=0)
        thr_s = tune_thresholds_maxmargin(tv_svm, Y8[tv, 1:])
        y7_s = (te_svm >= thr_s[None, :]).astype(int)
        oof_svm_P7[te] = te_svm
        oof_svm_Y8[te] = np.column_stack([(y7_s.sum(axis=1) == 0).astype(int), y7_s])

        # 1. Classical GBDT + Static SVM
        tv_cs = expit(0.80 * safe_logit(tv_gbdt) + 0.20 * safe_logit(tv_svm))
        te_cs = expit(0.80 * safe_logit(te_gbdt) + 0.20 * safe_logit(te_svm))
        thr_cs = tune_thresholds_maxmargin(tv_cs, Y8[tv, 1:])
        gate_cs = tune_stage1_gate_maxmargin(tv_cs, tv_patt_c, Y8[tv], thr_cs)
        oof_cls_P7[te], oof_cls_Patt[te] = te_cs, te_patt_c
        oof_cls_Y8[te] = decode_with_stage1_gate(te_cs, te_patt_c, thr_cs, gate_cs, HAS_BENIGN)

        # 2. Deep GPU model alone
        thr_dp = tune_thresholds_maxmargin(tv_deep, Y8[tv, 1:])
        y7_dp = (te_deep >= thr_dp[None, :]).astype(int)
        oof_deep_P7[te] = te_deep
        oof_deep_Y8[te] = np.column_stack([(y7_dp.sum(axis=1) == 0).astype(int), y7_dp])

        # 3. Grand Multimodal Fusion (per-label inner-OOF optimal convex logit weights)
        tv_fus, te_fus = np.zeros((len(tv), 7)), np.zeros((len(te), 7))
        for j in range(7):
            yj = Y8[tv, 1 + j]
            best_w = W3_GRID[0]
            if 0 < int(yj.sum()) < len(yj):
                best_ap = -1.0
                for w1, w2, w3 in W3_GRID:
                    pv = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
                    ap = average_precision_score(yj, pv)
                    if ap > best_ap:
                        best_ap, best_w = ap, (w1, w2, w3)
            w1, w2, w3 = best_w
            tv_fus[:, j] = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
            te_fus[:, j] = expit(w1 * safe_logit(te_gbdt[:, j]) + w2 * safe_logit(te_svm[:, j]) + w3 * safe_logit(te_deep[:, j]))

        tv_patt_d = 1.0 - np.prod(1.0 - np.clip(tv_deep, 0.0, 1.0), axis=1)
        te_patt_d = 1.0 - np.prod(1.0 - np.clip(te_deep, 0.0, 1.0), axis=1)
        tv_patt = 0.60 * tv_patt_c + 0.40 * tv_patt_d
        te_patt = 0.60 * te_patt_c + 0.40 * te_patt_d

        thr_f = tune_thresholds_maxmargin(tv_fus, Y8[tv, 1:])
        gate_f = tune_stage1_gate_maxmargin(tv_fus, tv_patt, Y8[tv], thr_f)
        oof_fus_P7[te], oof_fus_Patt[te] = te_fus, te_patt
        oof_fus_Y8[te] = decode_with_stage1_gate(te_fus, te_patt, thr_f, gate_f, HAS_BENIGN)

        # 4. Grand Multimodal Fusion + Cross-Label Meta-Calibrator
        tv_xl, te_xl = apply_cross_label_calibrator(tv_fus, Y8[tv, 1:], te_fus, GROUPS[tv], seed=seed + f_num)
        thr_x = tune_thresholds_maxmargin(tv_xl, Y8[tv, 1:])
        gate_x = tune_stage1_gate_maxmargin(tv_xl, tv_patt, Y8[tv], thr_x)
        oof_xl_P7[te], oof_xl_Patt[te] = te_xl, te_patt
        oof_xl_Y8[te] = decode_with_stage1_gate(te_xl, te_patt, thr_x, gate_x, HAS_BENIGN)

    rep_gbdt = compute_report(Y8, oof_gbdt_Y8, np.column_stack([1.0 - oof_cls_Patt, oof_gbdt_P7]))
    rep_svm  = compute_report(Y8, oof_svm_Y8,  np.column_stack([np.prod(1.0 - np.clip(oof_svm_P7, 0.0, 1.0), axis=1), oof_svm_P7]))
    rep_cls  = compute_report(Y8, oof_cls_Y8,  np.column_stack([1.0 - oof_cls_Patt, oof_cls_P7]))
    rep_dp   = compute_report(Y8, oof_deep_Y8, np.column_stack([np.prod(1.0 - np.clip(oof_deep_P7, 0.0, 1.0), axis=1), oof_deep_P7]))
    rep_fus  = compute_report(Y8, oof_fus_Y8,  np.column_stack([1.0 - oof_fus_Patt, oof_fus_P7]))
    rep_xl   = compute_report(Y8, oof_xl_Y8,   np.column_stack([1.0 - oof_xl_Patt, oof_xl_P7]))

    for k, rep in [
        ("gbdt_only", rep_gbdt), ("svm_static", rep_svm), ("gbdt_svm", rep_cls),
        ("deep_gpu", rep_dp), ("grand_fused", rep_fus), ("grand_xlabel", rep_xl),
    ]:
        seed_f1s[k].append(rep["macro_f1_present"])
        seed_maps[k].append(rep["mAP_present"])
        seed_accs[k].append(rep["subset_acc"])

    if seed == SEEDS[0]:
        ci_fus = group_bootstrap_ci(Y8, oof_fus_Y8, GROUPS, n_boot=1000, seed=seed)
        ci_xl  = group_bootstrap_ci(Y8, oof_xl_Y8,  GROUPS, n_boot=1000, seed=seed)
        seed_reports["primary"] = {
            "gbdt_only": rep_gbdt, "svm_static": rep_svm,
            "gbdt_svm": rep_cls, "deep_gpu": rep_dp,
            "grand_fused": rep_fus, "grand_xlabel": rep_xl,
            "ci_fused": ci_fus, "ci_xlabel": ci_xl,
        }
        oof_npz = os.path.join(RESULT_DIR, f"oof_grand_seed{seed}.npz")
        np.savez(
            oof_npz,
            P7_gbdt=oof_gbdt_P7, P7_svm=oof_svm_P7, P7_deep=oof_deep_P7,
            P7_fused=oof_fus_P7, Y8_fused=oof_fus_Y8,
            P7_xlabel=oof_xl_P7, Y8_xlabel=oof_xl_Y8,
        )
        sync_file_to_drive(oof_npz, DRIVE_RESULT_DIR, RESULT_DIR)

sum_rows = []
for key, title in [
    ("svm_static",   "Static TF-IDF Linear SVM (t=0)"),
    ("gbdt_only",    "GBDT Suite (CatBoost+XGB+LGB)"),
    ("gbdt_svm",     "Classical GBDT + Static SVM"),
    ("deep_gpu",     "Deep Event BiGRU+MLP+BC (A100)"),
    ("grand_fused",  "Grand Multimodal Fusion"),
    ("grand_xlabel", "Grand Fusion + Cross-Label"),
]:
    sum_rows.append({
        "model": title,
        "macro_f1_mean": round(float(np.mean(seed_f1s[key])), 4),
        "macro_f1_std": round(float(np.std(seed_f1s[key])), 4),
        "mAP_mean": round(float(np.mean(seed_maps[key])), 4),
        "subset_acc_mean": round(float(np.mean(seed_accs[key])), 4),
    })

sum_df = pd.DataFrame(sum_rows)
bench_csv = os.path.join(RESULT_DIR, "final_full_benchmark.csv")
sum_df.to_csv(bench_csv, index=False)
sync_file_to_drive(bench_csv, DRIVE_RESULT_DIR, RESULT_DIR)

print(f"\n=== FINAL MULTIMODAL BENCHMARK (N = {len(Y8):,}, {len(PRESENT_LABELS)}/8 classes present, {len(SEEDS)} seed(s) x {N_FOLDS}-Fold Clone-Grouped CV) ===")
print(sum_df.to_string(index=False))

best_key = "grand_xlabel" if np.mean(seed_f1s["grand_xlabel"]) >= np.mean(seed_f1s["grand_fused"]) else "grand_fused"
best_rep = seed_reports["primary"][best_key]
best_ci  = seed_reports["primary"]["ci_xlabel" if best_key == "grand_xlabel" else "ci_fused"]

per_cls_df = pd.DataFrame(best_rep["per_label"]).T
per_cls_df.index.name = "class"
per_cls_csv = os.path.join(RESULT_DIR, "final_per_class_report.csv")
per_cls_df.to_csv(per_cls_csv)
sync_file_to_drive(per_cls_csv, DRIVE_RESULT_DIR, RESULT_DIR)

print(f"\nCHAMPION ({best_key}): Macro-F1 = {best_rep['macro_f1_present']:.4f} (95% CI: {best_ci}) | mAP = {best_rep['mAP_present']:.4f} | Subset Acc = {best_rep['subset_acc']:.4f}")
print("\n=== PER-CLASS PUBLICATION TABLE ===")
print(per_cls_df.to_string())

rep_json = os.path.join(RESULT_DIR, "final_report.json")
with open(rep_json, "w", encoding="utf-8") as f:
    json.dump({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": GPU_NAME,
        "seeds": SEEDS,
        "n_contracts": int(len(Y8)),
        "present_classes": PRESENT_LABELS,
        "missing_classes": MISSING_LABELS,
        "summary": sum_rows,
        "champion_key": best_key,
        "champion_ci_95": best_ci,
        "champion": best_rep,
    }, f, indent=2)
sync_file_to_drive(rep_json, DRIVE_RESULT_DIR, RESULT_DIR)

# Save Champion Per-Class Publication Figure
fig, ax = plt.subplots(figsize=(11, 4.8))
plot_classes = PRESENT_LABELS
short = [
    c.replace("spam_impersonation_token", "spam_token")
     .replace("flash_loan_attack", "flash_loan")
     .replace("address_poisoning", "addr_poison")
    for c in plot_classes
]
x = np.arange(len(short))
f1s_p = [best_rep["per_label"][c]["f1"] for c in plot_classes]
aps_p = [best_rep["per_label"][c]["ap"] for c in plot_classes]
ax.bar(x - 0.18, f1s_p, width=0.35, label=f"F1 (Macro={best_rep['macro_f1_present']:.4f})", color="#2563eb")
ax.bar(x + 0.18, aps_p, width=0.35, label=f"AP (mAP={best_rep['mAP_present']:.4f})", color="#10b981")
for i, (fv, av) in enumerate(zip(f1s_p, aps_p)):
    ax.text(i - 0.18, fv + 0.015, f"{fv:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, av + 0.015, f"{av:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(short, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.10)
ax.set_ylabel("Score (Honest Clone-Grouped CV)")
ax.set_title(f"Champion ({best_key}) Per-Class Performance (N = {len(Y8):,})")
ax.legend()
plt.tight_layout()
fig1_path = os.path.join(RESULT_DIR, "final_per_class_performance.png")
plt.savefig(fig1_path, dpi=150)
plt.close(fig)
sync_file_to_drive(fig1_path, DRIVE_RESULT_DIR, RESULT_DIR)


# ==============================================================================
# STAGE 7: Q1 ROBUSTNESS & REVIEWER STRESS-TEST SUITE (EXP-12: R, T, F, E)
# ==============================================================================
if RUN_ROBUSTNESS_SUITE:
    print("\n" + "=" * 78)
    print("STAGE 7: Q1 ROBUSTNESS STRESS-TEST SUITE (PROTOCOLS R, T, F, E)")
    print("=" * 78)

    EXP12_JSON = os.path.join(RESULT_DIR, "exp12_robustness_report.json")
    PRIMARY_SEED = SEEDS[0]
    PRIMARY_FOLDS = ALL_SEED_FOLDS[PRIMARY_SEED]

    def eval_catboost_split(X_mat, col_names, log_cols, tr_idx, va_idx, te_idx, seed=42):
        X_tr, X_va = preprocess_fold(X_mat[tr_idx], X_mat[va_idx], col_names=col_names, log_cols=log_cols, scale=False)
        _,    X_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=col_names, log_cols=log_cols, scale=False)
        P7_va = np.zeros((len(va_idx), 7), dtype=np.float32)
        P7_te = np.zeros((len(te_idx), 7), dtype=np.float32)
        n_it = 700 if len(tr_idx) >= 3000 else 400
        for j in range(7):
            y_tr = Y7[tr_idx, j]
            pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
            if pos == 0:
                continue
            if neg == 0:
                P7_va[:, j] = P7_te[:, j] = 1.0
                continue
            spw = float(np.sqrt(neg / max(pos, 1)))
            cb_task = "GPU" if (len(tr_idx) >= 2000 and torch.cuda.is_available()) else "CPU"
            try:
                m = CatBoostClassifier(
                    iterations=n_it, learning_rate=0.04, depth=6 if IS_FULL_DATASET else 5,
                    l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
                    task_type=cb_task, random_seed=seed + j, verbose=0,
                )
                m.fit(X_tr, y_tr, verbose=False)
            except Exception:
                m = CatBoostClassifier(
                    iterations=n_it, learning_rate=0.04, depth=5,
                    l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
                    task_type="CPU", thread_count=-1, random_seed=seed + j, verbose=0,
                )
                m.fit(X_tr, y_tr, verbose=False)
            P7_va[:, j] = m.predict_proba(X_va)[:, 1]
            P7_te[:, j] = m.predict_proba(X_te)[:, 1]

        thr7 = tune_thresholds_maxmargin(P7_va, Y8[va_idx, 1:])
        y7_hat = (P7_te >= thr7[None, :]).astype(int)
        Y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        P8 = np.column_stack([np.prod(1.0 - np.clip(P7_te, 0.0, 1.0), axis=1), P7_te])
        return compute_report(Y8[te_idx], Y8_hat, P8)

    # --- Protocol R: Rule-Proxy Circularity Ablation (5-Fold Clone-Grouped CV) ---
    RULE_PROXY_DROP = {
        "active_span_secs", "n_active_days", "frac_events_first_hour", "frac_events_first_day",
        "n_unique_senders", "n_unique_counterparties", "n_normal", "n_total_events",
        "erc20_seller_buyer_ratio", "erc20_zero_val_ratio", "erc20_dust_ratio",
    }
    NO_PROXY_COLS = [c for c in ALL_FEAT_COLS if c not in RULE_PROXY_DROP]
    NO_PROXY_LOG  = [c for c in NO_PROXY_COLS if c in LOG1P_COLS]
    X_NOPROXY     = feat_df[NO_PROXY_COLS].to_numpy(dtype=np.float64)

    oof_12r_P7, oof_12r_Y8 = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
    for f in PRIMARY_FOLDS:
        tv, te = np.array(f["trainval"], dtype=int), np.array(f["test"], dtype=int)
        rng_r = np.random.default_rng(PRIMARY_SEED + f["fold"])
        tv_grps = np.unique(GROUPS[tv])
        rng_r.shuffle(tv_grps)
        va_g = set(tv_grps[:max(1, int(0.18 * len(tv_grps)))].tolist())
        itr = np.array([i for i in tv if GROUPS[i] not in va_g], dtype=int)
        iva = np.array([i for i in tv if GROUPS[i] in va_g], dtype=int)

        X_tr, X_va = preprocess_fold(X_NOPROXY[itr], X_NOPROXY[iva], NO_PROXY_COLS, NO_PROXY_LOG, scale=False)
        _,    X_te = preprocess_fold(X_NOPROXY[itr], X_NOPROXY[te],  NO_PROXY_COLS, NO_PROXY_LOG, scale=False)
        p_va, p_te = np.zeros((len(iva), 7), dtype=np.float32), np.zeros((len(te), 7), dtype=np.float32)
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
                spw, PRIMARY_SEED + j,
            )
        thr_r = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_r = (p_te >= thr_r[None, :]).astype(int)
        oof_12r_P7[te] = p_te
        oof_12r_Y8[te] = np.column_stack([(y7_r.sum(axis=1) == 0).astype(int), y7_r])

    rep_12r = compute_report(Y8, oof_12r_Y8, np.column_stack([np.prod(1.0 - np.clip(oof_12r_P7, 0.0, 1.0), axis=1), oof_12r_P7]))
    print(f"[Protocol R] No-Rule-Proxy ({len(NO_PROXY_COLS)} cols): Macro-F1 = {rep_12r['macro_f1_present']:.4f} | mAP = {rep_12r['mAP_present']:.4f}")

    # --- Protocol T: Temporal Concept-Drift Split (Train <=2022 -> Test >=2023, 0 clone overlap) ---
    years = pd.to_numeric(meta_df["creation_year"], errors="coerce")
    if "candidate_year" in meta_df.columns:
        years = years.fillna(pd.to_numeric(meta_df["candidate_year"], errors="coerce"))
    years = years.fillna(2022).to_numpy(dtype=int)

    te_idx_t = np.where(years >= 2023)[0]
    te_groups_t = set(GROUPS[te_idx_t].tolist())
    tv_idx_t = np.array([i for i in range(n) if (years[i] < 2023) and (GROUPS[i] not in te_groups_t)], dtype=int)

    rep_12t = None
    if len(te_idx_t) >= 20 and len(tv_idx_t) >= 40:
        rng_t = np.random.default_rng(PRIMARY_SEED)
        tv_grps_t = np.unique(GROUPS[tv_idx_t])
        rng_t.shuffle(tv_grps_t)
        va_gt = set(tv_grps_t[:max(1, int(0.18 * len(tv_grps_t)))].tolist())
        tr_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] not in va_gt], dtype=int)
        va_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] in va_gt], dtype=int)
        rep_12t = eval_catboost_split(X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, tr_idx_t, va_idx_t, te_idx_t, seed=PRIMARY_SEED)
        print(f"[Protocol T] Temporal <=2022 -> >=2023 (tr={len(tr_idx_t):,}, te={len(te_idx_t):,}): "
              f"Macro-F1 = {rep_12t['macro_f1_present']:.4f} | mAP = {rep_12t['mAP_present']:.4f} | Classes={rep_12t['n_present_classes']}/8")
    else:
        print(f"[Protocol T] Skipped (insufficient temporal split counts: <=2022={len(tv_idx_t)}, >=2023={len(te_idx_t)})")

    # --- Protocol F: Leave-Largest-Clone-Families-Out (size >= 3 unseen test) ---
    grp_size_map = pd.Series(GROUPS).value_counts().to_dict()
    fam_te_idx = np.array([i for i in range(n) if grp_size_map[GROUPS[i]] >= 3], dtype=int)
    fam_tv_idx = np.array([i for i in range(n) if grp_size_map[GROUPS[i]] < 3], dtype=int)

    rep_12f = None
    if len(fam_te_idx) >= 20 and len(fam_tv_idx) >= 40:
        rng_f = np.random.default_rng(PRIMARY_SEED + 7)
        fam_grps = np.unique(GROUPS[fam_tv_idx])
        rng_f.shuffle(fam_grps)
        va_gf = set(fam_grps[:max(1, int(0.18 * len(fam_grps)))].tolist())
        tr_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] not in va_gf], dtype=int)
        va_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] in va_gf], dtype=int)
        rep_12f = eval_catboost_split(X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, tr_idx_f, va_idx_f, fam_te_idx, seed=PRIMARY_SEED + 7)
        print(f"[Protocol F] Unseen Clone Families size>=3 (tr={len(tr_idx_f):,}, te={len(fam_te_idx):,}): "
              f"Macro-F1 = {rep_12f['macro_f1_present']:.4f} | mAP = {rep_12f['mAP_present']:.4f} | Classes={rep_12f['n_present_classes']}/8")
    else:
        print(f"[Protocol F] Skipped (insufficient family counts: size>=3={len(fam_te_idx)}, size<3={len(fam_tv_idx)})")

    # --- Protocol E: Early-Detection Curve (K = 0, 1, 5, 10, 25, 50, All) ---
    class EarlyEventBiGRU(nn.Module):
        def __init__(self, d_model=96, method_buckets=1024, n_num=12):
            super().__init__()
            self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
            self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
            self.num_proj   = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
            self.in_proj    = nn.Sequential(
                nn.Linear(16 + 32 + 48, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
            )
            self.gru       = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
            self.attn_pool = nn.Linear(d_model, 1)
            self.head      = nn.Sequential(
                nn.LayerNorm(d_model * 2), nn.Dropout(0.25),
                nn.Linear(d_model * 2, 96), nn.GELU(), nn.Linear(96, 7),
            )

        def forward(self, ev_s, ev_m, ev_n):
            safe_valid = (ev_s > 0).clone()
            safe_valid[:, 0] = True
            x = self.in_proj(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
            x, _ = self.gru(x)
            scores = self.attn_pool(x).squeeze(-1).masked_fill(~safe_valid, -1e4)
            vec_attn = (x * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
            mf = safe_valid.unsqueeze(-1).float()
            vec_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            return self.head(torch.cat([vec_attn, vec_mean], dim=1))

    EARLY_KS = [1, 5, 10, 25, 50, MAX_EVENTS]
    early_oof_P7 = {k: np.zeros((n, 7), dtype=np.float32) for k in EARLY_KS}
    early_oof_Y8 = {k: np.zeros((n, 8), dtype=int) for k in EARLY_KS}

    print(f"[Protocol E] Training Early-Detection BiGRU (K=0..{MAX_EVENTS}) across {len(PRIMARY_FOLDS)} folds on {GPU_NAME}...")
    for f in PRIMARY_FOLDS:
        f_num = f["fold"]
        c_data = np.load(os.path.join(PRED_CLS_DIR, f"seed{PRIMARY_SEED}_fold{f_num}.npz"))
        tv, te = c_data["tv_idx"], c_data["te_idx"]
        tv_svm, te_svm = c_data["tv_svm"], c_data["te_svm"]

        # Clone-grouped 82/18 split of tv for zero-leakage threshold tuning
        rng_e = np.random.default_rng(PRIMARY_SEED + 100 + f_num)
        tv_grps_e = np.unique(GROUPS[tv])
        rng_e.shuffle(tv_grps_e)
        va_ge = set(tv_grps_e[:max(1, int(0.18 * len(tv_grps_e)))].tolist())
        loc_tr = np.array([idx for idx, gi in enumerate(tv) if GROUPS[gi] not in va_ge], dtype=int)
        loc_va = np.array([idx for idx, gi in enumerate(tv) if GROUPS[gi] in va_ge], dtype=int)
        itr, iva = tv[loc_tr], tv[loc_va]

        en_tr, en_va, en_te = EVENT_NUM[itr].copy(), EVENT_NUM[iva].copy(), EVENT_NUM[te].copy()
        valid_tr = EVENT_STREAM[itr] > 0
        if valid_tr.any():
            mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
            sd[sd < 1e-6] = 1.0
            en_tr = np.where(EVENT_STREAM[itr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
            en_va = np.where(EVENT_STREAM[iva][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
            en_te = np.where(EVENT_STREAM[te][:, :, None]  > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

        tr_ds = TensorDataset(
            torch.tensor(EVENT_STREAM[itr].astype(np.int64)),
            torch.tensor(EVENT_METHOD[itr].astype(np.int64)),
            torch.tensor(en_tr),
            torch.tensor(Y7[itr].astype(np.float32)),
        )
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=USE_AMP)

        pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
        pw_arr = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
        pos_weight = torch.tensor(pw_arr, dtype=torch.float32, device=DEVICE)

        torch.manual_seed(PRIMARY_SEED + f_num)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(PRIMARY_SEED + f_num)

        ep_e = 30 if IS_FULL_DATASET else 38
        model_e = EarlyEventBiGRU(d_model=128 if IS_FULL_DATASET else 96).to(DEVICE)
        opt_e   = torch.optim.AdamW(model_e.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched_e = torch.optim.lr_scheduler.OneCycleLR(opt_e, max_lr=1.5e-3, epochs=ep_e, steps_per_epoch=max(1, len(tr_loader)))
        scaler_e = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        for _ in range(ep_e):
            model_e.train()
            for bes, bem, ben, by in tr_loader:
                bes, bem, ben, by = bes.to(DEVICE, non_blocking=True), bem.to(DEVICE, non_blocking=True), ben.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
                if np.random.rand() < 0.50:
                    k_cut = int(np.random.choice([1, 5, 10, 25, 50]))
                    bes[:, k_cut:] = 0
                    bem[:, k_cut:] = 0
                    ben[:, k_cut:, :] = 0.0
                opt_e.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model_e(bes, bem, ben), by, pos_weight=pos_weight)
                if scaler_e.is_enabled():
                    scaler_e.scale(loss).backward()
                    scaler_e.unscale_(opt_e)
                    torch.nn.utils.clip_grad_norm_(model_e.parameters(), 1.0)
                    scaler_e.step(opt_e)
                    scaler_e.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model_e.parameters(), 1.0)
                    opt_e.step()
                sched_e.step()

        model_e.eval()
        def _pred_k(es_arr, em_arr, en_arr, k_val):
            es_k = es_arr.copy(); es_k[:, k_val:] = 0
            em_k = em_arr.copy(); em_k[:, k_val:] = 0
            en_k = en_arr.copy(); en_k[:, k_val:, :] = 0.0
            ds_k = TensorDataset(torch.tensor(es_k.astype(np.int64)), torch.tensor(em_k.astype(np.int64)), torch.tensor(en_k))
            ld_k = DataLoader(ds_k, batch_size=BATCH_SIZE * 2, shuffle=False, pin_memory=USE_AMP)
            out = []
            with torch.no_grad():
                for bes, bem, ben in ld_k:
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                        lg = model_e(bes.to(DEVICE, non_blocking=True), bem.to(DEVICE, non_blocking=True), ben.to(DEVICE, non_blocking=True))
                    out.append(torch.sigmoid(lg).float().cpu().numpy())
            return np.vstack(out)

        for k_val in EARLY_KS:
            pv = 0.45 * tv_svm[loc_va] + 0.55 * _pred_k(EVENT_STREAM[iva], EVENT_METHOD[iva], en_va, k_val)
            pt = 0.45 * te_svm         + 0.55 * _pred_k(EVENT_STREAM[te],  EVENT_METHOD[te],  en_te, k_val)
            thr_k = tune_thresholds_maxmargin(pv, Y8[iva, 1:])
            y7_k = (pt >= thr_k[None, :]).astype(int)
            early_oof_P7[k_val][te] = pt
            early_oof_Y8[k_val][te] = np.column_stack([(y7_k.sum(axis=1) == 0).astype(int), y7_k])

        del model_e, opt_e, sched_e, scaler_e
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rep_svm0 = seed_reports["primary"]["svm_static"]
    early_rows = [{
        "K_events": "K=0 (t=0 Static)",
        "macro_f1_present": rep_svm0["macro_f1_present"],
        "mAP_present": rep_svm0["mAP_present"],
        "subset_acc": rep_svm0["subset_acc"],
    }]
    for k_val in EARLY_KS:
        rk = compute_report(Y8, early_oof_Y8[k_val], np.column_stack([np.prod(1.0 - np.clip(early_oof_P7[k_val], 0.0, 1.0), axis=1), early_oof_P7[k_val]]))
        early_rows.append({
            "K_events": f"K={k_val}" if k_val < MAX_EVENTS else f"K=All ({MAX_EVENTS})",
            "macro_f1_present": rk["macro_f1_present"],
            "mAP_present": rk["mAP_present"],
            "subset_acc": rk["subset_acc"],
        })

    early_df = pd.DataFrame(early_rows)
    early_csv = os.path.join(RESULT_DIR, "exp12e_early_detection_curve.csv")
    early_df.to_csv(early_csv, index=False)
    sync_file_to_drive(early_csv, DRIVE_RESULT_DIR, RESULT_DIR)
    print("\n=== PROTOCOL E — EARLY-DETECTION CURVE (t=0 Static -> Full History) ===")
    print(early_df.to_string(index=False))

    # Save Robustness JSON + 2-panel Publication Plot
    with open(EXP12_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "protocol_R_noproxy": rep_12r,
            "protocol_T_temporal": rep_12t,
            "protocol_F_unseen_families": rep_12f,
            "protocol_E_early_curve": early_rows,
        }, f, indent=2)
    sync_file_to_drive(EXP12_JSON, DRIVE_RESULT_DIR, RESULT_DIR)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    xk = np.arange(len(early_df))
    ax.plot(xk, early_df["macro_f1_present"], marker="o", linewidth=2.4, color="#2563eb", label="Macro-F1")
    ax.plot(xk, early_df["mAP_present"],      marker="s", linewidth=2.4, color="#10b981", label="mAP")
    for i, fv in enumerate(early_df["macro_f1_present"]):
        ax.text(i, fv + 0.018, f"{fv:.3f}", ha="center", fontsize=8, color="#1d4ed8")
    ax.set_xticks(xk)
    ax.set_xticklabels(early_df["K_events"], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (Clone-Grouped 5-Fold CV)")
    ax.set_title("Protocol E: Early-Detection Curve (t=0 -> Full History)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    rob_labels = ["Full GBDT Suite\n(All Features)", "Protocol R\nNo Rule-Proxy"]
    rob_f1  = [seed_reports["primary"]["gbdt_only"]["macro_f1_present"], rep_12r["macro_f1_present"]]
    rob_map = [seed_reports["primary"]["gbdt_only"]["mAP_present"],      rep_12r["mAP_present"]]
    if rep_12t is not None:
        rob_labels.append("Protocol T\nTemporal >=2023")
        rob_f1.append(rep_12t["macro_f1_present"])
        rob_map.append(rep_12t["mAP_present"])
    if rep_12f is not None:
        rob_labels.append("Protocol F\nUnseen Families")
        rob_f1.append(rep_12f["macro_f1_present"])
        rob_map.append(rep_12f["mAP_present"])
    xr = np.arange(len(rob_labels))
    ax.bar(xr - 0.18, rob_f1,  width=0.35, label="Macro-F1", color="#2563eb")
    ax.bar(xr + 0.18, rob_map, width=0.35, label="mAP",      color="#10b981")
    for i, (fv, mv) in enumerate(zip(rob_f1, rob_map)):
        ax.text(i - 0.18, fv + 0.015, f"{fv:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, mv + 0.015, f"{mv:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xr)
    ax.set_xticklabels(rob_labels, fontsize=8)
    ax.set_ylim(0.0, 1.10)
    ax.set_title("Q1 Robustness Stress Tests (Protocols R, T, F)")
    ax.legend()

    plt.tight_layout()
    fig2_path = os.path.join(RESULT_DIR, "exp12_q1_robustness_suite.png")
    plt.savefig(fig2_path, dpi=150)
    plt.close(fig)
    sync_file_to_drive(fig2_path, DRIVE_RESULT_DIR, RESULT_DIR)

# Final full sync of results -> Drive
sync_dir(RESULT_DIR, DRIVE_RESULT_DIR, desc="Final sync of all results to Google Drive")

if IN_COLAB:
    from IPython.display import Image, display
    for png_name in ["final_per_class_performance.png", "exp12_q1_robustness_suite.png"]:
        p = os.path.join(RESULT_DIR, png_name)
        if os.path.exists(p):
            display(Image(filename=p))

print("\n" + "=" * 78)
print(f"ALL EXPERIMENTS COMPLETE in {(time.time() - t_global_start) / 60.0:.1f} minutes!")
print(f"  Actual dataset folder (READ-ONLY) : {SOURCE_DATASET_DIR}")
print(f"  All caches & checkpoints on Drive : {DRIVE_CACHE_DIR}")
print(f"  All tables, reports & plots Drive : {DRIVE_RESULT_DIR}")
print("=" * 78)
