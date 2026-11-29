# ============================================================
# EXP-01 | STEP 1: Extract Rich Behavioral Features (Groups A-H)
#   - Streams all 5 clean JSON files per contract:
#       transactions, internal_transactions, erc-20, erc-721, erc-1155
#   - EXCLUDES failed_transactions (subset of normal)
#   - EXCLUDES ALL forbidden fields (gasPrice, absolute time,
#     tokenName/Symbol, balance_eth, has_source, addresses)
#   - Fixes outgoing ETH & receivers using internal_transactions
#   - Saves leakage-free feature table to /kaggle/working/exp01/cache/
# ============================================================

import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd

# 1. Install catboost & shap if missing (keep Kaggle's prebuilt CUDA torch/xgb/lgbm)
for pkg in ["catboost", "shap"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

# 2. Setup EXP-01 directories (reusing frozen workable data & splits from EXP-00)
EXP01_DIR = "/kaggle/working/exp01"
EXP01_CACHE = os.path.join(EXP01_DIR, "cache")
EXP01_RESULTS = os.path.join(EXP01_DIR, "results")
os.makedirs(EXP01_CACHE, exist_ok=True)
os.makedirs(EXP01_RESULTS, exist_ok=True)

WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")

# Reload frozen EXP-00 tables/splits if needed
if "work_df" not in globals() or "GROUPED_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)

ZERO_ADDR = "0x0000000000000000000000000000000000000000"

# Known common DeFi 4-byte method selectors (behavioral only, no names leaked)
SEL_APPROVE = "0x095ea7b3"
SEL_TRANSFER = "0xa9059cbb"
SEL_TRANSFER_FROM = "0x23b872dd"
SEL_PERMIT_SET = {"0xd505accf", "0x8fcbaf0c", "0x2b67b570", "0x30f28b7a"}
SEL_MULTICALL_SET = {"0xac9650d8", "0x5ae401dc", "0x1f0464d1", "0x252dba42"}


def load_tx_list(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("result"), list):
        return data["result"]
    return []


def shannon_entropy(counts_dict):
    total = sum(counts_dict.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts_dict.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def gini_coef(counts_dict):
    vals = sorted(counts_dict.values())
    n = len(vals)
    if n <= 1:
        return 0.0
    total = sum(vals)
    if total <= 0:
        return 0.0
    weighted = 0.0
    for i, v in enumerate(vals):
        weighted += (i + 1) * v
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def safe_int(val, default=0):
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def extract_behavioral_for_contract(workable_dir, cls_name, addr, creator, creation_ts):
    addr = str(addr).strip().lower()
    creator = str(creator).strip().lower() if pd.notna(creator) else ""
    base = os.path.join(workable_dir, cls_name)

    normal_tx = load_tx_list(os.path.join(base, "transactions", addr + ".json"))
    internal_tx = load_tx_list(os.path.join(base, "internal_transactions", addr + ".json"))
    erc20_tx = load_tx_list(os.path.join(base, "token", "erc-20", addr + ".json"))
    erc721_tx = load_tx_list(os.path.join(base, "token", "erc-721", addr + ".json"))
    erc1155_tx = load_tx_list(os.path.join(base, "token", "erc-1155", addr + ".json"))

    # --- GROUP A: Activity & Stream Shares ---
    n_normal = len(normal_tx)
    n_internal = len(internal_tx)
    n_erc20 = len(erc20_tx)
    n_erc721 = len(erc721_tx)
    n_erc1155 = len(erc1155_tx)
    n_total = n_normal + n_internal + n_erc20 + n_erc721 + n_erc1155
    denom_tot = max(n_total, 1)

    n_failed = 0
    # --- GROUP B/C/E/G collectors on normal_tx ---
    sender_counts = {}
    all_counterparties = set()
    method_counts = {}
    gas_used_all = []
    gas_used_failed = []
    input_bytes_all = []

    eth_in_wei = 0
    max_single_in_wei = 0
    zero_val_normal = 0
    creator_calls = 0
    tx_in_by_hash = {}

    approve_cnt = 0
    transfer_cnt = 0
    transferfrom_cnt = 0
    permit_cnt = 0
    multicall_cnt = 0

    all_ts = []
    block_counts = {}

    for tx in normal_tx:
        f_addr = (tx.get("from") or "").lower()
        val = safe_int(tx.get("value"), 0)
        is_err = str(tx.get("isError") or "0") == "1"
        g_used = safe_int(tx.get("gasUsed"), 0)
        ts = safe_int(tx.get("timeStamp"), 0)
        blk = safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if is_err:
            n_failed += 1
            gas_used_failed.append(g_used)
        gas_used_all.append(g_used)

        if f_addr and f_addr != addr:
            sender_counts[f_addr] = sender_counts.get(f_addr, 0) + 1
            all_counterparties.add(f_addr)
            if creator and f_addr == creator:
                creator_calls += 1

        if val == 0:
            zero_val_normal += 1
        else:
            eth_in_wei += val
            if val > max_single_in_wei:
                max_single_in_wei = val
            if txh:
                tx_in_by_hash[txh] = tx_in_by_hash.get(txh, 0) + val

        inp = tx.get("input") or "0x"
        inp_bytes = max(0, (len(inp) - 2) // 2) if inp.startswith("0x") else 0
        input_bytes_all.append(inp_bytes)
        if len(inp) >= 10:
            mid = inp[:10].lower()
            method_counts[mid] = method_counts.get(mid, 0) + 1
            if mid == SEL_APPROVE:
                approve_cnt += 1
            elif mid == SEL_TRANSFER:
                transfer_cnt += 1
            elif mid == SEL_TRANSFER_FROM:
                transferfrom_cnt += 1
            elif mid in SEL_PERMIT_SET:
                permit_cnt += 1
            elif mid in SEL_MULTICALL_SET:
                multicall_cnt += 1

        if ts > 0:
            all_ts.append(ts)
        if blk > 0:
            block_counts[blk] = block_counts.get(blk, 0) + 1

    # --- GROUP C/H: Internal Transactions (outgoing ETH, receivers, call types) ---
    int_receivers = set()
    eth_out_int_wei = 0
    int_eth_in_wei = 0
    int_call_cnt = 0
    int_delegate_cnt = 0
    int_create_cnt = 0
    int_err_cnt = 0
    int_val_tx_cnt = 0
    tx_out_by_hash = {}

    for tx in internal_tx:
        f_addr = (tx.get("from") or "").lower()
        t_addr = (tx.get("to") or "").lower()
        val = safe_int(tx.get("value"), 0)
        ctype = (tx.get("type") or "").lower()
        is_err = str(tx.get("isError") or "0") == "1"
        ts = safe_int(tx.get("timeStamp"), 0)
        blk = safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if is_err:
            int_err_cnt += 1
        if ctype == "call":
            int_call_cnt += 1
        elif ctype == "delegatecall":
            int_delegate_cnt += 1
        elif ctype in ("create", "create2"):
            int_create_cnt += 1

        if val > 0:
            int_val_tx_cnt += 1

        if f_addr == addr:
            eth_out_int_wei += val
            if t_addr and t_addr != addr:
                int_receivers.add(t_addr)
                all_counterparties.add(t_addr)
            if txh and val > 0:
                tx_out_by_hash[txh] = tx_out_by_hash.get(txh, 0) + val
        elif t_addr == addr:
            int_eth_in_wei += val
            if f_addr and f_addr != addr:
                all_counterparties.add(f_addr)

        if ts > 0:
            all_ts.append(ts)
        if blk > 0:
            block_counts[blk] = block_counts.get(blk, 0) + 1

    # Pct of incoming ETH forwarded out within the exact same tx hash
    same_tx_forwarded_wei = 0
    for txh, in_v in tx_in_by_hash.items():
        if txh in tx_out_by_hash:
            same_tx_forwarded_wei += min(in_v, tx_out_by_hash[txh])
    pct_forwarded_same_tx = same_tx_forwarded_wei / eth_in_wei if eth_in_wei > 0 else 0.0

    # --- GROUP D: Token Flow (ERC-20 / ERC-721 / ERC-1155; NO tokenName/Symbol!) ---
    tokens_20 = set()
    erc20_in = 0
    erc20_out = 0
    erc20_mint = 0
    erc20_burn = 0
    erc20_self_token = 0
    erc20_zero_val = 0
    erc20_from_set = set()
    erc20_to_set = set()
    erc20_pos_vals = []

    for tx in erc20_tx:
        t_contract = (tx.get("contractAddress") or "").lower()
        f_addr = (tx.get("from") or "").lower()
        t_addr = (tx.get("to") or "").lower()
        raw_val = safe_int(tx.get("value"), 0)
        dec = safe_int(tx.get("tokenDecimal"), 18)
        if dec < 0 or dec > 36:
            dec = 18
        ts = safe_int(tx.get("timeStamp"), 0)
        blk = safe_int(tx.get("blockNumber"), 0)

        if t_contract:
            tokens_20.add(t_contract)
            if t_contract == addr:
                erc20_self_token += 1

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
                all_counterparties.add(f_addr)
        if t_addr and t_addr != ZERO_ADDR:
            erc20_to_set.add(t_addr)
            if t_addr != addr:
                all_counterparties.add(t_addr)

        if raw_val == 0:
            erc20_zero_val += 1
        else:
            erc20_pos_vals.append(raw_val / (10.0 ** dec))

        if ts > 0:
            all_ts.append(ts)
        if blk > 0:
            block_counts[blk] = block_counts.get(blk, 0) + 1

    dust_cnt = 0
    if len(erc20_pos_vals) >= 3:
        med_tok = float(np.median(erc20_pos_vals))
        if med_tok > 0:
            thresh = 1e-6 * med_tok
            for v in erc20_pos_vals:
                if v < thresh:
                    dust_cnt += 1

    tokens_721 = set()
    for tx in erc721_tx:
        tc = (tx.get("contractAddress") or "").lower()
        if tc:
            tokens_721.add(tc)
        ts = safe_int(tx.get("timeStamp"), 0)
        if ts > 0:
            all_ts.append(ts)

    tokens_1155 = set()
    for tx in erc1155_tx:
        tc = (tx.get("contractAddress") or "").lower()
        if tc:
            tokens_1155.add(tc)
        ts = safe_int(tx.get("timeStamp"), 0)
        if ts > 0:
            all_ts.append(ts)

    # --- GROUP B aggregates ---
    n_unique_senders = len(sender_counts)
    sorted_s = sorted(sender_counts.values(), reverse=True)
    denom_norm = max(n_normal, 1)
    top1_sender_share = sorted_s[0] / denom_norm if sorted_s else 0.0
    top5_sender_share = sum(sorted_s[:5]) / denom_norm if sorted_s else 0.0
    repeat_senders = sum(1 for c in sender_counts.values() if c >= 2)
    repeat_sender_ratio = repeat_senders / max(n_unique_senders, 1)

    # --- GROUP E aggregates ---
    n_unique_methods = len(method_counts)
    sorted_m = sorted(method_counts.values(), reverse=True)
    top1_method_share = sorted_m[0] / denom_norm if sorted_m else 0.0

    # --- GROUP F: Relative Temporal Shape (NO absolute timestamps!) ---
    if len(all_ts) > 0:
        all_ts.sort()
        t0 = all_ts[0]
        t_end = all_ts[-1]
        active_span_secs = float(max(0, t_end - t0))
        c_ts = safe_int(creation_ts, 0)
        secs_creation_to_first = float(max(0, t0 - c_ts)) if c_ts > 0 else 0.0
        n_active_days = len(set(t // 86400 for t in all_ts))
        frac_first_hour = sum(1 for t in all_ts if (t - t0) <= 3600) / len(all_ts)
        frac_first_day = sum(1 for t in all_ts if (t - t0) <= 86400) / len(all_ts)
        events_per_active_day = len(all_ts) / max(n_active_days, 1)
        if len(all_ts) >= 2:
            gaps = np.diff(np.array(all_ts, dtype=np.float64))
            ia_mean = float(np.mean(gaps))
            ia_median = float(np.median(gaps))
            ia_std = float(np.std(gaps))
            ia_p90 = float(np.percentile(gaps, 90))
            burstiness = (ia_std - ia_mean) / (ia_std + ia_mean) if (ia_std + ia_mean) > 0 else 0.0
        else:
            ia_mean = ia_median = ia_std = ia_p90 = burstiness = 0.0
    else:
        secs_creation_to_first = active_span_secs = 0.0
        ia_mean = ia_median = ia_std = ia_p90 = burstiness = 0.0
        n_active_days = 0
        frac_first_hour = frac_first_day = events_per_active_day = 0.0

    max_events_same_block = max(block_counts.values()) if block_counts else 0

    # --- GROUP G: Gas Used & Calldata Size ---
    gas_mean = float(np.mean(gas_used_all)) if gas_used_all else 0.0
    gas_med = float(np.median(gas_used_all)) if gas_used_all else 0.0
    gas_std = float(np.std(gas_used_all)) if gas_used_all else 0.0
    gas_max = float(np.max(gas_used_all)) if gas_used_all else 0.0
    gas_fail_mean = float(np.mean(gas_used_failed)) if gas_used_failed else 0.0
    inp_mean = float(np.mean(input_bytes_all)) if input_bytes_all else 0.0
    inp_max = float(np.max(input_bytes_all)) if input_bytes_all else 0.0

    total_eth_in = (eth_in_wei + int_eth_in_wei) / 1e18
    total_eth_out = eth_out_int_wei / 1e18
    denom_int = max(n_internal, 1)
    denom_20 = max(n_erc20, 1)

    return {
        # Group A: Activity
        "n_normal": n_normal,
        "n_internal": n_internal,
        "n_erc20": n_erc20,
        "n_erc721": n_erc721,
        "n_erc1155": n_erc1155,
        "n_total_events": n_total,
        "n_failed": n_failed,
        "failed_ratio": n_failed / denom_norm,
        "share_normal": n_normal / denom_tot,
        "share_internal": n_internal / denom_tot,
        "share_erc20": n_erc20 / denom_tot,
        "share_nft": (n_erc721 + n_erc1155) / denom_tot,
        # Group B: Counterparties
        "n_unique_senders": n_unique_senders,
        "n_unique_receivers_int": len(int_receivers),
        "n_unique_counterparties": len(all_counterparties),
        "top1_sender_share": top1_sender_share,
        "top5_sender_share": top5_sender_share,
        "sender_entropy": shannon_entropy(sender_counts),
        "sender_gini": gini_coef(sender_counts),
        "creator_call_share": creator_calls / denom_norm,
        "repeat_sender_ratio": repeat_sender_ratio,
        "new_counterparty_rate": len(all_counterparties) / denom_tot,
        "sender_to_tx_ratio": n_unique_senders / denom_norm,
        # Group C: ETH flow
        "eth_in_total": total_eth_in,
        "eth_out_total_int": total_eth_out,
        "eth_out_in_ratio": total_eth_out / (total_eth_in + 1e-9) if total_eth_out > 0 else 0.0,
        "zero_value_tx_ratio": zero_val_normal / denom_norm,
        "max_single_in_share": max_single_in_wei / eth_in_wei if eth_in_wei > 0 else 0.0,
        "eth_in_mean": (eth_in_wei / 1e18) / denom_norm,
        "eth_out_mean_int": total_eth_out / denom_int,
        "pct_value_forwarded_same_tx": pct_forwarded_same_tx,
        # Group D: Token flow
        "n_unique_tokens_20": len(tokens_20),
        "n_unique_tokens_721": len(tokens_721),
        "n_unique_tokens_1155": len(tokens_1155),
        "erc20_in_count": erc20_in,
        "erc20_out_count": erc20_out,
        "erc20_out_in_ratio": erc20_out / max(erc20_in, 1) if erc20_out > 0 else 0.0,
        "erc20_mint_count": erc20_mint,
        "erc20_burn_count": erc20_burn,
        "erc20_self_token_ratio": erc20_self_token / denom_20 if n_erc20 > 0 else 0.0,
        "erc20_unique_from": len(erc20_from_set),
        "erc20_unique_to": len(erc20_to_set),
        "erc20_seller_buyer_ratio": len(erc20_from_set) / max(len(erc20_to_set), 1) if n_erc20 > 0 else 0.0,
        "erc20_transfers_per_receiver": n_erc20 / max(len(erc20_to_set), 1) if n_erc20 > 0 else 0.0,
        "erc20_zero_val_ratio": erc20_zero_val / denom_20 if n_erc20 > 0 else 0.0,
        "erc20_dust_ratio": dust_cnt / denom_20 if n_erc20 > 0 else 0.0,
        # Group E: Methods
        "n_unique_methods": n_unique_methods,
        "top1_method_share": top1_method_share,
        "method_entropy": shannon_entropy(method_counts),
        "approve_count": approve_cnt,
        "approve_ratio": approve_cnt / denom_norm,
        "transfer_count": transfer_cnt,
        "transferfrom_count": transferfrom_cnt,
        "permit_count": permit_cnt,
        "multicall_count": multicall_cnt,
        # Group F: Relative Temporal Shape
        "secs_creation_to_first": secs_creation_to_first,
        "active_span_secs": active_span_secs,
        "interarrival_mean": ia_mean,
        "interarrival_median": ia_median,
        "interarrival_std": ia_std,
        "interarrival_p90": ia_p90,
        "burstiness": burstiness,
        "n_active_days": n_active_days,
        "frac_events_first_hour": frac_first_hour,
        "frac_events_first_day": frac_first_day,
        "max_events_same_block": max_events_same_block,
        "events_per_active_day": events_per_active_day,
        # Group G: Gas Used & Input Size (NO gasPrice!)
        "gas_used_mean": gas_mean,
        "gas_used_median": gas_med,
        "gas_used_std": gas_std,
        "gas_used_max": gas_max,
        "gas_used_failed_mean": gas_fail_mean,
        "input_bytes_mean": inp_mean,
        "input_bytes_max": inp_max,
        # Group H: Internal Calls
        "int_call_share": int_call_cnt / denom_int if n_internal > 0 else 0.0,
        "int_delegatecall_share": int_delegate_cnt / denom_int if n_internal > 0 else 0.0,
        "int_create_share": int_create_cnt / denom_int if n_internal > 0 else 0.0,
        "int_error_ratio": int_err_cnt / denom_int if n_internal > 0 else 0.0,
        "int_value_tx_share": int_val_tx_cnt / denom_int if n_internal > 0 else 0.0,
        "int_per_normal_ratio": n_internal / denom_norm,
    }


# ---------------- RUN EXP-01 STEP 1 ----------------
t_start = time.time()
feat_rows = []
for _, row in work_df.iterrows():
    fdict = extract_behavioral_for_contract(
        WORKABLE_DIR,
        row["class_name"],
        row["address"],
        row.get("creator"),
        row.get("creation_ts"),
    )
    feat_rows.append(fdict)

behav_df = pd.DataFrame(feat_rows)
BEHAV_COLS = list(behav_df.columns)
check_no_forbidden(BEHAV_COLS)

# Audit for NaNs, Infs, and zero-variance columns
n_nan = int(behav_df.isna().sum().sum())
n_inf = int(np.isinf(behav_df.to_numpy(dtype=np.float64)).sum())
zero_var_cols = [c for c in BEHAV_COLS if behav_df[c].nunique(dropna=False) <= 1]

if zero_var_cols:
    print(f"Dropping {len(zero_var_cols)} constant columns: {zero_var_cols}")
    behav_df = behav_df.drop(columns=zero_var_cols)
    BEHAV_COLS = list(behav_df.columns)

# Identify non-negative right-skewed columns for log1p
BEHAV_LOG_COLS = []
for c in BEHAV_COLS:
    vals = behav_df[c].to_numpy(dtype=np.float64)
    if np.min(vals) >= 0 and abs(float(pd.Series(vals).skew())) > 2.0:
        BEHAV_LOG_COLS.append(c)

behav_out = os.path.join(EXP01_CACHE, "tabular_behavioral_AH.csv")
behav_df.to_csv(behav_out, index=False)

elapsed = round(time.time() - t_start, 2)
print(f"Extracted {len(BEHAV_COLS)} clean behavioral features (Groups A-H) for {len(behav_df)} contracts in {elapsed}s")
print(f"  NaNs: {n_nan} | Infs: {n_inf} | Skewed cols flagged for log1p: {len(BEHAV_LOG_COLS)}")
print(f"  Saved to: {behav_out}")

# Preview a few key behavioral signals per class
preview_cols = [
    "n_unique_receivers_int", "eth_out_total_int", "erc20_seller_buyer_ratio",
    "erc20_zero_val_ratio", "burstiness", "int_per_normal_ratio", "gas_used_mean",
]
prev_rows = []
for j, cls in enumerate(LABELS8):
    mask = Y8[:, j] == 1
    r = {"class": cls}
    for c in preview_cols:
        if c in behav_df.columns:
            r[c[:16]] = round(float(behav_df.loc[mask, c].median()), 3)
    prev_rows.append(r)

print("\nMedian Behavioral Signatures by Class (Sanity Check):")
print(pd.DataFrame(prev_rows).to_string(index=False))
print("\nEXP-01 Step 1 OK!")
