# ============================================================
# EXP-13 | STEP 1: Error Analysis + 32 Targeted Attack-Mechanic Features
#   - Diagnoses exact FP/FN & confusion pairs of EXP-11E (0.8283 F1 / 0.9250 mAP)
#   - Extracts 32 zero-leakage domain features targeting the 3 bottlenecks:
#       * Honeypot sell-trap mechanics (buyers never sold, late revert spike)
#       * Phishing drainer mechanics (fan-in to single sink, multi-token sweep)
#       * Spam token mechanics (batch airdrop, uniform amount, dead-ETH token)
#       * Flash-loan / MEV atomic mechanics (same-tx borrow-repay token loop)
#   - ZERO forbidden fields (NO tokenName/Symbol, NO gasPrice, NO absolute time)
# ============================================================

import json
import os
import time
import numpy as np
import pandas as pd

EXP13_DIR = "/kaggle/working/exp13"
EXP13_CACHE = os.path.join(EXP13_DIR, "cache")
EXP13_RESULTS = os.path.join(EXP13_DIR, "results")
os.makedirs(EXP13_CACHE, exist_ok=True)
os.makedirs(EXP13_RESULTS, exist_ok=True)

WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")
ZERO_ADDR = "0x0000000000000000000000000000000000000000"
SEL_APPROVE = "0x095ea7b3"
SEL_SET_APPROVAL_ALL = "0xa22cb465"

# 1. Error Analysis on EXP-11E (or EXP-04E)
ref_res = res_11e if "res_11e" in globals() else res_04e
Y8_hat_ref = ref_res["oof_Y8_hat"]
err_rows = []
for j, lbl in enumerate(LABELS8):
    yt = Y8[:, j]
    yp = Y8_hat_ref[:, j]
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    err_rows.append({
        "class": lbl, "support": int(yt.sum()), "TP": tp, "FP": fp, "FN": fn,
        "f1": ref_res["pooled"]["per_label"][lbl]["f1"],
        "ap": ref_res["pooled"]["per_label"][lbl]["ap"],
    })
print(f"=== PART A: ERROR ANALYSIS ON {ref_res['exp_name']} ===")
print(pd.DataFrame(err_rows).to_string(index=False))

# Show top FN confusions for the 3 hardest classes
print("\nWhere False Negatives in phishing / honeypot / spam_token went:")
for target_cls in ["phishing", "honeypot", "spam_impersonation_token"]:
    j = LABELS8.index(target_cls)
    fn_idx = np.where((Y8[:, j] == 1) & (Y8_hat_ref[:, j] == 0))[0]
    pred_as = {}
    for i in fn_idx:
        active = [LABELS8[k] for k in range(8) if Y8_hat_ref[i, k] == 1]
        key = "|".join(active) if active else "none"
        pred_as[key] = pred_as.get(key, 0) + 1
    top_conf = sorted(pred_as.items(), key=lambda x: -x[1])[:5]
    print(f"  {target_cls:25s} ({len(fn_idx)} FNs) -> predicted as: {top_conf}")


# 2. Extract 32 Targeted Zero-Leakage Attack-Mechanic Domain Features
def extract_domain_32(workable_dir, cls_name, addr, creator, row_behav, row_static):
    addr = str(addr).strip().lower()
    creator = str(creator).strip().lower() if pd.notna(creator) else ""
    base = os.path.join(workable_dir, cls_name)

    normal_tx = load_tx_list(os.path.join(base, "transactions", addr + ".json"))
    internal_tx = load_tx_list(os.path.join(base, "internal_transactions", addr + ".json"))
    erc20_tx = load_tx_list(os.path.join(base, "token", "erc-20", addr + ".json"))

    # --- Normal TX pass ---
    n_norm = len(normal_tx)
    norm_sorted = sorted(normal_tx, key=lambda t: (safe_int(t.get("timeStamp"), 0), safe_int(t.get("blockNumber"), 0)))
    sender_counts = {}
    failed_senders = set()
    norm_hashes = set()
    set_approval_all_cnt = 0
    first_approve_idx = -1
    fail_flags = []

    for idx, tx in enumerate(norm_sorted):
        f_addr = (tx.get("from") or "").lower()
        is_err = str(tx.get("isError") or "0") == "1"
        txh = (tx.get("hash") or "").lower()
        inp = (tx.get("input") or "0x").lower()

        if txh:
            norm_hashes.add(txh)
        if f_addr and f_addr != addr:
            sender_counts[f_addr] = sender_counts.get(f_addr, 0) + 1
            if is_err:
                failed_senders.add(f_addr)
        fail_flags.append(1 if is_err else 0)
        if len(inp) >= 10:
            mid = inp[:10]
            if mid == SEL_APPROVE and first_approve_idx < 0:
                first_approve_idx = idx
            elif mid == SEL_SET_APPROVAL_ALL:
                set_approval_all_cnt += 1

    # Early vs late revert spike (honeypot trap)
    if n_norm >= 4:
        mid_pt = n_norm // 2
        early_fail = float(np.mean(fail_flags[:mid_pt]))
        late_fail = float(np.mean(fail_flags[mid_pt:]))
        late_minus_early = late_fail - early_fail
    else:
        late_minus_early = 0.0

    if first_approve_idx >= 0 and first_approve_idx + 1 < n_norm:
        fail_after_approve = float(np.mean(fail_flags[first_approve_idx + 1:]))
    else:
        fail_after_approve = 0.0

    n_uniq_s = len(sender_counts)
    dist_fail_sender_ratio = len(failed_senders) / max(n_uniq_s, 1)
    single_tx_senders_ratio = sum(1 for c in sender_counts.values() if c == 1) / max(n_uniq_s, 1)

    # --- Internal TX pass ---
    int_per_tx = {}
    out_recv_wei = {}
    out_total_wei = 0
    out_to_creator_wei = 0
    int_hashes = set()

    for tx in internal_tx:
        f_addr = (tx.get("from") or "").lower()
        t_addr = (tx.get("to") or "").lower()
        val = safe_int(tx.get("value"), 0)
        txh = (tx.get("hash") or "").lower()
        if txh:
            int_hashes.add(txh)
            int_per_tx[txh] = int_per_tx.get(txh, 0) + 1
        if f_addr == addr and val > 0:
            out_total_wei += val
            if t_addr:
                out_recv_wei[t_addr] = out_recv_wei.get(t_addr, 0) + val
                if creator and t_addr == creator:
                    out_to_creator_wei += val

    top1_out_recv_share = (max(out_recv_wei.values()) / out_total_wei) if (out_total_wei > 0 and out_recv_wei) else 0.0
    out_to_creator_share = (out_to_creator_wei / out_total_wei) if out_total_wei > 0 else 0.0
    max_int_per_tx = max(int_per_tx.values()) if int_per_tx else 0

    # --- ERC-20 pass (ZERO tokenName/Symbol!) ---
    buyers = set()
    sellers = set()
    seller_counts = {}
    total_non_mint = 0
    creator_sells = 0

    in_from_set = set()
    out_to_set = set()

    erc20_per_block = {}
    erc20_per_tx = {}
    tokens_per_tx = {}
    tx_in_tokens = {}
    tx_out_tokens = {}
    amount_counts = {}
    total_pos_amt = 0
    erc20_hashes = set()

    for tx in erc20_tx:
        tc = (tx.get("contractAddress") or "").lower()
        f_addr = (tx.get("from") or "").lower()
        t_addr = (tx.get("to") or "").lower()
        raw_v = safe_int(tx.get("value"), 0)
        blk = safe_int(tx.get("blockNumber"), 0)
        txh = (tx.get("hash") or "").lower()

        if blk > 0:
            erc20_per_block[blk] = erc20_per_block.get(blk, 0) + 1
        if txh:
            erc20_hashes.add(txh)
            erc20_per_tx[txh] = erc20_per_tx.get(txh, 0) + 1
            if tc:
                if txh not in tokens_per_tx:
                    tokens_per_tx[txh] = set()
                tokens_per_tx[txh].add(tc)

        if t_addr and t_addr != ZERO_ADDR and t_addr != addr:
            buyers.add(t_addr)
        if f_addr and f_addr != ZERO_ADDR and f_addr != addr:
            sellers.add(f_addr)
            seller_counts[f_addr] = seller_counts.get(f_addr, 0) + 1
            total_non_mint += 1
            if creator and f_addr == creator:
                creator_sells += 1

        if t_addr == addr and f_addr and f_addr != ZERO_ADDR:
            in_from_set.add(f_addr)
            if txh and tc:
                if txh not in tx_in_tokens:
                    tx_in_tokens[txh] = set()
                tx_in_tokens[txh].add(tc)
        if f_addr == addr and t_addr and t_addr != ZERO_ADDR:
            out_to_set.add(t_addr)
            if txh and tc:
                if txh not in tx_out_tokens:
                    tx_out_tokens[txh] = set()
                tx_out_tokens[txh].add(tc)

        if raw_v > 0:
            total_pos_amt += 1
            amount_counts[raw_v] = amount_counts.get(raw_v, 0) + 1

    buyers_never_sold = len(buyers - sellers) / max(len(buyers), 1) if buyers else 0.0
    top1_seller_share = (max(seller_counts.values()) / total_non_mint) if (total_non_mint > 0 and seller_counts) else 0.0
    creator_sell_share = (creator_sells / total_non_mint) if total_non_mint > 0 else 0.0

    fanin_to_sink_ratio = len(in_from_set) / max(len(out_to_set), 1) if in_from_set else 0.0
    max_tokens_per_tx = max((len(s) for s in tokens_per_tx.values()), default=0)
    max_erc20_same_block = max(erc20_per_block.values()) if erc20_per_block else 0
    max_erc20_same_tx = max(erc20_per_tx.values()) if erc20_per_tx else 0
    uniform_amt_ratio = (max(amount_counts.values()) / total_pos_amt) if (total_pos_amt >= 2 and amount_counts) else 0.0

    # Atomic self-repay / arbitrage loop (receives AND sends SAME token in same tx!)
    atomic_repay_txs = 0
    for txh, in_toks in tx_in_tokens.items():
        if txh in tx_out_tokens and len(in_toks & tx_out_tokens[txh]) > 0:
            atomic_repay_txs += 1
    atomic_repay_ratio = atomic_repay_txs / max(len(erc20_hashes), 1) if erc20_hashes else 0.0

    # Multi-stream normal tx overlap
    multi_stream_norm = len(norm_hashes & (erc20_hashes | int_hashes)) / max(len(norm_hashes), 1) if norm_hashes else 0.0

    # Cross-modal derived ratios from already-clean behavioral & static summaries
    eth_in = float(row_behav["eth_in_total"])
    eth_out = float(row_behav["eth_out_total_int"])
    n_int = float(row_behav["n_internal"])
    n_20 = float(row_behav["n_erc20"])
    self_tok_r = float(row_behav["erc20_self_token_ratio"])
    inp_mean = float(row_behav["input_bytes_mean"])
    gas_med = float(row_behav["gas_used_median"])

    clean_bc = float(row_static.get("clean_code_bytes", 0.0))
    caller_r = float(row_static.get("op_caller_ratio", 0.0))
    sload_r = float(row_static.get("op_sload_ratio", 0.0))
    rev_cnt = float(row_static.get("op_revert_cnt", 0.0))
    jumpi_cnt = float(row_static.get("op_jumpi_cnt", 0.0))
    disp_erc20 = float(row_static.get("disp_erc20_core", 0.0))
    call_uni = float(row_static.get("call_uniswap_router", 0.0))

    return {
        # Honeypot sell-trap mechanics
        "hp_buyers_never_sold_ratio": buyers_never_sold,
        "hp_top1_seller_share": top1_seller_share,
        "hp_creator_sell_share": creator_sell_share,
        "hp_late_minus_early_fail": late_minus_early,
        "hp_fail_after_approve": fail_after_approve,
        "hp_dist_failed_senders_ratio": dist_fail_sender_ratio,
        "hp_single_tx_senders_ratio": single_tx_senders_ratio,
        "hp_bc_caller_sload_prod": caller_r * sload_r * 1000.0,
        "hp_bc_revert_per_jumpi": rev_cnt / max(jumpi_cnt, 1.0),
        # Phishing drainer mechanics
        "ph_top1_out_recv_share": top1_out_recv_share,
        "ph_out_to_creator_share": out_to_creator_share,
        "ph_erc20_fanin_to_sink": fanin_to_sink_ratio,
        "ph_max_tokens_per_tx": max_tokens_per_tx,
        "ph_set_approval_all_cnt": set_approval_all_cnt,
        "ph_multi_stream_tx_ratio": multi_stream_norm,
        "ph_input_per_bc_byte": inp_mean / max(clean_bc, 1.0),
        "ph_erc20_not_self_ratio": (1.0 - self_tok_r) if n_20 > 0 else 0.0,
        # Spam token mechanics (NO tokenName/Symbol!)
        "sp_max_erc20_same_block": max_erc20_same_block,
        "sp_max_erc20_same_tx": max_erc20_same_tx,
        "sp_uniform_amount_ratio": uniform_amt_ratio,
        "sp_zero_eth_and_zero_int": int(eth_in == 0.0 and eth_out == 0.0 and n_int == 0.0),
        "sp_mint_to_erc20_ratio": float(row_behav["erc20_mint_count"]) / max(n_20, 1.0) if n_20 > 0 else 0.0,
        "sp_erc20_recv_per_norm_tx": len(buyers) / max(n_norm, 1.0),
        "sp_low_tx_self_token": int(self_tok_r > 0.5 and n_norm <= 15),
        "sp_no_router_erc20": int(disp_erc20 >= 4 and call_uni == 0),
        # Flash-loan & MEV atomic burst mechanics
        "fl_max_int_per_tx": max_int_per_tx,
        "fl_single_tx_burst": int(n_norm <= 5 and max_erc20_same_tx >= 4),
        "fl_mean_erc20_per_norm_tx": n_20 / max(n_norm, 1.0),
        "fl_atomic_repay_ratio": atomic_repay_ratio,
        "fl_atomic_repay_cnt": atomic_repay_txs,
        "fl_gas_per_input_byte": gas_med / max(inp_mean, 1.0),
        "fl_eth_turnover_ratio": min(eth_in, eth_out) / max(eth_in, eth_out, 1e-9) if (eth_in > 0 or eth_out > 0) else 0.0,
    }


# ---------------- RUN EXP-13 STEP 1 ----------------
t0 = time.time()
dom_rows = []
for i, (_, row) in enumerate(work_df.iterrows()):
    dom_rows.append(extract_domain_32(
        WORKABLE_DIR, row["class_name"], row["address"], row.get("creator"),
        behav_df.iloc[i], static_df.iloc[i],
    ))

domain_df = pd.DataFrame(dom_rows)
DOMAIN_COLS = list(domain_df.columns)
check_no_forbidden(DOMAIN_COLS)

zero_dom = [c for c in DOMAIN_COLS if domain_df[c].nunique(dropna=False) <= 1]
if zero_dom:
    print(f"\nDropping constant domain cols: {zero_dom}")
    domain_df = domain_df.drop(columns=zero_dom)
    DOMAIN_COLS = list(domain_df.columns)

DOMAIN_LOG_COLS = [
    c for c in DOMAIN_COLS
    if np.min(domain_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(domain_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]

domain_df.to_csv(os.path.join(EXP13_CACHE, "tabular_domain_32.csv"), index=False)
print(f"\nExtracted {len(DOMAIN_COLS)} clean attack-mechanic domain features in {time.time() - t0:.2f}s (NaNs={int(domain_df.isna().sum().sum())})")

# Preview key new attack signatures per class
key_new = [
    "hp_buyers_never_sold_ratio", "hp_dist_failed_senders_ratio",
    "ph_erc20_not_self_ratio", "ph_multi_stream_tx_ratio",
    "sp_zero_eth_and_zero_int", "sp_no_router_erc20", "fl_atomic_repay_cnt",
]
prev = []
for j, cls in enumerate(LABELS8):
    mask = Y8[:, j] == 1
    r = {"class": cls}
    for c in key_new:
        if c in domain_df.columns:
            r[c[:14]] = round(float(domain_df.loc[mask, c].mean()), 3)
    prev.append(r)

print("\nMean Targeted Attack-Mechanic Signals by Class:")
print(pd.DataFrame(prev).to_string(index=False))
print("\nEXP-13 Step 1 OK!")
