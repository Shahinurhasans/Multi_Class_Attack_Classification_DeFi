# ============================================================
# FULL PIPELINE | STEP 2: Parallel Feature & Sequence Extraction
#   - Multi-core ProcessPoolExecutor across all CPU cores (resumable!)
#   - Extracts for every contract (ZERO forbidden fields):
#       1. 78 Behavioral features (Groups A-H from 5 clean streams)
#       2. 32 Targeted Attack-Mechanic Domain features (honeypot/phishing/
#          spam/flash-loan physics)
#       3. 22 High-Signal Static Bytecode & Selector features
#       4. Opcode 1-3-gram & Selector token strings (for per-fold TF-IDF)
#       5. Bytecode opcode sequence tensor [N, MAX_OP_LEN] uint16
#       6. 5-Stream Chronological Event Sequence tensors [N, MAX_EVENTS]
#       7. Clone-grouping metadata (effective_code_group, creator, impl)
# ============================================================

import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ZERO_ADDR = "0x0000000000000000000000000000000000000000"
SEL_APPROVE = "0x095ea7b3"
SEL_TRANSFER = "0xa9059cbb"
SEL_TRANSFER_FROM = "0x23b872dd"
SEL_SET_APPROVAL_ALL = "0xa22cb465"
SEL_PERMIT_SET = {"0xd505accf", "0x8fcbaf0c", "0x2b67b570", "0x30f28b7a"}
SEL_MULTICALL_SET = {"0xac9650d8", "0x5ae401dc", "0x1f0464d1", "0x252dba42"}
TRIVIAL_PUSH4 = {"0x00000000", "0xffffffff", "0x00000001"}
BLOCK_END_OPS = {0x00, 0x56, 0x57, 0xF3, 0xFD, 0xFE, 0xFF}

METHOD_BUCKETS = 1024
N_EVENT_NUM = 12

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


def _load_tx_list(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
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
    if os.path.exists(bc_path):
        with open(bc_path, "r", encoding="utf-8") as f:
            bc = json.load(f)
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
        # Strip Solidity CBOR metadata trailer
        clean_code = eff
        if len(eff) >= 4:
            mlen = int.from_bytes(eff[-2:], "big")
            if 10 <= mlen <= 120 and len(eff) > mlen + 2 and eff[-(mlen + 2)] in (0xA1, 0xA2, 0xA3):
                clean_code = eff[:-(mlen + 2)]

    # Disassemble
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

    # Selectors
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

    # Opcode sequence tensor (head 75% + tail 25%)
    raw_op_ids = [op + 1 for op, _ in insts]
    if len(raw_op_ids) > max_op_len:
        h_op = int(max_op_len * 0.75)
        raw_op_ids = raw_op_ids[:h_op] + raw_op_ids[-(max_op_len - h_op):]
    op_seq_arr = np.zeros(max_op_len, dtype=np.uint16)
    if raw_op_ids:
        op_seq_arr[:len(raw_op_ids)] = raw_op_ids

    op_ent = -sum((float(c) / denom_op) * math.log2(float(c) / denom_op) for c in op_counts if c > 0)

    # ---------------- 2. FIVE CLEAN TRANSACTION / TOKEN STREAMS ----------------
    normal_tx = _load_tx_list(os.path.join(base, "transactions", addr + ".json"))
    internal_tx = _load_tx_list(os.path.join(base, "internal_transactions", addr + ".json"))
    erc20_tx = _load_tx_list(os.path.join(base, "token", "erc-20", addr + ".json"))
    erc721_tx = _load_tx_list(os.path.join(base, "token", "erc-721", addr + ".json"))
    erc1155_tx = _load_tx_list(os.path.join(base, "token", "erc-1155", addr + ".json"))

    n_normal, n_internal = len(normal_tx), len(internal_tx)
    n_erc20, n_erc721, n_erc1155 = len(erc20_tx), len(erc721_tx), len(erc1155_tx)
    n_total = n_normal + n_internal + n_erc20 + n_erc721 + n_erc1155
    denom_tot, denom_norm, denom_int, denom_20 = max(n_total, 1), max(n_normal, 1), max(n_internal, 1), max(n_erc20, 1)

    # Normal tx pass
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

    # Internal tx pass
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

    # ERC-20 pass (NO tokenName/Symbol!)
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


# ---------------- RUN STEP 2 (PARALLEL EXTRACTION) ----------------
FEAT_CSV = os.path.join(CACHE_DIR, "features_132.csv")
CORPUS_CSV = os.path.join(CACHE_DIR, "static_corpus.csv")
META_CSV = os.path.join(CACHE_DIR, "meta_audited.csv")

if os.path.exists(FEAT_CSV) and os.path.exists(os.path.join(CACHE_DIR, "event_num.npy")):
    print("Loading cached Step 2 features & tensors from:", CACHE_DIR)
    feat_df = pd.read_csv(FEAT_CSV)
    corpus_df = pd.read_csv(CORPUS_CSV)
    meta_df = pd.read_csv(META_CSV, low_memory=False)
    OPCODE_SEQS = np.load(os.path.join(CACHE_DIR, "opcode_seqs.npy"))
    EVENT_STREAM = np.load(os.path.join(CACHE_DIR, "event_stream.npy"))
    EVENT_METHOD = np.load(os.path.join(CACHE_DIR, "event_method.npy"))
    EVENT_NUM = np.load(os.path.join(CACHE_DIR, "event_num.npy"))
else:
    t0 = time.time()
    meta_df = pd.read_csv(LABELS_CSV, low_memory=False)
    n = len(meta_df)
    tasks = [(DATA_DIR, row["class_name"], row["address"], MAX_OP_LEN, MAX_EVENTS) for _, row in meta_df.iterrows()]

    feat_rows, meta_rows, op_corp, sel_corp = [], [], [], []
    OPCODE_SEQS = np.zeros((n, MAX_OP_LEN), dtype=np.uint16)
    EVENT_STREAM = np.zeros((n, MAX_EVENTS), dtype=np.uint8)
    EVENT_METHOD = np.zeros((n, MAX_EVENTS), dtype=np.uint16)
    EVENT_NUM = np.zeros((n, MAX_EVENTS, N_EVENT_NUM), dtype=np.float32)

    print(f"Extracting 132 features + bytecode/event tensors for {n:,} contracts using {N_WORKERS} CPU workers...")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for idx, res in enumerate(ex.map(process_single_contract, tasks, chunksize=max(1, min(64, n // (N_WORKERS * 4) + 1)))):
            fdict, mdict, op_s, sel_s, op_arr, es, em, en = res
            feat_rows.append(fdict)
            meta_rows.append(mdict)
            op_corp.append(op_s)
            sel_corp.append(sel_s)
            OPCODE_SEQS[idx] = op_arr
            EVENT_STREAM[idx] = es
            EVENT_METHOD[idx] = em
            EVENT_NUM[idx] = en
            if (idx + 1) % 2500 == 0 or (idx + 1) == n:
                print(f"  Processed {idx + 1:,}/{n:,} ({time.time() - t0:.1f}s)")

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

# Drop constant columns if any & identify log1p columns
ALL_FEAT_COLS = [c for c in feat_df.columns if feat_df[c].nunique(dropna=False) > 1]
feat_df = feat_df[ALL_FEAT_COLS].copy()
check_no_forbidden(ALL_FEAT_COLS)
LOG1P_COLS = [
    c for c in ALL_FEAT_COLS
    if np.min(feat_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(feat_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]

# Also define the 110 behavioral+domain subset (proven strongest in EXP-13F!)
STATIC22_SET = {
    "clean_code_bytes", "n_opcodes", "n_unique_opcodes", "opcode_entropy", "push_ratio",
    "log_ratio", "arith_ratio", "mean_block_len", "branch_density", "sstore_sload_ratio",
    "n_disp_selectors", "n_called_only_selectors", "op_delegatecall_cnt", "op_staticcall_cnt",
    "op_sload_cnt", "op_sstore_cnt", "op_revert_cnt", "disp_erc20_core",
    "disp_pausable_blacklist", "disp_fee_tax_limits", "call_uniswap_router", "call_flash_callbacks",
}
BD_110_COLS = [c for c in ALL_FEAT_COLS if c not in STATIC22_SET]

print(f"Ready: {len(ALL_FEAT_COLS)} total verified features ({len(BD_110_COLS)} behav+domain, {len(ALL_FEAT_COLS)-len(BD_110_COLS)} static) | NaNs={int(feat_df.isna().sum().sum())}")
print("Full Pipeline Step 2 OK!")
