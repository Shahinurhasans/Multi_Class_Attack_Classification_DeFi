# ============================================================
# EXP-02 | STEP 1: Extract Leakage-Free Static Bytecode Features (t = 0)
#   - Uses effective_code (implementation > runtime > creation)
#   - ALWAYS strips Solidity CBOR metadata trailer first (zero compiler leak)
#   - Extracts:
#       1. Dense static & control-flow stats + curated selector group counts
#       2. 256-dim normalized opcode histogram (opcode_hist.npy)
#       3. Opcode sequence & selector token strings for PER-FOLD TF-IDF
#   - Zero transactions used -> pure deployment-time (t = 0) features
# ============================================================

import json
import math
import os
import time
import numpy as np
import pandas as pd

# Setup EXP-02 folders (reusing frozen workable dataset & splits from EXP-00)
EXP02_DIR = "/kaggle/working/exp02"
EXP02_CACHE = os.path.join(EXP02_DIR, "cache")
EXP02_RESULTS = os.path.join(EXP02_DIR, "results")
os.makedirs(EXP02_CACHE, exist_ok=True)
os.makedirs(EXP02_RESULTS, exist_ok=True)

WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")

# Reload frozen EXP-00 tables/splits if needed
if "work_df" not in globals() or "GROUPED_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)


# 1. Bytecode loader & CBOR metadata stripper (standalone-safe)
def _hex_to_bytes_s2(h):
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


def load_effective_bytecode_clean(bc_path):
    with open(bc_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    runtime = _hex_to_bytes_s2(data.get("bytecode", ""))
    impl = _hex_to_bytes_s2(data.get("implementation_bytecode", ""))
    creation_obj = data.get("creation") or {}
    creation = _hex_to_bytes_s2(creation_obj.get("creationBytecode", ""))

    # EIP-1167 minimal proxy pattern check directly on runtime bytes
    is_eip1167 = int(runtime.startswith(bytes.fromhex("363d3d373d3d3d363d73")) and len(runtime) >= 45)

    if len(impl) > 0:
        eff, src = impl, "implementation"
    elif len(runtime) > 0:
        eff, src = runtime, "runtime"
    elif len(creation) > 0:
        eff, src = creation, "creation"
    else:
        eff, src = b"", "empty"

    # Strip CBOR metadata trailer (prevents compiler/era leakage)
    clean = eff
    if len(eff) >= 4:
        meta_len = int.from_bytes(eff[-2:], "big")
        if 10 <= meta_len <= 120 and len(eff) > meta_len + 2:
            if eff[-(meta_len + 2)] in (0xA1, 0xA2, 0xA3):
                clean = eff[:-(meta_len + 2)]

    return clean, src, is_eip1167


# 2. Disassemble into (opcode, push_bytes) pairs
def disassemble_with_push(code_bytes):
    insts = []
    i = 0
    n = len(code_bytes)
    while i < n:
        op = code_bytes[i]
        if 0x60 <= op <= 0x7F:
            push_len = op - 0x5F
            pdata = code_bytes[i + 1 : i + 1 + push_len]
            insts.append((op, pdata))
            i += 1 + push_len
        else:
            insts.append((op, b""))
            i += 1
    return insts


# 3. Extract dispatcher selectors & called PUSH4 constants
TRIVIAL_PUSH4 = {"0x00000000", "0xffffffff", "0x00000001"}

def extract_selectors_from_insts(insts):
    disp_sels = set()
    all_push4 = set()
    n = len(insts)
    for i, (op, pdata) in enumerate(insts):
        if op == 0x63 and len(pdata) == 4:  # PUSH4
            sel = "0x" + pdata.hex()
            if sel in TRIVIAL_PUSH4:
                continue
            all_push4.add(sel)
            # Dispatcher pattern: PUSH4 followed within 3 opcodes by EQ (0x14)
            end = min(n, i + 4)
            for k in range(i + 1, end):
                if insts[k][0] == 0x14:
                    disp_sels.add(sel)
                    break
    return disp_sels, all_push4


# 4. Curated DeFi & attack 4-byte function selector groups
SELECTOR_GROUPS = {
    "erc20_core": {"0xa9059cbb", "0x23b872dd", "0x095ea7b3", "0x70a08231", "0x18160ddd", "0xdd62ed3e"},
    "erc20_meta": {"0x06fdde03", "0x95d89b41", "0x313ce567"},
    "erc721_1155": {"0x42842e0e", "0xa22cb465", "0xe985e9c5", "0xf242432a", "0x01ffc9a7"},
    "ownable": {"0x8da5cb5b", "0x715018a6", "0xf2fde38b"},
    "pausable_blacklist": {"0x8456cb59", "0x3f4ba83a", "0x5c975abb", "0x44337ea1", "0xf9f92be4", "0xfe575a87", "0x0ecb93c0", "0xe47d6060", "0x404e5129"},
    "mint_burn": {"0x40c10f19", "0xa0712d68", "0x42966c68", "0x79cc6790", "0x9dc29fac"},
    "uniswap_router": {"0x791ac947", "0x18cbafe5", "0x7ff36ab5", "0x38ed1739", "0xf305d719", "0xe8e33700", "0xc9c65396", "0x022c0d9f", "0x0902f1ac"},
    "flash_callbacks": {"0x10d1e85c", "0xfa461e33", "0x920f5c84", "0x1b11d0ff", "0xf04f2707", "0x23e30c8b", "0x8b418713", "0x5cffe9de", "0xab9c4b5d"},
    "permit": {"0xd505accf", "0x8fcbaf0c", "0x2b67b570", "0x30f28b7a"},
    "multicall": {"0xac9650d8", "0x5ae401dc", "0x1f0464d1", "0x252dba42"},
    "withdraw_sweep": {"0x3ccfd60b", "0x2e1a7d4d", "0x853828b6", "0x51cff8d9", "0x5fd8c710"},
    "fee_tax_limits": {"0x69fe0e2d", "0x751039fc", "0x8f9a55c0", "0x7d1db4a5", "0xc9567bf9", "0x8a8c523c", "0x0faee56f"},
    "claim_bait": {"0x4e71d92d", "0x379607f5", "0x2e7ba6ef", "0x506704e4", "0x1249c58b"},
}

SPECIAL_OPS = {
    "op_sha3": 0x20,
    "op_balance": 0x31,
    "op_origin": 0x32,
    "op_caller": 0x33,
    "op_callvalue": 0x34,
    "op_calldataload": 0x35,
    "op_extcodesize": 0x3B,
    "op_extcodehash": 0x3F,
    "op_timestamp": 0x42,
    "op_number": 0x43,
    "op_selfbalance": 0x47,
    "op_sload": 0x54,
    "op_sstore": 0x55,
    "op_jump": 0x56,
    "op_jumpi": 0x57,
    "op_gas": 0x5A,
    "op_jumpdest": 0x5B,
    "op_create": 0xF0,
    "op_call": 0xF1,
    "op_callcode": 0xF2,
    "op_delegatecall": 0xF4,
    "op_create2": 0xF5,
    "op_staticcall": 0xFA,
    "op_revert": 0xFD,
    "op_invalid": 0xFE,
    "op_selfdestruct": 0xFF,
}

BLOCK_END_OPS = {0x00, 0x56, 0x57, 0xF3, 0xFD, 0xFE, 0xFF}


def extract_static_for_contract(bc_path):
    clean, src, is_eip1167 = load_effective_bytecode_clean(bc_path)
    insts = disassemble_with_push(clean)
    n_ops = len(insts)
    denom = max(n_ops, 1)

    # 256-dim opcode counts (normalized histogram)
    counts = np.zeros(256, dtype=np.float32)
    op_tokens = []
    block_lens = []
    cur_blk = 0

    for op, _ in insts:
        counts[op] += 1.0
        # Collapse PUSH1..PUSH32 to P for n-gram TF-IDF (zero constant leakage)
        if 0x60 <= op <= 0x7F:
            op_tokens.append("P")
        else:
            op_tokens.append(f"{op:02x}")

        cur_blk += 1
        if op in BLOCK_END_OPS:
            block_lens.append(cur_blk)
            cur_blk = 0
        elif op == 0x5B and cur_blk > 1:
            block_lens.append(cur_blk - 1)
            cur_blk = 1
    if cur_blk > 0:
        block_lens.append(cur_blk)

    hist = counts / float(denom)

    # Opcode entropy
    ent = 0.0
    for c in counts:
        if c > 0:
            p = float(c) / denom
            ent -= p * math.log2(p)

    # Group ratios
    push_cnt = float(counts[0x60:0x80].sum())
    dup_cnt = float(counts[0x80:0x90].sum())
    swap_cnt = float(counts[0x90:0xA0].sum())
    log_cnt = float(counts[0xA0:0xA5].sum())
    arith_cnt = float(counts[0x01:0x0C].sum())

    disp_sels, all_push4 = extract_selectors_from_insts(insts)
    called_only = all_push4 - disp_sels

    # Selector token string for per-fold TF-IDF
    sel_tokens = sorted(["D_" + s for s in disp_sels]) + sorted(["C_" + s for s in called_only])

    feat = {
        "clean_code_bytes": len(clean),
        "n_opcodes": n_ops,
        "n_unique_opcodes": int((counts > 0).sum()),
        "opcode_entropy": ent,
        "push_ratio": push_cnt / denom,
        "dup_ratio": dup_cnt / denom,
        "swap_ratio": swap_cnt / denom,
        "log_ratio": log_cnt / denom,
        "arith_ratio": arith_cnt / denom,
        "n_basic_blocks": len(block_lens),
        "mean_block_len": float(np.mean(block_lens)) if block_lens else 0.0,
        "max_block_len": float(np.max(block_lens)) if block_lens else 0.0,
        "branch_density": float(counts[0x57]) / max(len(block_lens), 1),
        "sstore_sload_ratio": float(counts[0x55]) / max(float(counts[0x54]), 1.0),
        "code_is_empty": int(len(clean) == 0),
        "code_from_impl": int(src == "implementation"),
        "code_from_creation": int(src == "creation"),
        "is_eip1167_bytecode": is_eip1167,
        "has_delegatecall_op": int(counts[0xF4] > 0),
        "has_selfdestruct_op": int(counts[0xFF] > 0),
        "has_create2_op": int(counts[0xF5] > 0),
        "has_tx_origin_op": int(counts[0x32] > 0),
        "n_disp_selectors": len(disp_sels),
        "n_push4_constants": len(all_push4),
        "n_called_only_selectors": len(called_only),
    }

    for name, code_id in SPECIAL_OPS.items():
        feat[name + "_cnt"] = float(counts[code_id])
        feat[name + "_ratio"] = float(counts[code_id]) / denom

    for gname, gset in SELECTOR_GROUPS.items():
        feat["disp_" + gname] = len(disp_sels & gset)
        feat["call_" + gname] = len(all_push4 & gset)

    return feat, hist, " ".join(op_tokens), " ".join(sel_tokens)


# ---------------- RUN EXP-02 STEP 1 ----------------
t0 = time.time()
static_rows = []
hist_list = []
op_corpus = []
sel_corpus = []

for _, row in work_df.iterrows():
    bc_path = os.path.join(WORKABLE_DIR, row["class_name"], "bytecode", row["address"] + ".json")
    fdict, hist, op_str, sel_str = extract_static_for_contract(bc_path)
    static_rows.append(fdict)
    hist_list.append(hist)
    op_corpus.append(op_str)
    sel_corpus.append(sel_str)

static_df = pd.DataFrame(static_rows)
STATIC_COLS = list(static_df.columns)
check_no_forbidden(STATIC_COLS)

# Drop any zero-variance columns
zero_var_static = [c for c in STATIC_COLS if static_df[c].nunique(dropna=False) <= 1]
if zero_var_static:
    print(f"Dropping {len(zero_var_static)} constant static columns: {zero_var_static}")
    static_df = static_df.drop(columns=zero_var_static)
    STATIC_COLS = list(static_df.columns)

STATIC_LOG_COLS = [
    c for c in STATIC_COLS
    if np.min(static_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(static_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]

OPCODE_HIST = np.vstack(hist_list).astype(np.float32)
corpus_df = pd.DataFrame({
    "address": work_df["address"].values,
    "op_seq": op_corpus,
    "sel_seq": sel_corpus,
})

static_df.to_csv(os.path.join(EXP02_CACHE, "tabular_static_I.csv"), index=False)
np.save(os.path.join(EXP02_CACHE, "opcode_hist.npy"), OPCODE_HIST)
corpus_df.to_csv(os.path.join(EXP02_CACHE, "static_corpus.csv"), index=False)

elapsed = round(time.time() - t0, 2)
print(f"Extracted {len(STATIC_COLS)} dense static features + {OPCODE_HIST.shape} opcode hist + n-gram/selector corpus in {elapsed}s")
print(f"  NaNs: {int(static_df.isna().sum().sum())} | Skewed cols for log1p: {len(STATIC_LOG_COLS)}")

# Quick per-class static sanity preview
prev_cols = [
    "n_disp_selectors", "n_called_only_selectors", "disp_erc20_core",
    "call_uniswap_router", "call_flash_callbacks", "disp_fee_tax_limits", "op_delegatecall_cnt",
]
prev_rows = []
for j, cls in enumerate(LABELS8):
    mask = Y8[:, j] == 1
    r = {"class": cls}
    for c in prev_cols:
        if c in static_df.columns:
            r[c[:14]] = round(float(static_df.loc[mask, c].mean()), 2)
    prev_rows.append(r)

print("\nMean Static Bytecode & Selector Signatures by Class (t = 0, Zero Transactions!):")
print(pd.DataFrame(prev_rows).to_string(index=False))
print("\nEXP-02 Step 1 OK!")
