# ============================================================
# EXP-05 | STEP 1: Build GPU-Ready Bytecode & Selector Tensors (t = 0)
#   - Uses effective_code with CBOR metadata stripped (zero compiler leak)
#   - OPCODE_SEQS  : [N, 2048] uint16 (0=PAD, 1..256=opcode+1, 257=MASK)
#                    head 75% (1536) + tail 25% (512) truncation
#   - SEL_HASH_IDS : [N, 128] int32 hashed dispatcher + called PUSH4 selectors
#                    (0=PAD, 1..16383 deterministic MD5 buckets -> zero vocab leak)
#   - Saved to /kaggle/working/exp05/cache/ (reused by EXP-08 HybridNet)
# ============================================================

import hashlib
import os
import time
import numpy as np
import pandas as pd

EXP05_DIR = "/kaggle/working/exp05"
EXP05_CACHE = os.path.join(EXP05_DIR, "cache")
EXP05_RESULTS = os.path.join(EXP05_DIR, "results")
os.makedirs(EXP05_CACHE, exist_ok=True)
os.makedirs(EXP05_RESULTS, exist_ok=True)

WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")

MAX_OP_LEN = 2048
HEAD_OP_LEN = int(MAX_OP_LEN * 0.75)  # 1536
TAIL_OP_LEN = MAX_OP_LEN - HEAD_OP_LEN  # 512
MAX_SEL_LEN = 128
SEL_NUM_BUCKETS = 16384  # 0 = PAD, 1..16383 = hashed selectors


def hash_selector_token(tok, num_buckets=SEL_NUM_BUCKETS):
    digest = hashlib.md5(tok.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return 1 + (val % (num_buckets - 1))


def encode_contract_bytecode_tensors(bc_path):
    clean, _, _ = load_effective_bytecode_clean(bc_path)
    insts = disassemble_with_push(clean)

    # 1. Opcode sequence IDs (1..256), head 75% + tail 25% if longer than MAX_OP_LEN
    raw_ids = [op + 1 for op, _ in insts]
    orig_len = len(raw_ids)
    if orig_len > MAX_OP_LEN:
        raw_ids = raw_ids[:HEAD_OP_LEN] + raw_ids[-TAIL_OP_LEN:]

    op_arr = np.zeros(MAX_OP_LEN, dtype=np.uint16)
    if len(raw_ids) > 0:
        op_arr[:len(raw_ids)] = raw_ids

    # 2. Hashed selector IDs (dispatcher + called PUSH4 constants)
    disp_sels, all_push4 = extract_selectors_from_insts(insts)
    called_only = all_push4 - disp_sels
    sel_toks = sorted(["D_" + s for s in disp_sels]) + sorted(["C_" + s for s in called_only])

    sel_arr = np.zeros(MAX_SEL_LEN, dtype=np.int32)
    sel_ids = [hash_selector_token(t) for t in sel_toks[:MAX_SEL_LEN]]
    if len(sel_ids) > 0:
        sel_arr[:len(sel_ids)] = sel_ids

    return op_arr, len(raw_ids), orig_len > MAX_OP_LEN, sel_arr, len(sel_ids)


# ---------------- RUN EXP-05 STEP 1 ----------------
t0 = time.time()
n = len(work_df)
OPCODE_SEQS = np.zeros((n, MAX_OP_LEN), dtype=np.uint16)
OPCODE_LENS = np.zeros(n, dtype=np.int32)
SEL_HASH_IDS = np.zeros((n, MAX_SEL_LEN), dtype=np.int32)
SEL_LENS = np.zeros(n, dtype=np.int32)
n_truncated = 0

for i, (_, row) in enumerate(work_df.iterrows()):
    bc_path = os.path.join(WORKABLE_DIR, row["class_name"], "bytecode", row["address"] + ".json")
    op_arr, op_len, was_trunc, sel_arr, sel_len = encode_contract_bytecode_tensors(bc_path)
    OPCODE_SEQS[i] = op_arr
    OPCODE_LENS[i] = op_len
    SEL_HASH_IDS[i] = sel_arr
    SEL_LENS[i] = sel_len
    if was_trunc:
        n_truncated += 1

np.save(os.path.join(EXP05_CACHE, "opcode_seqs.npy"), OPCODE_SEQS)
np.save(os.path.join(EXP05_CACHE, "opcode_lens.npy"), OPCODE_LENS)
np.save(os.path.join(EXP05_CACHE, "sel_hash_ids.npy"), SEL_HASH_IDS)
np.save(os.path.join(EXP05_CACHE, "sel_lens.npy"), SEL_LENS)

print(f"Built bytecode tensors in {time.time() - t0:.2f}s:")
print(f"  OPCODE_SEQS  : {OPCODE_SEQS.shape} ({OPCODE_SEQS.dtype}) | truncated: {n_truncated}/{n} ({100*n_truncated/n:.1f}%)")
print(f"  SEL_HASH_IDS : {SEL_HASH_IDS.shape} ({SEL_HASH_IDS.dtype}) | non-empty: {int((SEL_LENS > 0).sum())}/{n}")
print(f"  Empty opcodes: {int((OPCODE_LENS == 0).sum())} | Median opcodes: {int(np.median(OPCODE_LENS))} | Median selectors: {int(np.median(SEL_LENS))}")
print("\nEXP-05 Step 1 OK!")
