# ============================================================
# EXP-06 | STEP 1: Build Chronological 5-Stream Event Sequences
#   - Merges normal, internal, erc-20, erc-721, erc-1155 (NEVER failed)
#   - Sorts chronologically; keeps head 75% (192) + tail 25% (64) = 256
#   - ZERO forbidden signals: NO absolute timestamps, NO gasPrice,
#     NO raw addresses, NO tokenName/Symbol
#   - Saves tensors to /kaggle/working/exp06/cache/ (reused by EXP-08)
# ============================================================

import hashlib
import json
import math
import os
import time
import numpy as np
import pandas as pd

EXP06_DIR = "/kaggle/working/exp06"
EXP06_CACHE = os.path.join(EXP06_DIR, "cache")
EXP06_RESULTS = os.path.join(EXP06_DIR, "results")
os.makedirs(EXP06_CACHE, exist_ok=True)
os.makedirs(EXP06_RESULTS, exist_ok=True)

WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")

MAX_EVENTS = 256
HEAD_EVENTS = int(MAX_EVENTS * 0.75)  # 192
TAIL_EVENTS = MAX_EVENTS - HEAD_EVENTS  # 64
METHOD_BUCKETS = 1024  # 0 = PAD/none, 1..1023 = hashed 4-byte selectors
N_EVENT_NUM = 12


def hash_method_id(mid, num_buckets=METHOD_BUCKETS):
    if not mid or len(mid) < 10:
        return 0
    digest = hashlib.md5(mid[:10].lower().encode("utf-8")).digest()
    return 1 + (int.from_bytes(digest[:4], "big") % (num_buckets - 1))


def build_event_sequence_for_contract(workable_dir, cls_name, addr, creator):
    addr = str(addr).strip().lower()
    creator = str(creator).strip().lower() if pd.notna(creator) else ""
    base = os.path.join(workable_dir, cls_name)

    streams_spec = [
        (1, os.path.join(base, "transactions", addr + ".json")),
        (2, os.path.join(base, "internal_transactions", addr + ".json")),
        (3, os.path.join(base, "token", "erc-20", addr + ".json")),
        (4, os.path.join(base, "token", "erc-721", addr + ".json")),
        (5, os.path.join(base, "token", "erc-1155", addr + ".json")),
    ]

    raw_events = []
    for s_id, path in streams_spec:
        recs = load_tx_list(path)
        for tx in recs:
            ts = safe_int(tx.get("timeStamp"), 0)
            blk = safe_int(tx.get("blockNumber"), 0)
            f_addr = (tx.get("from") or "").lower()
            t_addr = (tx.get("to") or "").lower()
            is_err = 1.0 if str(tx.get("isError") or "0") == "1" else 0.0
            g_used = safe_int(tx.get("gasUsed"), 0)

            if s_id in (1, 2):
                raw_v = safe_int(tx.get("value"), 0)
                val_norm = raw_v / 1e18
                is_zero = 1.0 if raw_v == 0 else 0.0
            elif s_id == 3:
                raw_v = safe_int(tx.get("value"), 0)
                dec = safe_int(tx.get("tokenDecimal"), 18)
                if dec < 0 or dec > 36:
                    dec = 18
                val_norm = raw_v / (10.0 ** dec)
                is_zero = 1.0 if raw_v == 0 else 0.0
            else:
                val_norm = 1.0
                is_zero = 0.0

            inp = tx.get("input") or "0x"
            inp_bytes = max(0, (len(inp) - 2) // 2) if (s_id == 1 and inp.startswith("0x")) else 0
            m_bucket = hash_method_id(inp) if s_id == 1 else 0

            dir_in = 1.0 if t_addr == addr else 0.0
            dir_out = 1.0 if f_addr == addr else 0.0
            cp = f_addr if dir_in == 1.0 else (t_addr if dir_out == 1.0 else f_addr)
            cp_is_creator = 1.0 if (creator and cp == creator) else 0.0

            raw_events.append((ts, blk, s_id, m_bucket, val_norm, is_zero, g_used, is_err, dir_in, dir_out, inp_bytes, cp, cp_is_creator))

    # Chronological sort
    raw_events.sort(key=lambda e: (e[0], e[1], e[2]))
    orig_n = len(raw_events)
    if orig_n > MAX_EVENTS:
        raw_events = raw_events[:HEAD_EVENTS] + raw_events[-TAIL_EVENTS:]

    ev_stream = np.zeros(MAX_EVENTS, dtype=np.uint8)
    ev_method = np.zeros(MAX_EVENTS, dtype=np.uint16)
    ev_num = np.zeros((MAX_EVENTS, N_EVENT_NUM), dtype=np.float32)

    if len(raw_events) == 0:
        return ev_stream, ev_method, ev_num, 0, False

    t0 = raw_events[0][0]
    prev_ts = t0
    prev_blk = -1
    seen_cp = set()

    for idx, ev in enumerate(raw_events):
        ts, blk, s_id, m_bucket, val_norm, is_zero, g_used, is_err, dir_in, dir_out, inp_bytes, cp, cp_is_creator = ev
        t_rel = max(0, ts - t0)
        gap = max(0, ts - prev_ts)
        same_blk = 1.0 if (blk > 0 and blk == prev_blk) else 0.0
        seen_before = 1.0 if (cp and cp in seen_cp) else 0.0
        if cp:
            seen_cp.add(cp)

        ev_stream[idx] = s_id
        ev_method[idx] = m_bucket
        ev_num[idx, 0] = math.log1p(t_rel)
        ev_num[idx, 1] = math.log1p(gap)
        ev_num[idx, 2] = math.log1p(min(max(val_norm, 0.0), 1e12))
        ev_num[idx, 3] = is_zero
        ev_num[idx, 4] = math.log1p(max(g_used, 0))
        ev_num[idx, 5] = is_err
        ev_num[idx, 6] = dir_in
        ev_num[idx, 7] = dir_out
        ev_num[idx, 8] = math.log1p(max(inp_bytes, 0))
        ev_num[idx, 9] = same_blk
        ev_num[idx, 10] = cp_is_creator
        ev_num[idx, 11] = seen_before

        prev_ts = ts
        prev_blk = blk

    return ev_stream, ev_method, ev_num, len(raw_events), orig_n > MAX_EVENTS


# ---------------- RUN EXP-06 STEP 1 ----------------
t0 = time.time()
n = len(work_df)
EVENT_STREAM = np.zeros((n, MAX_EVENTS), dtype=np.uint8)
EVENT_METHOD = np.zeros((n, MAX_EVENTS), dtype=np.uint16)
EVENT_NUM = np.zeros((n, MAX_EVENTS, N_EVENT_NUM), dtype=np.float32)
EVENT_LEN = np.zeros(n, dtype=np.int32)
n_ev_trunc = 0

for i, (_, row) in enumerate(work_df.iterrows()):
    es, em, en, el, trunc = build_event_sequence_for_contract(
        WORKABLE_DIR, row["class_name"], row["address"], row.get("creator")
    )
    EVENT_STREAM[i] = es
    EVENT_METHOD[i] = em
    EVENT_NUM[i] = en
    EVENT_LEN[i] = el
    if trunc:
        n_ev_trunc += 1

assert np.isfinite(EVENT_NUM).all(), "Non-finite value in EVENT_NUM!"

np.save(os.path.join(EXP06_CACHE, "event_stream.npy"), EVENT_STREAM)
np.save(os.path.join(EXP06_CACHE, "event_method.npy"), EVENT_METHOD)
np.save(os.path.join(EXP06_CACHE, "event_num.npy"), EVENT_NUM)
np.save(os.path.join(EXP06_CACHE, "event_len.npy"), EVENT_LEN)

print(f"Built 5-stream chronological event tensors in {time.time() - t0:.2f}s:")
print(f"  EVENT_STREAM : {EVENT_STREAM.shape} | EVENT_METHOD : {EVENT_METHOD.shape} | EVENT_NUM : {EVENT_NUM.shape}")
print(f"  Truncated    : {n_ev_trunc}/{n} ({100*n_ev_trunc/n:.1f}%) | Zero-event contracts: {int((EVENT_LEN == 0).sum())} | Median len: {int(np.median(EVENT_LEN))}")
print("\nEXP-06 Step 1 OK!")
