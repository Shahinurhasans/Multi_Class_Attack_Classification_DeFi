"""Turn the raw JSON into fixed-size arrays.

Absolute time, gas price, tx hashes, addresses and token names never leave this
file: only relative time gaps and behaviour features reach the model. Large files
are streamed, so a 2 GB transaction list does not have to fit in memory.

Usage: python preprocess.py [--raw DIR] [--out DIR] [--workers 3]
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path

import ijson
import numpy as np
import orjson
import pandas as pd

from common import (
    COUNT_FEATURES,
    MAX_EVENTS,
    MAX_OPCODES,
    METHOD_BUCKETS,
    N_EVENT_FEATURES,
    N_LABELS,
    PROCESSED_DIR,
    RATIO_FEATURES,
    RAW_DIR,
    connected_groups,
)

STREAM_ABOVE_BYTES = 32 * 1024 * 1024
HALF = MAX_EVENTS // 2
EVENT_TYPES = {"normal": 1, "internal": 2, "erc20": 3, "erc721": 4, "erc1155": 5}


def to_float(value, default=0.0):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def disassemble(hex_code):
    """Opcode ids shifted by 1 (0 is padding). PUSH immediates are skipped."""
    code = hex_code[2:] if hex_code.startswith("0x") else hex_code
    try:
        raw = bytes.fromhex(code)
    except ValueError:
        return np.zeros(0, dtype=np.uint16), 0
    out, i = [], 0
    while i < len(raw):
        op = raw[i]
        out.append(op + 1)
        i += 1 + (op - 0x5F if 0x60 <= op <= 0x7F else 0)
    return np.array(out, dtype=np.uint16), len(raw)


def iter_records(path):
    if not path.exists():
        return
    if path.stat().st_size <= STREAM_ABOVE_BYTES:
        result = orjson.loads(path.read_bytes()).get("result")
        if isinstance(result, list):
            yield from result
        return
    with open(path, "rb") as f:
        yield from ijson.items(f, "result.item", use_float=True)


def compact(rec, kind, address):
    """Reduce one record to what the model may see, plus the timestamp used for ordering."""
    frm, to = (rec.get("from") or "").lower(), (rec.get("to") or "").lower()
    if kind == "erc721":
        value = 1.0
    elif kind == "erc1155":
        value = to_float(rec.get("tokenValue"))
    elif kind == "erc20":
        value = to_float(rec.get("value")) / 10.0 ** min(to_float(rec.get("tokenDecimal"), 18.0), 77.0)
    else:
        value = to_float(rec.get("value")) / 1e18
    input_data = rec.get("input") or ""
    method = rec.get("methodId") or (input_data[:10] if kind == "normal" else "")
    try:
        method_id = int(method[:10], 16) % METHOD_BUCKETS + 1 if len(method) >= 10 else 0
    except ValueError:
        method_id = 0
    input_bytes = max(len(input_data) - 2, 0) / 2 if input_data.startswith("0x") else 0.0
    return (
        to_float(rec.get("timeStamp")),
        EVENT_TYPES[kind],
        method_id,
        value,
        to_float(rec.get("gasUsed")),
        to_float(rec.get("isError")),
        float(frm == address),
        float(to == address),
        float(to == "" or bool(rec.get("contractAddress")) and kind in ("normal", "internal")),
        input_bytes,
        to if frm == address else frm,
    )


def collect_events(base, address):
    """Each list is ascending in time, so its first and last HALF records cover the merged head and tail."""
    sources = {
        "normal": base / "transactions" / f"{address}.json",
        "internal": base / "internal_transactions" / f"{address}.json",
        "erc20": base / "token" / "erc-20" / f"{address}.json",
        "erc721": base / "token" / "erc-721" / f"{address}.json",
        "erc1155": base / "token" / "erc-1155" / f"{address}.json",
    }
    kept, seen = [], {}
    for kind, path in sources.items():
        head, tail, total = [], deque(maxlen=HALF), 0
        for rec in iter_records(path):
            total += 1
            item = compact(rec, kind, address)
            if len(head) < HALF:
                head.append(item)
            else:
                tail.append(item)
        kept += head + list(tail)
        seen[kind] = total
    kept.sort(key=lambda e: e[0])
    if len(kept) > MAX_EVENTS:
        kept = kept[:HALF] + kept[-HALF:]
    return kept, seen


def encode_events(events):
    types = np.zeros(MAX_EVENTS, dtype=np.int8)
    methods = np.zeros(MAX_EVENTS, dtype=np.int16)
    numeric = np.zeros((MAX_EVENTS, N_EVENT_FEATURES), dtype=np.float32)
    counterparties, prev_ts = set(), None
    for i, e in enumerate(events):
        ts, kind, method, value, gas, err, out, inc, created, input_bytes, other = e
        gap = 0.0 if prev_ts is None else max(ts - prev_ts, 0.0)
        prev_ts = ts
        types[i], methods[i] = kind, method
        numeric[i] = [
            math.log1p(max(value, 0.0)),
            math.log1p(gas),
            err,
            out,
            inc,
            math.log1p(gap),
            float(value == 0.0),
            created,
            math.log1p(input_bytes),
            # Seen-before is the only trace of counterparties that reaches the model.
            float(other in counterparties),
        ]
        counterparties.add(other)
    return types, methods, numeric


def process_one(args):
    address, class_name, raw, cache = args
    target = Path(cache) / f"{address}.npz"
    if target.exists():
        return address, "cached", 0.0
    start = time.time()
    base = Path(raw) / class_name
    with open(base / "bytecode" / f"{address}.json", "rb") as f:
        code = orjson.loads(f.read()).get("bytecode") or ""
    opcodes, code_bytes = disassemble(code)
    hist = np.bincount(opcodes, minlength=258)[1:257].astype(np.float32)
    hist = hist / max(hist.sum(), 1.0)
    trimmed = np.zeros(MAX_OPCODES, dtype=np.uint16)
    trimmed[: min(len(opcodes), MAX_OPCODES)] = opcodes[:MAX_OPCODES]
    events, totals = collect_events(base, address)
    types, methods, numeric = encode_events(events)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        opcodes=trimmed,
        hist=hist,
        types=types,
        methods=methods,
        numeric=numeric,
        code_bytes=code_bytes,
        totals=np.array([totals[kind] for kind in EVENT_TYPES], dtype=np.int64),
    )
    tmp.replace(target)
    return address, "done", time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(args.raw / f"master_dataset_label{i}.csv", encoding="utf-8-sig") for i in range(N_LABELS)]
    meta = pd.concat(frames, ignore_index=True)
    meta["address"] = meta["address"].str.lower()
    assert meta["address"].is_unique, "an address appears twice"

    numeric_ts = pd.to_numeric(meta["creation_timestamp"], errors="coerce")
    from_seconds = pd.to_datetime(numeric_ts, unit="s", errors="coerce", utc=True).dt.year
    from_text = pd.to_datetime(meta["creation_timestamp"], errors="coerce", utc=True).dt.year
    meta["creation_year"] = from_seconds.where(numeric_ts.notna(), from_text)
    meta["group"] = connected_groups(meta)

    jobs = [(r.address, r.class_name, str(args.raw), str(cache)) for r in meta.itertuples()]
    start = time.time()
    with mp.Pool(args.workers) as pool:
        for n, (address, status, seconds) in enumerate(pool.imap_unordered(process_one, jobs), 1):
            if seconds > 20 or n % 25 == 0 or n == len(jobs):
                print(f"[{n}/{len(jobs)}] {time.time() - start:7.0f}s {address} {status} {seconds:.0f}s", flush=True)

    keys = ["opcodes", "hist", "types", "methods", "numeric", "totals"]
    stacks = {k: [] for k in keys}
    for address in meta["address"]:
        with np.load(cache / f"{address}.npz") as item:
            for k in keys:
                stacks[k].append(item[k])
    arrays = {k: np.stack(v) for k, v in stacks.items()}
    np.savez_compressed(args.out / "arrays.npz", **arrays)
    # The *_wei columns hold integers too large for Parquet, and no feature uses them.
    keep = [
        "address", "label", "class_name", "code_group", "creator", "candidate_year", "candidate_evidence",
        "creation_year", "group", "data_is_partial", *COUNT_FEATURES, *RATIO_FEATURES,
    ]
    meta[keep].to_parquet(args.out / "meta.parquet", index=False)

    summary = {
        "contracts": int(len(meta)),
        "groups": int(meta["group"].nunique()),
        "groups_per_class": meta.groupby("class_name")["group"].nunique().to_dict(),
        "groups_spanning_classes": int((meta.groupby("group")["label"].nunique() > 1).sum()),
        "largest_group": int(meta["group"].value_counts().iloc[0]),
        "missing_creation_year": int(meta["creation_year"].isna().sum()),
        "empty_bytecode": int((arrays["opcodes"].sum(axis=1) == 0).sum()),
        "no_events": int(((arrays["types"] > 0).sum(axis=1) == 0).sum()),
        "max_records_in_a_list": dict(zip(EVENT_TYPES, arrays["totals"].max(axis=0).tolist())),
        "max_normal_records_per_class": meta.assign(n=arrays["totals"][:, 0]).groupby("class_name")["n"].max().to_dict(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
