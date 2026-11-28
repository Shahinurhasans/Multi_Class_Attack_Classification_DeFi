# ============================================================
# EXP-00 | STEP 3: I/O Helpers, Bytecode Tools & Data Audit
#   - Reusable helpers for reading JSON lists & bytecode
#   - Strips CBOR metadata, disassembles opcodes, detects EIP-1167
#   - Audits all 254 workable contracts & saves workable_audited.csv
# ============================================================

import hashlib
import json
import os
import re
import ijson
import numpy as np
import pandas as pd

STREAM_LIMIT = 32 * 1024 * 1024  # 32 MB threshold for streaming JSON
EIP1167_RE = re.compile(r"363d3d373d3d3d363d73([0-9a-f]{40})5af43d82803e903d91602b57fd5bf3")


# 1. File paths for one contract
def get_contract_paths(root_dir, cls, addr):
    base = os.path.join(root_dir, cls)
    return {
        "normal": os.path.join(base, "transactions", addr + ".json"),
        "internal": os.path.join(base, "internal_transactions", addr + ".json"),
        "failed": os.path.join(base, "failed_transactions", addr + ".json"),
        "erc20": os.path.join(base, "token", "erc-20", addr + ".json"),
        "erc721": os.path.join(base, "token", "erc-721", addr + ".json"),
        "erc1155": os.path.join(base, "token", "erc-1155", addr + ".json"),
        "bytecode": os.path.join(base, "bytecode", addr + ".json"),
        "address": os.path.join(base, "address", addr + ".json"),
        "source": os.path.join(base, "source", addr),
    }


# 2. Safe JSON reader (handles both plain list [...] and {"result": [...]})
def iter_json_records(path):
    if not os.path.exists(path):
        return
    size = os.path.getsize(path)
    if size == 0:
        return

    if size <= STREAM_LIMIT:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                yield item
        elif isinstance(data, dict) and isinstance(data.get("result"), list):
            for item in data["result"]:
                yield item
        return

    # Large file (> 32 MB): stream with ijson
    with open(path, "rb") as f:
        first_byte = f.read(64).lstrip()[:1]
        f.seek(0)
        prefix = "item" if first_byte == b"[" else "result.item"
        for item in ijson.items(f, prefix, use_float=True):
            yield item


# 3. Bytecode loader & helpers
def hex_to_bytes(hex_str):
    if not isinstance(hex_str, str):
        return b""
    s = hex_str.strip()
    if s.startswith("0x") or s.startswith("0X"):
        s = s[2:]
    if len(s) == 0 or len(s) % 2 != 0:
        return b""
    try:
        return bytes.fromhex(s)
    except ValueError:
        return b""


def load_bytecode_info(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    cre = d.get("creation") or {}
    raw_ts = cre.get("timestamp")
    creation_ts = None
    if raw_ts is not None and str(raw_ts).strip() != "":
        try:
            creation_ts = int(float(raw_ts))
        except ValueError:
            creation_ts = None

    return {
        "runtime": hex_to_bytes(d.get("bytecode", "")),
        "implementation": hex_to_bytes(d.get("implementation_bytecode", "")),
        "creation": hex_to_bytes(cre.get("creationBytecode", "")),
        "impl_addr": (d.get("implementation") or "").lower() or None,
        "creator": (cre.get("contractCreator") or "").lower() or None,
        "creation_ts": creation_ts,
        "code_status": d.get("code_status", "unknown"),
    }


def strip_metadata(code_bytes):
    """Remove Solidity/Vyper CBOR metadata trailer. Returns (clean_bytes, meta_len)."""
    if len(code_bytes) > 2:
        meta_len = int.from_bytes(code_bytes[-2:], "big")
        if 0 < meta_len <= len(code_bytes) - 2 and code_bytes[-meta_len - 2] in (0xA1, 0xA2, 0xA3):
            return code_bytes[: -meta_len - 2], meta_len
    return code_bytes, 0


def disassemble_opcodes(code_bytes):
    """Return list of EVM opcode ints (0..255), skipping PUSH1..PUSH32 immediate bytes."""
    ops = []
    i = 0
    n = len(code_bytes)
    while i < n:
        op = code_bytes[i]
        ops.append(op)
        if 0x60 <= op <= 0x7F:
            i += (op - 0x5F) + 1
        else:
            i += 1
    return ops


def detect_eip1167(code_bytes):
    """If code is a 45-byte EIP-1167 minimal proxy, return its 20-byte target address."""
    if not code_bytes:
        return None
    m = EIP1167_RE.fullmatch(code_bytes.hex())
    if m:
        return "0x" + m.group(1)
    return None


def get_effective_code(bc_info):
    """Priority: implementation bytecode -> runtime bytecode -> creation bytecode."""
    if len(bc_info["implementation"]) > 0:
        return bc_info["implementation"], "implementation"
    if len(bc_info["runtime"]) > 0:
        return bc_info["runtime"], "runtime"
    if len(bc_info["creation"]) > 0:
        return bc_info["creation"], "creation"
    return b"", "empty"


def get_code_family_hash(code_bytes):
    """SHA-256 of metadata-stripped, PUSH-collapsed opcodes (for clone grouping)."""
    if not code_bytes:
        return None
    clean, _ = strip_metadata(code_bytes)
    ops = disassemble_opcodes(clean)
    tokens = []
    for op in ops:
        if 0x60 <= op <= 0x7F:
            tokens.append("PUSH")
        else:
            tokens.append(f"{op:02x}")
    return hashlib.sha256(" ".join(tokens).encode()).hexdigest()


# ---------------- RUN STEP 3 AUDIT ----------------
work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_master.csv"), low_memory=False)

file_counts = {
    "bytecode": 0, "normal": 0, "internal": 0, "failed": 0,
    "erc20": 0, "erc721": 0, "erc1155": 0, "source": 0,
}

creators = []
creation_tss = []
creation_years = []
impl_addrs = []
eip1167_targets = []
eff_sources = []
eff_groups = []
uninformative_flags = []
cbor_lens = []
push0_flags = []

failed_checked = 0
failed_all_subset = True

for _, row in work_df.iterrows():
    cls = row["class_name"]
    addr = row["address"]
    paths = get_contract_paths(WORKABLE_DIR, cls, addr)

    for k in ["bytecode", "normal", "internal", "failed", "erc20", "erc721", "erc1155"]:
        if os.path.exists(paths[k]):
            file_counts[k] += 1
    if os.path.isdir(paths["source"]):
        file_counts["source"] += 1

    # Verify failed_transactions is a strict subset of normal transactions (first 20 contracts)
    if failed_checked < 20 and os.path.exists(paths["failed"]) and os.path.exists(paths["normal"]):
        normal_hashes = set()
        for tx in iter_json_records(paths["normal"]):
            h = tx.get("hash")
            if h:
                normal_hashes.add(h.lower())
        for tx in iter_json_records(paths["failed"]):
            h = (tx.get("hash") or "").lower()
            if h and h not in normal_hashes:
                failed_all_subset = False
        failed_checked += 1

    # Load bytecode & extract audit metadata
    bc = load_bytecode_info(paths["bytecode"])
    eff_code, eff_src = get_effective_code(bc)
    clean_code, meta_len = strip_metadata(eff_code)
    ops = disassemble_opcodes(clean_code)
    eip_target = detect_eip1167(bc["runtime"])
    eff_hash = get_code_family_hash(eff_code)

    is_uninformative = int((eip_target is not None and len(bc["implementation"]) == 0) or len(clean_code) < 100)
    has_push0 = int(0x5F in ops)

    c_ts = bc["creation_ts"]
    c_year = int(pd.to_datetime(c_ts, unit="s", utc=True).year) if c_ts is not None else np.nan

    creators.append(bc["creator"])
    creation_tss.append(c_ts)
    creation_years.append(c_year)
    impl_addrs.append(bc["impl_addr"])
    eip1167_targets.append(eip_target)
    eff_sources.append(eff_src)
    eff_groups.append(eff_hash)
    uninformative_flags.append(is_uninformative)
    cbor_lens.append(meta_len)
    push0_flags.append(has_push0)

work_df["creator"] = creators
work_df["creation_ts"] = creation_tss
work_df["creation_year"] = creation_years
work_df["impl_addr"] = impl_addrs
work_df["eip1167_target"] = eip1167_targets
work_df["effective_code_source"] = eff_sources
work_df["effective_code_group"] = eff_groups
work_df["bytecode_uninformative"] = uninformative_flags
work_df["cbor_meta_len"] = cbor_lens       # FORBIDDEN — used ONLY in Step 7 leakage probe
work_df["has_push0_opcode"] = push0_flags  # FORBIDDEN — used ONLY in Step 7 leakage probe

# Save enriched workable table for Steps 4..8
AUDITED_CSV = os.path.join(CACHE_DIR, "workable_audited.csv")
work_df.to_csv(AUDITED_CSV, index=False)

# Find cross-class code groups
grp_cls_counts = work_df.groupby("effective_code_group")["class_name"].nunique()
cross_groups = grp_cls_counts[grp_cls_counts > 1].index.tolist()
cross_df = work_df[work_df["effective_code_group"].isin(cross_groups)][
    ["effective_code_group", "address", "class_name", "labels", "contract_name", "bytecode_size"]
].sort_values("effective_code_group")
cross_df.to_csv(os.path.join(RESULT_DIR, "step03_cross_class_groups.csv"), index=False)

audit_report = {
    "total_contracts": int(len(work_df)),
    "file_counts": file_counts,
    "failed_is_subset_of_normal": failed_all_subset,
    "failed_checked_contracts": failed_checked,
    "destroyed_contracts": int((work_df["code_status"] == "destroyed").sum()),
    "zero_normal_tx": int((work_df["total_tx_count"] == 0).sum()),
    "partial_history_10k": int(work_df["data_is_partial"].astype(bool).sum()),
    "unresolved_eip1167_or_tiny": int(work_df["bytecode_uninformative"].sum()),
    "missing_candidate_year": int(work_df["candidate_year"].isna().sum()),
    "missing_creation_year": int(work_df["creation_year"].isna().sum()),
    "effective_code_source_counts": work_df["effective_code_source"].value_counts().to_dict(),
    "cross_class_code_groups": len(cross_groups),
    "cross_class_contracts": int(len(cross_df)),
}

with open(os.path.join(RESULT_DIR, "step03_audit_report.json"), "w", encoding="utf-8") as f:
    json.dump(audit_report, f, indent=2)

print(f"=== STEP 3 AUDIT SUMMARY ({len(work_df)} workable contracts) ===")
for k, v in audit_report.items():
    print(f"  {k:32}: {v}")

if len(cross_df) > 0:
    print(f"\nCross-class effective_code_groups ({len(cross_groups)} groups, {len(cross_df)} contracts):")
    print(cross_df[["class_name", "labels", "contract_name", "bytecode_size"]].to_string(index=False))

assert file_counts["bytecode"] == len(work_df), "Missing bytecode file!"
assert failed_all_subset, "failed_transactions had a tx not in transactions!"
print("\nStep 3 OK!")
