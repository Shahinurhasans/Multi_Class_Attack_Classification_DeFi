import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

# ---------------- CONFIG ----------------
API_KEY = ""            # paste key here OR store as Colab Secret 'ETHERSCAN_API_KEY'
API_URL = "https://api.etherscan.io/v2/api"
CHAIN_ID = 1

TX_LIMIT = 10000        # max records per type (normal, internal, token)
PAGE_SIZE = 1000        # Etherscan free plan limit per call
SLEEP_SEC = 0.25        # delay between API calls (~4 calls/sec)
REQUIRE_SOURCE = False  # keep False: most attack contracts are unverified

# Full uncapped collection across all 8 classes (exploit_contract dropped)
TARGET_LABELS = [0, 1, 2, 3, 4, 5, 6, 7]  # change to e.g. [0] to run one class at a time

CLASS_MAP = {
    0: "benign",
    1: "phishing",
    2: "honeypot",
    3: "rug_pull",
    4: "address_poisoning",
    5: "malicious_mev",
    6: "flash_loan_attack",
    7: "spam_impersonation_token",
}

ATTACK_LABELS = [
    "phishing",
    "honeypot",
    "rug_pull",
    "address_poisoning",
    "malicious_mev",
    "flash_loan_attack",
    "spam_impersonation_token",
]

ATTACKER_CLASSES = {"malicious_mev", "flash_loan_attack"}
INFRA_NAMES = {"UniswapV2Pair", "UniswapV3Pool", "PancakePair", "DefaultCallbackHandler"}

EIP1167_RE = re.compile(r"363d3d373d3d3d363d73([0-9a-f]{40})5af43d82803e903d91602b57fd5bf3")
EIP1967_SLOT = "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc"

# ---------------- COLAB + GOOGLE DRIVE SETUP ----------------
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

    # Optionally load API key from Colab Secrets if API_KEY is left blank
    if not API_KEY:
        try:
            from google.colab import userdata
            API_KEY = userdata.get("ETHERSCAN_API_KEY") or ""
        except Exception:
            pass

    DRIVE_PROJECT_DIR = "/content/drive/MyDrive/DEFI_DATASET"
    os.makedirs(DRIVE_PROJECT_DIR, exist_ok=True)
    OUT_DIR = os.path.join(DRIVE_PROJECT_DIR, "dataset_full")

    # Auto-locate etherscan_candidates.csv on Google Drive or Colab /content
    CANDIDATES_FILE = None
    for cand_path in [
        os.path.join(DRIVE_PROJECT_DIR, "etherscan_candidates.csv"),
        "/content/drive/MyDrive/etherscan_candidates.csv",
        "/content/etherscan_candidates.csv",
    ]:
        if os.path.exists(cand_path):
            CANDIDATES_FILE = cand_path
            break
    if CANDIDATES_FILE is None:
        raise FileNotFoundError(
            f"Upload etherscan_candidates.csv to {DRIVE_PROJECT_DIR} (or /content/) first!"
        )
else:
    # Fallback paths for Kaggle / local execution
    CANDIDATES_FILE = "/kaggle/input/datasets/zerotoinfinitya/etherscan-candidates-csv/etherscan_candidates.csv"
    OUT_DIR = "/kaggle/working/dataset_full"

if not API_KEY:
    raise ValueError("Set API_KEY at the top of the script (or as Colab Secret 'ETHERSCAN_API_KEY')!")

os.makedirs(OUT_DIR, exist_ok=True)
session = requests.Session()


# ---------------- SIMPLE HELPERS ----------------
def api_get(params):
    """Send one Etherscan v2 API request with simple retry and rate-limit wait."""
    full_params = {"chainid": CHAIN_ID, "apikey": API_KEY}
    full_params.update(params)

    for attempt in range(3):
        time.sleep(SLEEP_SEC)
        try:
            resp = session.get(API_URL, params=full_params, timeout=20).json()
            res = resp.get("result", "")

            # Only check for rate/daily limits when result is an error string (not a data list or 0x bytecode)
            if isinstance(res, str) and not res.startswith("0x"):
                msg = res.lower()
                if "daily" in msg:
                    raise SystemExit(f"Etherscan daily limit reached: {res}")
                if "rate limit" in msg:
                    print("  rate limit hit, waiting 10s...")
                    time.sleep(10)
                    continue

            return resp
        except SystemExit:
            raise
        except Exception as e:
            print(f"  request error (try {attempt + 1}): {e}")
            time.sleep(2)

    raise RuntimeError(f"API failed after 3 tries: {params.get('action')}")


def fetch_history(address, action, cap=TX_LIMIT, endblock=99999999):
    """Fetch paginated tx/token history up to cap records."""
    records = []
    startblock = 0
    truncated = False

    while True:
        resp = api_get({
            "module": "account",
            "action": action,
            "address": address,
            "startblock": startblock,
            "endblock": endblock,
            "page": 1,
            "offset": PAGE_SIZE,
            "sort": "asc",
        })

        batch = resp.get("result", [])
        if resp.get("status") != "1" or not isinstance(batch, list) or len(batch) == 0:
            break

        full_page = len(batch) >= PAGE_SIZE
        last_block = int(batch[-1]["blockNumber"])

        # Avoid splitting a block across pages
        if full_page:
            clean_batch = [tx for tx in batch if int(tx["blockNumber"]) < last_block]
            if len(clean_batch) == 0:
                records.extend(batch[: cap - len(records)])
                truncated = True
                break
            batch = clean_batch

        space_left = cap - len(records)
        if len(batch) >= space_left and full_page:
            records.extend(batch[:space_left])
            truncated = True
            break
        if len(batch) > space_left:
            records.extend(batch[:space_left])
            truncated = True
            break

        records.extend(batch)

        if not full_page or last_block >= endblock:
            break
        startblock = last_block

    return records, truncated


def get_code_group(code_bytes):
    """Hash opcodes (without PUSH data or metadata) so clones get the same group ID."""
    if not code_bytes:
        return None, 0, 0

    # Strip Solidity/Vyper CBOR metadata trailer if present
    if len(code_bytes) > 2:
        meta_len = int.from_bytes(code_bytes[-2:], "big")
        if 0 < meta_len <= len(code_bytes) - 2 and code_bytes[-meta_len - 2] in (0xA1, 0xA2, 0xA3):
            code_bytes = code_bytes[: -meta_len - 2]

    opcodes = []
    i = 0
    while i < len(code_bytes):
        op = code_bytes[i]
        if 0x60 <= op <= 0x7F:  # PUSH1..PUSH32
            opcodes.append("PUSH")
            i += (op - 0x5F) + 1
        else:
            opcodes.append(f"{op:02x}")
            i += 1

    group_hash = hashlib.sha256(" ".join(opcodes).encode()).hexdigest()
    return group_hash, len(opcodes), len(set(opcodes))


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_source_files(src_meta, folder, fallback_name):
    """Save .sol / .vy source files if the contract is verified."""
    code = src_meta.get("SourceCode") or ""
    if not code:
        return 0

    os.makedirs(folder, exist_ok=True)
    compiler = (src_meta.get("CompilerVersion") or "").lower()
    ext = ".vy" if compiler.startswith("vyper") else ".sol"

    files = {}
    if code.startswith("{"):
        try:
            raw = code[1:-1] if code.startswith("{{") else code
            parsed = json.loads(raw)
            sources = parsed.get("sources", parsed)
            for fname, item in sources.items():
                if isinstance(item, dict) and "content" in item:
                    files[fname] = item["content"]
        except Exception:
            files = {}

    if not files:
        name = src_meta.get("ContractName") or fallback_name
        files[f"{name}{ext}"] = code

    for fname, content in files.items():
        clean_name = fname.replace("\\", "/").split("/")[-1]
        if not clean_name:
            clean_name = f"{fallback_name}{ext}"
        with open(os.path.join(folder, clean_name), "w", encoding="utf-8") as f:
            f.write(content)

    return len(files)


# ---------------- LOAD CANDIDATES (FULL, NO CAP) ----------------
all_cands = pd.read_csv(CANDIDATES_FILE, low_memory=False)
all_cands["address"] = all_cands["address"].astype(str).str.strip().str.lower()
all_cands = all_cands[all_cands["class_id"].isin(CLASS_MAP.keys())].copy()

print("Candidates file:", CANDIDATES_FILE)
print("Output folder  :", OUT_DIR)
print("Full counts    :", {CLASS_MAP[i]: int((all_cands["class_id"] == i).sum()) for i in TARGET_LABELS})


# ---------------- MAIN LOOP OVER CLASSES ----------------
for label in TARGET_LABELS:
    class_name = CLASS_MAP[label]

    # Create folders for this class
    cdir = os.path.join(OUT_DIR, class_name)
    for sub in [
        "transactions",
        "internal_transactions",
        "failed_transactions",
        os.path.join("token", "erc-20"),
        os.path.join("token", "erc-721"),
        os.path.join("token", "erc-1155"),
        "bytecode",
        "source",
        "address",
    ]:
        os.makedirs(os.path.join(cdir, sub), exist_ok=True)

    checkpoint_file = os.path.join(OUT_DIR, f"checkpoint_label{label}.txt")
    master_file = os.path.join(OUT_DIR, f"master_label{label}.csv")

    # Resume support: load already checked addresses
    done = set()
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(line.strip().lower())

    collected = len(pd.read_csv(master_file)) if os.path.exists(master_file) else 0
    rows = all_cands[all_cands["class_id"] == label].sort_values("priority")
    total_cands = len(rows)

    print(f"\n=== Class {label}: {class_name} (already collected {collected:,} / {total_cands:,} candidates) ===")

    wallets_skipped = 0
    failed_count = 0

    for idx_pos, (_, row) in enumerate(rows.iterrows(), 1):
        addr = row["address"]
        if addr in done:
            continue

        print(f"\n[{idx_pos}/{total_cands}] {addr}  (label={label} / {class_name})  priority={row['priority']}")

        try:
            # 1. Check bytecode & creation (skip EOAs and EIP-7702 delegated wallets)
            code_resp = api_get({"module": "proxy", "action": "eth_getCode", "address": addr, "tag": "latest"})
            code_hex = code_resp.get("result", "0x")
            code_bytes = bytes.fromhex(code_hex[2:]) if isinstance(code_hex, str) and code_hex.startswith("0x") else b""

            # EIP-7702 delegated wallet = 23 bytes starting with ef0100
            if len(code_bytes) == 23 and code_bytes[:3] == b"\xef\x01\x00":
                print("  👛 Wallet (EIP-7702 delegation) — skipped")
                wallets_skipped += 1
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    f.write(addr + "\n")
                continue

            cre_resp = api_get({"module": "contract", "action": "getcontractcreation", "contractaddresses": addr})
            cre_list = cre_resp.get("result")
            creation = cre_list[0] if isinstance(cre_list, list) and len(cre_list) > 0 else None

            if not code_bytes and creation is None:
                print("  👛 Wallet (no contract code) — skipped")
                wallets_skipped += 1
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    f.write(addr + "\n")
                continue

            code_status = "live" if code_bytes else "destroyed"

            # 2. Fetch verified source metadata (optional)
            src_resp = api_get({"module": "contract", "action": "getsourcecode", "address": addr})
            src_list = src_resp.get("result")
            src = src_list[0] if isinstance(src_list, list) and len(src_list) > 0 else {}
            has_source = bool(src.get("SourceCode"))

            if not has_source and REQUIRE_SOURCE:
                print("  ⛔ No verified source — skipped")
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    f.write(addr + "\n")
                continue

            if class_name in ATTACKER_CLASSES and src.get("ContractName") in INFRA_NAMES:
                print(f"  ⛔ {src.get('ContractName')} is shared infrastructure — skipped")
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    f.write(addr + "\n")
                continue

            # 3. Fetch all 5 transaction/token lists, aligned to the same cut_block
            cut_block = None
            tx_data = {}
            tx_trunc = {}
            for action in ["txlist", "txlistinternal", "tokentx", "tokennfttx", "token1155tx"]:
                end_blk = cut_block if cut_block else 99999999
                recs, is_trunc = fetch_history(addr, action, cap=TX_LIMIT, endblock=end_blk)
                tx_data[action] = recs
                tx_trunc[action] = is_trunc
                if is_trunc and len(recs) > 0:
                    cut_block = int(recs[-1]["blockNumber"])

            if cut_block:
                for action in tx_data:
                    tx_data[action] = [tx for tx in tx_data[action] if int(tx["blockNumber"]) < cut_block]

            bal_resp = api_get({"module": "account", "action": "balance", "address": addr, "tag": "latest"})
            bal_raw = str(bal_resp.get("result", "0"))
            balance_wei = int(bal_raw) if bal_raw.isdigit() else 0

            # 4. Proxy implementation (Etherscan, EIP-1167 minimal proxy, or EIP-1967 storage slot)
            impl_addr = None
            if src.get("Proxy") == "1" and src.get("Implementation"):
                impl_addr = src["Implementation"].lower()
            elif code_bytes:
                m = EIP1167_RE.fullmatch(code_bytes.hex())
                if m:
                    impl_addr = "0x" + m.group(1)
                elif b"\xf4" in code_bytes:  # DELEGATECALL
                    slot_resp = api_get({
                        "module": "proxy",
                        "action": "eth_getStorageAt",
                        "address": addr,
                        "position": EIP1967_SLOT,
                        "tag": "latest",
                    })
                    slot_hex = slot_resp.get("result", "0x0")
                    if isinstance(slot_hex, str) and slot_hex.startswith("0x"):
                        slot_val = int(slot_hex[2:] or "0", 16)
                        if slot_val > 0:
                            impl_addr = f"0x{slot_val & ((1 << 160) - 1):040x}"

            impl_bytes = b""
            if impl_addr:
                imp_resp = api_get({"module": "proxy", "action": "eth_getCode", "address": impl_addr, "tag": "latest"})
                imp_hex = imp_resp.get("result", "0x")
                if isinstance(imp_hex, str) and imp_hex.startswith("0x"):
                    impl_bytes = bytes.fromhex(imp_hex[2:])

            # 5. Opcode clone group + save bytecode & optional source
            cre_hex = (creation or {}).get("creationBytecode") or "0x"
            cre_bytes = bytes.fromhex(cre_hex[2:]) if cre_hex.startswith("0x") and len(cre_hex) > 2 else b""
            effective_code = impl_bytes or code_bytes or cre_bytes
            code_group, opcode_count, unique_opcodes = get_code_group(effective_code)

            save_json(os.path.join(cdir, "bytecode", f"{addr}.json"), {
                "address": addr,
                "code_status": code_status,
                "bytecode": "0x" + code_bytes.hex(),
                "implementation": impl_addr,
                "implementation_bytecode": "0x" + impl_bytes.hex(),
                "code_group": code_group,
                "creation": creation,
            })

            n_source_files = save_source_files(src, os.path.join(cdir, "source", addr), addr) if has_source else 0

            print(
                f"  🔢 {code_status} bytecode {len(code_bytes):,} bytes"
                + (f"  proxy -> {impl_addr}" if impl_addr else "")
                + (f"  📄 {src.get('ContractName')} ({n_source_files} file(s))" if has_source else "  no verified source")
            )

            # 6. Compute simple summary features
            normal_tx = tx_data["txlist"]
            failed_tx = [tx for tx in normal_tx if tx.get("isError") == "1"]
            senders = set()
            receivers = set()
            methods = set()
            timestamps = []
            val_in = 0
            val_out = 0
            zero_val = 0
            approvals = 0

            for tx in normal_tx:
                f_addr = (tx.get("from") or "").lower()
                t_addr = (tx.get("to") or "").lower()
                val = int(tx.get("value") or 0)

                if f_addr == addr:
                    val_out += val
                    if t_addr:
                        receivers.add(t_addr)
                else:
                    val_in += val
                    if f_addr:
                        senders.add(f_addr)

                if val == 0:
                    zero_val += 1

                inp = tx.get("input") or "0x"
                if len(inp) >= 10:
                    mid = inp[:10]
                    methods.add(mid)
                    if mid == "0x095ea7b3":
                        approvals += 1

                if tx.get("timeStamp"):
                    timestamps.append(int(tx["timeStamp"]))

            first_ts = timestamps[0] if timestamps else None
            last_ts = timestamps[-1] if timestamps else None
            active_days = (last_ts - first_ts) / 86400.0 if (first_ts and last_ts) else 0.0

            y_flags = {
                f"y_{name}": int(row.get(f"y_{name}", 1 if class_name == name else 0))
                for name in ATTACK_LABELS
            }
            active_attacks = [name for name in ATTACK_LABELS if y_flags[f"y_{name}"] == 1]

            stats = {
                "address": addr,
                "label": label,
                "class_name": class_name,
                "labels": "|".join(active_attacks) if active_attacks else "benign",
                "num_labels": len(active_attacks),
                **y_flags,
                "candidate_year": row.get("year"),
                "candidate_evidence": row.get("evidence"),
                "has_source": has_source,           # metadata only (do not use as ML feature)
                "data_is_partial": bool(cut_block), # metadata only (do not use as ML feature)
                "code_group": code_group,           # use for clone-grouped train/test split
                "code_status": code_status,
                "is_proxy": bool(impl_addr),
                "contract_name": src.get("ContractName"),
                "n_source_files": n_source_files,
                "bytecode_size": len(code_bytes),
                "effective_code_size": len(effective_code),
                "opcode_count": opcode_count,
                "unique_opcode_count": unique_opcodes,
                "balance_eth": balance_wei / 1e18,
                "total_tx_count": len(normal_tx),
                "failed_tx_count": len(failed_tx),
                "failed_tx_ratio": len(failed_tx) / len(normal_tx) if normal_tx else 0.0,
                "internal_tx_count": len(tx_data["txlistinternal"]),
                "erc20_tx_count": len(tx_data["tokentx"]),
                "erc721_tx_count": len(tx_data["tokennfttx"]),
                "erc1155_tx_count": len(tx_data["token1155tx"]),
                "unique_senders_count": len(senders),
                "unique_receivers_count": len(receivers),
                "unique_method_ids_count": len(methods),
                "approval_count": approvals,
                "zero_value_tx_count": zero_val,
                "total_value_in_eth": val_in / 1e18,
                "total_value_out_eth": val_out / 1e18,
                "active_span_days": active_days,
                "first_tx_timestamp": first_ts,
                "last_tx_timestamp": last_ts,
                "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            }

            # 7. Save raw JSON files (skip empty token/failed files to keep Google Drive fast!)
            if normal_tx:
                save_json(os.path.join(cdir, "transactions", f"{addr}.json"), normal_tx)
            if tx_data["txlistinternal"]:
                save_json(os.path.join(cdir, "internal_transactions", f"{addr}.json"), tx_data["txlistinternal"])
            if tx_data["tokentx"]:
                save_json(os.path.join(cdir, "token", "erc-20", f"{addr}.json"), tx_data["tokentx"])
            if tx_data["tokennfttx"]:
                save_json(os.path.join(cdir, "token", "erc-721", f"{addr}.json"), tx_data["tokennfttx"])
            if tx_data["token1155tx"]:
                save_json(os.path.join(cdir, "token", "erc-1155", f"{addr}.json"), tx_data["token1155tx"])
            save_json(os.path.join(cdir, "address", f"{addr}.json"), stats)

            # 8. Save row to class CSV and flush checkpoint immediately to Google Drive
            pd.DataFrame([stats]).to_csv(master_file, mode="a", header=not os.path.exists(master_file), index=False)
            with open(checkpoint_file, "a", encoding="utf-8") as f:
                f.write(addr + "\n")
                f.flush()
                os.fsync(f.fileno())

            collected += 1
            partial_flag = f"⚠️ PARTIAL (before block {cut_block})" if cut_block else "✅ FULL"
            print(f"  txs={len(normal_tx):,}  internal={len(tx_data['txlistinternal']):,}  erc20={len(tx_data['tokentx']):,}  bal={balance_wei / 1e18:.4f} ETH  {partial_flag}")
            print(f"  ✅ Checkpointed ({collected:,} collected | {idx_pos:,}/{total_cands:,} checked | wallets skipped: {wallets_skipped}, failed: {failed_count})")

        except SystemExit:
            raise
        except Exception as e:
            failed_count += 1
            print(f"  ❌ FAILED on {addr}: {e}")

    # Auto-refresh merged master_full_dataset.csv on Drive after each class finishes
    all_dfs_partial = []
    for lbl_m in sorted(CLASS_MAP):
        fpath_m = os.path.join(OUT_DIR, f"master_label{lbl_m}.csv")
        if os.path.exists(fpath_m):
            all_dfs_partial.append(pd.read_csv(fpath_m, low_memory=False))
    if all_dfs_partial:
        merged_p = pd.concat(all_dfs_partial, ignore_index=True)
        merged_p.to_csv(os.path.join(OUT_DIR, "master_full_dataset.csv"), index=False)
        print(f"  💾 Updated master_full_dataset.csv on Drive ({len(merged_p):,} total rows)")


# ---------------- MERGE ALL CLASSES & PRINT SUMMARY ----------------
all_dfs = []
for label in sorted(CLASS_MAP):
    fpath = os.path.join(OUT_DIR, f"master_label{label}.csv")
    if os.path.exists(fpath):
        all_dfs.append(pd.read_csv(fpath, low_memory=False))

if all_dfs:
    merged = pd.concat(all_dfs, ignore_index=True)
    merged_file = os.path.join(OUT_DIR, "master_full_dataset.csv")
    merged.to_csv(merged_file, index=False)
    print("\nSaved merged dataset:", merged_file, f"({len(merged)} rows)")
    print(merged.groupby("class_name").agg(
        count=("address", "count"),
        with_source=("has_source", "sum"),
        unique_code_groups=("code_group", "nunique"),
        median_tx=("total_tx_count", "median"),
    ))
