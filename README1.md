# README1 — Complete Execution Plan: Multi-Label DeFi Smart-Contract Attack Classification

> **Audience:** the coding agent that will implement everything.
> **Rule for this document:** every step says *what* to build, *where* to put it, *which common functions* it uses, and *how we know it is done*.
> **Compute:** Kaggle (T4 GPU, 16 GB) for the **demo dataset (376 contracts, excluding `exploit_contract`)**; A100 / H100 for the **full uncapped dataset (~68k candidates across 8 classes)**. Nothing is run on the local Windows machine.
> **Target:** **Macro-F1 ≥ 0.95** on the honest evaluation protocol defined in §5 (clone-grouped 5-fold CV, thresholds tuned only on inner validation folds). A score reached with a leaky protocol does **not** count.

---

## Table of Contents

1. [Task Definition](#1-task-definition)
2. [What the Demo Dataset Contains (Audit Findings)](#2-what-the-demo-dataset-contains-audit-findings)
3. [Leakage Rules (Forbidden Inputs)](#3-leakage-rules-forbidden-inputs)
4. [Code Layout](#4-code-layout)
5. [Evaluation Protocol (Fixed for Every Experiment)](#5-evaluation-protocol-fixed-for-every-experiment)
6. [Common Library — Every Shared Function](#6-common-library--every-shared-function)
7. [Pipeline Stages (Run Once, Reused by All Experiments)](#7-pipeline-stages-run-once-reused-by-all-experiments)
8. [Experiments EXP-00 … EXP-16](#8-experiments-exp-00--exp-16)
9. [Strategy to Reach Macro-F1 ≥ 0.95](#9-strategy-to-reach-macro-f1--095)
10. [Kaggle (Demo) vs A100/H100 (Full) Execution](#10-kaggle-demo-vs-a100h100-full-execution)
11. [Results Format, Leaderboard and Paper Outputs](#11-results-format-leaderboard-and-paper-outputs)
12. [Ordered Task Checklist for the Coding Agent](#12-ordered-task-checklist-for-the-coding-agent)

---

## 1. Task Definition

### 1.1 Unit of prediction
One **smart-contract address** on Ethereum mainnet (2020–2025). EOAs and EIP-7702 delegated wallets were already excluded during collection.

### 1.2 Labels (multi-label)
A fixed label order is used **everywhere** in code (`LABELS8`). Index = the `class_id` used in `etherscan_candidates.csv` (`exploit_contract` / class 8 is dropped).

| Index | Label | Meaning |
|---:|---|---|
| 0 | `benign` | Derived: `1` **iff** all 7 attack labels are `0` |
| 1 | `phishing` | Drainer / phishing contract |
| 2 | `honeypot` | Token that can be bought but not sold |
| 3 | `rug_pull` | 1-day token whose liquidity was pulled |
| 4 | `address_poisoning` | Counterfeit token / poisoning attack contract |
| 5 | `malicious_mev` | Sandwich-attack bot contract |
| 6 | `flash_loan_attack` | One-shot flash-loan attacker contract |
| 7 | `spam_impersonation_token` | Token copying a top-100 token name/symbol |

* **`Y7`** = the 7 attack columns (indices 1–7). Models are trained on attack labels; `benign` is derived from them (see decoding in §6.9).
* **`Y8`** = `[benign] + Y7`, used for all metrics.
* A contract can have several attack labels at once (e.g. `honeypot|rug_pull`). `benign` never co-occurs with an attack label.

### 1.3 Primary metric
**Macro-F1 over the 8 labels of `Y8`**, computed on pooled out-of-fold (OOF) test predictions of clone-grouped 5-fold CV, reported as **mean ± std over folds** plus a **95% group-bootstrap CI**. Secondary metrics in §6.8.

---

## 2. What the Demo Dataset Contains (Audit Findings)

Location (local copy, for reference only): `DATASET/dataset_demo/` — on Kaggle it will be mounted under `/kaggle/input/<your-dataset-slug>/dataset_demo/`. Total size ≈ **4.56 GB**, 390 contracts.

### 2.1 Folder structure (per class folder, files named `<address>.json`)

| Sub-folder | Content | Format |
|---|---|---|
| `transactions/` | Normal txs (≤ 10,000, cut-block aligned) | **plain JSON list** of Etherscan records |
| `internal_transactions/` | Internal txs | plain JSON list |
| `failed_transactions/` | **Subset of `transactions/`** where `isError == "1"` | plain JSON list — **do NOT treat as a separate stream** (double counting) |
| `token/erc-20/`, `token/erc-721/`, `token/erc-1155/` | Token transfers (file exists even if empty) | plain JSON list |
| `bytecode/` | `{address, code_status, bytecode, implementation, implementation_bytecode, code_group, creation{contractAddress, contractCreator, txHash, blockNumber, timestamp, contractFactory, creationBytecode}}` | JSON dict |
| `source/<address>/` | Verified `.sol`/`.vy` files (only if verified) | text files — **never a model input for the main models** |
| `address/` | Same summary stats as the CSV row | JSON dict |

Root files: `master_demo_dataset.csv` (all 390 rows), `master_label{0..8}.csv`, `checkpoint_label{0..8}.txt`.

> The existing `training/preprocess.py` expects `{"result": [...]}`. The new reader must accept **both** a plain list and `{"result": [...]}` (see `iter_json_records`, §6.3).

### 2.2 Labels — must be joined (and class 8 dropped on demo)
`master_demo_dataset.csv` was produced by the older collector and **does not contain** `labels`, `num_labels`, or `y_*` columns (and still includes the 14 `exploit_contract` rows, which `build_label_table` drops). The multi-label vectors are **joined by `address`** from `etherscan_candidates.csv`, keeping `class_id ∈ 0..7` (376 rows). Function: `build_label_table` (§6.2).

| Statistic (demo, after join & dropping class 8) | Value |
|---|---|
| Contracts | 376 |
| `num_labels` = 0 (benign) / 1 / 2 / 3 | 50 / 301 / 24 / 1 |
| Positives per label | benign 50, phishing 49, honeypot 53, rug_pull 60, address_poisoning 47, malicious_mev 45, flash_loan_attack 44, spam_impersonation_token 54 |
| Multi-label combos | `honeypot|rug_pull` 11, `phishing|honeypot` 7, `address_poisoning|spam_impersonation_token` 3, `honeypot|spam_impersonation_token` 2, `phishing|honeypot|spam_impersonation_token` 1, `rug_pull|spam_impersonation_token` 1 |

### 2.3 Per-class demo profile

| Primary bucket | n | verified source | unique `code_group` | median normal txs | Evidence A/B/C |
|---|---:|---:|---:|---:|---|
| benign | 50 | 49 | 50 | 1,335 | 0/50/0 |
| phishing | 49 | 4 | **14** | 20 | 8/41/0 |
| honeypot | 45 | 37 | **14** | 77 | 45/0/0 |
| rug_pull | 49 | 27 | 46 | 5 | 0/49/0 |
| address_poisoning | 47 | 2 | **21** | 6,663 | 0/47/0 |
| malicious_mev | 45 | 1 | 41 | 4,655 | 0/45/0 |
| flash_loan_attack | 44 | 5 | 42 | 3 | 1/43/0 |
| spam_impersonation_token | 47 | 23 | 44 | 3 | 0/47/0 |

*(Note: 100% of the 376 kept demo rows are Evidence A or B — zero Evidence C.)*

### 2.4 Data-quality facts the code must handle

| Fact | Count (demo) | Required handling |
|---|---:|---|
| Destroyed contracts (no runtime code) | 3 | Use `creationBytecode` as fallback for bytecode features; set flag `code_from_creation=1` |
| Partial history (10k cap hit) | 74 | Keep; `data_is_partial` is **metadata only** |
| Zero normal transactions | 5 | Event sequence empty → models must handle (CLS token / zero vector) |
| Missing `candidate_year` | 50 | Use creation year from `bytecode/<addr>.json → creation.timestamp` for temporal split |
| `code_group` shared across >1 class | 9 groups | Grouping (§5.2) keeps them on one side of the split; investigate in EXP-00 |
| EIP-1167 minimal proxies (45-byte runtime) whose implementation was **not** resolved | several (e.g. `code_group ca42fa8d…` in flash_loan_attack & spam) | Detect pattern `363d3d373d3d3d363d73<20B>5af43d82803e903d91602b57fd5bf3`; set `bytecode_uninformative=1`; already fixed in the full collector (Stage F0, §7) |
| Clone families (phishing 49→14 groups, honeypot 45→14) | — | Random splits will be strongly inflated. **Grouped CV is mandatory.** |

---

## 3. Leakage Rules (Forbidden Inputs)

A feature registry (§6.6) holds **every** feature with a `group` and a `status`. Only `status == "allowed"` features may enter a model. Unit tests (§12) must assert that no forbidden column reaches a model.

### 3.1 FORBIDDEN (never a model input)

| Input | Why |
|---|---|
| `address` string or anything derived from it (prefix zeros, vanity patterns) | DaaS phishing contracts and MEV bots use vanity `0x0000…` addresses → label shortcut |
| `has_source`, `contract_name`, `n_source_files`, `compiler_version`, `source_language`, any source-code text | Benign is 98% verified, attackers ~2–10% → verification status = label |
| Collector's `is_proxy`, `implementation_found_by` | Derived from Etherscan verification metadata. Re-derive proxy flags **from bytecode only** |
| `candidate_year`, `candidate_evidence`, `candidate_priority`, `class_name`, `label`, `labels`, `num_labels`, `y_*` | Labels / label provenance |
| `data_is_partial`, `window_end_block`, `*_truncated`, `cap_applied`, `collected_at_utc`, `pipeline_version` | Collection artefacts |
| `balance_eth`, `balance_wei` | Depends on scrape date, not behaviour |
| Absolute timestamps, block numbers, calendar year/month, `gasPrice`, `avg_gas_price_*` | Era leakage (labels are unevenly distributed across years) |
| `account_age_days` | Depends on scrape date |
| `code_group`, `creator`, `creation_tx`, `implementation` address | Used **only** for grouping splits |
| Token names / symbols (`tokenName`, `tokenSymbol`) | `spam_impersonation_token` label rule is literally “name/symbol copies a top token” → direct label leak |
| CBOR metadata trailer of bytecode (compiler version + source hash) | Compiler era + verification fingerprint → always call `strip_metadata` first |
| `PUSH0` opcode presence as a standalone flag | Only exists after Shanghai (2023) → era proxy. Keep in histograms but report it in the leakage probe (EXP-00) |

### 3.2 RULE-PROXY features (allowed in main models, removed in ablation EXP-12C)
Features that directly re-compute a labeling rule. They are allowed in the headline model but **must** be removed in the circularity ablation to prove the model learned more than the labeling SQL.

| Feature | Related labeling rule |
|---|---|
| `active_span_days`, `time_first_to_last_event` | rug_pull (< 1 day), benign (≥ 180 days) |
| `unique_senders_count`, `n_unique_counterparties` | benign (≥ 200 senders), malicious_mev (≤ 20 EOAs) |
| `n_normal_tx` (raw count) | benign (popularity) |
| `erc20_sellers_vs_buyers` style ratios | honeypot rule |
| `zero_value_transfer_ratio` on stablecoins, `lookalike_counterparty_count` | address_poisoning rule |

Each feature in the registry gets `rule_proxy: true/false`.

---

## 4. Code Layout

Create a new top-level package (reuse ideas/code from the existing `training/` folder — `model.py` HybridNet, `common.py` metrics/splits — but adapt to multi-label and the new data format).

```
defi_ml/
├── configs/
│   ├── demo_kaggle.yaml          # paths for Kaggle, small sizes, 1 seed
│   └── full_h100.yaml            # paths for A100/H100, full sizes, 3 seeds
├── common/                       # ALL shared functions (§6). Experiments import only from here.
│   ├── __init__.py
│   ├── config.py                 # load_config, Config dataclass
│   ├── labels.py                 # LABELS8, build_label_table, get_Y8, derive_benign
│   ├── io_utils.py               # contract_paths, iter_json_records, load_bytecode_record
│   ├── bytecode.py               # strip_metadata, disassemble, opcode features, proxy detection
│   ├── selectors.py              # function-selector extraction, 4byte mapping, selector groups
│   ├── events.py                 # merge/encode event sequences, early-window truncation
│   ├── features.py               # tabular feature computation + FEATURE_REGISTRY
│   ├── cache.py                  # write/read the feature cache (parquet + npz)
│   ├── splits.py                 # build_groups, grouped multilabel folds, temporal, family holdout
│   ├── metrics.py                # multilabel_report, bootstrap_ci, fold_summary
│   ├── decoding.py               # tune_thresholds, decode_predictions
│   ├── losses.py                 # BCE+pos_weight, focal, ASL, class-balanced
│   ├── datasets.py               # torch Dataset/collate for opcodes, events, tabular, graphs
│   ├── models_classical.py       # LightGBM/XGBoost/CatBoost/LR/SVM wrappers (binary relevance etc.)
│   ├── models_deep.py            # BytecodeEncoder, EventEncoder, TabularMLP, HybridNet, GNN
│   ├── training.py               # train_torch_model, fit_classical, run_cv (generic runner)
│   ├── ensemble.py               # averaging, stacking
│   ├── explain.py                # SHAP, integrated gradients, attention export
│   ├── reporting.py              # save_results, update_leaderboard, make_tables
│   └── utils.py                  # set_seed, get_device, amp_context, timer, logger, env info
├── scripts/                      # pipeline stages (§7), run once per dataset
│   ├── s1_build_labels.py
│   ├── s2_audit.py
│   ├── s3_preprocess.py
│   └── s4_make_splits.py
├── experiments/                  # one file per experiment (§8); each ~50–150 lines
│   ├── exp00_audit_leakage_probe.py
│   ├── exp01_tabular_gbdt.py
│   ├── ...
│   └── exp16_final_model.py
├── tests/                        # pytest unit tests (§12)
├── notebooks/
│   ├── kaggle_demo_runner.ipynb  # installs deps, runs stages + selected experiments
│   └── h100_full_runner.ipynb
└── results/                      # written by experiments (§11)
```

**Rule:** an experiment file only (1) reads the config, (2) loads the cache + splits via common functions, (3) defines its model/feature choice, (4) calls `run_cv(...)`, (5) calls `save_results(...)`. No copy-pasted preprocessing, metrics or split code inside experiment files.

---

## 5. Evaluation Protocol (Fixed for Every Experiment)

### 5.1 Splits are created once and frozen
`scripts/s4_make_splits.py` writes `cache/splits/*.json`. Every experiment loads the same files. Never regenerate splits inside an experiment.

### 5.2 Grouping (prevents clone / deployer leakage)
Union-find over these keys; all contracts connected by any key form one group:
1. `code_group` recomputed from the **effective code** (implementation > runtime > creation code, metadata stripped, PUSH data removed).
2. `creator` (deployer address) — same deployer ⇒ same group.
3. Resolved implementation address (proxies of the same implementation).
4. EIP-1167 target address (minimal proxies of the same logic).

Groups are only used for splitting, never as features.

### 5.3 Main protocol: grouped, multilabel-stratified, nested 5-fold CV
* Outer: 5 folds over **groups**, stratified on the group's OR-ed `Y8` vector with iterative stratification.
* Inner: from each outer training part, carve ~15% of groups (same stratification) as **validation** → used for early stopping, hyper-parameter selection and **threshold tuning**.
* The outer test fold is touched **once**, for final predictions.
* Seeds: demo = 1 seed (`42`); full = 3 seeds (`42, 1337, 2024`) → 15 test folds.

### 5.4 Additional protocols (used in EXP-12)
| Code | Protocol | Purpose |
|---|---|---|
| T | **Temporal**: train on creation year ≤ 2023, test on ≥ 2024 (groups overlapping the test set are removed from train) | Concept drift |
| E | **Early detection**: inputs truncated to first K events after creation (K ∈ {0, 1, 5, 10, 25, 50, 100}) and first T seconds (T ∈ {1h, 24h, 7d}); K = 0 means bytecode-only | Deployment-time / early warning |
| R | **Rule-proxy ablation**: same folds, rule-proxy features removed | Circularity check |
| F | **Leave-family-out**: hold out the largest clone families of each class | Generalization to unseen code families |
| Q | **High-confidence test subset**: metrics restricted to Evidence A/B test rows | Label-noise robustness |
| S | **Random stratified split** (non-grouped) | **Only** to show how much random splits inflate scores. Never a headline number |

### 5.5 What “F1 ≥ 0.95” means in this project
`macro_f1_8` (pooled OOF, protocol 5.3) **≥ 0.95**, with thresholds tuned on inner validation only, on the **full dataset**. The demo (376 rows) is for pipeline validation and model ranking only; its scores are noisy and are reported with CIs.

---

## 6. Common Library — Every Shared Function

Signatures are Python-style. All functions have docstrings and type hints. Arrays are NumPy unless stated.

### 6.1 `config.py`
| Function | Description |
|---|---|
| `load_config(path: str) -> Config` | Reads YAML. Auto-discovers dataset root on Kaggle by globbing `/kaggle/input/**/master_demo_dataset.csv` (or `master_dataset.csv` for full) if `raw_dir: auto`. |
| `Config` fields | `raw_dir, candidates_csv, work_dir, cache_dir, results_dir, max_opcodes (demo 4096 / full 8192), max_events (demo 512 / full 1024), event_head (¾ of max_events), event_tail (¼), early_k_list, early_t_list, n_folds=5, inner_val_frac=0.15, seeds, num_workers, device, amp_dtype ("fp16" on T4, "bf16" on A100/H100), batch_size, epochs, patience, lr, fourbyte_db_path` |

### 6.2 `labels.py`
| Function | Description |
|---|---|
| `LABELS8: list[str]` | `["benign","phishing","honeypot","rug_pull","address_poisoning","malicious_mev","flash_loan_attack","spam_impersonation_token"]` |
| `ATTACK_LABELS = LABELS8[1:]` | 7 attack labels |
| `build_label_table(master_csv, candidates_csv) -> pd.DataFrame` | Left-join master rows to candidates on lower-cased `address`, filtering to `class_id ∈ 0..7` (drops `exploit_contract`). Output columns: `address, primary_class, primary_class_id, labels, num_labels, evidence, evidence_level (A/B/C), y_benign, y_phishing, …, y_spam_impersonation_token`. Asserts: every kept address matched; benign rows have all `y_* == 0`; non-benign rows have ≥ 1 positive; no duplicate addresses. If the master CSV already contains `y_*` columns (new collector), verify they agree with the candidates file. |
| `get_Y8(df) -> np.ndarray[int8] (N, 8)` | In `LABELS8` order |
| `get_Y7(df) -> (N, 7)` | Attack columns only |
| `derive_benign(Y7) -> (N,)` | `1` where row sum is 0 |
| `label_stats(df) -> dict` | Positives per label, combo counts, cardinality, density |

### 6.3 `io_utils.py`
| Function | Description |
|---|---|
| `contract_paths(raw_dir, primary_class, address) -> dict[str, Path]` | Keys: `normal, internal, failed, erc20, erc721, erc1155, bytecode, address_json, source_dir` |
| `iter_json_records(path) -> Iterator[dict]` | Yields records. Accepts plain list **or** `{"result": [...]}`. Files > 32 MB are streamed with `ijson` (`item` or `result.item` prefix). Missing file → yields nothing. |
| `count_records(path) -> int` | Streaming count |
| `load_bytecode_record(path) -> BytecodeRecord` | Dataclass: `runtime: bytes, implementation: bytes, creation: bytes, implementation_address, creator, creation_ts (int|None), creation_block, code_status` |
| `discover_contracts(raw_dir) -> pd.DataFrame` | Scans class folders; returns address, primary_class, which files exist, file sizes (for audit) |

### 6.4 `bytecode.py`
| Function | Description |
|---|---|
| `strip_metadata(code: bytes) -> bytes` | Removes CBOR trailer (last 2 bytes = length; marker 0xa1/0xa2/0xa3). **Always** called before any feature. |
| `disassemble(code) -> list[tuple[int pc, int opcode, bytes push_data]]` | Correct PUSH1..PUSH32 skipping |
| `opcode_ids(code, max_len) -> np.uint16[max_len]` | `opcode + 1`, 0 = padding. Keep first `max_len·0.75` and last `max_len·0.25` if longer (head+tail) |
| `opcode_histogram(code) -> float32[256]` | Normalized counts |
| `opcode_ngrams(code, ns=(1,2,3,4)) -> Counter[str]` | Mnemonic n-grams with PUSHn collapsed to `PUSH` |
| `special_opcode_stats(code) -> dict` | Counts & flags: `CALL, STATICCALL, DELEGATECALL, CALLCODE, CREATE, CREATE2, SELFDESTRUCT, ORIGIN, CALLER, TIMESTAMP, NUMBER, BLOCKHASH, BALANCE, SELFBALANCE, GAS, SLOAD, SSTORE, LOG0..LOG4, REVERT, INVALID, JUMPI` count, `code_len, n_basic_blocks, max_block_len, n_jumpdest` |
| `detect_eip1167(code) -> str|None` | Returns target address if minimal proxy |
| `effective_code(rec: BytecodeRecord) -> tuple[bytes, str source]` | Priority: implementation bytecode → runtime → creation; returns which one was used |
| `code_family_hash(code) -> str` | SHA-256 of opcode sequence without PUSH data (same as collector `code_group`) |
| `build_cfg(code) -> (nodes, edges)` *(optional, EXP-07)* | Basic blocks + static jump edges for CFG-GNN |
| `bytecode_flags(rec) -> dict` | `code_from_creation, bytecode_uninformative (EIP-1167 unresolved or len < 100), is_eip1167, has_delegatecall_proxy_pattern` |

### 6.5 `selectors.py`
| Function | Description |
|---|---|
| `extract_selectors(code) -> set[str]` | 4-byte selectors from the dispatcher: `PUSH4 x` followed within 3 opcodes by `EQ` (also handles `DUP1 PUSH4 EQ PUSH2 JUMPI` and the `GT`-split binary dispatcher). Returns `"0x%08x"` strings |
| `extract_push4_constants(code) -> set[str]` | All PUSH4 constants (captures selectors the contract **calls**, e.g. `transferFrom`, `flashLoan`, `swap`) |
| `load_4byte_db(path) -> dict[str, list[str]]` | Offline selector→signature DB (e.g. a dump of 4byte.directory / `ethereum-lists/4bytes`), stored as a Kaggle dataset |
| `selectors_to_text(sels, db) -> str` | Space-joined signatures, e.g. `"transfer(address,uint256) approve(address,uint256) …"` (unknown → `"unk"`) |
| `SELECTOR_GROUPS: dict[str, set[str]]` | Hand-curated groups: `erc20_core, erc20_ext, erc721, erc1155, ownable, pausable/blacklist, mint/burn, uniswap_v2_router_calls, uniswap_v2_callback (uniswapV2Call), aave_flash_callback (executeOperation), balancer_flash_callback (receiveFlashLoan), erc3156 (onFlashLoan), dydx (callFunction), permit/permit2, multicall, claim/airdrop bait (Claim(), SecurityUpdate(), …), withdraw/sweep, setFee/setTax/maxTx` |
| `selector_group_features(sels, push4s) -> dict` | One count/flag per group for both dispatcher selectors and called selectors |

### 6.6 `features.py` — tabular features + registry
`FEATURE_REGISTRY: dict[str, FeatureSpec]` with `FeatureSpec(name, group, status ∈ {allowed, forbidden, meta}, rule_proxy: bool, description)`.

`compute_tabular_features(paths, rec, address, creation_ts, max_events=None, max_seconds=None) -> dict[str, float]` streams all records (or only the early window when `max_events`/`max_seconds` is set) and returns:

| Group | Features (all relative / scale-free; `log1p` applied to counts at model time) |
|---|---|
| **A. Activity** | `n_normal, n_internal, n_erc20, n_erc721, n_erc1155, n_failed, failed_ratio, n_contract_creations, share_of_each_stream` |
| **B. Counterparties** | `n_unique_senders*, n_unique_receivers, top1_sender_share, top5_sender_share, sender_entropy, sender_gini, creator_call_share, repeat_sender_ratio, new_counterparty_rate (per event)` |
| **C. ETH flow** | `eth_in_log, eth_out_log, eth_out_in_ratio, zero_value_ratio, max_single_in_share, internal_eth_out_log, pct_value_forwarded_same_tx` |
| **D. Token flow** | `n_unique_tokens_20/721/1155, token_in_count, token_out_count, token_in_out_ratio, mint_from_zero_count, burn_to_zero_count, self_token_transfers (contract is the token), distinct_token_receivers, transfers_per_receiver, dust_transfer_ratio (value < 1e-6 of median), zero_value_token_transfer_ratio*` |
| **E. Methods** | `n_unique_methods, top_method_share, method_entropy, approve_count, transferFrom_count, permit_count, multicall_count, hashed method bag (512 buckets, sparse)` |
| **F. Temporal shape (relative only)** | `secs_creation_to_first_event, active_span_secs*, interarrival_{mean,median,std,min,p90}, burstiness=(σ−μ)/(σ+μ), n_active_days, frac_events_first_hour, frac_events_first_day, max_events_same_block, events_per_active_day` |
| **G. Gas (no gasPrice)** | `gas_used_{mean,median,std,max}, gas_used_failed_mean, input_bytes_{mean,max}` |
| **H. Internal calls** | `internal_call_type_share (call/delegatecall/create/create2), internal_error_ratio, internal_value_share` |
| **I. Static bytecode summary** | everything from `special_opcode_stats`, `bytecode_flags`, `n_dispatcher_selectors, n_push4_constants`, `selector_group_features` |

(* = `rule_proxy: true`). Also: `feature_matrix(cache, groups=[...], drop_rule_proxy=False) -> (X: np.ndarray, names: list[str])` and `assert_no_forbidden(names)`.

### 6.7 `events.py`
| Function | Description |
|---|---|
| `collect_events(paths, address, head, tail) -> list[Event]` | Merges **normal, internal, erc20, erc721, erc1155** (NOT failed — it is a subset of normal). Sort key `(timeStamp, blockNumber, transactionIndex, stream_order)`. Keeps first `head` and last `tail` events. |
| `Event` fields | `t_rel` (seconds since creation), `stream` (1–5), `method_bucket` (selector mod 4096 + 1), `value_log`, `is_zero_value`, `gas_used_log`, `is_error`, `direction_out`, `direction_in`, `is_creation`, `input_bytes_log`, `counterparty_seen_before`, `counterparty_is_creator`, `same_block_as_prev`, `token_is_self` |
| `encode_events(events, max_events) -> dict` | `stream:int8[L], method:int16[L], numeric:float32[L,F], t_rel:float32[L], gap_log:float32[L], valid:bool[L]` — **no addresses, no absolute time, no gasPrice** |
| `truncate_events(enc, k=None, seconds=None) -> enc` | Masks events beyond first `k` / beyond `t_rel > seconds` (used for protocol E) |

### 6.8 `metrics.py`
| Function | Description |
|---|---|
| `multilabel_report(Y_true8, Y_pred8, P8) -> dict` | `macro_f1_8` (**primary**), `macro_f1_attack7`, `micro_f1`, `weighted_f1`, `samples_f1`, per-label `precision/recall/f1/support/AP/ROC-AUC`, `mAP_8`, `macro_roc_auc`, `subset_accuracy` (exact match), `hamming_loss`, `jaccard_samples`, `benign_vs_attack_f1` (binary view) |
| `bootstrap_ci(Y_true8, Y_pred8, groups, n=2000, metric="macro_f1_8") -> (lo, hi)` | Resamples **groups** with replacement |
| `fold_summary(reports: list[dict]) -> dict` | mean ± std for every scalar metric |
| `cooccurrence_confusion(Y_true7, Y_pred7) -> np.ndarray` | Label-pair confusion for error analysis |

### 6.9 `decoding.py`
| Function | Description |
|---|---|
| `tune_thresholds(P7_val, Y7_val, grid=np.linspace(0.05,0.95,91)) -> np.ndarray(7)` | Per-label threshold maximizing that label's F1 on **inner validation** only; fallback 0.5 if a label has no positives in val |
| `decode_predictions(P7, thr7, benign_margin=None) -> Y8_hat` | `Y7_hat = P7 ≥ thr7`; `benign_hat = (Y7_hat.sum(1) == 0)`. Optional rule (tuned on val): if no attack passes its threshold but `max(P7) > benign_margin`, set the argmax attack to 1 |
| `probs_to_P8(P7) -> P8` | `P_benign = Π(1 − P7)` (for AP / AUC of the benign label) |

### 6.10 `losses.py`
`bce_with_pos_weight(pos_weight)`, `FocalLossML(gamma=2, alpha=None)`, `AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)` (ASL — strong for multi-label imbalance), `ClassBalancedBCE(beta=0.999)`, `compute_pos_weight(Y7_train, clip=(1, 50))`.

### 6.11 `datasets.py`
`ContractDataset(indices, cache, modalities, early=None, augment=False)`; `collate_fn`; augmentations (training only): opcode masking 5% (mask token 257), method-id dropout 10%, event dropout 10%, random contiguous event crop (only in EXP-06/08 variants), in-fold oversampling of rare labels via `WeightedRandomSampler` (**never** before splitting).

### 6.12 `models_classical.py`
| Wrapper | Description |
|---|---|
| `BinaryRelevance(base_factory)` | One binary model per attack label; per-label `scale_pos_weight`; supports early stopping on the inner val fold |
| `ClassifierChainEnsemble(base_factory, n_chains=10)` | Random label orders, averaged |
| `LabelPowersetBackoff(base_factory, min_count=5)` | Multi-class on label combos; rare combos backed off to their components |
| `make_lgbm(params)`, `make_xgb(params)` (GPU `device="cuda"`), `make_catboost(params)` (GPU `task_type="GPU"`), `make_logreg(C)`, `make_linear_svm(C)` (with calibration), `make_extratrees()` | Factories |

### 6.13 `models_deep.py`
| Module | Description |
|---|---|
| `BytecodeEncoder(d=128)` | Opcode embedding → 3× strided Conv1d (×8 down-sampling) → 2–4 Transformer layers → attention pool; CLS token for empty code (reuse `training/model.py::BytecodeBranch`) |
| `SelectorSetEncoder(d)` | Embedding-bag / DeepSets over dispatcher + PUSH4 selectors (hashed to 65,536 buckets) |
| `EventEncoder(d=128)` | Stream/method/numeric embeddings + continuous time encoding of `t_rel` (Time2Vec) → Transformer (2–4 layers) → attention pool (reuse `BehaviourBranch`) |
| `TabularMLP(d)` | LayerNorm → MLP; alternative `FTTransformer` |
| `TxGraphGNN(d)` | GraphSAGE / GAT over per-contract ego graph (EXP-07) |
| `HybridNet(modalities, d, fusion="attention", modality_dropout=0.15, head="independent"|"label_attention")` | Token per modality + modality embedding → Transformer fusion → head. `label_attention` = Query2Label-style learned label queries attending to modality tokens (captures label correlation) |
| `pretrain_mlm_bytecode(...)` | Masked-opcode pretraining for `BytecodeEncoder` (EXP-05B) |

### 6.14 `training.py`
| Function | Description |
|---|---|
| `fit_classical(model, X, Y7, tr, va) -> fitted` | Early stopping on `va` where supported |
| `train_torch_model(model, ds_tr, ds_va, loss_fn, cfg) -> (best_state, history)` | AdamW, OneCycle LR, grad-clip 1.0, AMP (`fp16`+GradScaler on T4, `bf16` on A100/H100), early stopping on **val macro-F1 (thresholds tuned per epoch)**, patience from config, logs every epoch |
| `predict_torch(model, ds) -> P7` | Sigmoid probabilities |
| `run_cv(exp_id, fit_predict_fn, cache, splits, cfg) -> CVResult` | **Generic runner used by every experiment.** For each (seed, fold): `fit_predict_fn(tr, va, te) -> (P7_va, P7_te)`; tunes thresholds on `P7_va`; decodes test; stores OOF `P7`, `Y8_hat`; computes fold reports; after all folds computes pooled report, `fold_summary`, `bootstrap_ci`. Handles resumption (skips folds whose result file exists — important on Kaggle 12 h sessions). |
| `run_protocol(exp_id, protocol ∈ {T,E,R,F,Q,S}, ...)` | Same as `run_cv` for the alternative protocols |

### 6.15 `ensemble.py`
`average_probs(list_P7, weights=None)`, `optimize_weights(list_P7_val, Y7_val)` (Nelder-Mead / Optuna on val macro-F1), `stack_logreg(list_P7_oof_train, Y7)` — per-label logistic regression meta-learner trained **only on inner-fold OOF predictions** (nested; never on outer test).

### 6.16 `explain.py`
`shap_tree(model, X, names)`, `integrated_gradients(model, batch, modality)`, `export_attention(model, batch)`, `top_features_per_label(shap_values, names, k=20)`, `case_study(address, ...)` (opcode spans + events with highest attribution).

### 6.17 `reporting.py` and `utils.py`
`save_results(exp_id, cfg, cv_result, extras)` (§11), `update_leaderboard(...)`, `make_paper_tables()`; `set_seed(seed)` (python/numpy/torch/cuDNN deterministic), `get_device()`, `amp_context(cfg)`, `env_info()` (GPU, package versions, git hash), `Timer`, `get_logger(exp_id)`.

---

## 7. Pipeline Stages (Run Once, Reused by All Experiments)

### Stage F0 — Full collection (already patched in `collect_demo_dataset.py`)
1. `DATASET/NOTEBOOKS/collect_demo_dataset.py` already drops `exploit_contract`, removes per-class caps, writes the 7 `y_*` multi-label columns, and resolves EIP-1167 + EIP-1967 proxies.
2. Run across all 8 classes (`TARGET_LABELS = [0..7]`) → up to ~68k contracts (no cap). Upload as a dataset for the A100/H100 machine.

### Stage S1 — Build labels (`scripts/s1_build_labels.py`)
* Calls `build_label_table`. Writes `cache/labels.parquet`. Prints `label_stats`.
* **Done when:** 376 rows (demo), all assertions pass, stats equal §2.2.

### Stage S2 — Audit (`scripts/s2_audit.py`)
* Calls `discover_contracts`; checks every master row has `bytecode` + `transactions` files; counts destroyed / zero-tx / partial / EIP-1167-unresolved / cross-class code groups; lists the 9 cross-class code groups with their addresses and labels.
* Writes `results/audit/audit_report.json` + `audit_cross_class_groups.csv`.
* **Done when:** report produced; no missing files (or missing files listed and excluded explicitly).

### Stage S3 — Preprocess / feature cache (`scripts/s3_preprocess.py`)
Parallel (`multiprocessing`, workers = CPU cores; per-contract result cached as `cache/per_contract/<addr>.npz` so it can resume). For each contract:
1. `load_bytecode_record` → `effective_code` → `strip_metadata`.
2. Bytecode outputs: `opcode_ids` (effective code), `opcode_histogram`, `opcode_ngrams` (kept as string counts), `extract_selectors`, `extract_push4_constants`, `special_opcode_stats`, `bytecode_flags`.
3. Event outputs: `collect_events` → `encode_events` (full) and the early variants are produced later by masking `t_rel` / index.
4. Tabular outputs: `compute_tabular_features` for **full history** and for each early window K ∈ {1,5,10,25,50,100}, T ∈ {1h, 24h, 7d} (K=0 = static only).

Then assemble:
| Cache file | Shape / content |
|---|---|
| `cache/meta.parquet` | address, primary_class, `Y8` columns, evidence_level, creation_ts, creation_year, flags, raw `code_group`, creator, impl address |
| `cache/tabular_full.parquet` | registry features (allowed + rule-proxy flags known via registry) |
| `cache/tabular_k{K}.parquet`, `cache/tabular_t{T}.parquet` | early-window tabular |
| `cache/opcodes.npy` | `uint16 [N, max_opcodes]` |
| `cache/opcode_hist.npy` | `float32 [N, 256]` |
| `cache/ngram_tfidf.npz` + `ngram_vocab.json` | sparse CSR; **vocabulary + IDF are fitted per training fold at model time** (store raw counts here, not TF-IDF, to avoid test-fold leakage) |
| `cache/selectors.npz` + `selector_vocab.json` | sparse binary (dispatcher) and (push4) matrices; raw, vocab filtered per fold (min_df) |
| `cache/selector_text.parquet` | `selectors_to_text` output (for EXP-10) |
| `cache/events.npz` | `stream, method, numeric, t_rel, gap_log, valid` `[N, max_events, ...]` |
| `cache/graphs/` *(EXP-07 only)* | per-contract ego-graph tensors |
| `cache/summary.json` | counts, shapes, timing |

**Done when:** all files exist, shapes match `N`, no NaN/Inf in float arrays, `assert_no_forbidden` passes for `tabular_full`.

> **Size note:** demo raw = 4.56 GB → cache ≈ 50–150 MB. Full raw ≈ 150–200 GB → cache ≈ 2–6 GB. Large JSON files must be streamed (`ijson`).

### Stage S4 — Splits (`scripts/s4_make_splits.py`)
1. `build_groups(meta)` (§5.2) → `cache/groups.npy`.
2. `make_grouped_multilabel_folds(Y8, groups, n_splits=5, seed)` for each seed → `cache/splits/cv_seed{s}.json` with `[{fold, train, val, test}]`.
   * Algorithm: aggregate each group's label vector (OR) and size → iterative stratification (`skmultilearn.model_selection.IterativeStratification` or `iterstrat`) **over groups** → map groups back to rows → repeat inside the training part for the inner val fold.
3. `make_temporal_split`, `make_family_holdout`, `make_random_split` (protocol S, illustration only).
4. Checks: no group appears in two parts of the same fold; every label has ≥ 1 positive in every test fold.

**Done when:** split JSONs written and checks printed.

---

## 8. Experiments EXP-00 … EXP-16

Each experiment block lists: **Goal · Inputs · Method · Training · Search space · Outputs · Done/Success**. Unless stated, protocol = §5.3, all results saved via `save_results`, and every experiment produces OOF probabilities so it can enter the ensemble (EXP-11).

---

### EXP-00 — Data audit, trivial baselines and leakage probe
* **Goal:** prove the protocol is honest and quantify shortcut risk before any real model.
* **Method:**
  1. Trivial baselines: (a) all-benign, (b) label-prior sampling, (c) predict most frequent combo.
  2. **Leakage probe:** LightGBM (binary relevance) trained on **forbidden** features only: `has_source`, `contract_name is null`, address-prefix zero count, `balance_eth`, `candidate_year`, `data_is_partial`, `gasPrice` mean, `PUSH0` flag, compiler-version from CBOR. Report macro-F1 — this number shows how much a leaky pipeline could “cheat”.
  3. **Split inflation probe:** EXP-01 model under protocol S (random) vs §5.3 (grouped) — the gap is the clone-leakage effect.
  4. Inspect the 9 cross-class code groups (print labels and addresses) and the EIP-1167 rows.
* **Outputs:** `results/exp00/leakage_probe.json`, `split_inflation.json`.
* **Done:** numbers recorded; forbidden-feature list confirmed in tests.

---

### EXP-01 — Tabular behaviour features + GBDT (baseline)
* **Goal:** strong, fast baseline on aggregated transaction/token behaviour.
* **Inputs:** `tabular_full` groups A–H (no static bytecode group I).
* **Method:** `BinaryRelevance` with LightGBM; repeat with XGBoost (GPU) and CatBoost (GPU).
* **Training:** early stopping (100 rounds) on inner val; `scale_pos_weight = neg/pos` per label.
* **Search (Optuna, 30 trials demo / 100 full, nested inside the inner split of fold 0 then fixed):** `num_leaves 15–255, learning_rate 0.01–0.1, min_child_samples 5–100, feature_fraction 0.5–1.0, bagging_fraction 0.5–1.0, lambda_l1/l2 1e-3–10, max_depth −1/4–12`.
* **Outputs:** OOF, per-label F1, SHAP top-20 per label.
* **Done:** results saved for all three GBDTs.

---

### EXP-02 — Static bytecode features (deployment-time, t = 0)
* **Goal:** detector that works before any transaction exists; robust against Trap-1 circularity.
* **Inputs:** opcode histogram, opcode 1–4-gram counts (TF-IDF fitted **inside each training fold**, `max_features` 50k demo / 200k full, `min_df=2`), dispatcher selectors + PUSH4 constants (binary, per-fold vocab), `special_opcode_stats`, `bytecode_flags`, `selector_group_features`.
* **Methods (each a sub-run):**
  * EXP-02A Logistic Regression (one-vs-rest, `C` grid 0.01–100, class_weight balanced) on sparse TF-IDF + selectors.
  * EXP-02B Linear SVM + Platt calibration.
  * EXP-02C LightGBM on [histogram + special stats + selector groups + SVD(200) of TF-IDF].
  * EXP-02D Selector-only model (Jaccard kNN on selector sets + LightGBM on selector bag) — shows how much the function interface alone explains.
* **Done:** all four saved; this experiment also serves as protocol E with K = 0.

---

### EXP-03 — Combined handcrafted features + GBDT (primary classical model)
* **Goal:** the strongest classical model; expected main candidate for ≥ 0.95.
* **Inputs:** `tabular_full` (A–I) + SVD(256) of opcode-n-gram TF-IDF (fitted per fold) + selector bag (top-k by per-fold document frequency, k = 2,000) + hashed method bag (512).
* **Method:** `BinaryRelevance` LightGBM / XGBoost / CatBoost; plus EXP-03D: per-label **feature selection** (keep features with non-zero gain in ≥ 3 of 5 inner runs) and re-train.
* **Search:** as EXP-01 (100 Optuna trials on full data).
* **Extras:** SHAP global + per-label; partial dependence for top 5 features.
* **Done:** saved; if macro-F1 ≥ 0.95 on full data → proceed straight to EXP-11/12 for robustness; otherwise continue with §9 playbook.

---

### EXP-04 — Label-correlation methods on EXP-03 features
* **Goal:** exploit co-occurrence (`honeypot|rug_pull`, `address_poisoning|spam_impersonation_token`).
* **Methods:**
  * EXP-04A `ClassifierChainEnsemble` (10 random orders, LightGBM base).
  * EXP-04B `LabelPowersetBackoff` (LightGBM multi-class over combos with ≥ 5 examples).
  * EXP-04C RAkEL (k = 3 label subsets, 20 subsets).
  * EXP-04D **Two-stage hierarchical:** stage 1 benign-vs-attack (binary GBDT), stage 2 attack-type multi-label on attack-predicted rows; train stage 2 only on true attacks.
  * EXP-04E Calibrated stacking of EXP-03 per-label outputs with label-pair features (meta-model sees all 7 probabilities).
* **Done:** compare against EXP-03 on per-label F1 for the correlated labels.

---

### EXP-05 — Deep bytecode encoder
* **Goal:** learned bytecode representation beyond n-grams.
* **EXP-05A (from scratch):** `BytecodeEncoder` + independent sigmoid head; loss = ASL (also try BCE+pos_weight, focal); `max_opcodes` 4096 (demo) / 8192 (full); batch 32 (T4) / 128 (H100); 60 epochs demo / 40 full, patience 10; LR 1e-3 (OneCycle).
* **EXP-05B (self-supervised pretraining):** masked-opcode modeling (15% masking, span masking) on an **unlabeled bytecode corpus** — bytecode of all ~68.5k candidates (`etherscan_candidates.csv`) **excluding** every address in the labeled dataset (fetch with one `eth_getCode` call each; or BigQuery `contracts` table sample of 500k–1M contracts on H100). Pretrain 1–3 epochs on H100, then fine-tune as in 05A.
* **EXP-05C:** `SelectorSetEncoder` + `BytecodeEncoder` (two static tokens fused).
* **Done:** 05A on demo (smoke + 5-fold); 05B only on full/H100.

---

### EXP-06 — Behaviour (event-sequence) encoder
* **Goal:** learn temporal transaction/token patterns.
* **EXP-06A:** `EventEncoder` (Transformer, Time2Vec on `t_rel`, 2–4 layers, d = 128), input = merged 5-stream sequence (head ¾ + tail ¼).
* **EXP-06B:** BiGRU baseline (2 layers, 128 hidden) on the same inputs.
* **EXP-06C:** Event Transformer + `TabularMLP` (behaviour + aggregates).
* **Training:** ASL loss; event dropout 10%; method dropout 10%; batch 32 (T4) / 128 (H100).
* **Done:** saved; per-label comparison with EXP-01.

---

### EXP-07 — Transaction-graph GNN (optional, H100 priority)
* **Goal:** relational patterns (fan-in/fan-out, token routing).
* **Graph per contract:** nodes = the contract + top-200 counterparties (by event count) + tokens touched; node features = role flags, degree, `counterparty_is_creator`, is-contract flag (from tx `contractAddress`/internal types; **no address strings**); edges = aggregated transfers per (src, dst, stream) with count, value_log sum, first/last `t_rel`.
* **Models:** GraphSAGE, GAT, GIN (PyTorch Geometric); readout = attention pooling of the contract node + global pooling.
* **EXP-07B:** static **CFG-GNN** over bytecode basic blocks (`build_cfg`).
* **Done:** saved (demo: smoke test only if time permits).

---

### EXP-08 — Multimodal fusion (HybridNet, main deep model)
* **Goal:** combine bytecode, selectors, events, tabular (and optionally graph) in one model.
* **Architecture:** modality tokens from `BytecodeEncoder`, `SelectorSetEncoder`, `EventEncoder`, `TabularMLP` (+ `TxGraphGNN`) → modality embeddings → 2-layer Transformer fusion → head.
* **Variants:**
  * EXP-08A independent sigmoid head, ASL loss.
  * EXP-08B **label-attention head** (Query2Label: 7 learned label queries cross-attend to modality tokens).
  * EXP-08C 08B + encoders initialized from EXP-05B pretraining.
  * EXP-08D 08B + **modality dropout 0.15–0.3** + early-window training augmentation (randomly train on truncated histories K ∈ {0,…,100}) → one model that works at any detection time.
  * EXP-08E Ablations: remove one modality at a time (the 4 “leave-one-out” models) + single-modality models → modality contribution table.
* **Training:** AdamW (lr 3e-4 encoders / 1e-3 heads), weight decay 0.01, OneCycle, epochs 40–60, patience 10, AMP, grad-clip 1.0; batch 32 (T4) / 128–256 (H100); 1 seed demo / 3 seeds full.
* **Done:** saved for all variants; best variant feeds EXP-11.

---

### EXP-09 — Verified-source subset analysis (NOT a headline model)
* **Goal:** answer the reviewer question “why not use source code?”.
* **Method:** on the subset with verified source only: fine-tune a code LM (CodeBERT / GraphCodeBERT / UniXcoder, max 512 tokens with chunking + mean pooling) on `.sol` text. Compare with EXP-03/08 restricted to the **same subset**.
* **Report:** coverage per label (§2.3 shows phishing 4/49, MEV 1/45 verified) → explains why source-based detection is not deployable.
* **Done:** subset table produced.

---

### EXP-10 — Function-signature semantics (selector → text embedding)
* **Goal:** semantic, interpretable static features that generalize across clone families.
* **Method:** `selectors_to_text` (4byte DB) → embeddings with a sentence-transformer (e.g. `all-MiniLM-L6-v2`, or a code embedding model) → mean-pool → LightGBM / MLP; also TF-IDF over signature tokens (`transfer`, `approve`, `flashLoan`, `uniswapV2Call`, `setFee`, `blacklist`, …).
* **EXP-10B:** concatenate with EXP-03 features.
* **Done:** saved; check gains on `flash_loan_attack`, `honeypot`, `phishing`.

---

### EXP-11 — Ensembling, stacking, threshold optimization
* **Goal:** combine the best diverse models to cross 0.95.
* **Inputs:** OOF probabilities of top models from EXP-03, 04, 06, 08, 10 (and 05/07 if strong).
* **Methods:**
  * EXP-11A probability averaging (equal weights).
  * EXP-11B weights optimized on inner-val predictions (`optimize_weights`).
  * EXP-11C per-label stacking (`stack_logreg`) trained with **nested** OOF (inner folds only).
  * EXP-11D thresholds re-tuned for the ensemble on inner val; optional `benign_margin` rule.
* **Done:** best ensemble identified; its config frozen for EXP-16.

---

### EXP-12 — Robustness and Q1 evaluation suite
Run on the **best single classical model**, **best deep model**, and **best ensemble**:
* **EXP-12T** temporal split (protocol T).
* **EXP-12E** early-detection curve (protocol E): macro-F1 and per-label F1 vs K ∈ {0,1,5,10,25,50,100} and T ∈ {1h, 24h, 7d}.
* **EXP-12R** rule-proxy ablation (protocol R).
* **EXP-12F** leave-family-out (protocol F).
* **EXP-12Q** Evidence A/B-only test subset (protocol Q).
* **EXP-12S** random split (protocol S) — only to report inflation vs grouped CV.
* **EXP-12V** seed variance (3 seeds × 5 folds) and group-bootstrap CIs.
* **Done:** one table per protocol + early-detection plot.

---

### EXP-13 — Explainability
* SHAP (tree models): global importance, per-label top-20, beeswarm plots.
* Integrated gradients / attention export for HybridNet: top opcode spans and events per label.
* 2–3 case studies per label (correct and wrong predictions).
* **Done:** figures saved in `results/exp13/figures/`.

---

### EXP-14 — Label-noise analysis and cleaning
* **Goal:** find wrong labels (especially any remaining victim protocols or borderline rule hits).
* **Method:** `cleanlab` (confident learning, multi-label mode) on pooled OOF probabilities of the best ensemble → ranked list of suspicious rows; manual audit list (`results/exp14/audit_queue.csv` with Etherscan links); co-teaching variant of EXP-08 as a noise-robust training baseline.
* **Policy:** labels are only changed after manual verification; every change goes into `training/flash_label_audit.csv`-style audit file (`address, old_labels, new_labels, evidence, reviewer`). Re-run S1→S4 afterwards. Report results **before and after** cleaning.
* **Done:** audit list produced; cleaned re-run reported.

---

### EXP-15 — Hyper-parameter optimization at scale (H100)
* Optuna (TPE, median pruner) for EXP-03 (GBDT) and EXP-08 (HybridNet: d ∈ {96,128,192,256}, layers 1–4, dropout 0.1–0.3, lr 1e-4–2e-3, ASL γ- 2–6, modality dropout 0–0.3, max_events {512,1024}, max_opcodes {4096,8192}).
* Objective = mean inner-val macro-F1 over folds 0–1 (never outer test).
* **Done:** best params stored in `configs/best_params.yaml`; EXP-03/08/11 re-run with them.

---

### EXP-16 — Final model and frozen report
* Retrain the final ensemble config with 3 seeds on 5 folds → final OOF numbers (headline).
* Train one deployable model on all data (for case studies / release), thresholds = median of fold thresholds.
* Produce all paper tables (§11.3).
* **Done:** `results/exp16/final_report.md` + tables.

---

## 9. Strategy to Reach Macro-F1 ≥ 0.95

### 9.1 Order of attack
1. **EXP-03** first (fast, strong). Look at **per-label F1** and the **label-pair confusion** (`cooccurrence_confusion`).
2. Fix the weakest labels with targeted features (§9.3), not with bigger models.
3. Add **EXP-08** (fusion) and **EXP-10** (signatures) for diversity.
4. **EXP-11** ensemble + per-label thresholds.
5. **EXP-14** label cleaning if a label stays below 0.90 and errors look like label noise.

### 9.2 Expected easy vs hard labels (from the demo profile)
| Likely easy | Why |
|---|---|
| `malicious_mev` | Very high event volume, few EOAs, swap-callback selectors, distinctive gas patterns |
| `address_poisoning` | Thousands of zero/dust transfers with 1–2 senders, counterfeit-token interface |
| `phishing` | Few drainer code families (14 groups), `transferFrom`/multicall patterns |
| `benign` | Long-lived, many counterparties (rule-proxy — watch EXP-12R) |

| Likely hard | Why | Targeted fix |
|---|---|---|
| `honeypot` vs `rug_pull` | Both scam tokens; overlap (`honeypot|rug_pull`) | ERC-20 flow features from the **token's own transfers**: share of transfers into the pair vs out of it, failed `transfer` attempts by buyers, number of distinct sellers vs buyers within first N transfers, time from first buy to LP removal; selector groups `blacklist`, `setFee/maxTx`, `onlyOwner`-gated transfer patterns in bytecode (`CALLER`+`SLOAD` near `transfer`) |
| `spam_impersonation_token` vs `rug_pull` | Both tiny-history tokens (median 3–5 txs) | Static interface (standard OpenZeppelin ERC-20 vs custom tax logic), mint pattern, holder count, absence of pool interaction |
| `flash_loan_attack` | Smallest attack class (1,454 candidates); one-shot attacker contracts | Flash-loan callback selectors (`executeOperation`, `receiveFlashLoan`, `onFlashLoan`, `uniswapV2Call`, `callFunction`), repay-in-same-tx event pattern, `CALL` fan-out, internal-call depth, EXP-10 signatures; in-fold oversampling |

### 9.3 Generic improvement levers (in order of cost)
1. Per-label threshold tuning (inner val) — often +1–3 points macro-F1.
2. Per-label `scale_pos_weight` / ASL loss for rare labels.
3. Feature additions from §9.2 targeted at the confused pair.
4. Per-label feature selection (EXP-03D).
5. Label-correlation models (EXP-04) for co-occurring pairs.
6. Diverse models + stacking (EXP-11).
7. Pretrained bytecode encoder (EXP-05B → 08C) on H100.
8. Label cleaning (EXP-14).

### 9.4 Decision gates
| Gate | Condition | Action |
|---|---|---|
| G1 (demo) | Pipeline runs end-to-end; EXP-00 leakage probe done | Start full collection (Stage F0) |
| G2 (full, EXP-03) | macro-F1 ≥ 0.95 | Go to EXP-11/12/13/16 |
| G2' | 0.90 ≤ macro-F1 < 0.95 | Apply §9.3 levers 1–6 |
| G2'' | < 0.90 | Inspect label noise (EXP-14) and grouping errors before modeling more |
| G3 | Any single label < 0.85 after ensembling | Dedicated error analysis and targeted features/cleaning for that label |

### 9.5 Things that are NOT allowed to reach the target
Tuning thresholds on outer test folds; random (non-grouped) splits as headline; any §3.1 forbidden feature; fitting TF-IDF/vocabularies/scalers on all data; oversampling before splitting; selecting the best seed/fold.

---

## 10. Kaggle (Demo) vs A100/H100 (Full) Execution

| Item | Kaggle demo | A100 / H100 full |
|---|---|---|
| Data | Upload `dataset_demo` (4.56 GB) + `etherscan_candidates.csv` + 4byte DB as Kaggle datasets | Full collection (~150–200 GB raw) on local NVMe |
| Install | `pip install iterative-stratification scikit-multilearn ijson orjson optuna shap cleanlab sentence-transformers torch_geometric` (Internet ON) | Same in a conda env; pin versions in `requirements.txt` |
| Preprocess | 4 CPU cores; cache to `/kaggle/working/cache`; save cache as a Kaggle dataset after the first run | 32–64 workers; cache on NVMe |
| GPU precision | T4: `fp16` AMP + GradScaler (no bf16) | `bf16` AMP; optional `torch.compile` |
| Batch sizes | 16–32 | 128–256 |
| Folds × seeds | 5 × 1 (smoke: 1 fold) | 5 × 3 |
| Optuna trials | 20–30 | 100+ |
| Session limits | 12 h per session → `run_cv` resumes per fold from saved files | n/a |
| Experiments to run | S1–S4, EXP-00, 01, 02, 03, 04A/D, 05A, 06A, 08A/B (+ 10 if 4byte DB available), 11, 12E (K=0,5,25), 13 (SHAP only) | **All** EXP-00 … EXP-16 |

**Demo purpose:** verify correctness end-to-end, catch bugs, rank model families. Demo scores (376 rows) have wide CIs.

---

## 11. Results Format, Leaderboard and Paper Outputs

### 11.1 Per experiment (`results/expXX[_variant]/`)
| File | Content |
|---|---|
| `config.yaml` | Full resolved config + model params |
| `env.json` | GPU, package versions, git commit |
| `oof_seed{s}.npz` | `P7` (N×7), `Y8_hat`, `tested_mask`, `thresholds_per_fold` |
| `fold_metrics.csv` | One row per (seed, fold) |
| `report.json` | Pooled `multilabel_report`, `fold_summary`, bootstrap CI |
| `per_label.csv` | Precision, recall, F1, AP, support per label |
| `log.txt` | Training log |
| `figures/` | Optional plots |

### 11.2 `results/leaderboard.csv` (appended by `update_leaderboard`)
`exp_id, variant, dataset (demo/full), protocol, modalities, model, macro_f1_8_mean, macro_f1_8_std, ci_lo, ci_hi, micro_f1, mAP_8, subset_acc, hamming, n_params, train_time_min, git_hash, timestamp`

### 11.3 Paper tables/figures produced by `make_paper_tables()`
1. Dataset statistics (per label, combos, evidence levels, years, code families).
2. Main results (grouped CV): all model families, mean ± std + CI.
3. Per-label F1 of the final model.
4. Modality ablation (EXP-08E).
5. Robustness: temporal (12T), rule-proxy ablation (12R), family holdout (12F), Evidence A/B subset (12Q), random vs grouped inflation (12S).
6. Early-detection curve (12E).
7. Label-noise before/after (EXP-14).
8. SHAP / attention figures (EXP-13).
9. Leakage probe (EXP-00) — shows that forbidden features would inflate results.

---

## 12. Ordered Task Checklist for the Coding Agent

| # | Task | Output | Done when |
|---:|---|---|---|
| 1 | Create `defi_ml/` skeleton (§4), `requirements.txt`, two YAML configs | folders + configs | `load_config` works on Kaggle with `raw_dir: auto` |
| 2 | Implement `labels.py`, `io_utils.py` + tests | — | Test: 376 rows (class 8 dropped), label stats equal §2.2; reader handles list and `{"result":[...]}` |
| 3 | Implement `bytecode.py`, `selectors.py` + tests | — | Tests: metadata stripping, PUSH skipping, EIP-1167 detection, selector extraction on a known ERC-20 bytecode returns `0xa9059cbb` (transfer) and `0x095ea7b3` (approve) |
| 4 | Implement `events.py`, `features.py` (+ registry) + tests | — | Tests: failed stream not double-counted; no absolute time / gasPrice / address in outputs; `assert_no_forbidden` raises on a forbidden column |
| 5 | Run S1 + S2 on Kaggle | `labels.parquet`, audit report | Audit matches §2.4 |
| 6 | Implement `cache.py`, run S3 on Kaggle | cache files | Shapes correct, no NaN |
| 7 | Implement `splits.py`, run S4 | split JSONs | No group overlap test passes |
| 8 | Implement `metrics.py`, `decoding.py`, `reporting.py`, `utils.py`, `training.py::run_cv` | — | Unit test on synthetic data reproduces sklearn F1 |
| 9 | EXP-00 | leakage + inflation numbers | Saved |
| 10 | EXP-01, EXP-02, EXP-03 | baselines | Leaderboard rows |
| 11 | EXP-04 | label-correlation results | Leaderboard rows |
| 12 | `models_deep.py`, `datasets.py`, `losses.py`, `train_torch_model` | — | 1-fold smoke test on T4 < 30 min |
| 13 | EXP-05A, EXP-06A, EXP-08A/B on demo | deep results | Leaderboard rows |
| 14 | EXP-10 (if 4byte DB available), EXP-11, EXP-12E (K = 0, 5, 25), EXP-13 (SHAP) on demo | demo report | `results/demo_summary.md` |
| 15 | Stage F0: run full uncapped collection (`collect_demo_dataset.py`) | full raw dataset | Up to ~68k contracts across 8 classes with multi-label columns |
| 16 | Re-run S1–S4 on A100/H100 with `full_h100.yaml` | full cache + splits | As steps 5–7 |
| 17 | Run EXP-00 … EXP-11 on full data (3 seeds) | full leaderboard | Gate G2 evaluated |
| 18 | Apply §9 playbook until macro-F1 ≥ 0.95 (or document the ceiling) | improved models | Gate G2 passed |
| 19 | EXP-12, EXP-13, EXP-14, EXP-15 | robustness, explainability, cleaning, HPO | Tables saved |
| 20 | EXP-16 + `make_paper_tables()` | final report + paper tables | `results/exp16/final_report.md` |

### Required unit tests (`tests/`)
* `test_labels.py` — join completeness, benign all-zero, no duplicates.
* `test_io.py` — list vs dict JSON, streaming of a > 32 MB synthetic file.
* `test_bytecode.py` — metadata strip, disassembly, EIP-1167, selectors.
* `test_features.py` — no forbidden features; failed stream not double-counted; early-window features use only events with `t_rel ≤ T` / first K.
* `test_splits.py` — no group in two parts of a fold; every row tested exactly once per seed.
* `test_metrics.py` — matches sklearn on synthetic data; benign derivation correct.
* `test_no_leakage_fit.py` — TF-IDF/vocab/scaler objects are fitted only on training indices (check vocabulary does not contain tokens that appear only in test rows).
