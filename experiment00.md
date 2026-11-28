# Experiment 00 (`experiment00.md`) — Micro-Task Execution Plan

> **Purpose:** Break **EXP-00 (Data Audit, Trivial Baselines, Forbidden-Feature Leakage Probe, and Clone-Split Inflation Probe)** — plus the reusable `defi_ml/common/` foundation it depends on — into **12 very small, independently testable chunks** for a coding agent.
> **Dataset:** `dataset_demo` (uploaded to Kaggle), **excluding `exploit_contract` (class 8)**, subsampled so its **class imbalance matches the full uncapped 8-class distribution (~68k candidates)**.
> **Compute:** Run on **Kaggle** (CPU or T4 GPU). Do **not** run training locally.
> **Reuse rule:** Every helper built in Chunks `00.1`–`00.9` lives in `defi_ml/common/` and will be reused directly by `EXP-01` through `EXP-16`.

---

## 0. Fixed Dataset Specification for EXP-00

### 0.1 Classes Used (8 Labels = `benign` + 7 Attacks; `exploit_contract` Dropped)

| `class_id` | Label (`LABELS8`) | Role in `Y7` / `Y8` | Full Uncapped Pool (`etherscan_candidates.csv`) | Full Share | Demo Available (`dataset_demo`) | **EXP-00 Imbalanced Demo Target** | **EXP-00 Share** |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | `benign` | Derived (`1` iff all 7 attacks = `0`) | 11,840 | 17.41% | 50 | **44** | 17.32% |
| 1 | `phishing` | Attack col 0 (`y_phishing`) | 3,710 | 5.45% | 49 | **14** | 5.51% |
| 2 | `honeypot` | Attack col 1 (`y_honeypot`) | 12,000 | 17.64% | 45 | **45** | 17.72% |
| 3 | `rug_pull` | Attack col 2 (`y_rug_pull`) | 12,000 | 17.64% | 49 | **45** | 17.72% |
| 4 | `address_poisoning` | Attack col 3 (`y_address_poisoning`) | 12,000 | 17.64% | 47 | **45** | 17.72% |
| 5 | `malicious_mev` | Attack col 4 (`y_malicious_mev`) | 3,013 | 4.43% | 45 | **11** | 4.33% |
| 6 | `flash_loan_attack` | Attack col 5 (`y_flash_loan_attack`) | 1,454 | 2.14% | 44 | **5** | 1.97% |
| 7 | `spam_impersonation_token` | Attack col 6 (`y_spam_impersonation_token`) | 12,000 | 17.64% | 47 | **45** | 17.72% |
| — | **Total** | **`exploit_contract` (id 8) DROPPED** | **68,017** | **100.00%** | **376** | **254** | **100.00%** |

**Why these exact numbers?**
* The maximum scale factor $s$ that keeps every class within its available demo count is determined by `honeypot`:
  $$s = \min_c \frac{N_{\text{demo}}[c]}{N_{\text{full}}[c]} = \frac{45}{12000} = 0.00375$$
* Multiplying every full class count by $0.00375$ and rounding gives **254 contracts** whose class percentages match the full 68,017-candidate imbalance within **±0.17%**, while giving the rarest class (`flash_loan_attack`) **5 contracts** (enough for 1 positive per fold in 5-fold CV).
* Note: Because the task is **multi-label**, the total positive count for `y_honeypot`, `y_rug_pull`, and `y_spam_impersonation_token` will be slightly higher than their primary bucket count due to composite contracts (e.g., `honeypot|rug_pull`).

---

## 1. Micro-Task Chunks (Execute Strictly in Order)

---

### Chunk 00.1 — Package Skeleton & Kaggle Config
* **Goal:** Create the minimal folder layout and YAML config loader so every script finds `dataset_demo` and `etherscan_candidates.csv` automatically on Kaggle.
* **Files to create:**
  * `defi_ml/__init__.py`
  * `defi_ml/common/__init__.py`
  * `defi_ml/common/config.py`
  * `defi_ml/configs/exp00_demo_imbalanced.yaml`
  * `defi_ml/scripts/__init__.py`
  * `defi_ml/experiments/__init__.py`
  * `defi_ml/tests/__init__.py`
* **Common functions to define (`config.py`):**
  * `Config` dataclass: `raw_dir`, `candidates_csv`, `work_dir`, `cache_dir`, `results_dir`, `seed=42`, `n_folds=5`, `inner_val_frac=0.15`, `match_full_imbalance=True`, `full_class_counts: dict[str, int]`, `excluded_classes: list[str]`.
  * `auto_find_file(filename: str, search_roots=("/kaggle/input", "/kaggle/working")) -> Path`.
  * `load_config(yaml_path: str) -> Config`: resolves `raw_dir: auto` (parent folder of `master_demo_dataset.csv`) and `candidates_csv: auto` (`etherscan_candidates.csv`).
* **Config defaults (`exp00_demo_imbalanced.yaml`):**
  * `excluded_classes: ["exploit_contract"]`
  * `match_full_imbalance: true`
  * `full_class_counts: {benign: 11840, phishing: 3710, honeypot: 12000, rug_pull: 12000, address_poisoning: 12000, malicious_mev: 3013, flash_loan_attack: 1454, spam_impersonation_token: 12000}`
  * `work_dir: /kaggle/working/defi_ml_run`
* **Done when:** `load_config("defi_ml/configs/exp00_demo_imbalanced.yaml")` prints valid existing paths for `raw_dir` and `candidates_csv` on Kaggle.

---

### Chunk 00.2 — 8-Label Loader & Multi-Label Join
* **Goal:** Load `master_demo_dataset.csv`, drop `exploit_contract` (class 8), join true multi-label columns from `etherscan_candidates.csv`, and validate label consistency.
* **File to create:** `defi_ml/common/labels.py`
* **Common constants & functions to define:**
  * `LABELS8 = ["benign", "phishing", "honeypot", "rug_pull", "address_poisoning", "malicious_mev", "flash_loan_attack", "spam_impersonation_token"]`
  * `ATTACK_LABELS = LABELS8[1:]` (7 labels)
  * `CLASS_ID_TO_NAME = {i: name for i, name in enumerate(LABELS8)}`
  * `build_label_table(master_csv: Path, candidates_csv: Path, excluded_classes=("exploit_contract",)) -> pd.DataFrame`:
    1. Read `master_demo_dataset.csv` and lower-case `address`.
    2. Drop rows where `class_name` is in `excluded_classes` (or `label == 8`).
    3. Read `etherscan_candidates.csv`, lower-case `address`, keep `["address", "evidence", "year"] + [f"y_{c}" for c in ATTACK_LABELS]`.
    4. Left-join onto master by `address`. Assert 100% match rate and unique addresses.
    5. Compute `y_benign = (Y7.sum(axis=1) == 0).astype(int8)`, `num_labels = Y7.sum(axis=1)`, and `labels = "|".join(active) or "benign"`.
    6. Assert: every `primary_class == "benign"` row has `num_labels == 0`; every non-benign row has `num_labels >= 1`.
  * `get_Y8(df) -> np.ndarray[int8]` `(N, 8)` and `get_Y7(df) -> np.ndarray[int8]` `(N, 7)`.
  * `derive_benign(Y7) -> np.ndarray[int8]` `(N,)`.
  * `label_stats(df) -> dict` (positives per label, multi-label combo counts, cardinality, density).
* **Done when (`tests/test_labels.py`):**
  * Returns exactly **376 rows** on `dataset_demo` (0 `exploit_contract` rows).
  * `y_exploit_contract` does not exist anywhere in the returned DataFrame.
  * All assertions pass; `label_stats` prints cleanly.

---

### Chunk 00.3 — Full-Imbalance Subsampler (Demo → Full Ratio)
* **Goal:** Deterministically subsample the 376 demo rows down to **254 rows** matching the exact full 68,017-candidate class distribution, while preserving clone-group diversity for rare classes.
* **File to create:** `defi_ml/common/imbalance.py`
* **Common functions to define:**
  * `compute_imbalanced_targets(demo_counts: dict[str, int], full_counts: dict[str, int]) -> dict[str, int]`:
    * Computes `scale = min(demo_counts[c] / full_counts[c] for c in LABELS8)`.
    * Returns `{c: max(1, round(full_counts[c] * scale)) for c in LABELS8}`.
    * Asserts `target[c] <= demo_counts[c]` for every class.
  * `subsample_to_full_imbalance(df: pd.DataFrame, full_counts: dict[str, int], group_col="code_group", seed=42) -> pd.DataFrame`:
    * For each `primary_class` in `LABELS8`:
      * Target `k = targets[primary_class]`.
      * If `k == len(sub)`, keep all rows.
      * Otherwise, sample **group-first** (seeded with `rng = np.random.default_rng(seed)`): pick 1 random contract from each distinct `code_group` first (round-robin across groups until `k` rows are picked). This guarantees rare classes (`flash_loan_attack=5`, `malicious_mev=11`, `phishing=14`) span the maximum possible number of independent code groups so 5-fold grouped CV has ≥ 1 positive in every fold!
    * Return sorted, reset-index DataFrame (254 rows).
  * `imbalance_comparison_table(df: pd.DataFrame, full_counts: dict[str, int]) -> pd.DataFrame`: returns columns `class_name, full_count, full_pct, demo_avail, sampled_count, sampled_pct, diff_pct`.
* **Script to run:** `defi_ml/scripts/s1_build_labels.py`
  * Runs `build_label_table` (saves `cache/labels_all376.parquet`), then `subsample_to_full_imbalance` (saves `cache/labels_imbalanced254.parquet` and `results/exp00/imbalance_table.csv`).
* **Done when:**
  * `labels_imbalanced254.parquet` has **254 rows** with exact targets `{benign:44, phishing:14, honeypot:45, rug_pull:45, address_poisoning:45, malicious_mev:11, flash_loan_attack:5, spam_impersonation_token:45}`.
  * Every class percentage matches full within ±0.2%.
  * `flash_loan_attack` has 5 distinct `code_group`s; `phishing` has ≥ 10 distinct `code_group`s.

---

### Chunk 00.4 — Safe JSON Reader & Bytecode Helpers
* **Goal:** Provide robust I/O for `dataset_demo`'s plain-list JSON files and bytecode JSONs, plus metadata stripping and opcode disassembly.
* **Files to create:**
  * `defi_ml/common/io_utils.py`
  * `defi_ml/common/bytecode.py`
* **Common functions in `io_utils.py`:**
  * `contract_paths(raw_dir: Path, primary_class: str, address: str) -> dict[str, Path]` (keys: `normal, internal, failed, erc20, erc721, erc1155, bytecode, address_json, source_dir`).
  * `iter_json_records(path: Path, stream_above_bytes=32*1024*1024) -> Iterator[dict]`:
    * Handles missing files (yields nothing).
    * Handles **both** plain JSON list `[...]` (used in `dataset_demo`) and dict `{"result": [...]}`.
    * Streams files > 32 MB with `ijson` (detect first non-whitespace byte: `[` → `item`, `{` → `result.item`).
  * `load_bytecode_record(path: Path) -> dict`: returns `runtime: bytes`, `implementation: bytes`, `creation: bytes`, `implementation_address: str|None`, `creator: str|None`, `creation_ts: int|None`, `code_status: str`.
* **Common functions in `bytecode.py`:**
  * `strip_metadata(code: bytes) -> tuple[bytes, int]` (returns `(clean_code, metadata_len)` — `metadata_len` is used ONLY in the Chunk 00.11 leakage probe!).
  * `disassemble(code: bytes) -> list[int]` (correct PUSH1..PUSH32 skipping; returns opcode ints `0..255`).
  * `detect_eip1167(code: bytes) -> str | None` (regex `363d3d373d3d3d363d73([0-9a-f]{40})5af43d82803e903d91602b57fd5bf3`).
  * `effective_code(rec: dict) -> tuple[bytes, str]` (priority: `implementation` → `runtime` → `creation`).
  * `code_family_hash(code: bytes) -> str | None` (SHA-256 of metadata-stripped, PUSH-collapsed opcode string).
* **Done when (`tests/test_io_bytecode.py`):**
  * `iter_json_records` reads both a plain list JSON and a `{"result": [...]}` JSON identically.
  * `strip_metadata` removes CBOR trailers cleanly; `detect_eip1167` extracts the 20-byte target on a known 45-byte minimal proxy.
  * Runs over all 254 contracts without exceptions.

---

### Chunk 00.5 — Data Integrity & Quality Audit (`s2_audit.py`)
* **Goal:** Audit all 254 imbalanced demo contracts (and log 376-row overview) for missing files, destroyed contracts, zero-tx contracts, unresolved EIP-1167 proxies, `failed_transactions` overlap, and cross-class `code_group` collisions.
* **File to create:** `defi_ml/scripts/s2_audit.py`
* **Checks implemented:**
  1. **File existence:** verify `bytecode/<addr>.json` and `address/<addr>.json` exist for 100% of rows; count how many have `transactions`, `internal_transactions`, `erc20`, `erc721`, `erc1155`, `source/`.
  2. **Failed-tx double-count verification:** on a sample of 20 contracts with `failed_transactions/`, assert every tx hash in `failed_transactions/<addr>.json` is already present in `transactions/<addr>.json` with `isError == "1"`.
  3. **Code quality:** count `code_status == "destroyed"`, `effective_code` empty, unresolved EIP-1167 minimal proxies (`len(runtime)==45` and `implementation` empty), and `has_source` rate per class.
  4. **Activity & time:** count `total_tx_count == 0`, `data_is_partial == True`, missing `candidate_year`, and missing `creation_ts` (from `bytecode/<addr>.json -> creation.timestamp`).
  5. **Cross-class code groups:** find every `code_group` (recomputed from `effective_code`) appearing in > 1 `primary_class`; export table of `(code_group, address, primary_class, labels, contract_name)` to `results/exp00/cross_class_groups.csv`.
* **Outputs:**
  * `results/exp00/audit_report.json`
  * `results/exp00/cross_class_groups.csv`
* **Done when:** Both files are written, zero missing `bytecode` files, and the failed-tx subset assertion passes.

---

### Chunk 00.6 — Feature Registry & Anti-Leakage Guard
* **Goal:** Create a single source of truth declaring which columns are `allowed`, `rule_proxy`, `meta`, or `forbidden` so no future experiment can accidentally train on a shortcut.
* **File to create:** `defi_ml/common/registry.py`
* **Common structures & functions:**
  * `FORBIDDEN_FEATURES: set[str]` — contains `address`, `addr_leading_zeros`, `addr_trailing_zeros`, `has_source`, `contract_name`, `contract_name_is_null`, `n_source_files`, `compiler_version`, `source_language`, `is_proxy`, `implementation_found_by`, `candidate_year`, `candidate_evidence`, `candidate_priority`, `class_name`, `label`, `labels`, `num_labels`, `y_*`, `data_is_partial`, `window_end_block`, `collected_at_utc`, `balance_eth`, `balance_wei`, `first_tx_timestamp`, `last_tx_timestamp`, `creation_timestamp`, `account_age_days`, `mean_gas_price_gwei`, `cbor_metadata_len`, `has_push0_opcode`, `code_group`, `creator`, `implementation`, `tokenName`, `tokenSymbol`.
  * `RULE_PROXY_FEATURES: set[str]` — contains `active_span_days`, `unique_senders_count`, `total_tx_count`.
  * `SAFE_EXP00_FEATURES: list[str]` — the 17 lightweight allowed columns already available for Chunk 00.12's split-inflation probe:
    `["bytecode_size", "effective_code_size", "opcode_count", "unique_opcode_count", "total_tx_count", "failed_tx_count", "failed_tx_ratio", "internal_tx_count", "erc20_tx_count", "erc721_tx_count", "erc1155_tx_count", "unique_senders_count", "unique_receivers_count", "unique_method_ids_count", "approval_count", "zero_value_tx_count", "total_value_in_eth", "total_value_out_eth", "active_span_days"]` (19 numeric features, zero forbidden features).
  * `assert_no_forbidden(feature_names: list[str])`: raises `ValueError` if any name is in `FORBIDDEN_FEATURES` or starts with `y_`.
* **Done when (`tests/test_registry.py`):**
  * `assert_no_forbidden(SAFE_EXP00_FEATURES)` passes.
  * `assert_no_forbidden(["bytecode_size", "has_source"])` raises `ValueError`.

---

### Chunk 00.7 — Union-Find Grouping & Frozen 5-Fold Splits
* **Goal:** Build leak-free clone+deployer groups and freeze both the **honest grouped 5-fold split** and the **leaky random 5-fold split** (for Chunk 00.12's inflation check).
* **Files to create:**
  * `defi_ml/common/splits.py`
  * `defi_ml/scripts/s4_make_splits.py`
* **Common functions in `splits.py`:**
  * `build_groups(df: pd.DataFrame) -> np.ndarray[int]`:
    * Union-Find connecting contracts that share any non-empty `effective_code_group`, `creator`, `implementation_address`, or `eip1167_target`.
  * `make_grouped_multilabel_folds(Y8: np.ndarray, groups: np.ndarray, n_splits=5, inner_val_frac=0.15, seed=42) -> list[dict]`:
    * Collapse rows to unique groups: `group_Y8[g]` = bitwise OR of `Y8` over rows in group `g`.
    * Run `MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)` (from `iterative-stratification`) **over unique groups**.
    * Map groups back to row indices `(trainval, test)`.
    * Inside `trainval`, carve ~15% of groups (using `MultilabelStratifiedShuffleSplit` or 1 fold of `MultilabelStratifiedKFold(n_splits=6)`) as `val`, rest as `train`.
    * Return list of `{"fold": f, "train": [...], "val": [...], "test": [...]}`.
  * `make_random_multilabel_folds(Y8: np.ndarray, n_splits=5, inner_val_frac=0.15, seed=42) -> list[dict]`:
    * Same iterative stratification directly over **rows** (ignoring `groups`) — **used ONLY for EXP-00C inflation check**.
  * `verify_splits(folds, groups, Y8, require_disjoint_groups=True)`:
    * Asserts every row appears in `test` **exactly once** across the 5 folds.
    * Asserts `train`, `val`, `test` are disjoint in every fold.
    * If `require_disjoint_groups=True`, asserts zero group intersection between `train`, `val`, and `test`.
    * Prints positives per label in each test fold (and warns if any fold has 0 positives for a label).
* **Outputs:**
  * `cache/splits/cv_grouped_seed42.json`
  * `cache/splits/cv_random_seed42.json`
  * `cache/groups.npy`
* **Done when (`tests/test_splits.py`):** `verify_splits` passes with zero group overlap on `cv_grouped_seed42.json` and every fold has ≥ 1 positive for all 8 labels (including `flash_loan_attack`).

---

### Chunk 00.8 — Multi-Label Metrics & Inner-Val Threshold Decoding
* **Goal:** Implement the exact 8-label metric suite and leak-free threshold tuning shared across all experiments.
* **Files to create:**
  * `defi_ml/common/decoding.py`
  * `defi_ml/common/metrics.py`
* **Common functions in `decoding.py`:**
  * `tune_thresholds(P7_val: np.ndarray, Y7_val: np.ndarray, grid=np.linspace(0.05, 0.95, 91)) -> np.ndarray[7]`:
    * For each attack column `j ∈ 0..6`, pick threshold `t` maximizing `f1_score(Y7_val[:, j], P7_val[:, j] >= t, zero_division=0)`. If `Y7_val[:, j].sum() == 0`, return `0.5`.
  * `decode_predictions(P7: np.ndarray, thr7: np.ndarray) -> np.ndarray[int8]` `(N, 8)`:
    * `Y7_hat = (P7 >= thr7[None, :]).astype(np.int8)`
    * `y_benign_hat = (Y7_hat.sum(axis=1) == 0).astype(np.int8)`
    * Return `np.column_stack([y_benign_hat, Y7_hat])`.
  * `probs_to_P8(P7: np.ndarray) -> np.ndarray[float32]` `(N, 8)`:
    * `p_benign = np.prod(1.0 - np.clip(P7, 0.0, 1.0), axis=1)`
    * Return `np.column_stack([p_benign, P7])`.
* **Common functions in `metrics.py`:**
  * `multilabel_report(Y_true8, Y_pred8, P8) -> dict`:
    * Primary: `macro_f1_8` (mean F1 over all 8 labels of `LABELS8`).
    * Secondary: `macro_f1_attack7`, `micro_f1`, `weighted_f1`, `samples_f1`, `mAP_8` (mean AP over labels present), `macro_roc_auc`, `subset_accuracy`, `hamming_loss`, `benign_vs_attack_f1`, and `per_label` dict (`precision, recall, f1, ap, support` for every label in `LABELS8`).
  * `bootstrap_ci(Y_true8, Y_pred8, groups, n_boot=2000, seed=42) -> tuple[float, float]`:
    * Resamples **unique groups** with replacement and computes 2.5th / 97.5th percentiles of `macro_f1_8`.
  * `fold_summary(fold_reports: list[dict]) -> dict` (mean ± std across folds for scalar metrics).
* **Done when (`tests/test_metrics.py`):** Unit tests on synthetic arrays verify `decode_predictions` always gives `benign=1` iff all 7 attacks are `0`, and `multilabel_report` matches `sklearn.metrics` to `1e-6`.

---

### Chunk 00.9 — Generic CV Runner, Utilities & Leaderboard Reporter
* **Goal:** Create the single reusable `run_cv(...)` engine and result saver that EXP-00 and all future experiments call.
* **Files to create:**
  * `defi_ml/common/utils.py` (`set_seed`, `env_info`, `Timer`, `get_logger`)
  * `defi_ml/common/training.py` (`run_cv`, `BinaryRelevanceLGBM` simple wrapper)
  * `defi_ml/common/reporting.py` (`save_results`, `update_leaderboard`)
* **Common function `run_cv(exp_id, variant, fit_predict_fn, splits, Y8, groups, out_dir)`:**
  1. Allocates OOF `P7` `(N, 7)`, `Y8_hat` `(N, 8)`, `tested` `(N,)`, `thresholds_per_fold` `(5, 7)`.
  2. For each fold `{fold, train, val, test}`:
     * Calls `P7_val, P7_test = fit_predict_fn(train, val, test)`.
     * Tunes `thr7 = tune_thresholds(P7_val, Y8[val, 1:])` on **inner val only**.
     * Decodes `Y8_test_hat = decode_predictions(P7_test, thr7)`.
     * Stores OOF arrays and computes `fold_report = multilabel_report(Y8[test], Y8_test_hat, probs_to_P8(P7_test))`.
  3. Computes pooled OOF `multilabel_report`, `fold_summary`, and `bootstrap_ci`.
  4. Returns a `CVResult` dict ready for `save_results(...)`.
* **Common function `save_results(exp_dir, cfg, cv_result, extra=None)`:**
  * Writes `report.json`, `per_label.csv`, `fold_metrics.csv`, `oof_seed42.npz`, `env.json`, and appends one row to `results/leaderboard.csv`.
* **Done when:** Smoke test with a dummy `fit_predict_fn` returning random probabilities produces all 5 files and appends a valid row to `results/leaderboard.csv`.

---

### Chunk 00.10 — EXP-00A: Trivial Baselines
* **Goal:** Establish the true zero-intelligence floor on the 254-row imbalanced demo dataset under grouped 5-fold CV.
* **File to create:** `defi_ml/experiments/exp00_audit_leakage_probe.py` (function `run_trivial_baselines(...)`)
* **3 Sub-runs (all via `run_cv` on `cv_grouped_seed42.json`):**
  1. `exp00a_all_benign`: predicts `P7 = 0.0` everywhere → always predicts `benign=1`, all attacks `0`.
  2. `exp00a_prior_sampling`: estimates training-fold prevalence `p_j = Y7[train, j].mean()` and draws Bernoulli(`p_j`) with fixed seed.
  3. `exp00a_most_frequent_combo`: finds the most common label vector in `Y8[train]` and predicts it for every test contract.
* **Outputs:** `results/exp00/exp00a_*/report.json` + leaderboard rows.
* **Done when:** All 3 baselines complete cleanly and `macro_f1_8` is recorded (expected ~0.04–0.15).

---

### Chunk 00.11 — EXP-00B: Forbidden-Feature Leakage Probe
* **Goal:** Prove empirically how dangerously high an accuracy/F1 a leaky pipeline could achieve using **ONLY forbidden shortcut features** (justifying §3 of `README1.md` for the Q1 paper!).
* **File to edit:** `defi_ml/experiments/exp00_audit_leakage_probe.py` (function `run_leakage_probe(...)`)
* **Forbidden probe feature extractor (kept strictly inside `exp00_audit_leakage_probe.py`, NEVER added to `common/features.py`):**
  For each of the 254 contracts, compute ONLY these 10 forbidden features:
  1. `has_source` (0/1)
  2. `contract_name_is_null` (0/1)
  3. `addr_leading_zeros` (count of leading `'0'` hex chars after `0x`)
  4. `addr_trailing_zeros` (count of trailing `'0'` hex chars)
  5. `balance_eth` (log1p)
  6. `first_tx_timestamp` (raw unix timestamp — era leak)
  7. `data_is_partial` (0/1)
  8. `mean_gas_price_gwei` (computed by streaming `transactions/<addr>.json` — era leak)
  9. `has_push0_opcode` (whether opcode `0x5f` appears in stripped bytecode — post-2023 Shanghai era leak)
  10. `cbor_metadata_len` (from `strip_metadata` — compiler fingerprint)
* **Sub-runs (via `run_cv` on `cv_grouped_seed42.json`):**
  1. `exp00b_all_forbidden`: LightGBM BinaryRelevance (`n_estimators=200, learning_rate=0.05, num_leaves=15`, per-label `scale_pos_weight`) trained on **all 10 forbidden features**.
  2. **Single-feature probe table:** train LightGBM on each of the 10 forbidden features **one at a time**; save sorted table `(feature, macro_f1_8, mAP_8, top_leaked_class)` to `results/exp00/leakage_probe_single_features.csv`.
* **Expected insight:** `has_source` + `first_tx_timestamp` + `addr_leading_zeros` + `mean_gas_price_gwei` alone will score shockingly high (likely Macro-F1 ~0.55–0.75+) without seeing a single legitimate behavioral or code feature — a killer Q1 ablation table!
* **Done when:** `results/exp00/exp00b_all_forbidden/report.json` and `results/exp00/leakage_probe_single_features.csv` are saved.

---

### Chunk 00.12 — EXP-00C: Clone-Split Inflation Probe & EXP-00 Final Summary
* **Goal:** Quantify exact score inflation caused by naive random splitting vs. clone+deployer grouped splitting on the imbalanced 254-row demo, and compile a clean `exp00_summary.md`.
* **File to edit:** `defi_ml/experiments/exp00_audit_leakage_probe.py` (function `run_split_inflation_probe(...)` + `write_exp00_summary(...)`)
* **Steps:**
  1. Build the lightweight safe feature matrix `X_safe` using `SAFE_EXP00_FEATURES` (19 allowed numeric columns, `log1p`-scaled on counts). Call `assert_no_forbidden(SAFE_EXP00_FEATURES)` first!
  2. Run the exact same LightGBM BinaryRelevance model (`n_estimators=200, learning_rate=0.05, num_leaves=15`, per-label `scale_pos_weight`) under:
     * `exp00c_safe_grouped` using `cache/splits/cv_grouped_seed42.json` (**honest**)
     * `exp00c_safe_random` using `cache/splits/cv_random_seed42.json` (**leaky random**)
  3. Compute `inflation_delta = random_report["macro_f1_8"] - grouped_report["macro_f1_8"]` overall and per label (save to `results/exp00/split_inflation.json`).
  4. Write `results/exp00/exp00_summary.md` containing:
     * Imbalance verification table (Full 68k vs Demo 254)
     * Audit highlights (file completeness, destroyed/zero-tx/EIP-1167 counts, cross-class `code_group` count)
     * Trivial baselines table (`exp00a`)
     * Forbidden-feature leakage table (`exp00b` all + single-feature ranking)
     * Grouped vs. Random split inflation table (`exp00c`, overall + per-label)
* **Done when:** `results/exp00/exp00_summary.md` and `results/leaderboard.csv` exist, all pytest unit tests pass, and **zero forbidden features** entered `exp00c`.

---

## 2. Kaggle Execution Flow (Copy-Paste Outline for the Coding Agent)

On Kaggle (Internet ON, `dataset_demo` and `etherscan_candidates.csv` attached via **Add Input**):

```bash
# 1. Install minimal EXP-00 dependencies (fast, < 30s)
pip install -q iterative-stratification ijson lightgbm pyyaml pytest

# 2. Run unit tests first
pytest defi_ml/tests/ -v

# 3. Run Stage S1 (8-label join + 254-row full-imbalance subsampling)
python -m defi_ml.scripts.s1_build_labels --config defi_ml/configs/exp00_demo_imbalanced.yaml

# 4. Run Stage S2 (data integrity & cross-class audit)
python -m defi_ml.scripts.s2_audit --config defi_ml/configs/exp00_demo_imbalanced.yaml

# 5. Run Stage S4 (freeze honest grouped + leaky random 5-fold splits)
python -m defi_ml.scripts.s4_make_splits --config defi_ml/configs/exp00_demo_imbalanced.yaml

# 6. Run EXP-00 (00A trivial + 00B leakage probe + 00C split inflation + summary)
python -m defi_ml.experiments.exp00_audit_leakage_probe --config defi_ml/configs/exp00_demo_imbalanced.yaml
```

---

## 3. Quick Verification Checklist for EXP-00 Sign-Off

| Check | Expected Result |
|---|---|
| `exploit_contract` present anywhere? | **No** (`0` rows, `0` columns) |
| Imbalanced demo row count | **254** (`44, 14, 45, 45, 45, 11, 5, 45`) |
| Max class-share deviation vs full 68,017 pool | **≤ 0.2%** |
| Group overlap across `train / val / test` in `cv_grouped_seed42.json` | **0** |
| Positives per label in every test fold of `cv_grouped_seed42.json` | **≥ 1** for all 8 labels |
| Thresholds tuned on outer test fold? | **Never** (inner validation only) |
| Forbidden features inside `exp00c`? | **0** (`assert_no_forbidden` enforced) |
| All common functions reusable by `EXP-01`…`EXP-16`? | **Yes** (`config, labels, imbalance, io_utils, bytecode, registry, splits, decoding, metrics, training, reporting, utils`) |
