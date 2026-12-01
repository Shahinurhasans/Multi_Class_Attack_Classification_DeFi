# Full-Dataset Production Pipeline (`experiment/full_pipeline/`)

Ready-to-run Q1-grade multi-label Ethereum smart-contract attack classification pipeline (8 classes; `exploit_contract` dropped), built directly from our verified **EXP-00 → EXP-13** benchmark (`0.8729` Macro-F1 / `0.9241` mAP / `0.8123` exact-match accuracy on only 277 demo contracts under zero-leakage clone-grouped 5-fold CV).

## Files
- `step01_config_and_labels.py` — Auto-discovers full or demo dataset, drops `exploit_contract`, joins/verifies 8-class multi-labels, auto-scales compute profile (`bf16` + 3 seeds × 5 folds on H100/A100 for `N >= 5000`; `fp16` + 1 seed on demo).
- `step02_extract_all_features_parallel.py` — Multi-core (`ProcessPoolExecutor`) extraction of all **132 verified zero-leakage tabular features** (78 behavioral A–H + 32 targeted attack-mechanic domain + 22 top static bytecode/selector), opcode/selector TF-IDF corpora, `[N, MAX_OP_LEN]` opcode tensors, and 5-stream chronological event sequences (`normal`, `internal`, `erc-20`, `erc-721`, `erc-1155`; `failed_transactions` excluded).
- `step03_clone_groups_and_splits.py` — Union-Find clone grouping (`effective_code_group + creator + impl_addr + eip1167_target`), frozen clone-grouped 5-fold CV splits (0 group overlap verified), fold-safe preprocessing, Max-Margin Midpoint Thresholding, and Stage-1 Gated Decoding.
- `step04_train_classical_and_svm.py` — Resumable per-fold Nested 4-Fold Full-TrainVal training of **CatBoost (auto-GPU)**, **XGBoost (GPU)**, **LightGBM**, **Sparse Static TF-IDF Calibrated SVM**, and **Stage-1 Benign-vs-Attack Gate**.
- `step05_train_deep_gpu.py` — Resumable per-fold GPU training (`bf16`/`fp16` AMP + Asymmetric Loss) of **DeepEventTabNet** (5-Stream Event BiGRU + Residual TabularMLP + Bytecode Conv1D).
- `step06_grand_ensemble_and_q1_report.py` — Per-label logit-space fusion + Clone-Grouped Cross-Label Meta-Calibrator + Max-Margin Thresholding + Multimodal Stage-1 Gate + multi-seed Q1 summary tables & figures.
- `master_full.ipynb` — Complete standalone Jupyter/Kaggle/Colab notebook combining Steps 1–6 in order.

## Running on Kaggle / Colab / H100
1. Upload `master_full.ipynb` (or run `step01..step06` sequentially).
2. Attach your dataset directory containing `master_full_dataset.csv` (plus per-class JSON folders) and `etherscan_candidates.csv`, or set environment variables:
   - `DEFI_RAW_DIR` — path to dataset root
   - `DEFI_CANDIDATES_CSV` — path to `etherscan_candidates.csv`
   - `DEFI_WORK_DIR` — output cache & results directory
3. All heavy stages (`step02`, `step04`, `step05`) automatically checkpoint and resume cleanly if a session restarts.
