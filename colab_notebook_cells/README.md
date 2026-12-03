# Colab Notebook Cells — Single-Seed Walkthrough

One Colab cell per file. Paste each into its own cell in a Colab Pro notebook
with an L4 GPU + High-RAM runtime and run them in order. Every cell leaves its
outputs in the Python namespace for later cells to reuse (no file I/O between
cells beyond what the pipeline already caches).

## Order

| # | File | Purpose | Needs training? | Approx. time |
|---|------|---------|------------------|--------------|
| 1 | `cell1_setup_load_cache.py` | Pulls the Stage 2 cache from a public Drive folder via `gdown`, loads features + event/opcode tensors, builds the 5-fold clone-grouped splits for seed 42. | No | 1–2 min (first run) / < 5 s (subsequent) |
| 2 | `cell2_model1_svm.py` | **Model 1 / 6** — Static TF-IDF Linear SVM at `t=0` (opcode + selector tokens; no transaction history). Reads cached Stage 4 `tv_svm` / `te_svm`, tunes per-class thresholds on inner-OOF, aggregates OOF, writes `results/model1_svm_*`. | No (uses cached preds) | ~45 s |
| 3 | `cell3_model2_gbdt.py` | **Model 2 / 6** — GBDT Suite (CatBoost + XGBoost + LightGBM logit-average) with Stage-1 benign-vs-attack gate. Reads cached Stage 4 `tv_gbdt` / `te_gbdt` / `tv_patt` / `te_patt`, tunes per-class thresholds *and* the Stage-1 gate on inner-OOF, decodes test fold (benign if gate shuts), writes `results/model2_gbdt_*`. | No (uses cached preds) | ~1–2 min |
| 4 | `cell4_model3_gbdt_svm.py` | **Model 3 / 6** — Classical GBDT + Static TF-IDF SVM convex logit blend (0.80 / 0.20). GBDT brings behavioural/domain signal, SVM brings bytecode/selector signal; Stage-1 gate re-tuned on the blended score. Writes `results/model3_gbdt_svm_*`. | No (uses cached preds) | ~1–2 min |
| 5 | `cell5_model4_deep.py` | **Model 4 / 6** — DeepEventTabNet alone (5-stream event BiGRU + tabular MLP + bytecode Conv1D). No Stage-1 gate; benign = no class fires, noisy-OR `1 - prod(1 - P_j)` as benign-ranking score. Reads cached Stage 5 `tv_deep` / `te_deep`. Writes `results/model4_deep_*`. | No (uses cached preds) | ~45–60 s |
| 6 | `cell6_model5_fusion.py` | **Model 5 / 6** — Grand Multimodal Fusion (GBDT + SVM + DeepEventTabNet). Per-label AP-optimal convex logit weights chosen on inner-OOF from `W3_GRID` (8 triples); multimodal Stage-1 gate `0.60 * p_att_cls + 0.40 * noisy_or(deep)`. Writes `results/model5_fusion_*`. | No (uses cached preds) | ~1–2 min |

| 6 | `cell6_model5_fusion.py` | **Model 5 / 6** — Grand Multimodal Fusion: per-label AP-optimal convex logit blend of GBDT + SVM + Deep from an 8-candidate weight grid. Combined Stage-1 gate `0.60 * classical_patt + 0.40 * noisy_or(deep)`. Writes `results/model5_fusion_*`. | No (uses cached preds) | ~2–3 min |
| 7 | `cell7_model6_fusion_xlabel.py` | **Model 6 / 6** — Grand Multimodal Fusion + Cross-Label Meta-Calibrator: same fusion + gate as Model 5, plus clone-grouped 4-fold logistic meta-calibrator over the 7 fused attack logits (`0.65 * fused + 0.35 * meta`). Writes `results/model6_fusion_xlabel_*`. | No (uses cached preds) | ~2–3 min |
| 8 | `cell8_summary_and_plots.py` | **Final Benchmark Summary & Champion Plot** — Aggregates Models 1–6 reports, computes 1,000-resample clone-grouped 95% bootstrap CIs for Models 5 & 6, selects the champion, writes `final_full_benchmark.csv` / `final_per_class_report.csv` / `final_report.json` / `final_per_class_performance.png`. | No (reads model outputs) | ~15–30 s |
| 9 | `cell9_robustness_rtf.py` | **Stage 7a: Q1 Robustness Suite (Protocols R, T, F)** — Rule-Proxy circularity ablation (Protocol R), Temporal drift `<=2022 -> >=2023` (Protocol T), and Leave-Largest-Clone-Families-Out `size>=3` (Protocol F). Writes `results/exp12_rtf_report.json`. | Yes (CatBoost GPU/CPU) | ~3–5 min |
| 10 | `cell10_robustness_early_detection.py` | **Stage 7b: Protocol E (Early-Detection Curve) + Q1 Robustness Plot** — Trains prefix-truncated `EarlyEventBiGRU` (`K = 1, 5, 10, 25, 50, All`) blended with `t=0` SVM, merges with Cell 9, writes `exp12e_early_detection_curve.csv` / `exp12_robustness_report.json` / `exp12_q1_robustness_suite.png`. | Yes (PyTorch L4 GPU) | ~4–6 min |
| 11 | `cell11_model_comparison_charts.py` | **All-Model Comparison Charts** — Reads Models 1–6 reports and renders a 2-panel comparison dashboard (Macro-F1 / mAP / Micro-F1 / Subset Acc grouped bars + Per-Class F1 heatmap), per-class grouped F1 bar chart, CSV table, and Markdown scoreboard. | No (reads model outputs) | ~5 s |
| 12 | `cell12_extra_ablation_models.py` | **All 10 Extra / Ablation Models (Resumable)** — Runs LightGBM, XGBoost, CatBoost, Static TF-IDF LR, Static CatBoost, ClassifierChainEnsemble (8 chains), DeepBytecodeNet, Event Transformer, Event BiGRU, and HybridNet on the same 5-fold clone-grouped split with live progress logs and per-model auto-resume. | Yes (GPU + CPU) | ~20–30 min |
| 13 | `cell13_gnn_models.py` | **Inductive GNN Models (G1 & G2)** — Pure-PyTorch Per-Contract Interaction Graph GAT (`EventGraphGAT` over 5-stream event graphs) + Inductive k-NN Contract-Similarity GNN (`GraphSAGE+GAT`, `k=16` strictly against `itr`). Live progress logs & auto-resume. | Yes (PyTorch L4 GPU) | ~6–10 min |
| 14 | `cell14_hybrid_defi_graph_moe.py` | **Champion Hybrid: `DeFi-GraphMoE`** — Stage A trains 4-branch `DeFiGraphTabNet` (BiGRU→GATv2 Event Graph + Multi-Scale Bytecode Conv1D + Inductive k-NN GraphSAGE + Tabular MLP + Label-Query Attention, EMA, nested 3-fold inner-CV, cached per fold). Stage B fuses GBDT + SVM + DeepEventTabNet + DeFiGraphTabNet via a Regime-Aware MoE Stacker (LightGBM depth-3 + L2 LR) + Learned Multimodal Stage-1 Benign Gate. | Yes (PyTorch L4 GPU) | ~8–12 min |

All 10 single-seed walkthrough cells (Setup + 6 Benchmark Models + Summary/Plots + Stage 7 Robustness Protocols R/T/F/E) are complete.

## Scores so far (seed=42, 5-fold clone-grouped OOF)

| Model | Macro-F1 (present) | mAP | Subset acc |
|---|---|---|---|
| 1. Static TF-IDF Linear SVM (t=0) | 0.7771 | 0.8358 | 0.5977 |
| 2. GBDT Suite (CB+XGB+LGB) | _run pending_ | _run pending_ | _run pending_ |
| 3. Classical GBDT + Static SVM | _run pending_ | _run pending_ | _run pending_ |
| 4. DeepEventTabNet alone | _run pending_ | _run pending_ | _run pending_ |
| 5. Grand Multimodal Fusion | _run pending_ | _run pending_ | _run pending_ |
| 6. Grand Fusion + Cross-Label | _run pending_ | _run pending_ | _run pending_ |
| 5. Grand Multimodal Fusion | _run pending_ | _run pending_ | _run pending_ |
| 6. Grand Fusion + Cross-Label | _run pending_ | _run pending_ | _run pending_ |

## Conventions

- Single seed (42) only. Multi-seed runs are a later step.
- All intermediate artefacts live under `/content/defi_run/` on Colab local SSD.
- Per-fold prediction `.npz` files in `preds_classical/` and `preds_deep/`
  are reused automatically when a cell sees them on disk.
- Results land in `/content/defi_run/results/`.
