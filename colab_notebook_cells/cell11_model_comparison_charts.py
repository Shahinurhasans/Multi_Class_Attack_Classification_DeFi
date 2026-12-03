# ============================================================================
# CELL 11 -- ALL-MODEL COMPARISON CHARTS (MODELS 1-6)
#   Reads saved model{1..6}_*_report.json from RESULT_DIR and generates:
#     1. all_models_comparison_dashboard.png  (2-panel: Overall Metrics + Per-Class F1 Heatmap)
#     2. all_models_per_class_f1_bars.png     (Per-class grouped F1 bars across all 6 models)
#     3. all_models_comparison_table.csv      (Clean summary table)
#   Also prints a Markdown scoreboard ready to paste into README.md.
#
# Runs in ~5 s on CPU. Depends on Cell 1 globals + Cells 2-7 reports in RESULT_DIR.
# ============================================================================

import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

MODELS = [
    ("1. Static SVM\n(t=0)",           "1. Static TF-IDF Linear SVM (t=0)", "model1_svm"),
    ("2. GBDT Suite\n(CB+XGB+LGB)",    "2. GBDT Suite (CB+XGB+LGB)",        "model2_gbdt"),
    ("3. GBDT + SVM\n(0.80/0.20)",     "3. Classical GBDT + Static SVM",    "model3_gbdt_svm"),
    ("4. DeepEvent\nTabNet",           "4. DeepEventTabNet alone",          "model4_deep"),
    ("5. Grand\nFusion",               "5. Grand Multimodal Fusion",        "model5_fusion"),
    ("6. Fusion +\nCross-Label",       "6. Grand Fusion + Cross-Label",     "model6_fusion_xlabel"),
]

loaded = []
for short_lbl, full_lbl, prefix in MODELS:
    p = f"{RESULT_DIR}/{prefix}_report.json"
    if not os.path.exists(p):
        print(f"  [WARN] missing {p} -- skipping {full_lbl}")
        continue
    with open(p) as fp:
        loaded.append((short_lbl, full_lbl, prefix, json.load(fp)))

assert len(loaded) >= 2, "Need at least 2 model reports in RESULT_DIR to compare."

present_classes = [c for j, c in enumerate(LABELS8) if int(Y8[:, j].sum()) > 0]
short_classes = [
    c.replace("spam_impersonation_token", "spam_token")
     .replace("flash_loan_attack", "flash_loan")
     .replace("address_poisoning", "addr_poison")
    for c in present_classes
]

# --- 1. Summary DataFrame & Markdown scoreboard -----------------------------
rows = []
for _, full_lbl, _, rep in loaded:
    rows.append({
        "Model": full_lbl,
        "Macro-F1": rep["macro_f1_present"],
        "Micro-F1": rep["micro_f1"],
        "mAP": rep["mAP_present"],
        "Subset Acc": rep["subset_acc"],
        "Hamming Loss": rep["hamming_loss"],
    })
comp_df = pd.DataFrame(rows)
csv_path = f"{RESULT_DIR}/all_models_comparison_table.csv"
comp_df.to_csv(csv_path, index=False)

print("=== ALL-MODEL COMPARISON TABLE ===")
print(comp_df.to_string(index=False))

print("\n=== README.md SCOREBOARD (COPY-PASTE) ===")
print("| Model | Macro-F1 (present) | mAP | Subset acc |")
print("|---|---|---|---|")
for r in rows:
    print(f"| {r['Model']} | {r['Macro-F1']:.4f} | {r['mAP']:.4f} | {r['Subset Acc']:.4f} |")

# --- 2. Dashboard Figure: Overall Metrics (left) + Per-Class F1 Heatmap (right) ---
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Grouped bar chart of Macro-F1, mAP, Micro-F1, Subset Acc
ax = axes[0]
x = np.arange(len(loaded))
w = 0.20
metrics = [
    ("Macro-F1",   [r["Macro-F1"]   for r in rows], "#2563eb"),
    ("mAP",        [r["mAP"]        for r in rows], "#10b981"),
    ("Micro-F1",   [r["Micro-F1"]   for r in rows], "#f59e0b"),
    ("Subset Acc", [r["Subset Acc"] for r in rows], "#8b5cf6"),
]
for idx, (m_name, vals, col) in enumerate(metrics):
    offset = (idx - 1.5) * w
    bars = ax.bar(x + offset, vals, width=w, label=m_name, color=col, edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.2, rotation=90)

best_idx = int(np.argmax([r["Macro-F1"] for r in rows]))
ax.axvspan(best_idx - 0.45, best_idx + 0.45, color="#dbeafe", alpha=0.35, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels([m[0] for m in loaded], fontsize=8.5)
ax.set_ylim(0.0, 1.14)
ax.set_ylabel("Score (5-Fold Clone-Grouped OOF, seed=42)", fontsize=9.5)
ax.set_title(f"All-Model Benchmark Comparison (N = {N:,})", fontsize=11, fontweight="bold")
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.legend(loc="lower right", ncol=2, fontsize=8.5, framealpha=0.9)

# Panel B: Per-Class F1 Heatmap (Models x Classes)
ax = axes[1]
heat = np.array([
    [rep["per_label"][c]["f1"] for c in present_classes]
    for _, _, _, rep in loaded
])
im = ax.imshow(heat, cmap="YlGnBu", vmin=max(0.4, float(heat.min()) - 0.05), vmax=1.0, aspect="auto")
ax.set_xticks(np.arange(len(short_classes)))
ax.set_xticklabels(short_classes, rotation=32, ha="right", fontsize=8.5)
ax.set_yticks(np.arange(len(loaded)))
ax.set_yticklabels([m[0].replace("\n", " ") for m in loaded], fontsize=8.5)
ax.set_title("Per-Class F1 Heatmap Across All Models", fontsize=11, fontweight="bold")

thresh = (im.norm.vmin + im.norm.vmax) / 2.0
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat[i, j]
        is_col_best = (val >= heat[:, j].max() - 1e-4)
        ax.text(
            j, i, f"{val:.3f}",
            ha="center", va="center",
            fontsize=8,
            fontweight="bold" if is_col_best else "normal",
            color="white" if val > thresh else "#111827",
        )
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("F1 Score", fontsize=8.5)

plt.tight_layout()
dash_path = f"{RESULT_DIR}/all_models_comparison_dashboard.png"
plt.savefig(dash_path, dpi=200, bbox_inches="tight")
plt.show()

# --- 3. Per-Class Grouped F1 Bar Chart across all 6 models ------------------
fig, ax = plt.subplots(figsize=(13.5, 5.0))
xc = np.arange(len(short_classes))
n_m = len(loaded)
bw = 0.82 / n_m
palette = ["#64748b", "#3b82f6", "#0ea5e9", "#f59e0b", "#10b981", "#7c3aed"]
for i, (short_lbl, _, _, rep) in enumerate(loaded):
    vals = [rep["per_label"][c]["f1"] for c in present_classes]
    off = (i - (n_m - 1) / 2.0) * bw
    ax.bar(xc + off, vals, width=bw, label=short_lbl.replace("\n", " "),
           color=palette[i % len(palette)], edgecolor="white", linewidth=0.5)

ax.set_xticks(xc)
ax.set_xticklabels(short_classes, rotation=25, ha="right", fontsize=9.5)
ax.set_ylim(0.0, 1.08)
ax.set_ylabel("Per-Class F1 (5-Fold Clone-Grouped OOF)")
ax.set_title(f"Per-Class F1 Breakdown Across All 6 Models (N = {N:,}, seed={SEED})",
             fontsize=11.5, fontweight="bold")
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.legend(loc="lower right", ncol=3, fontsize=8.5, framealpha=0.92)
plt.tight_layout()
bars_path = f"{RESULT_DIR}/all_models_per_class_f1_bars.png"
plt.savefig(bars_path, dpi=200, bbox_inches="tight")
plt.show()

print(f"\n  saved: {csv_path}")
print(f"         {dash_path}")
print(f"         {bars_path}")
print("\n[OK] CELL 11 COMPARISON CHARTS DONE.")
