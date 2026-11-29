# ============================================================
# EXP-00 | STEP 5B: EDA & Leakage-Free Preprocessing Check
#   - Label distribution & multi-label co-occurrence matrix
#   - Missing / Inf / zero / outlier / skewness audit on safe features
#   - Bias & confounder EDA by class (source rate, era, 10k cap, clones)
#   - Clean EDA plots saved to RESULT_DIR/eda_plots/
#   - Fold-safe preprocessing helper (fit on train fold ONLY)
# ============================================================

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reload from cache if kernel restarted
if "work_df" not in globals() or "GROUPED_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)
    with open(os.path.join(SPLIT_DIR, "cv_random_seed42.json"), "r", encoding="utf-8") as f:
        RANDOM_FOLDS = json.load(f)

if "SAFE_EXP00_FEATURES" not in globals():
    SAFE_EXP00_FEATURES = [
        "bytecode_size", "effective_code_size", "opcode_count", "unique_opcode_count",
        "total_tx_count", "failed_tx_count", "failed_tx_ratio", "internal_tx_count",
        "erc20_tx_count", "erc721_tx_count", "erc1155_tx_count",
        "unique_senders_count", "unique_receivers_count", "unique_method_ids_count",
        "approval_count", "zero_value_tx_count", "total_value_in_eth",
        "total_value_out_eth", "active_span_days",
    ]

EDA_DIR = os.path.join(RESULT_DIR, "eda_plots")
os.makedirs(EDA_DIR, exist_ok=True)

# 1. Confirm which safe numeric features exist in workable_audited.csv
SAFE_COLS = [c for c in SAFE_EXP00_FEATURES if c in work_df.columns]
MISSING_SAFE = [c for c in SAFE_EXP00_FEATURES if c not in work_df.columns]
print(f"Dataset shape: {work_df.shape} | Safe features found: {len(SAFE_COLS)}/{len(SAFE_EXP00_FEATURES)}")
if MISSING_SAFE:
    print("  Note - safe columns not in CSV:", MISSING_SAFE)

# 2. Label distribution & multi-label co-occurrence
print("\n=== 1. LABEL DISTRIBUTION & MULTI-LABEL OVERLAP ===")
label_rows = []
for j, name in enumerate(LABELS8):
    pos = int(Y8[:, j].sum())
    label_rows.append({"label": name, "positives": pos, "pct": round(100.0 * pos / len(work_df), 2)})
print(pd.DataFrame(label_rows).to_string(index=False))

attack_counts = Y7.sum(axis=1)
print("\nActive attack labels per contract (0 = benign, >=2 = multi-label):")
print(pd.Series(attack_counts).value_counts().sort_index().to_string())

co_mat = pd.DataFrame(Y8.T @ Y8, index=LABELS8, columns=[c[:10] for c in LABELS8])
co_mat.to_csv(os.path.join(RESULT_DIR, "eda_cooccurrence.csv"))
print("\nMulti-label Co-Occurrence Matrix (diagonal = total positives):")
print(co_mat.to_string())

# 3. Data quality & skewness audit on SAFE_COLS
print("\n=== 2. DATA QUALITY & SKEWNESS AUDIT (SAFE FEATURES) ===")
qual_rows = []
SKEWED_COLS = []
for col in SAFE_COLS:
    s = pd.to_numeric(work_df[col], errors="coerce")
    vals = s.to_numpy(dtype=float)
    n_nan = int(np.isnan(vals).sum())
    n_inf = int(np.isinf(vals).sum())
    clean = vals[np.isfinite(vals)]
    n_neg = int((clean < 0).sum())
    zero_pct = round(100.0 * float((clean == 0).mean()), 1) if len(clean) > 0 else 0.0
    skew_raw = float(pd.Series(clean).skew()) if len(clean) > 2 else 0.0

    if len(clean) > 2 and n_neg == 0:
        skew_log = float(pd.Series(np.log1p(clean)).skew())
    else:
        skew_log = np.nan

    needs_log = (n_neg == 0) and (abs(skew_raw) > 2.0)
    if needs_log:
        SKEWED_COLS.append(col)

    qual_rows.append({
        "feature": col,
        "nan": n_nan,
        "inf": n_inf,
        "neg": n_neg,
        "zero_%": zero_pct,
        "median": round(float(np.median(clean)), 2) if len(clean) else np.nan,
        "p95": round(float(np.percentile(clean, 95)), 2) if len(clean) else np.nan,
        "max": round(float(np.max(clean)), 2) if len(clean) else np.nan,
        "skew_raw": round(skew_raw, 2),
        "skew_log1p": round(skew_log, 2) if pd.notna(skew_log) else np.nan,
        "use_log1p": needs_log,
    })

qual_df = pd.DataFrame(qual_rows)
qual_df.to_csv(os.path.join(RESULT_DIR, "eda_feature_quality.csv"), index=False)
print(qual_df.to_string(index=False))
print(f"\nHeavy-skew features flagged for log1p ({len(SKEWED_COLS)}): {SKEWED_COLS}")

# 4. Per-class profile & confounder/leakage check
print("\n=== 3. PER-CLASS PROFILE & CONFOUNDER CHECK ===")
grp_sizes = pd.Series(GROUPS).map(pd.Series(GROUPS).value_counts()).to_numpy()
prof_rows = []
for j, name in enumerate(LABELS8):
    mask = Y8[:, j] == 1
    sub = work_df[mask]
    has_src_pct = round(100.0 * float(sub["has_source"].astype(bool).mean()), 1) if "has_source" in sub.columns else np.nan
    part_pct = round(100.0 * float(sub["data_is_partial"].astype(bool).mean()), 1) if "data_is_partial" in sub.columns else np.nan
    clone_pct = round(100.0 * float((grp_sizes[mask] >= 2).mean()), 1)
    med_yr = int(sub["creation_year"].median()) if "creation_year" in sub.columns else np.nan
    med_tx = round(float(sub["total_tx_count"].median()), 1) if "total_tx_count" in sub.columns else np.nan
    med_bc = round(float(sub["bytecode_size"].median()), 1) if "bytecode_size" in sub.columns else np.nan
    med_op = round(float(sub["opcode_count"].median()), 1) if "opcode_count" in sub.columns else np.nan
    prof_rows.append({
        "class": name,
        "n_pos": int(mask.sum()),
        "has_source_%": has_src_pct,
        "partial_10k_%": part_pct,
        "in_clone_%": clone_pct,
        "med_year": med_yr,
        "med_tx": med_tx,
        "med_bc_bytes": med_bc,
        "med_opcodes": med_op,
    })

prof_df = pd.DataFrame(prof_rows)
prof_df.to_csv(os.path.join(RESULT_DIR, "eda_class_profile.csv"), index=False)
print(prof_df.to_string(index=False))

# 5. Plot Figure 1: Labels, Co-occurrence, and Leakage Confounders
short_names = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1A: Positive counts per class
ax = axes[0, 0]
pos_vals = [int(Y8[:, j].sum()) for j in range(len(LABELS8))]
ax.barh(short_names[::-1], pos_vals[::-1], color="#3b82f6")
for i, v in enumerate(pos_vals[::-1]):
    ax.text(v + 0.8, i, str(v), va="center", fontsize=9)
ax.set_title("Multi-Label Positive Counts (N = 277)")
ax.set_xlabel("Positive Contracts")

# 1B: Co-occurrence heatmap
ax = axes[0, 1]
mat = Y8.T @ Y8
im = ax.imshow(mat, cmap="Blues")
ax.set_xticks(range(len(short_names)))
ax.set_yticks(range(len(short_names)))
ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(short_names, fontsize=8)
for r in range(len(short_names)):
    for c in range(len(short_names)):
        if mat[r, c] > 0:
            color = "white" if mat[r, c] > mat.max() * 0.55 else "black"
            ax.text(c, r, str(mat[r, c]), ha="center", va="center", color=color, fontsize=8)
ax.set_title("Multi-Label Co-Occurrence Matrix")

# 1C: Confounder rates (has_source % & partial_10k %) by class
ax = axes[1, 0]
x = np.arange(len(short_names))
w = 0.38
ax.bar(x - w / 2, prof_df["has_source_%"], width=w, label="has_source %", color="#ef4444")
ax.bar(x + w / 2, prof_df["partial_10k_%"], width=w, label="partial_10k %", color="#f59e0b")
ax.set_xticks(x)
ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Percent (%)")
ax.set_ylim(0, 110)
ax.set_title("Confounder Bias by Class (Why These Are Forbidden)")
ax.legend()

# 1D: Creation year distribution by class
ax = axes[1, 1]
year_groups = [work_df.loc[Y8[:, j] == 1, "creation_year"].dropna().to_numpy() for j in range(len(LABELS8))]
ax.boxplot(year_groups, vert=True)
ax.set_xticks(range(1, len(short_names) + 1))
ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Creation Year")
ax.set_title("Temporal Era Skew by Class (Forbidden Timestamp Signal)")

plt.tight_layout()
fig1_path = os.path.join(EDA_DIR, "eda_01_labels_and_confounders.png")
plt.savefig(fig1_path, dpi=150)
plt.show()

# 6. Plot Figure 2: Feature Skewness, Distributions & Clone Groups
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 2A: Raw vs log1p skewness
ax = axes[0, 0]
plot_q = qual_df.dropna(subset=["skew_log1p"]).sort_values("skew_raw", ascending=True)
y_pos = np.arange(len(plot_q))
ax.barh(y_pos - 0.18, plot_q["skew_raw"], height=0.35, label="Raw skew", color="#94a3b8")
ax.barh(y_pos + 0.18, plot_q["skew_log1p"], height=0.35, label="After log1p", color="#10b981")
ax.axvline(2.0, color="#ef4444", linestyle="--", linewidth=1, label="Skew = 2")
ax.set_yticks(y_pos)
ax.set_yticklabels(plot_q["feature"], fontsize=8)
ax.set_title("Feature Skewness: Raw vs After log1p")
ax.legend(fontsize=8)

# 2B: log1p(total_tx_count) by class
ax = axes[0, 1]
tx_groups = [np.log1p(np.clip(work_df.loc[Y8[:, j] == 1, "total_tx_count"].fillna(0).to_numpy(), 0, None)) for j in range(len(LABELS8))]
ax.boxplot(tx_groups)
ax.set_xticks(range(1, len(short_names) + 1))
ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("log1p(total_tx_count)")
ax.set_title("Transaction Volume by Class (log1p)")

# 2C: log1p(bytecode_size) by class
ax = axes[1, 0]
bc_groups = [np.log1p(np.clip(work_df.loc[Y8[:, j] == 1, "bytecode_size"].fillna(0).to_numpy(), 0, None)) for j in range(len(LABELS8))]
ax.boxplot(bc_groups)
ax.set_xticks(range(1, len(short_names) + 1))
ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("log1p(bytecode_size)")
ax.set_title("Bytecode Size by Class (log1p)")

# 2D: Clone group size distribution
ax = axes[1, 1]
gs_counts = pd.Series(GROUPS).value_counts().value_counts().sort_index()
ax.bar(gs_counts.index.astype(str), gs_counts.values, color="#6366f1")
for i, v in enumerate(gs_counts.values):
    ax.text(i, v + 1.5, str(v), ha="center", fontsize=9)
ax.set_xlabel("Contracts per Union-Find Clone Group")
ax.set_ylabel("Number of Groups")
ax.set_title("Clone Group Size Distribution (204 Groups)")

plt.tight_layout()
fig2_path = os.path.join(EDA_DIR, "eda_02_features_and_skewness.png")
plt.savefig(fig2_path, dpi=150)
plt.show()

print(f"\nSaved EDA plots to: {EDA_DIR}")


# 7. Reusable leakage-free tabular preprocessing helper (fit on TRAIN fold ONLY!)
def preprocess_fold(X_tr, X_va, X_te, col_names, log_cols=None, scale=False):
    X_tr = np.array(X_tr, dtype=np.float64, copy=True)
    X_va = np.array(X_va, dtype=np.float64, copy=True)
    X_te = np.array(X_te, dtype=np.float64, copy=True)

    # Replace +/-inf with NaN first
    for arr in (X_tr, X_va, X_te):
        arr[~np.isfinite(arr)] = np.nan

    # Median imputation fitted strictly on train fold
    for j in range(X_tr.shape[1]):
        col_tr = X_tr[:, j]
        valid = col_tr[~np.isnan(col_tr)]
        med = float(np.median(valid)) if len(valid) > 0 else 0.0
        for arr in (X_tr, X_va, X_te):
            bad = np.isnan(arr[:, j])
            if np.any(bad):
                arr[bad, j] = med

    # Apply log1p to right-skewed non-negative count/size features
    if log_cols:
        log_set = set(log_cols)
        for j, name in enumerate(col_names):
            if name in log_set:
                X_tr[:, j] = np.log1p(np.clip(X_tr[:, j], 0.0, None))
                X_va[:, j] = np.log1p(np.clip(X_va[:, j], 0.0, None))
                X_te[:, j] = np.log1p(np.clip(X_te[:, j], 0.0, None))

    # Optional standardization fitted strictly on train fold (for linear/neural models)
    if scale:
        mean = X_tr.mean(axis=0)
        std = X_tr.std(axis=0)
        std[std == 0] = 1.0
        X_tr = (X_tr - mean) / std
        X_va = (X_va - mean) / std
        X_te = (X_te - mean) / std

    return X_tr, X_va, X_te


# Quick sanity test on Fold 0
X_safe_raw = work_df[SAFE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
f0 = GROUPED_FOLDS[0]
X_tr_p, X_va_p, X_te_p = preprocess_fold(
    X_safe_raw[f0["train"]], X_safe_raw[f0["val"]], X_safe_raw[f0["test"]],
    col_names=SAFE_COLS, log_cols=SKEWED_COLS, scale=True,
)
assert np.isfinite(X_tr_p).all() and np.isfinite(X_va_p).all() and np.isfinite(X_te_p).all(), "Non-finite values left!"
assert abs(float(X_tr_p.mean())) < 1e-6, "Train fold mean not centered!"
print(f"Preprocess sanity check passed on Fold 0: train={X_tr_p.shape}, val={X_va_p.shape}, test={X_te_p.shape}")
print("\nStep 5B (EDA & Preprocessing) OK!")
