# ============================================================
# EXP-00 | STEP 8 (EXP-00C): Clone-Split Inflation Probe & Final Summary
#   - Uses ONLY clean safe features (drops 2 all-zero columns from EDA)
#   - Guards against forbidden features via check_no_forbidden()
#   - Runs identical GPU XGBoost on GROUPED_FOLDS vs RANDOM_FOLDS
#   - Measures exact fake inflation (Delta = Random - Grouped)
#   - Writes final EXP-00 summary report & prints leaderboard.csv
# ============================================================

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reload from cache if kernel restarted
if "work_df" not in globals() or "GROUPED_FOLDS" not in globals() or "RANDOM_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)
    with open(os.path.join(SPLIT_DIR, "cv_random_seed42.json"), "r", encoding="utf-8") as f:
        RANDOM_FOLDS = json.load(f)

if "FORBIDDEN_FEATURES" not in globals():
    FORBIDDEN_FEATURES = {
        "address", "addr_leading_zeros", "addr_trailing_zeros",
        "has_source", "contract_name", "contract_name_is_null", "n_source_files",
        "compiler_version", "source_language", "is_proxy", "implementation_found_by",
        "candidate_year", "candidate_evidence", "candidate_priority",
        "class_name", "label", "labels", "num_labels",
        "data_is_partial", "window_end_block", "collected_at_utc",
        "balance_eth", "balance_wei",
        "first_tx_timestamp", "last_tx_timestamp", "creation_ts", "creation_year",
        "account_age_days", "mean_gas_price_gwei",
        "cbor_meta_len", "has_push0_opcode",
        "code_group", "effective_code_group", "creator", "impl_addr", "eip1167_target",
        "tokenName", "tokenSymbol",
    }

if "check_no_forbidden" not in globals():
    def check_no_forbidden(feature_names):
        bad = [n for n in feature_names if n in FORBIDDEN_FEATURES or n.startswith("y_")]
        if bad:
            raise ValueError(f"Forbidden leakage features detected: {bad}")

# 1. Select active safe features (drop the 2 all-zero columns found in EDA)
DEAD_ZERO_COLS = {"unique_receivers_count", "total_value_out_eth"}
SAFE_BASE_COLS = [
    "bytecode_size", "effective_code_size", "opcode_count", "unique_opcode_count",
    "total_tx_count", "failed_tx_count", "failed_tx_ratio", "internal_tx_count",
    "erc20_tx_count", "erc721_tx_count", "erc1155_tx_count",
    "unique_senders_count", "unique_method_ids_count",
    "approval_count", "zero_value_tx_count", "total_value_in_eth", "active_span_days",
]
SAFE_CLEAN_COLS = [c for c in SAFE_BASE_COLS if c in work_df.columns and c not in DEAD_ZERO_COLS]
check_no_forbidden(SAFE_CLEAN_COLS)

LOG1P_COLS = [
    "failed_tx_count", "failed_tx_ratio", "internal_tx_count",
    "erc20_tx_count", "erc721_tx_count", "erc1155_tx_count",
    "unique_senders_count", "unique_method_ids_count",
    "approval_count", "zero_value_tx_count", "total_value_in_eth",
]

X_safe = work_df[SAFE_CLEAN_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
print(f"Running EXP-00C on {len(SAFE_CLEAN_COLS)} verified SAFE features (0 forbidden, 2 dead zero cols dropped)")


# 2. Fold-safe preprocessing + GPU XGBoost runner
def safe_xgb_fold_fn(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_safe[tr], X_safe[va], X_safe[te],
        col_names=SAFE_CLEAN_COLS, log_cols=LOG1P_COLS, scale=False,
    )
    return fit_predict_xgb_gpu(X_tr, Y7[tr], X_va, Y7[va], X_te, seed=SEED)


# 3. Evaluate on HONEST Grouped 5-Fold CV vs LEAKY Random 5-Fold CV
res_grouped = run_cv("exp00c_safe_grouped", safe_xgb_fold_fn, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp00c_safe_grouped", "grouped_cv", "xgb_safe_17", res_grouped)

res_random = run_cv("exp00c_safe_random", safe_xgb_fold_fn, RANDOM_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp00c_safe_random", "random_cv_LEAKY", "xgb_safe_17", res_random)

pg = res_grouped["pooled"]
pr = res_random["pooled"]
delta_macro = round(pr["macro_f1_8"] - pg["macro_f1_8"], 4)
delta_map = round(pr["mAP_8"] - pg["mAP_8"], 4)
delta_acc = round(pr["subset_acc"] - pg["subset_acc"], 4)

print("\n=== EXP-00C: HONEST GROUPED CV vs LEAKY RANDOM CV (SAME 17 SAFE FEATURES) ===")
comp_overall = pd.DataFrame([
    {
        "split": "Honest Grouped 5-Fold CV",
        "macro_f1_8": pg["macro_f1_8"],
        "ci95": res_grouped["ci95"],
        "macro_f1_attack7": pg["macro_f1_attack7"],
        "mAP_8": pg["mAP_8"],
        "micro_f1": pg["micro_f1"],
        "subset_acc": pg["subset_acc"],
        "hamming": pg["hamming_loss"],
    },
    {
        "split": "Leaky Random 5-Fold CV",
        "macro_f1_8": pr["macro_f1_8"],
        "ci95": res_random["ci95"],
        "macro_f1_attack7": pr["macro_f1_attack7"],
        "mAP_8": pr["mAP_8"],
        "micro_f1": pr["micro_f1"],
        "subset_acc": pr["subset_acc"],
        "hamming": pr["hamming_loss"],
    },
])
print(comp_overall.to_string(index=False))
print(f"\nClone-Leakage Inflation Delta (Random - Grouped): Macro-F1 = {delta_macro:+.4f} | mAP = {delta_map:+.4f} | Subset Acc = {delta_acc:+.4f}")

# 4. Per-class comparison table (showing clone rate vs inflation delta)
grp_sizes = pd.Series(GROUPS).map(pd.Series(GROUPS).value_counts()).to_numpy()
cls_rows = []
for j, lbl in enumerate(LABELS8):
    mask = Y8[:, j] == 1
    clone_pct = round(100.0 * float((grp_sizes[mask] >= 2).mean()), 1)
    gf1 = pg["per_label"][lbl]["f1"]
    rf1 = pr["per_label"][lbl]["f1"]
    gap = pg["per_label"][lbl]["ap"]
    rap = pr["per_label"][lbl]["ap"]
    cls_rows.append({
        "class": lbl,
        "n_pos": int(mask.sum()),
        "in_clone_%": clone_pct,
        "grouped_f1": gf1,
        "random_f1": rf1,
        "delta_f1": round(rf1 - gf1, 4),
        "grouped_ap": gap,
        "random_ap": rap,
    })

cls_comp_df = pd.DataFrame(cls_rows)
cls_comp_df.to_csv(os.path.join(RESULT_DIR, "exp00c_split_inflation_per_class.csv"), index=False)
print("\n=== PER-CLASS F1: HONEST GROUPED vs LEAKY RANDOM ===")
print(cls_comp_df.to_string(index=False))

# 5. Plot Grouped vs Random F1 per class
EDA_DIR = os.path.join(RESULT_DIR, "eda_plots")
os.makedirs(EDA_DIR, exist_ok=True)
short_names = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(short_names))
w = 0.36
ax.bar(x - w / 2, cls_comp_df["grouped_f1"], width=w, label=f"Honest Grouped CV (Macro-F1={pg['macro_f1_8']:.4f})", color="#2563eb")
ax.bar(x + w / 2, cls_comp_df["random_f1"], width=w, label=f"Leaky Random CV (Macro-F1={pr['macro_f1_8']:.4f})", color="#ef4444")
for i in range(len(short_names)):
    d = cls_comp_df.loc[i, "delta_f1"]
    top = max(cls_comp_df.loc[i, "grouped_f1"], cls_comp_df.loc[i, "random_f1"])
    ax.text(i, top + 0.02, f"{d:+.2f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("F1 Score")
ax.set_title(f"EXP-00C: Clone-Split Inflation Probe (Delta Macro-F1 = {delta_macro:+.4f})")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "exp00c_grouped_vs_random.png"), dpi=150)
plt.show()

# 6. Print full EXP-00 Leaderboard & save markdown summary
lb_path = os.path.join(RESULT_DIR, "leaderboard.csv")
lb_df = pd.read_csv(lb_path)
print("\n=== EXP-00 FINAL LEADERBOARD ===")
print(lb_df.to_string(index=False))

summary_lines = [
    "# EXP-00 Final Summary (Demo Workable Dataset, N = 277)",
    "",
    "## 1. Dataset & Audit",
    f"- Contracts: **{len(work_df)}** (8-class multi-label; `exploit_contract` dropped; full-dataset imbalance ratio matched).",
    f"- Union-Find Clone Groups: **{len(np.unique(GROUPS))}** (0 train/val/test group overlap in `cv_grouped_seed42.json`).",
    "- `failed_transactions` verified strict subset of `transactions` (excluded from event streams).",
    "- `unique_receivers_count` and `total_value_out_eth` were 100% zero in normal tx (dropped; outgoing transfers must be extracted from `internal_transactions/` in Stage S3).",
    "",
    "## 2. Benchmark Results (Pooled 8-Class Macro-F1)",
    f"- **EXP-00A Trivial Baselines (Grouped CV):** `all_benign` = 0.0356, `most_frequent_combo` = 0.0701, `prior_sampling` = 0.1410.",
    "- **EXP-00B Forbidden-Only Leakage Probe (Grouped CV):** All 10 forbidden features = **0.4129** (proves severe confounder shortcutting, led by `malicious_mev` F1=0.7727 and `address_poisoning` F1=0.5962).",
    f"- **EXP-00C Safe 17-Feature XGBoost (Honest Grouped CV):** Macro-F1 = **{pg['macro_f1_8']:.4f}** (95% CI: {res_grouped['ci95']}), mAP = **{pg['mAP_8']:.4f}**, Subset Acc = **{pg['subset_acc']:.4f}**.",
    f"- **EXP-00C Safe 17-Feature XGBoost (Leaky Random CV):** Macro-F1 = **{pr['macro_f1_8']:.4f}** (95% CI: {res_random['ci95']}), mAP = **{pr['mAP_8']:.4f}**.",
    f"- **Clone-Leakage Inflation (Random - Grouped):** **{delta_macro:+.4f}** Macro-F1 ({delta_map:+.4f} mAP).",
    "",
    "## 3. Sign-Off",
    "- Anti-leakage guard, clone-grouped 5-fold CV, inner-val threshold tuning, and fold-safe preprocessing are verified and ready for Stage S3 feature engineering & EXP-01.",
]

summary_path = os.path.join(RESULT_DIR, "exp00_summary.md")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines) + "\n")

print(f"\nSaved EXP-00 summary to: {summary_path}")
print("\nStep 8 (EXP-00C & Summary) OK! EXP-00 COMPLETE!")
