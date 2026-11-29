# ============================================================
# EXP-00 | STEP 7 (EXP-00B): Forbidden-Feature Leakage Probe
#   - Extracts the 10 forbidden shortcut/confounder features ONLY
#   - Measures how high Macro-F1 jumps using ZERO real attack features
#   - Runs all 10 combined + each single feature individually
# ============================================================

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reload essentials if kernel restarted
WORKABLE_DIR = os.path.join(WORK_DIR, "workable_demo")
if "work_df" not in globals() or "GROUPED_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)


def count_leading_zeros_hex(addr):
    h = str(addr).strip().lower()
    if h.startswith("0x"):
        h = h[2:]
    return len(h) - len(h.lstrip("0"))


def count_trailing_zeros_hex(addr):
    h = str(addr).strip().lower()
    if h.startswith("0x"):
        h = h[2:]
    return len(h) - len(h.rstrip("0"))


def read_mean_gas_price_gwei(tx_path):
    if not os.path.exists(tx_path):
        return np.nan
    with open(tx_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("result", []) if isinstance(data, dict) else data
    if not isinstance(records, list) or len(records) == 0:
        return np.nan

    gas_vals = []
    for tx in records:
        gp = tx.get("gasPrice")
        if gp is not None and str(gp).isdigit():
            gas_vals.append(int(gp) / 1e9)
    return float(np.mean(gas_vals)) if len(gas_vals) > 0 else np.nan


# 1. Build the 10-column forbidden-only feature matrix
forb_df = pd.DataFrame(index=work_df.index)
forb_df["has_source"] = work_df["has_source"].astype(bool).astype(int)
forb_df["contract_name_is_null"] = work_df["contract_name"].isna().astype(int)
forb_df["addr_leading_zeros"] = [count_leading_zeros_hex(a) for a in work_df["address"]]
forb_df["addr_trailing_zeros"] = [count_trailing_zeros_hex(a) for a in work_df["address"]]
forb_df["balance_eth"] = pd.to_numeric(work_df["balance_eth"], errors="coerce")
forb_df["first_tx_timestamp"] = pd.to_numeric(work_df["first_tx_timestamp"], errors="coerce")
if "creation_ts" in work_df.columns:
    forb_df["first_tx_timestamp"] = forb_df["first_tx_timestamp"].fillna(
        pd.to_numeric(work_df["creation_ts"], errors="coerce")
    )
forb_df["data_is_partial"] = work_df["data_is_partial"].astype(bool).astype(int)

mean_gas_list = []
for _, row in work_df.iterrows():
    tx_path = os.path.join(WORKABLE_DIR, row["class_name"], "transactions", row["address"] + ".json")
    mean_gas_list.append(read_mean_gas_price_gwei(tx_path))
forb_df["mean_gas_price_gwei"] = mean_gas_list

forb_df["has_push0_opcode"] = pd.to_numeric(work_df["has_push0_opcode"], errors="coerce")
forb_df["cbor_meta_len"] = pd.to_numeric(work_df["cbor_meta_len"], errors="coerce")

FORB_COLS = list(forb_df.columns)
X_forb_all = forb_df.to_numpy(dtype=np.float64)


# Helper: run GPU XGBoost on any column subset using fold-safe median fill
def make_xgb_fold_fn(X_full, seed=SEED):
    def fold_fn(tr, va, te):
        X_tr = X_full[tr].copy()
        X_va = X_full[va].copy()
        X_te = X_full[te].copy()
        for j in range(X_tr.shape[1]):
            col = X_tr[:, j]
            valid = col[np.isfinite(col)]
            med = float(np.median(valid)) if len(valid) > 0 else 0.0
            for arr in (X_tr, X_va, X_te):
                bad = ~np.isfinite(arr[:, j])
                if np.any(bad):
                    arr[bad, j] = med
        return fit_predict_xgb_gpu(X_tr, Y7[tr], X_va, Y7[va], X_te, seed=seed)
    return fold_fn


# 2. Run ALL 10 forbidden features combined
res_all10 = run_cv(
    "exp00b_forbidden_all10",
    make_xgb_fold_fn(X_forb_all, seed=SEED),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp00b_forbidden_all10", "grouped_cv", "xgb_forbidden_10", res_all10)

print("=== EXP-00B: ALL 10 FORBIDDEN FEATURES COMBINED (ZERO REAL FEATURES) ===")
p_all = res_all10["pooled"]
print(f"  Macro-F1 (8-class) : {p_all['macro_f1_8']:.4f}  (95% CI: {res_all10['ci95']})")
print(f"  Macro-F1 (7-attack): {p_all['macro_f1_attack7']:.4f}")
print(f"  mAP (8-class)      : {p_all['mAP_8']:.4f}")
print(f"  Subset Acc         : {p_all['subset_acc']:.4f}")

print("\nPer-label F1 using ONLY forbidden features:")
for lbl in LABELS8:
    d = p_all["per_label"][lbl]
    print(f"  {lbl:26s} | F1={d['f1']:.4f} | P={d['precision']:.4f} | R={d['recall']:.4f} | AP={d['ap']:.4f}")

# 3. Run each forbidden feature individually
single_rows = []
for idx, col in enumerate(FORB_COLS):
    X_one = X_forb_all[:, [idx]]
    res_one = run_cv(
        f"exp00b_single_{col}",
        make_xgb_fold_fn(X_one, seed=SEED),
        GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
    )
    p = res_one["pooled"]
    best_cls = max(LABELS8, key=lambda c: p["per_label"][c]["f1"])
    best_f1 = p["per_label"][best_cls]["f1"]
    mf1 = p["macro_f1_8"]
    verdict = "SEVERE" if mf1 >= 0.35 else ("MODERATE" if mf1 >= 0.25 else "LOW")
    single_rows.append({
        "forbidden_feature": col,
        "macro_f1_8": mf1,
        "mAP_8": p["mAP_8"],
        "top_cheated_class": best_cls,
        "top_class_f1": best_f1,
        "leakage_level": verdict,
    })

single_df = pd.DataFrame(single_rows).sort_values("macro_f1_8", ascending=False).reset_index(drop=True)
single_df.to_csv(os.path.join(RESULT_DIR, "leakage_probe_single_features.csv"), index=False)

print("\n=== EXP-00B: SINGLE FORBIDDEN FEATURE LEAKAGE TABLE ===")
print(single_df.to_string(index=False))

# 4. Plot leakage probe bar chart
EDA_DIR = os.path.join(RESULT_DIR, "eda_plots")
os.makedirs(EDA_DIR, exist_ok=True)

plot_names = ["ALL 10 FORBIDDEN"] + single_df["forbidden_feature"].tolist()
plot_scores = [p_all["macro_f1_8"]] + single_df["macro_f1_8"].tolist()
colors = ["#dc2626"] + ["#f97316" if s >= 0.35 else ("#eab308" if s >= 0.25 else "#64748b") for s in single_df["macro_f1_8"]]

fig, ax = plt.subplots(figsize=(10, 5.5))
y_pos = np.arange(len(plot_names))
ax.barh(y_pos[::-1], plot_scores[::-1], color=colors[::-1])
ax.axvline(0.1410, color="#2563eb", linestyle="--", linewidth=1.5, label="Trivial prior baseline (0.1410)")
for i, v in enumerate(plot_scores[::-1]):
    ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=9)
ax.set_yticks(y_pos)
ax.set_yticklabels(plot_names[::-1], fontsize=9)
ax.set_xlim(0, min(1.05, max(plot_scores) + 0.14))
ax.set_xlabel("Pooled 8-Class Macro-F1 (Honest Grouped 5-Fold CV)")
ax.set_title("EXP-00B: Shortcut Power of Forbidden Features (Zero Attack Features Used)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "exp00b_leakage_probe.png"), dpi=150)
plt.show()

print("\nStep 7 (EXP-00B) OK!")
