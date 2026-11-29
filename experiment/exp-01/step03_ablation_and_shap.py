# ============================================================
# EXP-01 | STEP 3: Feature-Group Ablation, Honest OOF SHAP & Summary
#   - Leave-One-Group-Out ablation across Groups A-H (CatBoost)
#   - Honest out-of-fold TreeSHAP via CatBoost native ShapValues
#   - Prints Top-8 behavioral features driving each attack class
#   - Saves plots + final EXP-01 summary report
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool

# 1. Map every behavioral feature to its Group (A-H)
GROUP_MAP = {
    "A_activity": [
        "n_normal", "n_internal", "n_erc20", "n_erc721", "n_erc1155", "n_total_events",
        "n_failed", "failed_ratio", "share_normal", "share_internal", "share_erc20", "share_nft",
    ],
    "B_counterparties": [
        "n_unique_senders", "n_unique_receivers_int", "n_unique_counterparties",
        "top1_sender_share", "top5_sender_share", "sender_entropy", "sender_gini",
        "creator_call_share", "repeat_sender_ratio", "new_counterparty_rate", "sender_to_tx_ratio",
    ],
    "C_eth_flow": [
        "eth_in_total", "eth_out_total_int", "eth_out_in_ratio", "zero_value_tx_ratio",
        "max_single_in_share", "eth_in_mean", "eth_out_mean_int", "pct_value_forwarded_same_tx",
    ],
    "D_token_flow": [
        "n_unique_tokens_20", "n_unique_tokens_721", "n_unique_tokens_1155",
        "erc20_in_count", "erc20_out_count", "erc20_out_in_ratio", "erc20_mint_count",
        "erc20_burn_count", "erc20_self_token_ratio", "erc20_unique_from", "erc20_unique_to",
        "erc20_seller_buyer_ratio", "erc20_transfers_per_receiver",
        "erc20_zero_val_ratio", "erc20_dust_ratio",
    ],
    "E_methods": [
        "n_unique_methods", "top1_method_share", "method_entropy", "approve_count",
        "approve_ratio", "transfer_count", "transferfrom_count", "permit_count", "multicall_count",
    ],
    "F_temporal_rel": [
        "secs_creation_to_first", "active_span_secs", "interarrival_mean", "interarrival_median",
        "interarrival_std", "interarrival_p90", "burstiness", "n_active_days",
        "frac_events_first_hour", "frac_events_first_day", "max_events_same_block", "events_per_active_day",
    ],
    "G_gas_calldata": [
        "gas_used_mean", "gas_used_median", "gas_used_std", "gas_used_max",
        "gas_used_failed_mean", "input_bytes_mean", "input_bytes_max",
    ],
    "H_internal_calls": [
        "int_call_share", "int_delegatecall_share", "int_create_share",
        "int_error_ratio", "int_value_tx_share", "int_per_normal_ratio",
    ],
}


# Fast honest 5-fold CatBoost evaluator (skips 1000x bootstrap for quick ablation + returns OOF SHAP)
def eval_catboost_subset(cols, compute_shap=False):
    X_sub = behav_df[cols].to_numpy(dtype=np.float64)
    log_sub = [c for c in cols if c in BEHAV_LOG_COLS]
    n = len(Y8)
    oof_P7 = np.zeros((n, 7), dtype=float)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    oof_shap = np.zeros((7, n, len(cols)), dtype=float) if compute_shap else None

    for f in GROUPED_FOLDS:
        tr, va, te = f["train"], f["val"], f["test"]
        X_tr, X_va, X_te = preprocess_fold(
            X_sub[tr], X_sub[va], X_sub[te],
            col_names=cols, log_cols=log_sub, scale=False,
        )
        P7_va = np.zeros((len(va), 7), dtype=float)
        P7_te = np.zeros((len(te), 7), dtype=float)

        for j in range(7):
            y_tr = Y7[tr, j]
            y_va = Y7[va, j]
            pos = int(y_tr.sum())
            neg = int(len(y_tr) - pos)
            if pos == 0:
                continue
            if neg == 0:
                P7_va[:, j] = 1.0
                P7_te[:, j] = 1.0
                continue

            model = CatBoostClassifier(
                iterations=500,
                learning_rate=0.04,
                depth=5,
                l2_leaf_reg=3.0,
                scale_pos_weight=neg / max(pos, 1),
                loss_function="Logloss",
                eval_metric="Logloss",
                task_type="CPU",
                random_seed=SEED + j,
                verbose=0,
            )
            if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
                model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
            else:
                model.fit(X_tr, y_tr, verbose=False)

            P7_va[:, j] = model.predict_proba(X_va)[:, 1]
            P7_te[:, j] = model.predict_proba(X_te)[:, 1]

            if compute_shap:
                sv = model.get_feature_importance(Pool(X_te), type="ShapValues")
                oof_shap[j, te, :] = sv[:, :-1]

        thr7 = tune_thresholds(P7_va, Y8[va, 1:])
        oof_P7[te] = P7_te
        oof_Y8_hat[te] = decode_predictions(P7_te, thr7)

    rep = compute_report(Y8, oof_Y8_hat, probs_to_P8(oof_P7))
    return rep, oof_shap


# 2. Full CatBoost + Honest OOF SHAP
t0 = time.time()
full_rep, oof_shap = eval_catboost_subset(BEHAV_COLS, compute_shap=True)
base_f1 = full_rep["macro_f1_8"]
base_map = full_rep["mAP_8"]
print(f"Full 78-feature CatBoost + OOF SHAP done in {time.time() - t0:.1f}s | Macro-F1={base_f1:.4f} | mAP={base_map:.4f}")

# 3. Leave-One-Group-Out Ablation across Groups A-H
ablation_rows = []
for grp_name, grp_cols in GROUP_MAP.items():
    drop_set = set(grp_cols)
    keep_cols = [c for c in BEHAV_COLS if c not in drop_set]
    n_dropped = len(BEHAV_COLS) - len(keep_cols)
    rep_g, _ = eval_catboost_subset(keep_cols, compute_shap=False)
    drop_f1 = round(rep_g["macro_f1_8"] - base_f1, 4)
    drop_map = round(rep_g["mAP_8"] - base_map, 4)

    # Find which class lost the most F1 when this group was removed
    worst_cls = min(
        LABELS8,
        key=lambda c: rep_g["per_label"][c]["f1"] - full_rep["per_label"][c]["f1"],
    )
    worst_delta = round(rep_g["per_label"][worst_cls]["f1"] - full_rep["per_label"][worst_cls]["f1"], 4)

    ablation_rows.append({
        "dropped_group": grp_name,
        "n_feats": n_dropped,
        "macro_f1_8": rep_g["macro_f1_8"],
        "delta_f1": drop_f1,
        "mAP_8": rep_g["mAP_8"],
        "delta_mAP": drop_map,
        "most_hurt_class": worst_cls,
        "class_delta": worst_delta,
    })

abl_df = pd.DataFrame(ablation_rows).sort_values("delta_f1").reset_index(drop=True)
abl_df.to_csv(os.path.join(EXP01_RESULTS, "exp01_group_ablation.csv"), index=False)
print("\n=== EXP-01 LEAVE-ONE-GROUP-OUT ABLATION (NEGATIVE DELTA = GROUP HELPED) ===")
print(abl_df.to_string(index=False))

# 4. Global & Per-Attack Top SHAP Features (Honest Out-of-Fold |SHAP|)
global_imp = np.mean(np.abs(oof_shap), axis=(0, 1))
top_global_idx = np.argsort(global_imp)[::-1][:15]
global_shap_df = pd.DataFrame([
    {"feature": BEHAV_COLS[i], "mean_abs_shap": round(float(global_imp[i]), 4)}
    for i in top_global_idx
])
global_shap_df.to_csv(os.path.join(EXP01_RESULTS, "exp01_shap_global_top15.csv"), index=False)

print("\n=== TOP-15 GLOBAL BEHAVIORAL FEATURES (HONEST OOF |SHAP|) ===")
print(global_shap_df.to_string(index=False))

per_cls_shap_rows = []
print("\n=== TOP-6 BEHAVIORAL FEATURES PER ATTACK CLASS (HONEST OOF |SHAP|) ===")
for j, lbl in enumerate(ATTACK_LABELS):
    imp_j = np.mean(np.abs(oof_shap[j]), axis=0)
    top_idx = np.argsort(imp_j)[::-1][:6]
    top_str = ", ".join([f"{BEHAV_COLS[i]} ({imp_j[i]:.3f})" for i in top_idx])
    print(f"  {lbl:25s}: {top_str}")
    for rank, i in enumerate(top_idx, 1):
        per_cls_shap_rows.append({
            "attack_class": lbl,
            "rank": rank,
            "feature": BEHAV_COLS[i],
            "mean_abs_shap": round(float(imp_j[i]), 4),
        })

pd.DataFrame(per_cls_shap_rows).to_csv(os.path.join(EXP01_RESULTS, "exp01_shap_per_attack.csv"), index=False)

# 5. Plot Group Ablation + Top-15 Global OOF SHAP
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
colors = ["#dc2626" if d < 0 else "#64748b" for d in abl_df["delta_f1"]]
ax.barh(abl_df["dropped_group"][::-1], abl_df["delta_f1"][::-1], color=colors[::-1])
ax.axvline(0.0, color="black", linewidth=1)
ax.set_xlabel("Macro-F1 Change When Group Dropped (More Negative = More Important)")
ax.set_title(f"EXP-01 Leave-One-Group-Out Ablation (Full = {base_f1:.4f})")

ax = axes[1]
ax.barh(global_shap_df["feature"][::-1], global_shap_df["mean_abs_shap"][::-1], color="#2563eb")
ax.set_xlabel("Mean |OOF SHAP| Across 7 Attack Classes")
ax.set_title("EXP-01 Top-15 Behavioral Features (CatBoost)")

plt.tight_layout()
plot_path = os.path.join(EXP01_RESULTS, "exp01_ablation_and_shap.png")
plt.savefig(plot_path, dpi=150)
plt.show()

# 6. Write EXP-01 Final Summary
summary_lines = [
    "# EXP-01 Final Summary (78 Behavioral Features A-H, Honest Grouped 5-Fold CV)",
    "",
    "## 1. Model Comparison (Pooled 8-Class Macro-F1)",
    f"- EXP-00C Baseline (17 basic safe features, XGBoost): **0.6469** (mAP 0.7686, Subset Acc 0.4765)",
    f"- EXP-01A LightGBM (78 behavioral): **0.7268** (+0.0799)",
    f"- EXP-01B XGBoost GPU (78 behavioral): **0.7411** (+0.0942)",
    f"- EXP-01C CatBoost (78 behavioral): **0.7745** (+0.1276, mAP 0.8597)",
    f"- EXP-01D 3-GBDT Average Blend: **0.7826** (+0.1357, mAP 0.8644, Subset Acc 0.6787)",
    "",
    "## 2. Key Takeaways for EXP-02 (Static Bytecode & Selectors)",
    "- Behavior alone already excels on `malicious_mev` (0.909-0.930), `rug_pull` (0.869), `address_poisoning` (0.837-0.871), `flash_loan_attack` (0.800), and `benign` (0.792-0.871).",
    "- The remaining bottlenecks (`phishing` 0.619, `spam_impersonation_token` 0.716, `honeypot` 0.719) require static bytecode opcodes & 4-byte function selectors -> directly motivates **EXP-02**.",
]
with open(os.path.join(EXP01_RESULTS, "exp01_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines) + "\n")

print(f"\nSaved plot & summary to: {EXP01_RESULTS}")
print("\nEXP-01 Step 3 OK! EXP-01 COMPLETE!")
