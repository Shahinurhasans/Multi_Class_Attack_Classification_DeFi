# ============================================================
# EXP-08 | STEP 2: Leave-One-Modality-Out Ablation & Q2L Attention Map
#   - EXP-08E: Removes 1 modality at a time from HybridNet (Indep)
#              [EventSeq, BehavTab, BytecodeCNN, StaticSVD]
#   - Plots Query2Label cross-attention weights (7 attacks x 4 modalities)
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MOD_NAMES = ["EventSeq (BiGRU)", "BehavTab (MLP)", "Bytecode (CNN)", "Static+SVD (MLP)"]

# 1. EXP-08E: Leave-One-Modality-Out Ablation on HybridNet (indep, base = 0.7712)
ablation_configs = [
    ("Drop EventSeq",    [0.0, 1.0, 1.0, 1.0]),
    ("Drop BehavTab",    [1.0, 0.0, 1.0, 1.0]),
    ("Drop BytecodeCNN", [1.0, 1.0, 0.0, 1.0]),
    ("Drop Static+SVD",  [1.0, 1.0, 1.0, 0.0]),
]

base_f1 = res_08a["pooled"]["macro_f1_8"]
base_map = res_08a["pooled"]["mAP_8"]

abl_rows = []
for name, mask_vec in ablation_configs:
    res_ab = run_cv(
        f"exp08e_{name.lower().replace(' ', '_').replace('+', '_')}",
        make_hybridnet_fn(head_type="indep", mod_drop=0.0, early_aug=False, active_mods=mask_vec, epochs=50),
        GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
    )
    p = res_ab["pooled"]
    worst_cls = min(
        LABELS8,
        key=lambda c: p["per_label"][c]["f1"] - res_08a["pooled"]["per_label"][c]["f1"],
    )
    worst_delta = round(p["per_label"][worst_cls]["f1"] - res_08a["pooled"]["per_label"][worst_cls]["f1"], 4)
    abl_rows.append({
        "ablation": name,
        "macro_f1_8": p["macro_f1_8"],
        "delta_f1": round(p["macro_f1_8"] - base_f1, 4),
        "mAP_8": p["mAP_8"],
        "delta_mAP": round(p["mAP_8"] - base_map, 4),
        "most_hurt_class": worst_cls,
        "class_delta": worst_delta,
    })

abl08_df = pd.DataFrame(abl_rows).sort_values("delta_f1").reset_index(drop=True)
abl08_df.to_csv(os.path.join(EXP08_RESULTS, "exp08e_modality_ablation.csv"), index=False)
print(f"=== EXP-08E: LEAVE-ONE-MODALITY-OUT ABLATION (Full HybridNet = {base_f1:.4f}, mAP = {base_map:.4f}) ===")
print(abl08_df.to_string(index=False))

# 2. Aggregate Query2Label Cross-Attention Weights across all 5 outer test folds
#    Q2L_ATTN_OOF[key] has shape [n_te, 7, 4]
attn_sum = np.zeros((7, 4), dtype=float)
attn_cnt = np.zeros(7, dtype=float)

for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))
    if key not in Q2L_ATTN_OOF:
        continue
    a_te = Q2L_ATTN_OOF[key]  # [n_te, 7, 4]
    y_te = Y7[te]
    for j in range(7):
        pos_mask = y_te[:, j] == 1
        if pos_mask.any():
            attn_sum[j] += a_te[pos_mask, j, :].sum(axis=0)
            attn_cnt[j] += float(pos_mask.sum())

attn_mean = attn_sum / np.maximum(attn_cnt[:, None], 1.0)
attn_df = pd.DataFrame(np.round(attn_mean, 3), index=ATTACK_LABELS, columns=MOD_NAMES)
attn_df.to_csv(os.path.join(EXP08_RESULTS, "exp08_q2l_modality_attention.csv"))
print("\n=== QUERY2LABEL MEAN ATTENTION WEIGHTS (POSITIVE CONTRACTS, OOF) ===")
print(attn_df.to_string())

# 3. Plot Modality Ablation + Q2L Attention Heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
cols = ["#dc2626" if d < 0 else "#64748b" for d in abl08_df["delta_f1"]]
ax.barh(abl08_df["ablation"][::-1], abl08_df["delta_f1"][::-1], color=cols[::-1])
ax.axvline(0.0, color="black", linewidth=1)
ax.set_xlabel("Macro-F1 Change When Modality Removed")
ax.set_title(f"EXP-08E Modality Ablation (Full = {base_f1:.4f})")

ax = axes[1]
im = ax.imshow(attn_mean, cmap="YlGnBu", aspect="auto", vmin=0, vmax=max(0.5, float(attn_mean.max())))
ax.set_xticks(range(4))
ax.set_yticks(range(7))
ax.set_xticklabels(["EventSeq", "BehavTab", "Bytecode", "Static+SVD"], fontsize=9)
ax.set_yticklabels([c.replace("spam_impersonation_token", "spam_token") for c in ATTACK_LABELS], fontsize=9)
for r in range(7):
    for c in range(4):
        color = "white" if attn_mean[r, c] > attn_mean.max() * 0.6 else "black"
        ax.text(c, r, f"{attn_mean[r, c]:.2f}", ha="center", va="center", color=color, fontsize=9)
ax.set_title("Query2Label Attention: Which Modality Each Attack Uses")

plt.tight_layout()
plt.savefig(os.path.join(EXP08_RESULTS, "exp08_ablation_and_q2l_attn.png"), dpi=150)
plt.show()

print("\nEXP-08 Step 2 OK! EXP-08 COMPLETE!")
