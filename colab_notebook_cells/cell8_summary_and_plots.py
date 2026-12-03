# ============================================================================
# CELL 8 -- FINAL BENCHMARK SUMMARY, 95% GROUP-BOOTSTRAP CI & PUBLICATION PLOT
#   Aggregates the saved reports + OOF predictions from Models 1-6 (Cells 2-7),
#   computes 1,000-resample clone-grouped 95% bootstrap CIs for Models 5 & 6,
#   selects the champion model, and writes final summary tables + per-class plot.
#
# Runs in ~15-30 s on CPU. Depends on Cell 1 globals + Cells 2-7 outputs in RESULT_DIR.
# ============================================================================

import os, time, json
from datetime import datetime, timezone
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

t0 = time.time()
seed = SEED


def group_bootstrap_ci(Y_true8, Y_pred8, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_rows = {g: np.where(groups == g)[0] for g in uniq_g}
    active_j = [j for j in range(8) if Y_true8[:, j].sum() > 0]
    scores = []
    for _ in range(n_boot):
        picked = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_rows[g] for g in picked])
        scores.append(np.mean([
            f1_score(Y_true8[idx, j], Y_pred8[idx, j], zero_division=0)
            for j in active_j
        ]))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


MODELS = [
    ("svm_static",   "1. Static TF-IDF Linear SVM (t=0)", "model1_svm"),
    ("gbdt_only",    "2. GBDT Suite (CB+XGB+LGB)",        "model2_gbdt"),
    ("gbdt_svm",     "3. Classical GBDT + Static SVM",    "model3_gbdt_svm"),
    ("deep_gpu",     "4. DeepEventTabNet alone",          "model4_deep"),
    ("grand_fused",  "5. Grand Multimodal Fusion",        "model5_fusion"),
    ("grand_xlabel", "6. Grand Fusion + Cross-Label",     "model6_fusion_xlabel"),
]

reports = {}
sum_rows = []
for key, title, prefix in MODELS:
    rep_path = f"{RESULT_DIR}/{prefix}_report.json"
    if not os.path.exists(rep_path):
        print(f"  [WARN] missing {rep_path} -- run its cell first")
        continue
    with open(rep_path) as fp:
        rep = json.load(fp)
    reports[key] = rep
    sum_rows.append({
        "model": title,
        "macro_f1": rep["macro_f1_present"],
        "micro_f1": rep["micro_f1"],
        "mAP": rep["mAP_present"],
        "subset_acc": rep["subset_acc"],
        "hamming_loss": rep["hamming_loss"],
    })

sum_df = pd.DataFrame(sum_rows)
bench_csv = f"{RESULT_DIR}/final_full_benchmark.csv"
sum_df.to_csv(bench_csv, index=False)

present_labels = [c for j, c in enumerate(LABELS8) if int(Y8[:, j].sum()) > 0]
missing_labels = [c for c in LABELS8 if c not in present_labels]

print("=" * 78)
print(f"FINAL MULTIMODAL BENCHMARK (N = {N:,}, {len(present_labels)}/8 classes, "
      f"seed={seed}, {N_FOLDS}-Fold Clone-Grouped CV)")
print("=" * 78)
print(sum_df.to_string(index=False))

# --- 95% clone-grouped bootstrap CIs for Models 5 & 6 ---
cis = {}
for key, prefix in [("grand_fused", "model5_fusion"), ("grand_xlabel", "model6_fusion_xlabel")]:
    oof_path = f"{RESULT_DIR}/{prefix}_oof.npz"
    if key in reports and os.path.exists(oof_path):
        Y8_hat = np.load(oof_path)["Y8"]
        cis[key] = group_bootstrap_ci(Y8, Y8_hat, GROUPS, n_boot=1000, seed=seed)
        print(f"\n  95% group-bootstrap CI ({key}): {cis[key]}")

# --- Select champion ---
best_key = max(reports.keys(), key=lambda k: reports[k]["macro_f1_present"])
best_rep = reports[best_key]
best_ci = cis.get(best_key)

per_cls_df = pd.DataFrame(best_rep["per_label"]).T
per_cls_df.index.name = "class"
per_cls_csv = f"{RESULT_DIR}/final_per_class_report.csv"
per_cls_df.to_csv(per_cls_csv)

print(f"\nCHAMPION ({best_key}): Macro-F1 = {best_rep['macro_f1_present']:.4f}"
      + (f" (95% CI: {best_ci})" if best_ci else "")
      + f" | mAP = {best_rep['mAP_present']:.4f} | Subset Acc = {best_rep['subset_acc']:.4f}")
print("\n=== CHAMPION PER-CLASS TABLE ===")
print(per_cls_df.to_string())

rep_json = f"{RESULT_DIR}/final_report.json"
with open(rep_json, "w") as fp:
    json.dump({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "n_contracts": int(N),
        "present_classes": present_labels,
        "missing_classes": missing_labels,
        "summary": sum_rows,
        "bootstrap_ci_95": cis,
        "champion_key": best_key,
        "champion_ci_95": best_ci,
        "champion": best_rep,
    }, fp, indent=2)

# --- Champion per-class publication figure ---
fig, ax = plt.subplots(figsize=(11, 4.8))
short = [
    c.replace("spam_impersonation_token", "spam_token")
     .replace("flash_loan_attack", "flash_loan")
     .replace("address_poisoning", "addr_poison")
    for c in present_labels
]
x = np.arange(len(short))
f1s_p = [best_rep["per_label"][c]["f1"] for c in present_labels]
aps_p = [best_rep["per_label"][c]["ap"] for c in present_labels]
ax.bar(x - 0.18, f1s_p, width=0.35, label=f"F1 (Macro={best_rep['macro_f1_present']:.4f})", color="#2563eb")
ax.bar(x + 0.18, aps_p, width=0.35, label=f"AP (mAP={best_rep['mAP_present']:.4f})", color="#10b981")
for i, (fv, av) in enumerate(zip(f1s_p, aps_p)):
    ax.text(i - 0.18, fv + 0.015, f"{fv:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, av + 0.015, f"{av:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(short, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.10)
ax.set_ylabel("Score (Honest Clone-Grouped CV)")
ax.set_title(f"Champion ({best_key}) Per-Class Performance (N = {N:,})")
ax.legend()
plt.tight_layout()
fig_path = f"{RESULT_DIR}/final_per_class_performance.png"
plt.savefig(fig_path, dpi=150)
plt.show()

print(f"\n  wall-time: {time.time()-t0:.1f}s")
print(f"  saved: {bench_csv}")
print(f"         {per_cls_csv}")
print(f"         {rep_json}")
print(f"         {fig_path}")
print("\n[OK] CELL 8 SUMMARY DONE.")
