# ============================================================
# EXP-00 | STEP 6 (EXP-00A): Trivial Baselines on Grouped 5-Fold CV
#   1. all_benign          : always predicts benign
#   2. prior_sampling      : samples each label at its train-fold rate
#   3. most_frequent_combo : predicts most common train-fold combo
# ============================================================

import json
import os
import numpy as np
import pandas as pd

# Reload from cache if kernel restarted (no need to re-run Cell 4)
if "GROUPED_FOLDS" not in globals():
    work_df = pd.read_csv(os.path.join(CACHE_DIR, "workable_audited.csv"), low_memory=False)
    Y8 = work_df[["y_" + c for c in LABELS8]].to_numpy(dtype=int)
    Y7 = Y8[:, 1:]
    GROUPS = np.load(os.path.join(CACHE_DIR, "groups.npy"))
    with open(os.path.join(SPLIT_DIR, "cv_grouped_seed42.json"), "r", encoding="utf-8") as f:
        GROUPED_FOLDS = json.load(f)
    with open(os.path.join(SPLIT_DIR, "cv_random_seed42.json"), "r", encoding="utf-8") as f:
        RANDOM_FOLDS = json.load(f)


# 1. All-benign baseline
def trivial_all_benign(tr, va, te):
    return np.zeros((len(va), 7)), np.zeros((len(te), 7))


# 2. Label-prior sampling baseline
def trivial_prior_sampling(tr, va, te):
    rng = np.random.default_rng(SEED + len(te))
    priors = Y7[tr].mean(axis=0)
    p_va = (rng.random((len(va), 7)) < priors[None, :]).astype(float)
    p_te = (rng.random((len(te), 7)) < priors[None, :]).astype(float)
    return p_va, p_te


# 3. Most-frequent label combination baseline
def trivial_most_frequent_combo(tr, va, te):
    combo_counts = {}
    for row in Y7[tr]:
        key = tuple(row.tolist())
        combo_counts[key] = combo_counts.get(key, 0) + 1

    best_combo = max(combo_counts, key=combo_counts.get)
    best_vec = np.array(best_combo, dtype=float)
    p_va = np.tile(best_vec, (len(va), 1))
    p_te = np.tile(best_vec, (len(te), 1))
    return p_va, p_te


# ---------------- RUN STEP 6 ----------------
baselines = [
    ("exp00a_all_benign", "all_benign", trivial_all_benign),
    ("exp00a_prior_sampling", "prior_sampling", trivial_prior_sampling),
    ("exp00a_most_frequent_combo", "most_frequent_combo", trivial_most_frequent_combo),
]

rows_out = []
for exp_name, model_name, fn in baselines:
    res = run_cv(exp_name, fn, GROUPED_FOLDS, Y8, GROUPS, tune_thr=False)
    save_exp_result(exp_name, "grouped_cv", model_name, res)
    p = res["pooled"]
    rows_out.append({
        "exp_name": exp_name,
        "macro_f1_8": p["macro_f1_8"],
        "fold_mean": res["fold_macro_f1_mean"],
        "fold_std": res["fold_macro_f1_std"],
        "ci95": res["ci95"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
    })

print("=== EXP-00A: TRIVIAL BASELINES (HONEST GROUPED 5-FOLD CV) ===")
print(pd.DataFrame(rows_out).to_string(index=False))
print("\nStep 6 OK!")
