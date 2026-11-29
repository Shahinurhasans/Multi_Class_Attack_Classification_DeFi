# ============================================================
# EXP-00 | STEP 5: Metrics, Threshold Decoding, Dual-T4 GPU Helper & CV Runner
#   - Reusable by EXP-00 through EXP-16
#   - Inner-val-only threshold tuning (zero test leakage)
#   - Parallel Binary-Relevance XGBoost across BOTH Tesla T4 GPUs
# ============================================================

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier


# 1. Threshold tuning (ONLY on inner validation fold) & decoding
def tune_thresholds(P7_val, Y7_val):
    grid = np.linspace(0.05, 0.95, 91)
    best_thr = np.full(7, 0.5, dtype=float)

    for j in range(7):
        y_true = Y7_val[:, j]
        if y_true.sum() == 0:
            best_thr[j] = 0.5
            continue
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            pred = (P7_val[:, j] >= t).astype(int)
            score = f1_score(y_true, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        best_thr[j] = best_t

    return best_thr


def decode_predictions(P7, thr7):
    Y7_hat = (P7 >= thr7[None, :]).astype(int)
    benign_hat = (Y7_hat.sum(axis=1) == 0).astype(int)
    return np.column_stack([benign_hat, Y7_hat])


def probs_to_P8(P7):
    P7_clip = np.clip(P7, 0.0, 1.0)
    p_benign = np.prod(1.0 - P7_clip, axis=1)
    return np.column_stack([p_benign, P7_clip])


# 2. Multi-label 8-class metrics & group-bootstrap 95% CI
def compute_report(Y_true8, Y_pred8, P8):
    per_label = {}
    f1_list = []
    ap_list = []

    for j, name in enumerate(LABELS8):
        yt = Y_true8[:, j]
        yp = Y_pred8[:, j]
        pr = P8[:, j]
        p_val = float(precision_score(yt, yp, zero_division=0))
        r_val = float(recall_score(yt, yp, zero_division=0))
        f_val = float(f1_score(yt, yp, zero_division=0))
        ap_val = float(average_precision_score(yt, pr)) if yt.sum() > 0 else 0.0
        per_label[name] = {
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1": round(f_val, 4),
            "ap": round(ap_val, 4),
            "support": int(yt.sum()),
        }
        f1_list.append(f_val)
        if yt.sum() > 0:
            ap_list.append(ap_val)

    exact_match = float(np.all(Y_true8 == Y_pred8, axis=1).mean())
    b_true = (Y_true8[:, 0] == 0).astype(int)  # 1 = attack, 0 = benign
    b_pred = (Y_pred8[:, 0] == 0).astype(int)

    return {
        "macro_f1_8": round(float(np.mean(f1_list)), 4),
        "macro_f1_attack7": round(float(np.mean(f1_list[1:])), 4),
        "micro_f1": round(float(f1_score(Y_true8, Y_pred8, average="micro", zero_division=0)), 4),
        "mAP_8": round(float(np.mean(ap_list)) if ap_list else 0.0, 4),
        "subset_acc": round(exact_match, 4),
        "hamming_loss": round(float(hamming_loss(Y_true8, Y_pred8)), 4),
        "benign_vs_attack_f1": round(float(f1_score(b_true, b_pred, zero_division=0)), 4),
        "per_label": per_label,
    }


def group_bootstrap_ci(Y_true8, Y_pred8, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    unique_g = np.unique(groups)
    g_to_rows = {}
    for g in unique_g:
        g_to_rows[g] = np.where(groups == g)[0]

    scores = []
    for _ in range(n_boot):
        picked_g = rng.choice(unique_g, size=len(unique_g), replace=True)
        idx = np.concatenate([g_to_rows[g] for g in picked_g])
        f1s = []
        for j in range(8):
            f1s.append(f1_score(Y_true8[idx, j], Y_pred8[idx, j], zero_division=0))
        scores.append(np.mean(f1s))

    lo = float(np.percentile(scores, 2.5))
    hi = float(np.percentile(scores, 97.5))
    return round(lo, 4), round(hi, 4)


# 3. Dual-T4 GPU Parallel Binary-Relevance XGBoost (uses GPU 0 & GPU 1 together)
def fit_predict_xgb_dual_gpu(X_tr, Y7_tr, X_va, Y7_va, X_te, seed=42):
    n_gpus = torch.cuda.device_count()
    n_workers = n_gpus if n_gpus > 0 else 2

    def train_one_label(j):
        y_tr = Y7_tr[:, j]
        y_va = Y7_va[:, j]
        pos = int(y_tr.sum())
        neg = int(len(y_tr) - pos)
        if pos == 0:
            return j, np.zeros(len(X_va)), np.zeros(len(X_te))
        if neg == 0:
            return j, np.ones(len(X_va)), np.ones(len(X_te))

        dev = f"cuda:{j % n_gpus}" if n_gpus > 0 else "cpu"
        model = XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg / max(pos, 1),
            tree_method="hist",
            device=dev,
            eval_metric="logloss",
            early_stopping_rounds=30,
            random_state=seed + j,
            verbosity=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model.set_params(early_stopping_rounds=None)
            model.fit(X_tr, y_tr, verbose=False)

        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return j, p_va, p_te

    P7_va = np.zeros((len(X_va), 7), dtype=float)
    P7_te = np.zeros((len(X_te), 7), dtype=float)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for j, p_va, p_te in pool.map(train_one_label, range(7)):
            P7_va[:, j] = p_va
            P7_te[:, j] = p_te

    return P7_va, P7_te


# 4. Generic 5-fold CV runner + result saver (reused by all experiments)
def run_cv(exp_name, fit_predict_fn, folds, Y8, groups, tune_thr=True):
    t0 = time.time()
    n = len(Y8)
    oof_P7 = np.zeros((n, 7), dtype=float)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    fold_reports = []
    fold_thrs = []

    for f in folds:
        tr = f["train"]
        va = f["val"]
        te = f["test"]

        P7_va, P7_te = fit_predict_fn(tr, va, te)
        if tune_thr:
            thr7 = tune_thresholds(P7_va, Y8[va, 1:])
        else:
            thr7 = np.full(7, 0.5, dtype=float)

        Y8_te_hat = decode_predictions(P7_te, thr7)
        oof_P7[te] = P7_te
        oof_Y8_hat[te] = Y8_te_hat
        fold_thrs.append(thr7.tolist())

        fr = compute_report(Y8[te], Y8_te_hat, probs_to_P8(P7_te))
        fr["fold"] = f["fold"]
        fold_reports.append(fr)

    pooled = compute_report(Y8, oof_Y8_hat, probs_to_P8(oof_P7))
    ci_lo, ci_hi = group_bootstrap_ci(Y8, oof_Y8_hat, groups, n_boot=1000, seed=SEED)
    fold_f1s = [fr["macro_f1_8"] for fr in fold_reports]

    result = {
        "exp_name": exp_name,
        "pooled": pooled,
        "fold_macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_f1s)), 4),
        "ci95": [ci_lo, ci_hi],
        "elapsed_sec": round(time.time() - t0, 2),
        "fold_reports": fold_reports,
        "thresholds": fold_thrs,
        "oof_P7": oof_P7,
        "oof_Y8_hat": oof_Y8_hat,
    }
    return result


def save_exp_result(exp_name, protocol, model_name, result):
    exp_dir = os.path.join(RESULT_DIR, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Save report JSON (without large numpy arrays)
    clean_res = {k: v for k, v in result.items() if k not in ("oof_P7", "oof_Y8_hat")}
    with open(os.path.join(exp_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)

    # Save per-label table & OOF predictions
    pd.DataFrame(result["pooled"]["per_label"]).T.to_csv(os.path.join(exp_dir, "per_label.csv"))
    np.savez(os.path.join(exp_dir, "oof.npz"), P7=result["oof_P7"], Y8_hat=result["oof_Y8_hat"])

    # Append to leaderboard.csv
    lb_path = os.path.join(RESULT_DIR, "leaderboard.csv")
    row = pd.DataFrame([{
        "exp_name": exp_name,
        "protocol": protocol,
        "model": model_name,
        "macro_f1_8": result["pooled"]["macro_f1_8"],
        "fold_mean": result["fold_macro_f1_mean"],
        "fold_std": result["fold_macro_f1_std"],
        "ci95_lo": result["ci95"][0],
        "ci95_hi": result["ci95"][1],
        "micro_f1": result["pooled"]["micro_f1"],
        "mAP_8": result["pooled"]["mAP_8"],
        "subset_acc": result["pooled"]["subset_acc"],
        "hamming": result["pooled"]["hamming_loss"],
        "sec": result["elapsed_sec"],
    }])
    if os.path.exists(lb_path):
        old = pd.read_csv(lb_path)
        old = old[old["exp_name"] != exp_name]
        pd.concat([old, row], ignore_index=True).to_csv(lb_path, index=False)
    else:
        row.to_csv(lb_path, index=False)


# ---------------- QUICK SELF-TEST (VERIFY DUAL T4 GPUs) ----------------
rng_test = np.random.default_rng(SEED)
X_syn = rng_test.normal(size=(60, 5)).astype(np.float32)
Y7_syn = (rng_test.random((60, 7)) > 0.7).astype(int)
p_va, p_te = fit_predict_xgb_dual_gpu(X_syn[:35], Y7_syn[:35], X_syn[35:48], Y7_syn[35:48], X_syn[48:])
thr_test = tune_thresholds(p_va, Y7_syn[35:48])
pred8_test = decode_predictions(p_te, thr_test)
assert pred8_test.shape == (12, 8), "Wrong decoded shape!"
assert np.all((pred8_test[:, 0] == 1) == (pred8_test[:, 1:].sum(axis=1) == 0)), "Benign derivation broken!"

print(f"Dual-GPU XGBoost self-test passed on {torch.cuda.device_count()} GPU(s)!")
print("Decoded shape:", pred8_test.shape, "| Sample thresholds:", np.round(thr_test, 2).tolist())
print("\nStep 5 OK!")
