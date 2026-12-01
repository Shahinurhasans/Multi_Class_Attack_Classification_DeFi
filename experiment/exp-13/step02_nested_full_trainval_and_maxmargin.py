# ============================================================
# EXP-13 | STEP 2: Max-Margin Threshold Fix + Nested 4-Fold Full-TrainVal
#   - Diagnosed from Step 1 Error Analysis:
#       * Leftmost-tie threshold picking caused massive FPs (24 FP on
#         phishing, 4 FP on MEV despite 1.0000 AP, 4 FP on flash_loan!)
#       * Carving 34 rows for inner val wasted 18% of train data & added jitter
#   - EXP-13A: Instant Max-Margin Midpoint Threshold fix on EXP-11E (0 retrain)
#   - EXP-13B: 110 Behavioral+Domain Features (78 + 32 new) + Static SVM
#              trained on 100% of train+val (~220 rows) with Nested 4-Fold
#              Clone-Grouped Inner OOF for Max-Margin Thresholds & Stage-1 Gate!
#   - EXP-13C: Grand Deep (EXP-06C + EXP-08A) + EXP-13B Upgraded Logit Fusion!
# ============================================================

import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from scipy.special import logit, expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

warnings.filterwarnings("ignore")

DEVICE_STR = "cuda:0" if torch.cuda.is_available() else "cpu"


# 1. Max-Margin Midpoint Threshold Tuner (fixes leftmost-tie FP bug!)
#    When multiple thresholds tie for max F1 (within 1e-4), picks the MIDPOINT
#    of the optimal plateau instead of the leftmost edge!
def tune_thresholds_maxmargin(P7_val, Y7_val, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    thr7 = np.full(7, 0.5, dtype=float)
    for j in range(7):
        y = Y7_val[:, j]
        p = P7_val[:, j]
        if y.sum() == 0:
            thr7[j] = 0.5
            continue
        scores = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
        max_f = float(scores.max())
        best_ts = grid[scores >= max_f - 1e-4]
        thr7[j] = float(np.median(best_ts))
    return thr7


def tune_stage1_gate_maxmargin(P7_val, p_att_val, Y8_val, thr7):
    grid = np.linspace(0.15, 0.85, 71)
    scores = []
    for g in grid:
        y8_hat = decode_with_stage1_gate(P7_val, p_att_val, thr7, float(g))
        mf1 = float(np.mean([f1_score(Y8_val[:, j], y8_hat[:, j], zero_division=0) for j in range(8)]))
        scores.append(mf1)
    scores = np.array(scores)
    best_gs = grid[scores >= float(scores.max()) - 1e-4]
    return float(np.median(best_gs))


# ============================================================
# EXP-13A: Instant Proof — Apply Max-Margin Midpoint Fix to EXP-11E (0 retrain!)
# ============================================================
def run_cv_maxmargin_on_existing(exp_name, prob_fn, stage1_dict):
    t0 = time.time()
    n = len(Y8)
    oof_P7, oof_P_att = np.zeros((n, 7)), np.zeros(n)
    oof_Y8_hat = np.zeros((n, 8), dtype=int)
    fold_reports = []
    for f in GROUPED_FOLDS:
        tr, va, te = f["train"], f["val"], f["test"]
        key = (len(tr), len(va), int(te[0]))
        P7_va, P7_te = prob_fn(tr, va, te)
        p_att_va, p_att_te = stage1_dict[key]
        thr7 = tune_thresholds_maxmargin(P7_va, Y8[va, 1:])
        gate = tune_stage1_gate_maxmargin(P7_va, p_att_va, Y8[va], thr7)
        Y8_te_hat = decode_with_stage1_gate(P7_te, p_att_te, thr7, gate)
        oof_P7[te], oof_P_att[te], oof_Y8_hat[te] = P7_te, p_att_te, Y8_te_hat
        fr = compute_report(Y8[te], Y8_te_hat, np.column_stack([1.0 - p_att_te, P7_te]))
        fr["fold"] = f["fold"]
        fold_reports.append(fr)
    pooled = compute_report(Y8, oof_Y8_hat, np.column_stack([1.0 - oof_P_att, oof_P7]))
    ci_lo, ci_hi = group_bootstrap_ci(Y8, oof_Y8_hat, GROUPS, n_boot=1000, seed=SEED)
    f1s = [fr["macro_f1_8"] for fr in fold_reports]
    return {
        "exp_name": exp_name, "pooled": pooled,
        "fold_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "fold_macro_f1_std": round(float(np.std(f1s)), 4),
        "ci95": [ci_lo, ci_hi], "elapsed_sec": round(time.time() - t0, 2),
        "fold_reports": fold_reports, "oof_P7": oof_P7, "oof_Y8_hat": oof_Y8_hat,
    }


res_13a = run_cv_maxmargin_on_existing("exp13a_11e_maxmargin_fix", fit_predict_11e_logit_blend, MULTIMODAL_STAGE1)
save_exp_result("exp13a_11e_maxmargin_fix", "grouped_cv", "11e_maxmargin_thr", res_13a)
print(f"=== EXP-13A (Instant Max-Margin Threshold Fix on EXP-11E, 0 retrain) ===")
print(f"  EXP-11E before fix : Macro-F1 = {res_11e['pooled']['macro_f1_8']:.4f} | mAP = {res_11e['pooled']['mAP_8']:.4f}")
print(f"  EXP-13A after fix  : Macro-F1 = {res_13a['pooled']['macro_f1_8']:.4f} (95% CI: {res_13a['ci95']}) | mAP = {res_13a['pooled']['mAP_8']:.4f} | Subset Acc = {res_13a['pooled']['subset_acc']:.4f}")


# ============================================================
# EXP-13B: 110 Behavioral+Domain Features + Static SVM trained on 100%
#          of train+val (~220 rows) using Nested 4-Fold Clone-Grouped OOF!
# ============================================================
full_behav_dom_df = pd.concat(
    [behav_df[BEHAV_COLS].reset_index(drop=True), domain_df[DOMAIN_COLS].reset_index(drop=True)],
    axis=1,
)
BD_COLS = list(full_behav_dom_df.columns)
check_no_forbidden(BD_COLS)
BD_LOG_COLS = [
    c for c in BD_COLS
    if np.min(full_behav_dom_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(full_behav_dom_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]
X_BD = full_behav_dom_df.to_numpy(dtype=np.float64)
print(f"\nBuilding EXP-13B Nested 4-Fold Full-TrainVal Ensemble on {len(BD_COLS)} verified features (78 behav + 32 domain) + Static SVM...")


def make_inner_grouped_splits(tv_indices, n_splits=4, seed=42):
    tv_indices = np.array(tv_indices, dtype=int)
    sub_groups = GROUPS[tv_indices]
    uniq_g = np.unique(sub_groups)
    g_to_local = {}
    g_Y8 = np.zeros((len(uniq_g), 8), dtype=int)
    for gi, g_id in enumerate(uniq_g):
        loc = np.where(sub_groups == g_id)[0].tolist()
        g_to_local[gi] = loc
        g_Y8[gi] = (Y8[tv_indices[loc]].sum(axis=0) > 0).astype(int)

    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for g_tr, g_va in mskf.split(np.zeros(len(uniq_g)), g_Y8):
        loc_tr = [i for gi in g_tr for i in g_to_local[gi]]
        loc_va = [i for gi in g_va for i in g_to_local[gi]]
        splits.append((tv_indices[sorted(loc_tr)], tv_indices[sorted(loc_va)], sorted(loc_va)))
    return splits


def fit_predict_bd_bundle(tr_idx, te_idx, seed=42):
    """Fits CatBoost + XGBoost GPU + LightGBM + Static SVM + Stage-1 on tr_idx, predicts te_idx."""
    X_tr, _, X_te = preprocess_fold(
        X_BD[tr_idx], X_BD[te_idx], X_BD[te_idx],
        col_names=BD_COLS, log_cols=BD_LOG_COLS, scale=False,
    )

    # Static TF-IDF SVM fitted strictly on tr_idx
    vec_op = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=10000, binary=True)
    T_tr = hstack([vec_op.fit_transform([OP_TEXT[i] for i in tr_idx]), vec_sel.fit_transform([SEL_TEXT[i] for i in tr_idx])]).tocsr()
    T_te = hstack([vec_op.transform([OP_TEXT[i] for i in te_idx]), vec_sel.transform([SEL_TEXT[i] for i in te_idx])]).tocsr()

    P_cb = np.zeros((len(te_idx), 7), dtype=float)
    P_xgb = np.zeros((len(te_idx), 7), dtype=float)
    P_lgb = np.zeros((len(te_idx), 7), dtype=float)
    P_svm = np.zeros((len(te_idx), 7), dtype=float)

    for j in range(7):
        y_tr = Y7[tr_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        # Moderate sqrt class weight -> much better probability calibration & fewer FPs!
        spw = float(np.sqrt(neg / max(pos, 1)))

        cb = CatBoostClassifier(
            iterations=360, learning_rate=0.04, depth=5, l2_leaf_reg=3.5,
            scale_pos_weight=spw, loss_function="Logloss", task_type="CPU",
            random_seed=seed + j, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
        P_cb[:, j] = cb.predict_proba(X_te)[:, 1]

        xgb = XGBClassifier(
            n_estimators=300, learning_rate=0.04, max_depth=4, min_child_weight=2,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=2.0,
            scale_pos_weight=spw, tree_method="hist", device=DEVICE_STR,
            eval_metric="logloss", random_state=seed + j, verbosity=0,
        )
        xgb.fit(X_tr, y_tr, verbose=False)
        P_xgb[:, j] = xgb.predict_proba(X_te)[:, 1]

        lgbm = lgb.LGBMClassifier(
            n_estimators=280, learning_rate=0.04, num_leaves=15, max_depth=5,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=0.1, reg_lambda=2.0, scale_pos_weight=spw,
            random_state=seed + j, n_jobs=-1, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        P_lgb[:, j] = lgbm.predict_proba(X_te)[:, 1]

        base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed + j)
        cv_k = min(3, pos, neg)
        if cv_k >= 2:
            clf_s = CalibratedClassifierCV(base_svm, method="sigmoid", cv=cv_k)
            clf_s.fit(T_tr, y_tr)
            P_svm[:, j] = clf_s.predict_proba(T_te)[:, 1]
        else:
            base_svm.fit(T_tr, y_tr)
            P_svm[:, j] = 1.0 / (1.0 + np.exp(-base_svm.decision_function(T_te)))

    # Stage-1 benign-vs-attack binary model on 110 features
    y_att = (Y8[tr_idx, 0] == 0).astype(int)
    pos1, neg1 = int(y_att.sum()), int(len(y_att) - y_att.sum())
    spw1 = float(np.sqrt(neg1 / max(pos1, 1)))
    cb1 = CatBoostClassifier(
        iterations=360, learning_rate=0.04, depth=5, l2_leaf_reg=3.5,
        scale_pos_weight=spw1, loss_function="Logloss", task_type="CPU",
        random_seed=seed, verbose=0,
    )
    cb1.fit(X_tr, y_att, verbose=False)
    xgb1 = XGBClassifier(
        n_estimators=300, learning_rate=0.04, max_depth=4, min_child_weight=2,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=2.0,
        scale_pos_weight=spw1, tree_method="hist", device=DEVICE_STR,
        eval_metric="logloss", random_state=seed, verbosity=0,
    )
    xgb1.fit(X_tr, y_att, verbose=False)
    p_att = 0.6 * cb1.predict_proba(X_te)[:, 1] + 0.4 * xgb1.predict_proba(X_te)[:, 1]

    # Logit-space bundle blend (CatBoost + XGB + LGBM + Static SVM)
    z_out = 0.35 * safe_logit(P_cb) + 0.25 * safe_logit(P_xgb) + 0.20 * safe_logit(P_lgb) + 0.20 * safe_logit(P_svm)
    return expit(z_out), p_att


# Run Nested 5-Outer x 4-Inner Full-TrainVal CV
t_start = time.time()
n = len(Y8)
oof_13b_P7 = np.zeros((n, 7), dtype=float)
oof_13b_Patt = np.zeros(n, dtype=float)
oof_13b_Y8 = np.zeros((n, 8), dtype=int)

oof_13c_P7 = np.zeros((n, 7), dtype=float)
oof_13c_Patt = np.zeros(n, dtype=float)
oof_13c_Y8 = np.zeros((n, 8), dtype=int)

fold_rep_13b, fold_rep_13c = [], []

for f in GROUPED_FOLDS:
    f_num = f["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    tv = sorted(tr + va)  # 100% of train+val (~220 rows — ZERO outer test rows!)
    key = (len(tr), len(va), int(te[0]))

    # Step 1: Build strictly out-of-fold inner predictions over ALL ~220 tv rows (clone-grouped!)
    inner_splits = make_inner_grouped_splits(tv, n_splits=4, seed=SEED + f_num * 13)
    tv_oof_P7 = np.zeros((len(tv), 7), dtype=float)
    tv_oof_Patt = np.zeros(len(tv), dtype=float)
    for itr, iva, loc_va in inner_splits:
        p7_in, patt_in = fit_predict_bd_bundle(itr, iva, seed=SEED + f_num)
        tv_oof_P7[loc_va] = p7_in
        tv_oof_Patt[loc_va] = patt_in

    # Step 2: Fit final outer model on 100% of train+val (~220 rows) -> predict outer test ONCE!
    te_P7, te_Patt = fit_predict_bd_bundle(tv, te, seed=SEED + f_num)

    # Step 3: Tune Max-Margin thresholds & Stage-1 Gate on 220 inner-OOF rows (6.5x more stable!)
    thr_13b = tune_thresholds_maxmargin(tv_oof_P7, Y8[tv, 1:])
    gate_13b = tune_stage1_gate_maxmargin(tv_oof_P7, tv_oof_Patt, Y8[tv], thr_13b)
    y8_13b = decode_with_stage1_gate(te_P7, te_Patt, thr_13b, gate_13b)

    oof_13b_P7[te] = te_P7
    oof_13b_Patt[te] = te_Patt
    oof_13b_Y8[te] = y8_13b
    fr_b = compute_report(Y8[te], y8_13b, np.column_stack([1.0 - te_Patt, te_P7]))
    fr_b["fold"] = f_num
    fold_rep_13b.append(fr_b)

    # Step 4 (EXP-13C): Combine EXP-13B (110-feat Full-TrainVal) + Deep Experts (EXP-06C + EXP-08A)
    # Use the va subset of tv_oof_P7 aligned with st_06c/st_08a for inner-val threshold tuning!
    va_pos_in_tv = [tv.index(i) for i in va]
    va_13b_P7 = tv_oof_P7[va_pos_in_tv]
    va_13b_Patt = tv_oof_Patt[va_pos_in_tv]

    deep_va = 0.65 * st_06c[key][0] + 0.35 * st_08a[key][0]
    deep_te = 0.65 * st_06c[key][1] + 0.35 * st_08a[key][1]

    comb_va = expit(0.65 * safe_logit(va_13b_P7) + 0.35 * safe_logit(deep_va))
    comb_te = expit(0.65 * safe_logit(te_P7) + 0.35 * safe_logit(deep_te))

    p_att_deep_va = 1.0 - np.prod(1.0 - np.clip(st_06c[key][0], 0.0, 1.0), axis=1)
    p_att_deep_te = 1.0 - np.prod(1.0 - np.clip(st_06c[key][1], 0.0, 1.0), axis=1)
    comb_att_va = 0.60 * va_13b_Patt + 0.40 * p_att_deep_va
    comb_att_te = 0.60 * te_Patt + 0.40 * p_att_deep_te

    # Blend threshold from 220-row inner-OOF (stable!) and va-aligned deep fusion
    thr_va_c = tune_thresholds_maxmargin(comb_va, Y8[va, 1:])
    thr_13c = 0.5 * thr_13b + 0.5 * thr_va_c
    gate_13c = tune_stage1_gate_maxmargin(comb_va, comb_att_va, Y8[va], thr_13c)
    y8_13c = decode_with_stage1_gate(comb_te, comb_att_te, thr_13c, gate_13c)

    oof_13c_P7[te] = comb_te
    oof_13c_Patt[te] = comb_att_te
    oof_13c_Y8[te] = y8_13c
    fr_c = compute_report(Y8[te], y8_13c, np.column_stack([1.0 - comb_att_te, comb_te]))
    fr_c["fold"] = f_num
    fold_rep_13c.append(fr_c)

    print(f"  Outer Fold {f_num}/4 done | EXP-13B F1={fr_b['macro_f1_8']:.4f} | EXP-13C F1={fr_c['macro_f1_8']:.4f} ({time.time() - t_start:.1f}s)")

# Summarize EXP-13B & EXP-13C
def pack_res(name, oof_P7, oof_Patt, oof_Y8, fold_reps, elapsed):
    pooled = compute_report(Y8, oof_Y8, np.column_stack([1.0 - oof_Patt, oof_P7]))
    lo, hi = group_bootstrap_ci(Y8, oof_Y8, GROUPS, n_boot=1000, seed=SEED)
    f1s = [fr["macro_f1_8"] for fr in fold_reps]
    return {
        "exp_name": name, "pooled": pooled,
        "fold_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "fold_macro_f1_std": round(float(np.std(f1s)), 4),
        "ci95": [lo, hi], "elapsed_sec": round(elapsed, 2),
        "fold_reports": fold_reps, "oof_P7": oof_P7, "oof_Y8_hat": oof_Y8,
    }

tot_sec = time.time() - t_start
res_13b = pack_res("exp13b_nested_110feat_fulltv", oof_13b_P7, oof_13b_Patt, oof_13b_Y8, fold_rep_13b, tot_sec)
res_13c = pack_res("exp13c_nested_110_plus_deep", oof_13c_P7, oof_13c_Patt, oof_13c_Y8, fold_rep_13c, tot_sec)

save_exp_result("exp13b_nested_110feat_fulltv", "grouped_cv", "nested4_110_svm_mm", res_13b)
save_exp_result("exp13c_nested_110_plus_deep", "grouped_cv", "nested4_110_deep_mm", res_13c)
np.save(os.path.join(EXP13_CACHE, "oof_exp13b.npy"), oof_13b_P7)
np.save(os.path.join(EXP13_CACHE, "oof_exp13c.npy"), oof_13c_P7)

summary_13 = []
for label, r in [
    ("EXP-04E Old Classical Best", res_04e),
    ("EXP-11E Old Grand Ensemble", res_11e),
    ("EXP-13A 11E + MaxMargin Fix", res_13a),
    ("EXP-13B Nested 110-Feat FullTV", res_13b),
    ("EXP-13C Nested 110 + Deep GPU", res_13c),
]:
    p = r["pooled"]
    summary_13.append({
        "model": label, "macro_f1_8": p["macro_f1_8"], "ci95": r["ci95"],
        "mAP_8": p["mAP_8"], "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"], "hamming": p["hamming_loss"],
    })

print("\n=== EXP-13 RESULTS: MAX-MARGIN + 32 DOMAIN FEATURES + FULL TRAINVAL ===")
print(pd.DataFrame(summary_13).to_string(index=False))

best_13 = max([res_13a, res_13b, res_13c], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nNEW CHAMPION: {best_13['exp_name']} | Macro-F1 = {best_13['pooled']['macro_f1_8']:.4f} (95% CI: {best_13['ci95']}) | mAP = {best_13['pooled']['mAP_8']:.4f} | Subset Acc = {best_13['pooled']['subset_acc']:.4f}")

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "11e_old": res_11e["pooled"]["per_label"][lbl]["f1"],
        "13a_mmfix": res_13a["pooled"]["per_label"][lbl]["f1"],
        "13b_110tv": res_13b["pooled"]["per_label"][lbl]["f1"],
        "13c_110deep": res_13c["pooled"]["per_label"][lbl]["f1"],
        "best_ap": best_13["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 JUMP (EXP-11E -> EXP-13A / 13B / 13C) ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-13 Step 2 OK!")
