# ============================================================
# EXP-13 | STEP 4 (EXP-13G): Top-22 Static Bytecode + 110 Behav/Domain
#                             + Per-Label 220-Row Inner-OOF Optimal Fusion
#   - Adds ONLY the 22 highest-signal static bytecode/selector features
#     (selected in >=4/5 folds of EXP-03) to our 110 behavioral+domain
#     features -> 132 verified zero-leakage features!
#   - Keeps 3 separate experts on the EXACT SAME 220 nested inner-OOF rows:
#       E1: GBDT Suite (CatBoost + XGBoost GPU + LightGBM on 132 feats)
#       E2: Sparse Static TF-IDF Calibrated Linear SVM (opcodes + selectors)
#       E3: Deep Event BiGRU + TabularMLP(132) on T4 GPU
#   - Tunes per-label convex weights (w1, w2, w3) strictly on 220 nested
#     inner-OOF rows (maximizing inner-OOF AP), then Max-Margin thresholds
#     + Multimodal Stage-1 Gate!
# ============================================================

import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from scipy.special import logit, expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, average_precision_score

warnings.filterwarnings("ignore")

# 1. Select ONLY the 22 highest-signal static bytecode/selector features (no 256 noisy hist bins)
TOP_STATIC_22 = [
    "clean_code_bytes", "n_opcodes", "n_unique_opcodes", "opcode_entropy",
    "push_ratio", "log_ratio", "arith_ratio", "mean_block_len", "branch_density",
    "sstore_sload_ratio", "n_disp_selectors", "n_called_only_selectors",
    "op_delegatecall_cnt", "op_staticcall_cnt", "op_sload_cnt", "op_sstore_cnt",
    "op_revert_cnt", "disp_erc20_core", "disp_pausable_blacklist",
    "disp_fee_tax_limits", "call_uniswap_router", "call_flash_callbacks",
]
TOP_STATIC_22 = [c for c in TOP_STATIC_22 if c in static_df.columns]

full_132_df = pd.concat(
    [
        behav_df[BEHAV_COLS].reset_index(drop=True),
        domain_df[DOMAIN_COLS].reset_index(drop=True),
        static_df[TOP_STATIC_22].reset_index(drop=True),
    ],
    axis=1,
)
COLS_132 = list(full_132_df.columns)
check_no_forbidden(COLS_132)
LOG_132 = [
    c for c in COLS_132
    if np.min(full_132_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(full_132_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]
X_132 = full_132_df.to_numpy(dtype=np.float64)
print(f"EXP-13G verified feature matrix: {len(BEHAV_COLS)} behav + {len(DOMAIN_COLS)} domain + {len(TOP_STATIC_22)} static = {len(COLS_132)} features (0 forbidden)")


# 2. Separate 3-expert trainer on any (tr_idx -> te_idx)
def fit_predict_3experts_132(tr_idx, te_idx, seed=42):
    X_tr, _, X_te = preprocess_fold(X_132[tr_idx], X_132[te_idx], X_132[te_idx], col_names=COLS_132, log_cols=LOG_132, scale=False)
    X_tr_s, _, X_te_s = preprocess_fold(X_132[tr_idx], X_132[te_idx], X_132[te_idx], col_names=COLS_132, log_cols=LOG_132, scale=True)

    # Expert 2: Static TF-IDF Calibrated SVM
    vec_op = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=10000, binary=True)
    T_tr = hstack([vec_op.fit_transform([OP_TEXT[i] for i in tr_idx]), vec_sel.fit_transform([SEL_TEXT[i] for i in tr_idx])]).tocsr()
    T_te = hstack([vec_op.transform([OP_TEXT[i] for i in te_idx]), vec_sel.transform([SEL_TEXT[i] for i in te_idx])]).tocsr()

    P_cb, P_xgb, P_lgb, P_svm = [np.zeros((len(te_idx), 7), dtype=float) for _ in range(4)]

    for j in range(7):
        y_tr = Y7[tr_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        spw = float(np.sqrt(neg / max(pos, 1)))

        cb = CatBoostClassifier(
            iterations=320, learning_rate=0.04, depth=5, l2_leaf_reg=3.5,
            scale_pos_weight=spw, loss_function="Logloss", task_type="CPU",
            random_seed=seed + j, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
        P_cb[:, j] = cb.predict_proba(X_te)[:, 1]

        xgb = XGBClassifier(
            n_estimators=280, learning_rate=0.04, max_depth=4, min_child_weight=2,
            subsample=0.8, colsample_bytree=0.70, reg_alpha=0.1, reg_lambda=2.0,
            scale_pos_weight=spw, tree_method="hist", device=DEVICE_STR,
            eval_metric="logloss", random_state=seed + j, verbosity=0,
        )
        xgb.fit(X_tr, y_tr, verbose=False)
        P_xgb[:, j] = xgb.predict_proba(X_te)[:, 1]

        lgbm = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.04, num_leaves=15, max_depth=5,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.70,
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

    # Expert 1: GBDT blend in logit space
    P_gbdt = expit(0.42 * safe_logit(P_cb) + 0.33 * safe_logit(P_xgb) + 0.25 * safe_logit(P_lgb))

    # Stage-1 benign-vs-attack binary detector on 132 features
    y_att = (Y8[tr_idx, 0] == 0).astype(int)
    spw1 = float(np.sqrt(int((y_att == 0).sum()) / max(int(y_att.sum()), 1)))
    cb1 = CatBoostClassifier(iterations=320, learning_rate=0.04, depth=5, l2_leaf_reg=3.5, scale_pos_weight=spw1, loss_function="Logloss", task_type="CPU", random_seed=seed, verbose=0)
    cb1.fit(X_tr, y_att, verbose=False)
    xgb1 = XGBClassifier(n_estimators=280, learning_rate=0.04, max_depth=4, min_child_weight=2, subsample=0.8, colsample_bytree=0.70, reg_lambda=2.0, scale_pos_weight=spw1, tree_method="hist", device=DEVICE_STR, eval_metric="logloss", random_state=seed, verbosity=0)
    xgb1.fit(X_tr, y_att, verbose=False)
    p_att_cls = 0.6 * cb1.predict_proba(X_te)[:, 1] + 0.4 * xgb1.predict_proba(X_te)[:, 1]

    # Expert 3: Deep Event BiGRU + TabularMLP(132) on GPU (2-seed avg)
    en_tr, en_te = EVENT_NUM[tr_idx].copy(), EVENT_NUM[te_idx].copy()
    valid_tr = EVENT_STREAM[tr_idx] > 0
    mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    en_tr = np.where(EVENT_STREAM[tr_idx][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
    en_te = np.where(EVENT_STREAM[te_idx][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    P_deep_sum = np.zeros((len(te_idx), 7), dtype=float)
    for s_off in (0, 300):
        torch.manual_seed(seed + s_off)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + s_off)
        tr_loader = DataLoader(
            TensorDataset(
                torch.tensor(EVENT_STREAM[tr_idx].astype(np.int64)),
                torch.tensor(EVENT_METHOD[tr_idx].astype(np.int64)),
                torch.tensor(en_tr),
                torch.tensor(X_tr_s.astype(np.float32)),
                torch.tensor(Y7[tr_idx].astype(np.float32)),
            ),
            batch_size=32, shuffle=True,
        )
        pos_cnt = Y7[tr_idx].sum(axis=0).astype(np.float32)
        neg_cnt = (len(tr_idx) - pos_cnt).astype(np.float32)
        pw = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 4.5), dtype=torch.float32, device=DEVICE)

        model = DeepEventNet(arch="bigru", tab_dim=X_tr_s.shape[1], d_model=96, method_buckets=METHOD_BUCKETS, n_num=N_EVENT_NUM).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=38, steps_per_epoch=len(tr_loader))
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

        for ep in range(38):
            model.train()
            for bes, bem, ben, bxt, by in tr_loader:
                bes, bem, ben, bxt, by = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE), bxt.to(DEVICE), by.to(DEVICE)
                if ep < 32:
                    ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                    ev_drop[:, 0] = False
                    bes = bes.masked_fill(ev_drop, 0)
                    ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                    bem = bem.masked_fill((torch.rand_like(bem.float()) < 0.10) & (bem > 0), 0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    loss = asymmetric_loss(model(bes, bem, ben, bxt), by, pos_weight=pw, gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

        model.eval()
        with torch.no_grad():
            P_deep_sum += torch.sigmoid(model(
                torch.tensor(EVENT_STREAM[te_idx].astype(np.int64), device=DEVICE),
                torch.tensor(EVENT_METHOD[te_idx].astype(np.int64), device=DEVICE),
                torch.tensor(en_te, device=DEVICE),
                torch.tensor(X_te_s.astype(np.float32), device=DEVICE),
            )).cpu().numpy()

    P_deep = P_deep_sum / 2.0
    return P_gbdt, P_svm, P_deep, p_att_cls


# 3. Per-label convex weight grid (w_gbdt, w_svm, w_deep) tuned strictly on 220 inner-OOF AP!
W3_GRID = [
    (0.55, 0.10, 0.35),
    (0.65, 0.10, 0.25),
    (0.45, 0.25, 0.30),
    (0.35, 0.35, 0.30),
    (0.40, 0.15, 0.45),
    (0.75, 0.05, 0.20),
    (0.50, 0.20, 0.30),
    (0.30, 0.20, 0.50),
]

t_start = time.time()
n = len(Y8)
oof_13g_P7, oof_13g_Patt, oof_13g_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
oof_13h_P7, oof_13h_Patt, oof_13h_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
fr_13g, fr_13h = [], []
LEARNED_W_13G = []

print("Running EXP-13G/13H: 132-Feature (Behav+Domain+TopStatic22) + Per-Label 220-Row Fusion...")

for f in GROUPED_FOLDS:
    f_num = f["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    tv = sorted(tr + va)
    key = (len(tr), len(va), int(te[0]))

    inner_splits = make_inner_grouped_splits(tv, n_splits=4, seed=SEED + f_num * 13)
    tv_gbdt, tv_svm, tv_deep = np.zeros((len(tv), 7)), np.zeros((len(tv), 7)), np.zeros((len(tv), 7))
    tv_patt_c = np.zeros(len(tv))

    for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
        pg, ps, pd_, pa = fit_predict_3experts_132(itr, iva, seed=SEED + f_num * 10 + s_idx)
        tv_gbdt[loc_va], tv_svm[loc_va], tv_deep[loc_va], tv_patt_c[loc_va] = pg, ps, pd_, pa

    te_gbdt, te_svm, te_deep, te_patt_c = fit_predict_3experts_132(tv, te, seed=SEED + f_num * 10)

    # Tune per-label weights strictly on the 220 inner-OOF rows (maximizing AP!)
    tv_fused = np.zeros((len(tv), 7))
    te_fused = np.zeros((len(te), 7))
    fold_ws = []
    for j in range(7):
        yj = Y8[tv, 1 + j]
        best_w, best_ap = W3_GRID[0], -1.0
        for w1, w2, w3 in W3_GRID:
            pv = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
            ap = average_precision_score(yj, pv)
            if ap > best_ap:
                best_ap, best_w = ap, (w1, w2, w3)
        w1, w2, w3 = best_w
        fold_ws.append(best_w)
        tv_fused[:, j] = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j]) + w3 * safe_logit(tv_deep[:, j]))
        te_fused[:, j] = expit(w1 * safe_logit(te_gbdt[:, j]) + w2 * safe_logit(te_svm[:, j]) + w3 * safe_logit(te_deep[:, j]))
    LEARNED_W_13G.append(fold_ws)

    # Multimodal Stage-1 gate
    tv_patt_d = 1.0 - np.prod(1.0 - np.clip(tv_deep, 0.0, 1.0), axis=1)
    te_patt_d = 1.0 - np.prod(1.0 - np.clip(te_deep, 0.0, 1.0), axis=1)
    tv_patt = 0.60 * tv_patt_c + 0.40 * tv_patt_d
    te_patt = 0.60 * te_patt_c + 0.40 * te_patt_d

    # EXP-13G: Per-label weighted 3-expert fusion + Max-Margin thresholds + Stage-1 Gate
    thr_g = tune_thresholds_maxmargin(tv_fused, Y8[tv, 1:])
    gate_g = tune_stage1_gate_maxmargin(tv_fused, tv_patt, Y8[tv], thr_g)
    y8_g = decode_with_stage1_gate(te_fused, te_patt, thr_g, gate_g)
    oof_13g_P7[te], oof_13g_Patt[te], oof_13g_Y8[te] = te_fused, te_patt, y8_g
    rg = compute_report(Y8[te], y8_g, np.column_stack([1.0 - te_patt, te_fused]))
    rg["fold"] = f_num
    fr_13g.append(rg)

    # EXP-13H: + 220-Row Clone-Grouped Cross-Label Meta-Calibrator
    tv_xl, te_xl = apply_cross_label_meta_220(tv_fused, Y8[tv, 1:], te_fused, GROUPS[tv], seed=SEED + f_num)
    thr_h = tune_thresholds_maxmargin(tv_xl, Y8[tv, 1:])
    gate_h = tune_stage1_gate_maxmargin(tv_xl, tv_patt, Y8[tv], thr_h)
    y8_h = decode_with_stage1_gate(te_xl, te_patt, thr_h, gate_h)
    oof_13h_P7[te], oof_13h_Patt[te], oof_13h_Y8[te] = te_xl, te_patt, y8_h
    rh = compute_report(Y8[te], y8_h, np.column_stack([1.0 - te_patt, te_xl]))
    rh["fold"] = f_num
    fr_13h.append(rh)

    print(f"  Outer Fold {f_num}/4 done | EXP-13G={rg['macro_f1_8']:.4f} | EXP-13H={rh['macro_f1_8']:.4f} ({time.time() - t_start:.1f}s)")

tot_sec = time.time() - t_start
res_13g = pack_res("exp13g_132feat_perlabel_opt", oof_13g_P7, oof_13g_Patt, oof_13g_Y8, fr_13g, tot_sec)
res_13h = pack_res("exp13h_132feat_perlabel_xlbl", oof_13h_P7, oof_13h_Patt, oof_13h_Y8, fr_13h, tot_sec)
save_exp_result("exp13g_132feat_perlabel_opt", "grouped_cv", "132_perlabel_3exp_mm", res_13g)
save_exp_result("exp13h_132feat_perlabel_xlbl", "grouped_cv", "132_perlabel_xlbl_mm", res_13h)
np.save(os.path.join(EXP13_CACHE, "oof_exp13g.npy"), oof_13g_P7)
np.save(os.path.join(EXP13_CACHE, "oof_exp13h.npy"), oof_13h_P7)

rows_fin = []
for name, r in [
    ("EXP-00C Basic Safe (17)", res_grouped),
    ("EXP-04E Old Classical", res_04e),
    ("EXP-13E Grand 110 FullTV", res_13e),
    ("EXP-13F Grand 110 X-Label", res_13f),
    ("EXP-13G 132+Static22 PerLbl", res_13g),
    ("EXP-13H 132+Static22 X-Lbl", res_13h),
]:
    p = r["pooled"]
    rows_fin.append({
        "model": name, "macro_f1_8": p["macro_f1_8"], "ci95": r["ci95"],
        "mAP_8": p["mAP_8"], "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"], "hamming": p["hamming_loss"],
    })
print("\n=== EXP-13G / 13H FINAL BENCHMARK (HONEST CLONE-GROUPED 5-FOLD CV) ===")
print(pd.DataFrame(rows_fin).to_string(index=False))

best_all = max([res_13e, res_13f, res_13g, res_13h], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nFINAL DEMO CHAMPION: {best_all['exp_name']} | Macro-F1 = {best_all['pooled']['macro_f1_8']:.4f} (95% CI: {best_all['ci95']}) | mAP = {best_all['pooled']['mAP_8']:.4f} | Subset Acc = {best_all['pooled']['subset_acc']:.4f}")

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "13f_110_xl": res_13f["pooled"]["per_label"][lbl]["f1"],
        "13g_132_opt": res_13g["pooled"]["per_label"][lbl]["f1"],
        "13h_132_xl": res_13h["pooled"]["per_label"][lbl]["f1"],
        "best_ap": best_all["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 & AP (EXP-13F vs EXP-13G / 13H) ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-13 Step 4 OK!")
