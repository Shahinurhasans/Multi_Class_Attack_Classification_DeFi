# ============================================================
# EXP-13 | STEP 3: Nested Full-TrainVal Deep BiGRU+MLP(110) +
#                  220-Row Cross-Label Calibrated Grand Champion
#   - Upgrades Deep Event BiGRU+MLP to ALL 110 behavioral+domain features
#     AND trains on 100% of train+val (~220 rows) via Nested 4-Fold OOF!
#   - Fuses EXP-13B (Classical+SVM on 110 feats, Full-TV) +
#           EXP-13D (Deep Event BiGRU+MLP on 110 feats, Full-TV)
#   - Tunes Cross-Label Meta-Calibrator + Max-Margin Thresholds +
#     Multimodal Stage-1 Gate on ALL ~220 strictly nested inner-OOF rows
#     (6.5x larger than 34-row va -> zero threshold jitter, zero leakage!)
# ============================================================

import copy
import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score

warnings.filterwarnings("ignore")


# 1. GPU Deep Event BiGRU + TabularMLP(110) trainer on any (tr_idx -> te_idx)
def fit_predict_deep_110(tr_idx, te_idx, epochs=42, batch_size=32, lr=1.5e-3, seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Fold-safe standardization of EVENT_NUM on tr_idx valid events ONLY
    en_tr, en_te = EVENT_NUM[tr_idx].copy(), EVENT_NUM[te_idx].copy()
    valid_tr = EVENT_STREAM[tr_idx] > 0
    mu = en_tr[valid_tr].mean(axis=0)
    sd = en_tr[valid_tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    en_tr = np.where(EVENT_STREAM[tr_idx][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
    en_te = np.where(EVENT_STREAM[te_idx][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    # Fold-safe standardization of 110 behavioral+domain features on tr_idx ONLY
    Xt_tr, _, Xt_te = preprocess_fold(
        X_BD[tr_idx], X_BD[te_idx], X_BD[te_idx],
        col_names=BD_COLS, log_cols=BD_LOG_COLS, scale=True,
    )

    es_tr = torch.tensor(EVENT_STREAM[tr_idx].astype(np.int64))
    em_tr = torch.tensor(EVENT_METHOD[tr_idx].astype(np.int64))
    en_tr_t = torch.tensor(en_tr)
    xt_tr_t = torch.tensor(Xt_tr.astype(np.float32))
    y_tr_t = torch.tensor(Y7[tr_idx].astype(np.float32))

    tr_loader = DataLoader(TensorDataset(es_tr, em_tr, en_tr_t, xt_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    pos_cnt = Y7[tr_idx].sum(axis=0).astype(np.float32)
    neg_cnt = (len(tr_idx) - pos_cnt).astype(np.float32)
    pos_weight = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 4.5), dtype=torch.float32, device=DEVICE)

    model = DeepEventNet(arch="bigru", tab_dim=Xt_tr.shape[1], d_model=96, method_buckets=METHOD_BUCKETS, n_num=N_EVENT_NUM).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for ep in range(epochs):
        model.train()
        for bes, bem, ben, bxt, by in tr_loader:
            bes, bem, ben, bxt, by = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE), bxt.to(DEVICE), by.to(DEVICE)
            if ep < epochs - 6:
                ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                ev_drop[:, 0] = False
                bes = bes.masked_fill(ev_drop, 0)
                ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                bem = bem.masked_fill((torch.rand_like(bem.float()) < 0.10) & (bem > 0), 0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                loss = asymmetric_loss(model(bes, bem, ben, bxt), by, pos_weight=pos_weight, gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

    model.eval()
    with torch.no_grad():
        es_te = torch.tensor(EVENT_STREAM[te_idx].astype(np.int64), device=DEVICE)
        em_te = torch.tensor(EVENT_METHOD[te_idx].astype(np.int64), device=DEVICE)
        en_te_t = torch.tensor(en_te, device=DEVICE)
        xt_te_t = torch.tensor(Xt_te.astype(np.float32), device=DEVICE)
        P7_te = torch.sigmoid(model(es_te, em_te, en_te_t, xt_te_t)).cpu().numpy()
    return P7_te


# 2. Cross-Label Meta-Calibrator trained strictly on the ~220 nested inner-OOF rows!
def apply_cross_label_meta_220(tv_P7, tv_Y7, te_P7, tv_groups, seed=42):
    tv_meta = np.zeros_like(tv_P7)
    te_meta = np.zeros_like(te_P7)
    tv_Z = safe_logit(tv_P7)
    te_Z = safe_logit(te_P7)

    # Use clone-grouped 4-fold inner CV over tv so meta OOF is 100% clone-safe too!
    uniq_g = np.unique(tv_groups)
    g_to_loc, g_Y7 = {}, np.zeros((len(uniq_g), 7), dtype=int)
    for gi, gid in enumerate(uniq_g):
        loc = np.where(tv_groups == gid)[0].tolist()
        g_to_loc[gi] = loc
        g_Y7[gi] = (tv_Y7[loc].sum(axis=0) > 0).astype(int)

    mskf = MultilabelStratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    meta_splits = []
    for gtr, gva in mskf.split(np.zeros(len(uniq_g)), g_Y7):
        ltr = sorted([i for gi in gtr for i in g_to_loc[gi]])
        lva = sorted([i for gi in gva for i in g_to_loc[gi]])
        meta_splits.append((ltr, lva))

    for j in range(7):
        y = tv_Y7[:, j]
        if y.sum() < 3:
            tv_meta[:, j] = tv_P7[:, j]
            te_meta[:, j] = te_P7[:, j]
            continue

        for ltr, lva in meta_splits:
            if y[ltr].sum() == 0:
                tv_meta[lva, j] = tv_P7[lva, j]
                continue
            clf = LogisticRegression(C=0.4, class_weight="balanced", max_iter=500)
            clf.fit(tv_Z[ltr], y[ltr])
            tv_meta[lva, j] = clf.predict_proba(tv_Z[lva])[:, 1]

        clf_full = LogisticRegression(C=0.4, class_weight="balanced", max_iter=500)
        clf_full.fit(tv_Z, y)
        te_meta[:, j] = clf_full.predict_proba(te_Z)[:, 1]

    return expit(0.65 * safe_logit(tv_P7) + 0.35 * safe_logit(tv_meta)), expit(0.65 * safe_logit(te_P7) + 0.35 * safe_logit(te_meta))


# ---------------- RUN EXP-13 STEP 3 ----------------
t_start = time.time()
n = len(Y8)

oof_13d_P7, oof_13d_Y8 = np.zeros((n, 7)), np.zeros((n, 8), dtype=int)
oof_13e_P7, oof_13e_Patt, oof_13e_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
oof_13f_P7, oof_13f_Patt, oof_13f_Y8 = np.zeros((n, 7)), np.zeros(n), np.zeros((n, 8), dtype=int)
fr_13d, fr_13e, fr_13f = [], [], []

print("Running EXP-13 Step 3: Nested 4-Fold Full-TrainVal Deep(110) + Classical(110) + 220-Row Cross-Label Fusion...")

for f in GROUPED_FOLDS:
    f_num = f["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    tv = sorted(tr + va)

    inner_splits = make_inner_grouped_splits(tv, n_splits=4, seed=SEED + f_num * 13)
    tv_deep_P7 = np.zeros((len(tv), 7), dtype=float)
    tv_cls_P7 = np.zeros((len(tv), 7), dtype=float)
    tv_cls_Patt = np.zeros(len(tv), dtype=float)

    for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
        # 2-seed average of DeepEventNet(110) on GPU for lower variance
        d1 = fit_predict_deep_110(itr, iva, epochs=42, seed=SEED + f_num * 10 + s_idx)
        d2 = fit_predict_deep_110(itr, iva, epochs=42, seed=SEED + 500 + f_num * 10 + s_idx)
        tv_deep_P7[loc_va] = 0.5 * d1 + 0.5 * d2

        p7_c, patt_c = fit_predict_bd_bundle(itr, iva, seed=SEED + f_num)
        tv_cls_P7[loc_va] = p7_c
        tv_cls_Patt[loc_va] = patt_c

    # Outer fold: fit Deep(110) (2-seed avg) on 100% of train+val (~220 rows) -> predict outer test ONCE!
    te_deep_P7 = 0.5 * fit_predict_deep_110(tv, te, epochs=42, seed=SEED + f_num * 10) + \
                 0.5 * fit_predict_deep_110(tv, te, epochs=42, seed=SEED + 500 + f_num * 10)
    # Reuse EXP-13B outer test predictions already computed on exact same tv -> te!
    te_cls_P7 = oof_13b_P7[te]
    te_cls_Patt = oof_13b_Patt[te]

    # --- EXP-13D: Upgraded Deep Event BiGRU+MLP(110) alone (Full-TV + MaxMargin 220) ---
    thr_13d = tune_thresholds_maxmargin(tv_deep_P7, Y8[tv, 1:])
    y8_13d = decode_predictions(te_deep_P7, thr_13d)
    oof_13d_P7[te], oof_13d_Y8[te] = te_deep_P7, y8_13d
    r_d = compute_report(Y8[te], y8_13d, probs_to_P8(te_deep_P7))
    r_d["fold"] = f_num
    fr_13d.append(r_d)

    # --- EXP-13E: Logit Fusion of Full-TV Classical(110) + Full-TV Deep(110) on 220 inner-OOF rows ---
    tv_fused_P7 = expit(0.60 * safe_logit(tv_cls_P7) + 0.40 * safe_logit(tv_deep_P7))
    te_fused_P7 = expit(0.60 * safe_logit(te_cls_P7) + 0.40 * safe_logit(te_deep_P7))

    tv_deep_Patt = 1.0 - np.prod(1.0 - np.clip(tv_deep_P7, 0.0, 1.0), axis=1)
    te_deep_Patt = 1.0 - np.prod(1.0 - np.clip(te_deep_P7, 0.0, 1.0), axis=1)
    tv_fused_Patt = 0.60 * tv_cls_Patt + 0.40 * tv_deep_Patt
    te_fused_Patt = 0.60 * te_cls_Patt + 0.40 * te_deep_Patt

    thr_13e = tune_thresholds_maxmargin(tv_fused_P7, Y8[tv, 1:])
    gate_13e = tune_stage1_gate_maxmargin(tv_fused_P7, tv_fused_Patt, Y8[tv], thr_13e)
    y8_13e = decode_with_stage1_gate(te_fused_P7, te_fused_Patt, thr_13e, gate_13e)

    oof_13e_P7[te], oof_13e_Patt[te], oof_13e_Y8[te] = te_fused_P7, te_fused_Patt, y8_13e
    r_e = compute_report(Y8[te], y8_13e, np.column_stack([1.0 - te_fused_Patt, te_fused_P7]))
    r_e["fold"] = f_num
    fr_13e.append(r_e)

    # --- EXP-13F: 220-Row Clone-Grouped Cross-Label Meta-Calibrator + Multimodal Stage-1 Gate ---
    tv_xl_P7, te_xl_P7 = apply_cross_label_meta_220(tv_fused_P7, Y8[tv, 1:], te_fused_P7, GROUPS[tv], seed=SEED + f_num)
    thr_13f = tune_thresholds_maxmargin(tv_xl_P7, Y8[tv, 1:])
    gate_13f = tune_stage1_gate_maxmargin(tv_xl_P7, tv_fused_Patt, Y8[tv], thr_13f)
    y8_13f = decode_with_stage1_gate(te_xl_P7, te_fused_Patt, thr_13f, gate_13f)

    oof_13f_P7[te], oof_13f_Patt[te], oof_13f_Y8[te] = te_xl_P7, te_fused_Patt, y8_13f
    r_f = compute_report(Y8[te], y8_13f, np.column_stack([1.0 - te_fused_Patt, te_xl_P7]))
    r_f["fold"] = f_num
    fr_13f.append(r_f)

    print(f"  Outer Fold {f_num}/4 done | Deep110={r_d['macro_f1_8']:.4f} | Fused220={r_e['macro_f1_8']:.4f} | XLabel220={r_f['macro_f1_8']:.4f} ({time.time() - t_start:.1f}s)")

tot_sec = time.time() - t_start
res_13d = pack_res("exp13d_deep_bigru_110_fulltv", oof_13d_P7, 1.0 - probs_to_P8(oof_13d_P7)[:, 0], oof_13d_Y8, fr_13d, tot_sec)
res_13e = pack_res("exp13e_grand_fulltv_220", oof_13e_P7, oof_13e_Patt, oof_13e_Y8, fr_13e, tot_sec)
res_13f = pack_res("exp13f_grand_xlabel_220", oof_13f_P7, oof_13f_Patt, oof_13f_Y8, fr_13f, tot_sec)

save_exp_result("exp13d_deep_bigru_110_fulltv", "grouped_cv", "deep_bigru_110_fulltv", res_13d)
save_exp_result("exp13e_grand_fulltv_220", "grouped_cv", "grand_110_fulltv_mm", res_13e)
save_exp_result("exp13f_grand_xlabel_220", "grouped_cv", "grand_110_xlabel_mm", res_13f)
np.save(os.path.join(EXP13_CACHE, "oof_exp13d_deep110.npy"), oof_13d_P7)
np.save(os.path.join(EXP13_CACHE, "oof_exp13e_grand220.npy"), oof_13e_P7)
np.save(os.path.join(EXP13_CACHE, "oof_exp13f_xlabel220.npy"), oof_13f_P7)

final_rows = []
for name, r in [
    ("EXP-00C Basic Safe (17)", res_grouped),
    ("EXP-04E Old Classical Best", res_04e),
    ("EXP-06C Old Deep BiGRU(78)", res_06c),
    ("EXP-13B Classical(110) FullTV", res_13b),
    ("EXP-13D Deep BiGRU(110) FullTV", res_13d),
    ("EXP-13E Grand Deep+Cls FullTV", res_13e),
    ("EXP-13F Grand X-Label FullTV", res_13f),
]:
    p = r["pooled"]
    final_rows.append({
        "model": name, "macro_f1_8": p["macro_f1_8"], "ci95": r["ci95"],
        "mAP_8": p["mAP_8"], "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"], "hamming": p["hamming_loss"],
    })
print("\n=== EXP-13 STEP 3: FULL-TRAINVAL DEEP(110) + CLASSICAL(110) GRAND CHAMPION ===")
print(pd.DataFrame(final_rows).to_string(index=False))

champ = max([res_13b, res_13d, res_13e, res_13f], key=lambda r: r["pooled"]["macro_f1_8"])
print(f"\nOVERALL CHAMPION: {champ['exp_name']} | Macro-F1 = {champ['pooled']['macro_f1_8']:.4f} (95% CI: {champ['ci95']}) | mAP = {champ['pooled']['mAP_8']:.4f} | Subset Acc = {champ['pooled']['subset_acc']:.4f}")

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "13b_cls110": res_13b["pooled"]["per_label"][lbl]["f1"],
        "13d_deep110": res_13d["pooled"]["per_label"][lbl]["f1"],
        "13e_fused": res_13e["pooled"]["per_label"][lbl]["f1"],
        "13f_xlabel": res_13f["pooled"]["per_label"][lbl]["f1"],
        "champ_ap": champ["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 & AP (EXP-13 FINAL) ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-13 Step 3 OK!")
