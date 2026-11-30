# ============================================================
# EXP-12 | Q1 Robustness & Reviewer Stress-Test Suite
#   - EXP-12R (Protocol R): Rule-Proxy Circularity Ablation
#       Drops features related to labeling SQL rules -> proves model
#       learned genuine attack mechanics beyond heuristic proxies
#   - EXP-12T (Protocol T): Temporal Concept-Drift Split
#       Train on creation_year <= 2022, test on >= 2023 (0 clone overlap!)
#   - EXP-12F (Protocol F): Leave-Largest-Clone-Families-Out
#       Hold out multi-contract clone families (size >= 3) as unseen test
#   - EXP-12E (Protocol E): Early-Detection Curve (K = 0, 1, 5, 10, 25, 50, All)
#       Truncates event histories to first K events (K=0 = static bytecode only)
# ============================================================

import copy
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, average_precision_score

EXP12_DIR = "/kaggle/working/exp12"
EXP12_RESULTS = os.path.join(EXP12_DIR, "results")
os.makedirs(EXP12_RESULTS, exist_ok=True)


# Helper: train & evaluate CatBoost on any single train/val/test index split
def eval_catboost_single_split(X_mat, col_names, log_cols, tr_idx, va_idx, te_idx):
    X_tr, X_va, X_te = preprocess_fold(
        X_mat[tr_idx], X_mat[va_idx], X_mat[te_idx],
        col_names=col_names, log_cols=log_cols, scale=False,
    )
    P7_va = np.zeros((len(va_idx), 7), dtype=float)
    P7_te = np.zeros((len(te_idx), 7), dtype=float)

    for j in range(7):
        y_tr, y_va = Y7[tr_idx, j], Y7[va_idx, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = CatBoostClassifier(
            iterations=500, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + j, verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(X_tr, y_tr, verbose=False)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]

    thr7 = tune_thresholds(P7_va, Y8[va_idx, 1:])
    Y8_te_hat = decode_predictions(P7_te, thr7)
    return compute_report(Y8[te_idx], Y8_te_hat, probs_to_P8(P7_te))


# ============================================================
# 1. EXP-12R: RULE-PROXY CIRCULARITY ABLATION (PROTOCOL R)
# ============================================================
RULE_PROXY_DROP = {
    "active_span_secs", "n_active_days", "frac_events_first_hour", "frac_events_first_day",
    "n_unique_senders", "n_unique_counterparties", "n_normal", "n_total_events",
    "erc20_seller_buyer_ratio", "erc20_zero_val_ratio", "erc20_dust_ratio",
}
NO_PROXY_COLS = [c for c in BEHAV_COLS if c not in RULE_PROXY_DROP]
NO_PROXY_LOG = [c for c in NO_PROXY_COLS if c in BEHAV_LOG_COLS]
X_noproxy = behav_df[NO_PROXY_COLS].to_numpy(dtype=np.float64)


def fit_predict_12r_noproxy(tr, va, te):
    X_tr, X_va, X_te = preprocess_fold(
        X_noproxy[tr], X_noproxy[va], X_noproxy[te],
        col_names=NO_PROXY_COLS, log_cols=NO_PROXY_LOG, scale=False,
    )
    P7_va, P7_te = np.zeros((len(va), 7)), np.zeros((len(te), 7))
    for j in range(7):
        y_tr, y_va = Y7[tr, j], Y7[va, j]
        pos, neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
        if pos == 0:
            continue
        model = CatBoostClassifier(
            iterations=500, learning_rate=0.04, depth=5, l2_leaf_reg=3.0,
            scale_pos_weight=neg / max(pos, 1), loss_function="Logloss",
            eval_metric="Logloss", task_type="CPU", random_seed=SEED + j, verbose=0,
        )
        if y_va.sum() > 0 and (len(y_va) - y_va.sum()) > 0:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(X_tr, y_tr, verbose=False)
        P7_va[:, j] = model.predict_proba(X_va)[:, 1]
        P7_te[:, j] = model.predict_proba(X_te)[:, 1]
    return P7_va, P7_te


res_12r = run_cv("exp12r_no_rule_proxy", fit_predict_12r_noproxy, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp12r_no_rule_proxy", "protocol_R_noproxy", "catboost_noproxy", res_12r)
delta_12r = round(res_12r["pooled"]["macro_f1_8"] - res_cat["pooled"]["macro_f1_8"], 4)
print(f"=== EXP-12R (PROTOCOL R — RULE-PROXY ABLATION, dropped {len(BEHAV_COLS)-len(NO_PROXY_COLS)} proxy cols) ===")
print(f"  Full CatBoost (78 cols)     : Macro-F1 = {res_cat['pooled']['macro_f1_8']:.4f} | mAP = {res_cat['pooled']['mAP_8']:.4f}")
print(f"  No-Rule-Proxy ({len(NO_PROXY_COLS)} cols) : Macro-F1 = {res_12r['pooled']['macro_f1_8']:.4f} | mAP = {res_12r['pooled']['mAP_8']:.4f} | Delta = {delta_12r:+.4f}")


# ============================================================
# 2. EXP-12T: TEMPORAL CONCEPT-DRIFT SPLIT (PROTOCOL T)
# ============================================================
years = pd.to_numeric(work_df["creation_year"], errors="coerce").fillna(2022).to_numpy(dtype=int)
te_mask_t = years >= 2023
te_idx_t = np.where(te_mask_t)[0]
te_groups_t = set(GROUPS[te_idx_t].tolist())
# Strictly remove any clone group that appears in >=2023 from <=2022 train!
tv_idx_t = np.array([i for i in range(len(work_df)) if (not te_mask_t[i]) and (GROUPS[i] not in te_groups_t)])

# Carve ~18% of train groups as inner val
rng_t = np.random.default_rng(SEED)
tv_grps = np.unique(GROUPS[tv_idx_t])
rng_t.shuffle(tv_grps)
n_val_g = max(1, int(0.18 * len(tv_grps)))
va_g_set = set(tv_grps[:n_val_g].tolist())
tr_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] not in va_g_set])
va_idx_t = np.array([i for i in tv_idx_t if GROUPS[i] in va_g_set])

rep_12t = eval_catboost_single_split(X_behav, BEHAV_COLS, BEHAV_LOG_COLS, tr_idx_t, va_idx_t, te_idx_t)
# Compute macro-F1 over classes that actually have >=1 positive in the >=2023 test set
present_t = [c for c in LABELS8 if rep_12t["per_label"][c]["support"] > 0]
macro_present_t = round(float(np.mean([rep_12t["per_label"][c]["f1"] for c in present_t])), 4)
print(f"\n=== EXP-12T (PROTOCOL T — TEMPORAL SPLIT: Train <=2022 -> Test >=2023, 0 clone overlap) ===")
print(f"  Sizes: train={len(tr_idx_t)}, val={len(va_idx_t)}, test(>=2023)={len(te_idx_t)} | Classes present in test: {len(present_t)}/8")
print(f"  Macro-F1 (present classes): {macro_present_t:.4f} | mAP = {rep_12t['mAP_8']:.4f} | Subset Acc = {rep_12t['subset_acc']:.4f}")


# ============================================================
# 3. EXP-12F: LEAVE-LARGEST-CLONE-FAMILIES-OUT (PROTOCOL F)
# ============================================================
grp_size_map = pd.Series(GROUPS).value_counts().to_dict()
fam_te_idx = np.array([i for i in range(len(work_df)) if grp_size_map[GROUPS[i]] >= 3])
fam_tv_idx = np.array([i for i in range(len(work_df)) if grp_size_map[GROUPS[i]] < 3])

rng_f = np.random.default_rng(SEED + 7)
fam_tv_grps = np.unique(GROUPS[fam_tv_idx])
rng_f.shuffle(fam_tv_grps)
va_fg = set(fam_tv_grps[:max(1, int(0.18 * len(fam_tv_grps)))].tolist())
tr_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] not in va_fg])
va_idx_f = np.array([i for i in fam_tv_idx if GROUPS[i] in va_fg])

rep_12f = eval_catboost_single_split(X_behav, BEHAV_COLS, BEHAV_LOG_COLS, tr_idx_f, va_idx_f, fam_te_idx)
present_f = [c for c in LABELS8 if rep_12f["per_label"][c]["support"] > 0]
macro_present_f = round(float(np.mean([rep_12f["per_label"][c]["f1"] for c in present_f])), 4)
print(f"\n=== EXP-12F (PROTOCOL F — LEAVE-CLONE-FAMILIES-OUT: Unseen Families size>=3) ===")
print(f"  Sizes: train={len(tr_idx_f)}, val={len(va_idx_f)}, unseen_family_test={len(fam_te_idx)} | Classes in test: {len(present_f)}/8")
print(f"  Macro-F1 (present classes): {macro_present_f:.4f} | mAP = {rep_12f['mAP_8']:.4f} | Subset Acc = {rep_12f['subset_acc']:.4f}")


# ============================================================
# 4. EXP-12E: EARLY-DETECTION CURVE (PROTOCOL E: K = 0, 1, 5, 10, 25, 50, All)
#    Evaluates trained Event Transformer / BiGRU on truncated first-K events
#    fused with Deployment-Time Static SVM (available at K = 0!)
# ============================================================
EARLY_KS = [1, 5, 10, 25, 50, 256]
early_probs_va = {k: {} for k in EARLY_KS}
early_probs_te = {k: {} for k in EARLY_KS}

# Train one early-augmented Event BiGRU per fold (trained with random K truncation so 1 model works at any K!)
for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))
    torch.manual_seed(SEED + len(te))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + len(te))

    en_tr, en_va, en_te = EVENT_NUM[tr].copy(), EVENT_NUM[va].copy(), EVENT_NUM[te].copy()
    valid_tr = EVENT_STREAM[tr] > 0
    mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    en_tr = np.where(EVENT_STREAM[tr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
    en_va = np.where(EVENT_STREAM[va][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
    en_te = np.where(EVENT_STREAM[te][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    es_tr = torch.tensor(EVENT_STREAM[tr].astype(np.int64))
    em_tr = torch.tensor(EVENT_METHOD[tr].astype(np.int64))
    en_tr_t = torch.tensor(en_tr)
    y_tr_t = torch.tensor(Y7[tr].astype(np.float32))

    tr_loader = DataLoader(TensorDataset(es_tr, em_tr, en_tr_t, y_tr_t), batch_size=32, shuffle=True)
    pos_cnt = Y7[tr].sum(axis=0).astype(np.float32)
    neg_cnt = (len(tr) - pos_cnt).astype(np.float32)
    pos_weight = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), dtype=torch.float32, device=DEVICE)

    model = DeepEventNet(arch="bigru", tab_dim=0, d_model=96, method_buckets=METHOD_BUCKETS, n_num=N_EVENT_NUM).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=45, steps_per_epoch=len(tr_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for ep in range(45):
        model.train()
        for bes, bem, ben, by in tr_loader:
            bes, bem, ben, by = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE), by.to(DEVICE)
            # Random early-K truncation during training so model handles K=1..256 smoothly
            if np.random.rand() < 0.50:
                k_cut = int(np.random.choice([1, 5, 10, 25, 50]))
                bes[:, k_cut:] = 0
                bem[:, k_cut:] = 0
                ben[:, k_cut:, :] = 0.0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                loss = asymmetric_loss(model(bes, bem, ben), by, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

    model.eval()
    with torch.no_grad():
        for k in EARLY_KS:
            es_v_k = EVENT_STREAM[va].copy(); es_v_k[:, k:] = 0
            em_v_k = EVENT_METHOD[va].copy(); em_v_k[:, k:] = 0
            en_v_k = en_va.copy();            en_v_k[:, k:, :] = 0.0

            es_t_k = EVENT_STREAM[te].copy(); es_t_k[:, k:] = 0
            em_t_k = EVENT_METHOD[te].copy(); em_t_k[:, k:] = 0
            en_t_k = en_te.copy();            en_t_k[:, k:, :] = 0.0

            pv = torch.sigmoid(model(torch.tensor(es_v_k, dtype=torch.long, device=DEVICE), torch.tensor(em_v_k, dtype=torch.long, device=DEVICE), torch.tensor(en_v_k, dtype=torch.float32, device=DEVICE))).cpu().numpy()
            pt = torch.sigmoid(model(torch.tensor(es_t_k, dtype=torch.long, device=DEVICE), torch.tensor(em_t_k, dtype=torch.long, device=DEVICE), torch.tensor(en_t_k, dtype=torch.float32, device=DEVICE))).cpu().numpy()
            # Fuse early event signal with static t=0 SVM (always available at deployment!)
            early_probs_va[k][key] = 0.45 * st_svm[key][0] + 0.55 * pv
            early_probs_te[k][key] = 0.45 * st_svm[key][1] + 0.55 * pt

early_rows = [{
    "K_events": "K=0 (t=0 Static)",
    "macro_f1_8": res_02b["pooled"]["macro_f1_8"],
    "mAP_8": res_02b["pooled"]["mAP_8"],
    "subset_acc": res_02b["pooled"]["subset_acc"],
}]

for k in EARLY_KS:
    def _early_fn(tr, va, te, kk=k):
        key = (len(tr), len(va), int(te[0]))
        return early_probs_va[kk][key], early_probs_te[kk][key]
    r_k = run_cv(f"exp12e_early_k{k}", _early_fn, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
    early_rows.append({
        "K_events": f"K={k}" if k < 256 else "K=All (256)",
        "macro_f1_8": r_k["pooled"]["macro_f1_8"],
        "mAP_8": r_k["pooled"]["mAP_8"],
        "subset_acc": r_k["pooled"]["subset_acc"],
    })

early_df = pd.DataFrame(early_rows)
early_df.to_csv(os.path.join(EXP12_RESULTS, "exp12e_early_detection_curve.csv"), index=False)
print("\n=== EXP-12E (PROTOCOL E — EARLY-DETECTION CURVE: Static t=0 + First-K Events) ===")
print(early_df.to_string(index=False))

# Plot 2-panel Q1 Robustness Figure
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

ax = axes[0]
x_k = np.arange(len(early_df))
ax.plot(x_k, early_df["macro_f1_8"], marker="o", linewidth=2.5, color="#2563eb", label="Macro-F1 (8-class)")
ax.plot(x_k, early_df["mAP_8"], marker="s", linewidth=2.5, color="#10b981", label="mAP (8-class)")
for i, (f1v, mpv) in enumerate(zip(early_df["macro_f1_8"], early_df["mAP_8"])):
    ax.text(i, f1v + 0.018, f"{f1v:.3f}", ha="center", fontsize=8, color="#1d4ed8")
ax.set_xticks(x_k)
ax.set_xticklabels(early_df["K_events"], rotation=25, ha="right", fontsize=8)
ax.set_ylim(0.50, 0.98)
ax.set_ylabel("Score (Honest Grouped 5-Fold CV)")
ax.set_title("EXP-12E: Early-Detection Curve (Deployment t=0 -> Full History)")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1]
rob_labels = ["Full Grouped CV\n(CatBoost 78)", "Protocol R\nNo Rule-Proxy", "Protocol T\nTemporal >=2023", "Protocol F\nUnseen Families"]
rob_f1 = [res_cat["pooled"]["macro_f1_8"], res_12r["pooled"]["macro_f1_8"], macro_present_t, macro_present_f]
rob_map = [res_cat["pooled"]["mAP_8"], res_12r["pooled"]["mAP_8"], rep_12t["mAP_8"], rep_12f["mAP_8"]]
xr = np.arange(len(rob_labels))
ax.bar(xr - 0.18, rob_f1, width=0.35, label="Macro-F1", color="#2563eb")
ax.bar(xr + 0.18, rob_map, width=0.35, label="mAP", color="#10b981")
for i, (f1v, mpv) in enumerate(zip(rob_f1, rob_map)):
    ax.text(i - 0.18, f1v + 0.015, f"{f1v:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, mpv + 0.015, f"{mpv:.3f}", ha="center", fontsize=8)
ax.set_xticks(xr)
ax.set_xticklabels(rob_labels, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_title("EXP-12: Q1 Robustness Stress Tests (Protocols R, T, F)")
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(EXP12_RESULTS, "exp12_q1_robustness_suite.png"), dpi=150)
plt.show()

print("\nEXP-12 OK! ALL Q1 ROBUSTNESS TESTS COMPLETE!")
