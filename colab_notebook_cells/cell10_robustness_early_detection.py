# ============================================================================
# CELL 10 -- STAGE 7b: PROTOCOL E (EARLY-DETECTION CURVE) + ROBUSTNESS PLOT
#   Trains EarlyEventBiGRU (prefix-truncated at K in {1, 5, 10, 25, 50, All})
#   across 5 clone-grouped folds on GPU (bf16/fp16 AMP), blends 0.45 * SVM +
#   0.55 * EarlyEventBiGRU, evaluates K=0 (static SVM) through K=All, merges
#   with Cell 9's Protocols R/T/F report, and renders the 2-panel Q1 plot.
#
# Runs in ~4-6 min on L4 GPU. Depends on Cell 1 globals + Cell 2 (SVM) +
# Cell 3 (GBDT) + Cell 9 (exp12_rtf_report.json) outputs in RESULT_DIR.
# ============================================================================

import os, time, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_AMP = torch.cuda.is_available()
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
FUSED_OPT = torch.cuda.is_available()
BATCH_SIZE = 256 if IS_FULL_DATASET else 128
EVAL_BATCH_SIZE = 512
NUM_WORKERS_DL = min(4, os.cpu_count() or 2) if USE_AMP else 0
PERSISTENT = NUM_WORKERS_DL > 0
PREFETCH = 2 if NUM_WORKERS_DL > 0 else None


def asymmetric_loss(logits, targets, pos_weight=None, gamma_neg=2.0, gamma_pos=0.0, clip=0.05):
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = (1.0 - probs + clip).clamp(max=1.0) if clip > 0 else (1.0 - probs)
    los_pos = targets * torch.log(xs_pos.clamp(min=1e-7))
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
    if pos_weight is not None:
        los_pos = los_pos * pos_weight
    pt = xs_pos * targets + xs_neg * (1.0 - targets)
    one_sided_gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
    return (-(los_pos + los_neg) * torch.pow(1.0 - pt, one_sided_gamma)).mean()


def tune_thresholds_maxmargin(P7_val, Y7_val, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    thr7 = np.full(7, 0.5, dtype=float)
    for j in range(7):
        y, p = Y7_val[:, j], P7_val[:, j]
        if y.sum() == 0:
            thr7[j] = 1.01
            continue
        scores = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
        thr7[j] = float(np.median(grid[scores >= float(scores.max()) - 1e-4]))
    return thr7


def compute_report(Y_true8, Y_pred8, P8):
    per_label, f1_all, f1_present, aps = {}, [], [], []
    for j, name in enumerate(LABELS8):
        yt, yp, pr = Y_true8[:, j], Y_pred8[:, j], P8[:, j]
        sup = int(yt.sum())
        f1v = float(f1_score(yt, yp, zero_division=0)) if sup > 0 else 0.0
        apv = float(average_precision_score(yt, pr)) if (0 < sup < len(yt)) else 0.0
        per_label[name] = {
            "f1": round(f1v, 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4) if sup > 0 else 0.0,
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4) if sup > 0 else 0.0,
            "ap": round(apv, 4),
            "support": sup,
        }
        f1_all.append(f1v)
        if sup > 0:
            f1_present.append(f1v)
            if sup < len(yt):
                aps.append(apv)
    return {
        "macro_f1_present": round(float(np.mean(f1_present)) if f1_present else 0.0, 4),
        "macro_f1_8":       round(float(np.mean(f1_all)), 4),
        "micro_f1":         round(float(f1_score(Y_true8, Y_pred8, average="micro", zero_division=0)), 4),
        "mAP_present":      round(float(np.mean(aps)) if aps else 0.0, 4),
        "subset_acc":       round(float(np.all(Y_true8 == Y_pred8, axis=1).mean()), 4),
        "hamming_loss":     round(float(hamming_loss(Y_true8, Y_pred8)), 4),
        "n_present_classes": len(f1_present),
        "per_label": per_label,
    }


class EarlyEventBiGRU(nn.Module):
    def __init__(self, d_model=96, method_buckets=1024, n_num=12):
        super().__init__()
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj   = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.in_proj    = nn.Sequential(
            nn.Linear(16 + 32 + 48, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        self.gru       = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head      = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(0.25),
            nn.Linear(d_model * 2, 96), nn.GELU(), nn.Linear(96, 7),
        )

    def forward(self, ev_s, ev_m, ev_n):
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True
        x = self.in_proj(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        x, _ = self.gru(x)
        scores = self.attn_pool(x).squeeze(-1).masked_fill(~safe_valid, -1e4)
        vec_attn = (x * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        vec_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([vec_attn, vec_mean], dim=1))


# ----------------------------- run -----------------------------------------
t0 = time.time()
seed = SEED
EARLY_KS = [1, 5, 10, 25, 50, MAX_EVENTS]
early_oof_P7 = {k: np.zeros((N, 7), dtype=np.float32) for k in EARLY_KS}
early_oof_Y8 = {k: np.zeros((N, 8), dtype=int) for k in EARLY_KS}

print(f"[STAGE 7b -- PROTOCOL E: Early-Detection BiGRU (K=0..{MAX_EVENTS})]  "
      f"seed={seed}, {N_FOLDS}-fold CV on {GPU_NAME}\n")

for f in FOLDS:
    f_num = f["fold"]
    c_data = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")
    tv, te = c_data["tv_idx"], c_data["te_idx"]
    tv_svm, te_svm = c_data["tv_svm"], c_data["te_svm"]

    # Clone-grouped 82/18 split of tv for zero-leakage threshold tuning
    rng_e = np.random.default_rng(seed + 100 + f_num)
    tv_grps_e = np.unique(GROUPS[tv])
    rng_e.shuffle(tv_grps_e)
    va_ge = set(tv_grps_e[:max(1, int(0.18 * len(tv_grps_e)))].tolist())
    loc_tr = np.array([idx for idx, gi in enumerate(tv) if GROUPS[gi] not in va_ge], dtype=int)
    loc_va = np.array([idx for idx, gi in enumerate(tv) if GROUPS[gi] in va_ge], dtype=int)
    itr, iva = tv[loc_tr], tv[loc_va]

    en_tr, en_va, en_te = EVENT_NUM[itr].copy(), EVENT_NUM[iva].copy(), EVENT_NUM[te].copy()
    valid_tr = EVENT_STREAM[itr] > 0
    if valid_tr.any():
        mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        en_tr = np.where(EVENT_STREAM[itr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
        en_va = np.where(EVENT_STREAM[iva][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
        en_te = np.where(EVENT_STREAM[te][:, :, None]  > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    tr_ds = TensorDataset(
        torch.tensor(EVENT_STREAM[itr].astype(np.int64)),
        torch.tensor(EVENT_METHOD[itr].astype(np.int64)),
        torch.tensor(en_tr),
        torch.tensor(Y7[itr].astype(np.float32)),
    )
    dl_kwargs = dict(batch_size=BATCH_SIZE, shuffle=True, pin_memory=USE_AMP, num_workers=NUM_WORKERS_DL)
    if NUM_WORKERS_DL > 0:
        dl_kwargs.update(persistent_workers=PERSISTENT, prefetch_factor=PREFETCH)
    tr_loader = DataLoader(tr_ds, **dl_kwargs)

    pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
    neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
    pw_arr = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
    pos_weight = torch.tensor(pw_arr, dtype=torch.float32, device=DEVICE)

    torch.manual_seed(seed + f_num)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + f_num)

    ep_e = 30 if IS_FULL_DATASET else 38
    model_e = EarlyEventBiGRU(d_model=128 if IS_FULL_DATASET else 96, n_num=EVENT_NUM.shape[-1]).to(DEVICE)
    opt_e   = torch.optim.AdamW(model_e.parameters(), lr=1.5e-3, weight_decay=2e-2, fused=FUSED_OPT)
    sched_e = torch.optim.lr_scheduler.OneCycleLR(opt_e, max_lr=1.5e-3, epochs=ep_e, steps_per_epoch=max(1, len(tr_loader)))
    scaler_e = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

    for _ in range(ep_e):
        model_e.train()
        for bes, bem, ben, by in tr_loader:
            bes = bes.to(DEVICE, non_blocking=True)
            bem = bem.to(DEVICE, non_blocking=True)
            ben = ben.to(DEVICE, non_blocking=True)
            by  = by.to(DEVICE, non_blocking=True)
            if np.random.rand() < 0.50:
                k_cut = int(np.random.choice([1, 5, 10, 25, 50]))
                bes[:, k_cut:] = 0
                bem[:, k_cut:] = 0
                ben[:, k_cut:, :] = 0.0
            opt_e.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                loss = asymmetric_loss(model_e(bes, bem, ben), by, pos_weight=pos_weight)
            if scaler_e.is_enabled():
                scaler_e.scale(loss).backward()
                scaler_e.unscale_(opt_e)
                torch.nn.utils.clip_grad_norm_(model_e.parameters(), 1.0)
                scaler_e.step(opt_e)
                scaler_e.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_e.parameters(), 1.0)
                opt_e.step()
            sched_e.step()

    model_e.eval()
    def _pred_k(es_arr, em_arr, en_arr, k_val):
        es_k = es_arr.copy(); es_k[:, k_val:] = 0
        em_k = em_arr.copy(); em_k[:, k_val:] = 0
        en_k = en_arr.copy(); en_k[:, k_val:, :] = 0.0
        ds_k = TensorDataset(
            torch.tensor(es_k.astype(np.int64)),
            torch.tensor(em_k.astype(np.int64)),
            torch.tensor(en_k),
        )
        ld_k = DataLoader(ds_k, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                          pin_memory=USE_AMP, num_workers=min(2, NUM_WORKERS_DL))
        out = []
        with torch.no_grad():
            for bes, bem, ben in ld_k:
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    lg = model_e(bes.to(DEVICE, non_blocking=True),
                                 bem.to(DEVICE, non_blocking=True),
                                 ben.to(DEVICE, non_blocking=True))
                out.append(torch.sigmoid(lg).float().cpu().numpy())
        return np.vstack(out)

    for k_val in EARLY_KS:
        pv = 0.45 * tv_svm[loc_va] + 0.55 * _pred_k(EVENT_STREAM[iva], EVENT_METHOD[iva], en_va, k_val)
        pt = 0.45 * te_svm         + 0.55 * _pred_k(EVENT_STREAM[te],  EVENT_METHOD[te],  en_te, k_val)
        thr_k = tune_thresholds_maxmargin(pv, Y8[iva, 1:])
        y7_k = (pt >= thr_k[None, :]).astype(int)
        early_oof_P7[k_val][te] = pt
        early_oof_Y8[k_val][te] = np.column_stack([(y7_k.sum(axis=1) == 0).astype(int), y7_k])

    print(f"  [Protocol E fold {f_num+1}/{N_FOLDS}] cum_time={time.time()-t0:.1f}s", flush=True)
    del model_e, opt_e, sched_e, scaler_e
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# --- Assemble early-detection curve (K=0 from Model 1 SVM if available) ---
early_rows = []
svm_rep_path = f"{RESULT_DIR}/model1_svm_report.json"
if os.path.exists(svm_rep_path):
    rep_svm0 = json.load(open(svm_rep_path))
    early_rows.append({
        "K_events": "K=0 (t=0 Static)",
        "macro_f1_present": rep_svm0["macro_f1_present"],
        "mAP_present": rep_svm0["mAP_present"],
        "subset_acc": rep_svm0["subset_acc"],
    })
for k_val in EARLY_KS:
    rk = compute_report(
        Y8, early_oof_Y8[k_val],
        np.column_stack([np.prod(1.0 - np.clip(early_oof_P7[k_val], 0.0, 1.0), axis=1), early_oof_P7[k_val]]),
    )
    early_rows.append({
        "K_events": f"K={k_val}" if k_val < MAX_EVENTS else f"K=All ({MAX_EVENTS})",
        "macro_f1_present": rk["macro_f1_present"],
        "mAP_present": rk["mAP_present"],
        "subset_acc": rk["subset_acc"],
    })

early_df = pd.DataFrame(early_rows)
os.makedirs(RESULT_DIR, exist_ok=True)
early_csv = f"{RESULT_DIR}/exp12e_early_detection_curve.csv"
early_df.to_csv(early_csv, index=False)
print("\n=== PROTOCOL E -- EARLY-DETECTION CURVE (t=0 Static -> Full History) ===")
print(early_df.to_string(index=False))

# --- Merge with Cell 9 (Protocols R, T, F) + render 2-panel Q1 plot ---
rtf = {}
rtf_path = f"{RESULT_DIR}/exp12_rtf_report.json"
if os.path.exists(rtf_path):
    rtf = json.load(open(rtf_path))

exp12_json = f"{RESULT_DIR}/exp12_robustness_report.json"
with open(exp12_json, "w") as fp:
    json.dump({
        "protocol_R_noproxy": rtf.get("protocol_R_noproxy"),
        "protocol_T_temporal": rtf.get("protocol_T_temporal"),
        "protocol_F_unseen_families": rtf.get("protocol_F_unseen_families"),
        "protocol_E_early_curve": early_rows,
    }, fp, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
ax = axes[0]
xk = np.arange(len(early_df))
ax.plot(xk, early_df["macro_f1_present"], marker="o", linewidth=2.4, color="#2563eb", label="Macro-F1")
ax.plot(xk, early_df["mAP_present"],      marker="s", linewidth=2.4, color="#10b981", label="mAP")
for i, fv in enumerate(early_df["macro_f1_present"]):
    ax.text(i, fv + 0.018, f"{fv:.3f}", ha="center", fontsize=8, color="#1d4ed8")
ax.set_xticks(xk)
ax.set_xticklabels(early_df["K_events"], rotation=25, ha="right", fontsize=8)
ax.set_ylim(0.0, 1.08)
ax.set_ylabel("Score (Clone-Grouped 5-Fold CV)")
ax.set_title("Protocol E: Early-Detection Curve (t=0 -> Full History)")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1]
rob_labels, rob_f1, rob_map = [], [], []
gbdt_rep_path = f"{RESULT_DIR}/model2_gbdt_report.json"
if os.path.exists(gbdt_rep_path):
    rep_g = json.load(open(gbdt_rep_path))
    rob_labels.append("Full GBDT Suite\n(All Features)")
    rob_f1.append(rep_g["macro_f1_present"])
    rob_map.append(rep_g["mAP_present"])
for key, lbl in [
    ("protocol_R_noproxy", "Protocol R\nNo Rule-Proxy"),
    ("protocol_T_temporal", "Protocol T\nTemporal >=2023"),
    ("protocol_F_unseen_families", "Protocol F\nUnseen Families"),
]:
    if rtf.get(key) is not None:
        rob_labels.append(lbl)
        rob_f1.append(rtf[key]["macro_f1_present"])
        rob_map.append(rtf[key]["mAP_present"])

if rob_labels:
    xr = np.arange(len(rob_labels))
    ax.bar(xr - 0.18, rob_f1,  width=0.35, label="Macro-F1", color="#2563eb")
    ax.bar(xr + 0.18, rob_map, width=0.35, label="mAP",      color="#10b981")
    for i, (fv, mv) in enumerate(zip(rob_f1, rob_map)):
        ax.text(i - 0.18, fv + 0.015, f"{fv:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, mv + 0.015, f"{mv:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xr)
    ax.set_xticklabels(rob_labels, fontsize=8)
    ax.set_ylim(0.0, 1.10)
    ax.set_title("Q1 Robustness Stress Tests (Protocols R, T, F)")
    ax.legend()

plt.tight_layout()
fig2_path = f"{RESULT_DIR}/exp12_q1_robustness_suite.png"
plt.savefig(fig2_path, dpi=150)
plt.show()

print(f"\n  wall-time: {time.time()-t0:.1f}s")
print(f"  saved: {early_csv}")
print(f"         {exp12_json}")
print(f"         {fig2_path}")
print("\n[OK] CELL 10 (PROTOCOL E + ROBUSTNESS SUITE) DONE.")
