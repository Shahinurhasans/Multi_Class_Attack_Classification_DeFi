# ============================================================
# EXP-06 | STEP 2: Deep Behavioral Event-Sequence Models (T4 GPU)
#   - Standardizes EVENT_NUM per fold on train valid events ONLY
#   - EXP-06A: Event Transformer (2-layer + attention pool)
#   - EXP-06B: Event BiGRU (2-layer + attention pool)
#   - EXP-06C: Event BiGRU + Residual TabularMLP (sequences + 78 aggregates)
#   - Trained on cuda:0 (AMP fp16, ASL loss, event/method dropout,
#     early stopping on inner-val mAP) under frozen GROUPED_FOLDS
# ============================================================

import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
print("EXP-06 training device:", DEVICE, "| AMP fp16:", USE_AMP)

if "asymmetric_loss" not in globals():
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


# 1. Event-Sequence + Optional TabularMLP Neural Network
class DeepEventNet(nn.Module):
    def __init__(self, arch="bigru", tab_dim=0, d_model=96, method_buckets=1024, n_num=12):
        super().__init__()
        self.arch = arch
        self.use_tab = tab_dim > 0

        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 24, padding_idx=0)
        self.num_proj = nn.Sequential(
            nn.Linear(n_num, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(16 + 24 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )

        if arch == "transformer":
            self.pos_emb = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=0.25, activation="gelu", batch_first=True,
            )
            self.seq_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            seq_out = d_model
        else:
            self.seq_enc = nn.GRU(
                d_model, d_model // 2, num_layers=2,
                batch_first=True, bidirectional=True, dropout=0.25,
            )
            seq_out = d_model

        self.attn_pool = nn.Linear(seq_out, 1)

        head_in = seq_out * 2  # attention pool + mean pool
        if self.use_tab:
            self.tab_mlp = nn.Sequential(
                nn.Linear(tab_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(128, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(0.30),
            )
            head_in += 96

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(0.35),
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 7),
        )

    def forward(self, ev_s, ev_m, ev_n, tab_x=None):
        valid = ev_s > 0  # [B, L]
        # Ensure at least position 0 is valid to avoid NaN on any empty sequence
        safe_valid = valid.clone()
        safe_valid[:, 0] = True

        x = torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1)
        x = self.in_proj(x)

        if self.arch == "transformer":
            x = x + self.pos_emb[:, :x.size(1), :]
            x = self.seq_enc(x, src_key_padding_mask=~safe_valid)
        else:
            x, _ = self.seq_enc(x)

        # Masked attention pool + masked mean pool
        scores = self.attn_pool(x).squeeze(-1)
        scores = scores.masked_fill(~safe_valid, -1e4)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        vec_attn = (x * w).sum(dim=1)

        m_float = safe_valid.unsqueeze(-1).float()
        vec_mean = (x * m_float).sum(dim=1) / m_float.sum(dim=1).clamp(min=1.0)
        feat = torch.cat([vec_attn, vec_mean], dim=1)

        if self.use_tab and tab_x is not None:
            feat = torch.cat([feat, self.tab_mlp(tab_x)], dim=1)

        return self.head(feat)


# 2. Fold trainer for DeepEventNet (strictly fold-safe normalization + inner-val early stopping)
def make_deep_event_fn(arch="bigru", use_tab=False, epochs=55, batch_size=32, lr=1.5e-3):
    def fold_fn(tr, va, te):
        torch.manual_seed(SEED + len(te))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + len(te))

        # Standardize EVENT_NUM strictly on train valid events
        en_tr = EVENT_NUM[tr].copy()
        en_va = EVENT_NUM[va].copy()
        en_te = EVENT_NUM[te].copy()
        valid_tr = EVENT_STREAM[tr] > 0
        if valid_tr.any():
            mu = en_tr[valid_tr].mean(axis=0)
            sd = en_tr[valid_tr].std(axis=0)
            sd[sd < 1e-6] = 1.0
            en_tr = np.where(EVENT_STREAM[tr][:, :, None] > 0, (en_tr - mu) / sd, 0.0)
            en_va = np.where(EVENT_STREAM[va][:, :, None] > 0, (en_va - mu) / sd, 0.0)
            en_te = np.where(EVENT_STREAM[te][:, :, None] > 0, (en_te - mu) / sd, 0.0)

        # Optional fold-standardized 78 behavioral aggregates
        if use_tab:
            Xt_tr, Xt_va, Xt_te = preprocess_fold(
                X_behav[tr], X_behav[va], X_behav[te],
                col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=True,
            )
            tab_dim = Xt_tr.shape[1]
        else:
            Xt_tr = np.zeros((len(tr), 1), dtype=np.float32)
            Xt_va = np.zeros((len(va), 1), dtype=np.float32)
            Xt_te = np.zeros((len(te), 1), dtype=np.float32)
            tab_dim = 0

        es_tr = torch.tensor(EVENT_STREAM[tr].astype(np.int64), dtype=torch.long)
        es_va = torch.tensor(EVENT_STREAM[va].astype(np.int64), dtype=torch.long)
        es_te = torch.tensor(EVENT_STREAM[te].astype(np.int64), dtype=torch.long)

        em_tr = torch.tensor(EVENT_METHOD[tr].astype(np.int64), dtype=torch.long)
        em_va = torch.tensor(EVENT_METHOD[va].astype(np.int64), dtype=torch.long)
        em_te = torch.tensor(EVENT_METHOD[te].astype(np.int64), dtype=torch.long)

        en_tr_t = torch.tensor(en_tr.astype(np.float32), dtype=torch.float32)
        en_va_t = torch.tensor(en_va.astype(np.float32), dtype=torch.float32)
        en_te_t = torch.tensor(en_te.astype(np.float32), dtype=torch.float32)

        xt_tr_t = torch.tensor(Xt_tr.astype(np.float32), dtype=torch.float32)
        xt_va_t = torch.tensor(Xt_va.astype(np.float32), dtype=torch.float32)
        xt_te_t = torch.tensor(Xt_te.astype(np.float32), dtype=torch.float32)
        y_tr_t = torch.tensor(Y7[tr].astype(np.float32), dtype=torch.float32)

        tr_loader = DataLoader(
            TensorDataset(es_tr, em_tr, en_tr_t, xt_tr_t, y_tr_t),
            batch_size=batch_size, shuffle=True,
        )

        pos_cnt = Y7[tr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(tr) - pos_cnt).astype(np.float32)
        pos_weight = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), dtype=torch.float32, device=DEVICE)

        model = DeepEventNet(arch=arch, tab_dim=tab_dim, d_model=96, method_buckets=METHOD_BUCKETS, n_num=N_EVENT_NUM).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader))
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

        best_val_map, best_state, patience_left = -1.0, None, 15

        for ep in range(epochs):
            model.train()
            for bes, bem, ben, bxt, by in tr_loader:
                bes, bem, ben, bxt, by = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE), bxt.to(DEVICE), by.to(DEVICE)

                # Training-only augmentation: 10% event dropout + 10% method dropout
                if ep < epochs - 5:
                    ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                    ev_drop[:, 0] = False
                    bes = bes.masked_fill(ev_drop, 0)
                    ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                    m_drop = (torch.rand_like(bem.float()) < 0.10) & (bem > 0)
                    bem = bem.masked_fill(m_drop, 0)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    logits = model(bes, bem, ben, bxt if use_tab else None)
                    loss = asymmetric_loss(logits, by, pos_weight=pos_weight, gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(es_va.to(DEVICE), em_va.to(DEVICE), en_va_t.to(DEVICE), xt_va_t.to(DEVICE) if use_tab else None)).cpu().numpy()

            aps = [average_precision_score(Y7[va, j], p_va[:, j]) for j in range(7) if Y7[va, j].sum() > 0]
            val_map = float(np.mean(aps)) if aps else 0.0
            if val_map > best_val_map + 1e-4:
                best_val_map = val_map
                best_state = copy.deepcopy(model.state_dict())
                patience_left = 15
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            P7_va = torch.sigmoid(model(es_va.to(DEVICE), em_va.to(DEVICE), en_va_t.to(DEVICE), xt_va_t.to(DEVICE) if use_tab else None)).cpu().numpy()
            P7_te = torch.sigmoid(model(es_te.to(DEVICE), em_te.to(DEVICE), en_te_t.to(DEVICE), xt_te_t.to(DEVICE) if use_tab else None)).cpu().numpy()
        return P7_va, P7_te

    return fold_fn


def wrap_store_s6(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        store_dict[(len(tr), len(va), int(te[0]))] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-06 STEP 2 ----------------
st_06a, st_06b, st_06c = {}, {}, {}

res_06a = run_cv("exp06a_event_transformer", wrap_store_s6(make_deep_event_fn(arch="transformer", use_tab=False), st_06a), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp06a_event_transformer", "grouped_cv", "event_transformer", res_06a)
np.save(os.path.join(EXP06_CACHE, "oof_exp06a_tf.npy"), res_06a["oof_P7"])

res_06b = run_cv("exp06b_event_bigru", wrap_store_s6(make_deep_event_fn(arch="bigru", use_tab=False), st_06b), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp06b_event_bigru", "grouped_cv", "event_bigru", res_06b)
np.save(os.path.join(EXP06_CACHE, "oof_exp06b_bigru.npy"), res_06b["oof_P7"])

res_06c = run_cv("exp06c_event_bigru_tabmlp", wrap_store_s6(make_deep_event_fn(arch="bigru", use_tab=True), st_06c), GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp06c_event_bigru_tabmlp", "grouped_cv", "event_bigru_tabmlp", res_06c)
np.save(os.path.join(EXP06_CACHE, "oof_exp06c_bigru_tab.npy"), res_06c["oof_P7"])

runs_06 = [
    ("exp01d_gbdt_behav (ref)", res_blend),
    ("exp06a_event_transformer", res_06a),
    ("exp06b_event_bigru", res_06b),
    ("exp06c_event_bigru_tabmlp", res_06c),
]
rows_06 = []
for name, r in runs_06:
    p = r["pooled"]
    rows_06.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

df06 = pd.DataFrame(rows_06)
df06.to_csv(os.path.join(EXP06_RESULTS, "exp06_deep_event_comparison.csv"), index=False)
print("\n=== EXP-06: DEEP BEHAVIORAL EVENT-SEQUENCE ENCODERS (HONEST GROUPED CV) ===")
print(df06.to_string(index=False))

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "01d_gbdt": res_blend["pooled"]["per_label"][lbl]["f1"],
        "06a_tf": res_06a["pooled"]["per_label"][lbl]["f1"],
        "06b_bigru": res_06b["pooled"]["per_label"][lbl]["f1"],
        "06c_bigru_tab": res_06c["pooled"]["per_label"][lbl]["f1"],
        "06c_ap": res_06c["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1: DEEP EVENT MODELS vs EXP-01 GBDT ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-06 Step 2 OK! EXP-06 COMPLETE!")
