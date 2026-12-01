# ============================================================
# FULL PIPELINE | STEP 5: Deep Event BiGRU+MLP & HybridNet (GPU AMP)
#   - Auto-uses bf16 on H100/A100, fp16 on T4
#   - Resumable per (seed, fold) checkpoint saved to cache/preds_deep/
#   - Trains our proven Deep Event BiGRU + TabularMLP (2-seed avg)
#     on 100% of trainval + Nested 4-Fold Clone-Grouped Inner OOF
# ============================================================

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PRED_DEEP_DIR = os.path.join(CACHE_DIR, "preds_deep")
os.makedirs(PRED_DEEP_DIR, exist_ok=True)

USE_AMP = torch.cuda.is_available()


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


class DeepEventTabNet(nn.Module):
    def __init__(self, tab_dim, d_model=128, method_buckets=1024, n_num=12):
        super().__init__()
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.in_proj = nn.Sequential(
            nn.Linear(16 + 32 + 48, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn_pool = nn.Linear(d_model, 1)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.30),
            nn.Linear(192, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.25),
        )
        # Compact bytecode Conv1D branch fused directly into DeepEventTabNet
        self.op_emb = nn.Embedding(258, 32, padding_idx=0)
        self.bc_conv = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(64, 96, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(96, 96, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(96), nn.GELU(),
        )
        self.bc_attn = nn.Linear(96, 1)

        head_in = d_model * 3 + 96
        self.head = nn.Sequential(
            nn.LayerNorm(head_in), nn.Dropout(0.30),
            nn.Linear(head_in, 128), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(128, 7),
        )

    def forward(self, ev_s, ev_m, ev_n, tab_x, op_ids):
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True
        x = self.in_proj(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        x, _ = self.gru(x)
        scores = self.attn_pool(x).squeeze(-1).masked_fill(~safe_valid, -1e4)
        vec_attn = (x * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        vec_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        tab_vec = self.tab_mlp(tab_x)

        bx = self.bc_conv(self.op_emb(op_ids).transpose(1, 2)).transpose(1, 2)
        bc_vec = (bx * torch.softmax(self.bc_attn(bx), dim=1)).sum(dim=1)

        return self.head(torch.cat([vec_attn, vec_mean, tab_vec, bc_vec], dim=1))


def fit_predict_deep_fold(tr_idx, te_idx, seed=42):
    X_mat = X_ALL_132 if IS_FULL_DATASET else X_BD_110
    cols = ALL_FEAT_COLS if IS_FULL_DATASET else BD_110_COLS
    lcols = LOG1P_COLS if IS_FULL_DATASET else LOG_110
    epochs = 35 if IS_FULL_DATASET else 42
    d_model = 128 if IS_FULL_DATASET else 96

    Xt_tr, Xt_te = preprocess_fold(X_mat[tr_idx], X_mat[te_idx], col_names=cols, log_cols=lcols, scale=True)

    en_tr, en_te = EVENT_NUM[tr_idx].copy(), EVENT_NUM[te_idx].copy()
    valid_tr = EVENT_STREAM[tr_idx] > 0
    if valid_tr.any():
        mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        en_tr = np.where(EVENT_STREAM[tr_idx][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
        en_te = np.where(EVENT_STREAM[te_idx][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    tr_ds = TensorDataset(
        torch.tensor(EVENT_STREAM[tr_idx].astype(np.int64)),
        torch.tensor(EVENT_METHOD[tr_idx].astype(np.int64)),
        torch.tensor(en_tr),
        torch.tensor(Xt_tr.astype(np.float32)),
        torch.tensor(OPCODE_SEQS[tr_idx].astype(np.int64)),
        torch.tensor(Y7[tr_idx].astype(np.float32)),
    )
    te_ds = TensorDataset(
        torch.tensor(EVENT_STREAM[te_idx].astype(np.int64)),
        torch.tensor(EVENT_METHOD[te_idx].astype(np.int64)),
        torch.tensor(en_te),
        torch.tensor(Xt_te.astype(np.float32)),
        torch.tensor(OPCODE_SEQS[te_idx].astype(np.int64)),
    )

    pos_cnt = Y7[tr_idx].sum(axis=0).astype(np.float32)
    neg_cnt = (len(tr_idx) - pos_cnt).astype(np.float32)
    pos_weight = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 4.5), dtype=torch.float32, device=DEVICE)

    P_sum = np.zeros((len(te_idx), 7), dtype=np.float32)
    n_ens_seeds = 1 if IS_FULL_DATASET else 2  # Full dataset already has 3 outer seeds!

    for s_off in range(n_ens_seeds):
        torch.manual_seed(seed + s_off * 300)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + s_off * 300)

        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
        te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE * 2, shuffle=False)

        model = DeepEventTabNet(tab_dim=Xt_tr.shape[1], d_model=d_model).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=epochs, steps_per_epoch=len(tr_loader))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        for ep in range(epochs):
            model.train()
            for bes, bem, ben, bxt, bop, by in tr_loader:
                bes, bem, ben = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE)
                bxt, bop, by = bxt.to(DEVICE), bop.to(DEVICE), by.to(DEVICE)
                if ep < epochs - 5:
                    ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                    ev_drop[:, 0] = False
                    bes = bes.masked_fill(ev_drop, 0)
                    ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                    bem = bem.masked_fill((torch.rand_like(bem.float()) < 0.10) & (bem > 0), 0)
                    bop = bop.masked_fill((torch.rand_like(bop.float()) < 0.05) & (bop > 0), 257)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model(bes, bem, ben, bxt, bop), by, pos_weight=pos_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bes, bem, ben, bxt, bop in te_loader:
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = model(bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE), bxt.to(DEVICE), bop.to(DEVICE))
                preds.append(torch.sigmoid(logits).float().cpu().numpy())
        P_sum += np.vstack(preds)

    return P_sum / float(n_ens_seeds)


# ---------------- RUN STEP 5 (RESUMABLE PER FOLD) ----------------
t0 = time.time()
for seed in SEEDS:
    for f in ALL_SEED_FOLDS[seed]:
        f_num = f["fold"]
        out_npz = os.path.join(PRED_DEEP_DIR, f"seed{seed}_fold{f_num}.npz")
        if os.path.exists(out_npz):
            print(f"  [SKIP cached] Deep GPU seed={seed} fold={f_num}")
            continue

        tv, te = f["trainval"], f["test"]
        inner_splits = make_inner_grouped_splits(tv, Y8, GROUPS, n_splits=4, seed=seed + f_num * 13)
        tv_deep = np.zeros((len(tv), 7), dtype=np.float32)

        for s_idx, (itr, iva, loc_va) in enumerate(inner_splits):
            tv_deep[loc_va] = fit_predict_deep_fold(itr, iva, seed=seed + f_num * 10 + s_idx)

        te_deep = fit_predict_deep_fold(tv, te, seed=seed + f_num * 10)
        np.savez(out_npz, tv_deep=tv_deep, te_deep=te_deep)
        print(f"  Saved Deep GPU seed={seed} fold={f_num}/{N_FOLDS - 1} ({time.time() - t0:.1f}s)")

print("Full Pipeline Step 5 (Deep GPU Models) OK!")
