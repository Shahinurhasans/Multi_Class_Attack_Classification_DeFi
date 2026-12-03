# ============================================================================
# CELL 14 -- CHAMPION HYBRID: DeFi-GraphMoE
#   Part A: DeFiGraphTabNet (4-Branch Neural + Graph Backbone, GPU AMP + EMA)
#     - Branch 1: 5-Stream Event BiGRU -> Multi-Head GATv2 Interaction Graph
#     - Branch 2: Multi-Scale Bytecode Conv1D (kernels k=3, 7, 15)
#     - Branch 3: Inductive k-NN GraphSAGE+Attention (k=16, strictly on itr)
#     - Branch 4: Tabular Residual MLP (132 features)
#     - Head    : Label-Query Cross-Attention (7 learnable class queries)
#     Trained via nested 3-fold clone-grouped inner-CV per outer fold so we
#     obtain zero-leakage tv_gnet (100% of tv) and 3-model ensemble te_gnet.
#     Per-fold predictions are cached to CACHE_DIR/preds_graphmoe/ for resume.
#
#   Part B: Regime-Aware Mixture-of-Experts (MoE) Meta-Stacker + Learned Gate
#     Fuses nested inner-OOF logits from ALL 4 diverse model families:
#       GBDT Suite + Static TF-IDF SVM + DeepEventTabNet + DeFiGraphTabNet
#     plus cross-model disagreement stds and contract-regime features
#     (tx activity, bytecode size, sender count) using a clone-grouped 4-fold
#     inner-OOF LightGBM (depth=3) + L2 Logistic meta-stacker + learned
#     Multimodal Stage-1 Benign Gate + max-margin thresholding.
#
#   Live flushed progress logs at every fold/inner-fold/epoch.
#   Runs in ~8-12 min on L4 GPU (instant resume if preds_graphmoe cached).
#   Depends on variables set by cell1_setup_load_cache.py.
# ============================================================================

import os, time, json, gc, copy
import numpy as np, pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ---- Device / AMP / Cache paths --------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_AMP = torch.cuda.is_available()
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
FUSED_OPT = torch.cuda.is_available()
BATCH_SIZE = 128 if IS_FULL_DATASET else 64
EVAL_BATCH_SIZE = 256
NUM_WORKERS_DL = min(4, os.cpu_count() or 2) if USE_AMP else 0

PRED_GMOE_DIR = f"{CACHE_DIR}/preds_graphmoe"
os.makedirs(PRED_GMOE_DIR, exist_ok=True)
T_GLOBAL = time.time()


def _ts():
    return f"{(time.time() - T_GLOBAL) / 60.0:5.1f}m"


def safe_logit(p, eps=1e-4):
    return logit(np.clip(p, eps, 1.0 - eps))


def noisy_or(p):
    return 1.0 - np.prod(1.0 - np.clip(p, 0.0, 1.0), axis=1)


def preprocess_fold(X_tr, X_te, col_names, log_cols=None, scale=False):
    X_tr = np.array(X_tr, dtype=np.float64, copy=True)
    X_te = np.array(X_te, dtype=np.float64, copy=True)
    for arr in (X_tr, X_te):
        arr[~np.isfinite(arr)] = np.nan
    for j in range(X_tr.shape[1]):
        valid = X_tr[:, j][~np.isnan(X_tr[:, j])]
        med = float(np.median(valid)) if len(valid) > 0 else 0.0
        for arr in (X_tr, X_te):
            bad = np.isnan(arr[:, j])
            if np.any(bad):
                arr[bad, j] = med
    if log_cols:
        lset = set(log_cols)
        for j, name in enumerate(col_names):
            if name in lset:
                X_tr[:, j] = np.log1p(np.clip(X_tr[:, j], 0.0, None))
                X_te[:, j] = np.log1p(np.clip(X_te[:, j], 0.0, None))
    if scale:
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd[sd < 1e-6] = 1.0
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd
    return X_tr, X_te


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


def decode_with_stage1_gate(P7, p_att, thr7, gate_thr, has_benign=True):
    Y7_hat = (P7 >= thr7[None, :]).astype(int)
    if has_benign:
        for i in range(len(P7)):
            if p_att[i] < gate_thr:
                Y7_hat[i, :] = 0
            elif Y7_hat[i].sum() == 0:
                Y7_hat[i, int(np.argmax(P7[i]))] = 1
    else:
        for i in range(len(P7)):
            if Y7_hat[i].sum() == 0:
                Y7_hat[i, int(np.argmax(P7[i]))] = 1
    return np.column_stack([(Y7_hat.sum(axis=1) == 0).astype(int), Y7_hat])


def tune_stage1_gate_maxmargin(P7_val, p_att_val, Y8_val, thr7):
    if int(Y8_val[:, 0].sum()) == 0:
        return 0.0
    active_j = [j for j in range(8) if Y8_val[:, j].sum() > 0]
    grid = np.linspace(0.15, 0.85, 71)
    scores = np.array([
        float(np.mean([
            f1_score(Y8_val[:, j],
                     decode_with_stage1_gate(P7_val, p_att_val, thr7, float(g), True)[:, j],
                     zero_division=0)
            for j in active_j
        ]))
        for g in grid
    ])
    return float(np.median(grid[scores >= float(scores.max()) - 1e-4]))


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


def make_group_splits(indices, Y7_sub, n_splits, seed_val):
    g_sub = GROUPS[indices]
    uniq_g = np.unique(g_sub)
    g_to_loc = {}
    g_Y7 = np.zeros((len(uniq_g), 7), dtype=int)
    for gi, gid in enumerate(uniq_g):
        loc = np.where(g_sub == gid)[0].tolist()
        g_to_loc[gi] = loc
        g_Y7[gi] = (Y7_sub[loc].sum(axis=0) > 0).astype(int)
    mskf = MultilabelStratifiedKFold(n_splits=min(n_splits, len(uniq_g)), shuffle=True, random_state=seed_val)
    return [
        (sorted([i for gi in gtr for i in g_to_loc[gi]]),
         sorted([i for gi in gva for i in g_to_loc[gi]]))
        for gtr, gva in mskf.split(np.zeros(len(uniq_g)), g_Y7)
    ]


def build_inductive_knn(X_tr, X_q, k=16, is_train=False):
    tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    q_t  = torch.tensor(X_q,  dtype=torch.float32, device=DEVICE)
    tr_n = F.normalize(tr_t, p=2, dim=1)
    q_n  = F.normalize(q_t,  p=2, dim=1)
    k_eff = min(k, len(X_tr) - (1 if is_train else 0))
    nbr_idx = np.zeros((len(X_q), k_eff), dtype=np.int64)
    nbr_sim = np.zeros((len(X_q), k_eff), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X_q), 1024):
            e = min(len(X_q), s + 1024)
            sims = torch.matmul(q_n[s:e], tr_n.T)
            if is_train:
                rows = torch.arange(e - s, device=DEVICE)
                cols = torch.arange(s, e, device=DEVICE)
                sims[rows, cols] = -1e9
            vals, inds = torch.topk(sims, k=k_eff, dim=1)
            nbr_idx[s:e] = inds.cpu().numpy()
            nbr_sim[s:e] = vals.cpu().numpy()
    del tr_t, q_t, tr_n, q_n
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return nbr_idx, nbr_sim


# ============================================================================
# PART A ARCHITECTURE: DeFiGraphTabNet (4-Branch + Label-Query Attention)
# ============================================================================
class DenseGATv2Layer(nn.Module):
    def __init__(self, d_model, n_heads=4, dropout=0.20):
        super().__init__()
        self.h = n_heads
        self.dh = d_model // n_heads
        self.w_l = nn.Linear(d_model, d_model, bias=False)
        self.w_r = nn.Linear(d_model, d_model, bias=False)
        self.a = nn.Parameter(torch.empty(1, n_heads, 1, self.dh))
        nn.init.xavier_uniform_(self.a)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj_mask):
        B, L, D = x.shape
        hl = self.w_l(x).view(B, L, self.h, self.dh).transpose(1, 2)
        hr = self.w_r(x).view(B, L, self.h, self.dh).transpose(1, 2)
        e = F.leaky_relu(hl.unsqueeze(3) + hr.unsqueeze(2), 0.2)
        scores = (e * self.a.unsqueeze(3)).sum(dim=-1).masked_fill(~adj_mask.unsqueeze(1), -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, hr).transpose(1, 2).reshape(B, L, D)
        return self.norm(x + self.drop(F.gelu(self.out_proj(out))))


class DeFiGraphTabNet(nn.Module):
    def __init__(self, tab_dim, d_model=96, method_buckets=1024, n_num=12, max_nodes=96):
        super().__init__()
        self.max_nodes = max_nodes
        # Branch 1: Event BiGRU -> GATv2 Interaction Graph
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.ev_in = nn.Sequential(nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20))
        self.ev_gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.ev_gat = DenseGATv2Layer(d_model, n_heads=4, dropout=0.20)
        self.ev_pool = nn.Linear(d_model, 1)

        # Branch 2: Multi-Scale Bytecode Conv1D (k=3, 7, 15)
        self.op_emb = nn.Embedding(258, 32, padding_idx=0)
        c_mid = d_model // 3
        c_rem = d_model - 2 * c_mid
        self.bc_k3  = nn.Sequential(nn.Conv1d(32, c_mid, 3, stride=4, padding=1), nn.BatchNorm1d(c_mid), nn.GELU())
        self.bc_k7  = nn.Sequential(nn.Conv1d(32, c_mid, 7, stride=4, padding=3), nn.BatchNorm1d(c_mid), nn.GELU())
        self.bc_k15 = nn.Sequential(nn.Conv1d(32, c_rem, 15, stride=4, padding=7), nn.BatchNorm1d(c_rem), nn.GELU())
        self.bc_out = nn.Sequential(nn.Conv1d(d_model, d_model, 5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU())
        self.bc_norm = nn.LayerNorm(d_model)

        # Branch 3: Inductive k-NN GraphSAGE + Attention
        self.tab_enc = nn.Sequential(
            nn.Linear(tab_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        self.knn_att = nn.Linear(d_model * 2 + 1, 1)
        self.knn_sage = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )

        # Branch 4: Direct Tabular Residual MLP
        self.tab_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )

        # Label-Query Cross-Attention Head (7 learnable attack-class queries)
        self.label_queries = nn.Parameter(torch.randn(1, 7, d_model) * 0.02)
        self.q_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.15, batch_first=True)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_ffn = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(0.20), nn.Linear(d_model, 1)
        )

    @staticmethod
    def build_adj(ev_s, ev_m):
        B, L = ev_s.shape
        dev = ev_s.device
        valid = ev_s > 0
        vp = valid.unsqueeze(2) & valid.unsqueeze(1)
        eye = torch.eye(L, dtype=torch.bool, device=dev).unsqueeze(0).expand(B, L, L)
        idx = torch.arange(L, device=dev)
        temp = ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() == 1).unsqueeze(0) & vp
        same_m = (ev_m.unsqueeze(2) == ev_m.unsqueeze(1)) & (ev_m.unsqueeze(2) > 0) & vp
        local = ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= 8).unsqueeze(0)
        same_s = (ev_s.unsqueeze(2) == ev_s.unsqueeze(1)) & local & vp
        return eye | temp | same_m | same_s

    def forward(self, ev_s, ev_m, ev_n, op_ids, x_tab, x_nbr, nbr_sim):
        # 1. Event BiGRU -> GATv2
        ev_s = ev_s[:, :self.max_nodes]
        ev_m = ev_m[:, :self.max_nodes]
        ev_n = ev_n[:, :self.max_nodes, :]
        sv = (ev_s > 0).clone(); sv[:, 0] = True
        adj = self.build_adj(ev_s, ev_m)
        eh = self.ev_in(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        eh, _ = self.ev_gru(eh)
        eh = self.ev_gat(eh, adj)
        ew = torch.softmax(self.ev_pool(eh).squeeze(-1).masked_fill(~sv, -1e4), dim=1).unsqueeze(-1)
        tok_graph = (eh * ew).sum(dim=1)

        # 2. Multi-Scale Bytecode Conv1D
        oe = self.op_emb(op_ids).transpose(1, 2)
        bh = torch.cat([self.bc_k3(oe), self.bc_k7(oe), self.bc_k15(oe)], dim=1)
        tok_bc = self.bc_norm(self.bc_out(bh).mean(dim=-1))

        # 3. Inductive k-NN GraphSAGE + Attention
        h_s = self.tab_enc(x_tab)
        h_n = self.tab_enc(x_nbr)
        B, K, D = h_n.shape
        att_in = torch.cat([h_s.unsqueeze(1).expand(B, K, D), h_n, nbr_sim.unsqueeze(-1)], dim=-1)
        alpha = torch.softmax(F.leaky_relu(self.knn_att(att_in).squeeze(-1), 0.2), dim=1).unsqueeze(-1)
        tok_knn = h_s + self.knn_sage(torch.cat([h_s, (h_n * alpha).sum(dim=1)], dim=-1))

        # 4. Direct Tabular Residual MLP
        tok_tab = h_s + self.tab_mlp(h_s)

        # Label-Query Cross-Attention over [tok_graph, tok_bc, tok_knn, tok_tab]
        mem = torch.stack([tok_graph, tok_bc, tok_knn, tok_tab], dim=1)  # [B, 4, D]
        q = self.label_queries.expand(B, -1, -1)                         # [B, 7, D]
        q_out, _ = self.q_attn(q, mem, mem)
        q_out = self.q_norm(q + q_out)
        return self.q_ffn(q_out).squeeze(-1)                             # [B, 7]


def update_ema(ema_model, model, decay=0.992):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


# ============================================================================
# STAGE A: NESTED 3-FOLD INNER-CV TRAINING OF DeFiGraphTabNet (CACHED PER FOLD)
# ============================================================================
seed = SEED
X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
EPOCHS_A = 20
K_NBR = 16

print("=" * 78)
print(f"[CELL 14 -- DeFi-GraphMoE CHAMPION HYBRID]  seed={seed}, N={N:,}, GPU={GPU_NAME}")
print("=" * 78, flush=True)

oof_gnet_P7 = np.zeros((N, 7), dtype=np.float32)
oof_gnet_Y8 = np.zeros((N, 8), dtype=int)

for f in FOLDS:
    f_num = f["fold"]
    cache_path = f"{PRED_GMOE_DIR}/seed{seed}_fold{f_num}.npz"
    c_cls = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")
    tv, te = c_cls["tv_idx"], c_cls["te_idx"]

    if os.path.exists(cache_path):
        g_dat = np.load(cache_path)
        tv_gnet, te_gnet = g_dat["tv_gnet"], g_dat["te_gnet"]
        print(f"  [STAGE A | fold {f_num+1}/{N_FOLDS}] loaded cached {cache_path} ({_ts()})", flush=True)
    else:
        t_f = time.time()
        print(f"\n  [STAGE A | fold {f_num+1}/{N_FOLDS}] Training DeFiGraphTabNet (3 inner folds x {EPOCHS_A} ep)...", flush=True)
        inner_splits = make_group_splits(tv, Y7[tv], n_splits=3, seed_val=seed + 900 + f_num)
        tv_gnet = np.zeros((len(tv), 7), dtype=np.float32)
        te_gnet_sum = np.zeros((len(te), 7), dtype=np.float64)

        for sp_i, (loc_tr, loc_va) in enumerate(inner_splits):
            t_sp = time.time()
            itr, iva = tv[loc_tr], tv[loc_va]

            # Normalize event numeric features strictly on itr
            en_tr, en_va, en_te = EVENT_NUM[itr].copy(), EVENT_NUM[iva].copy(), EVENT_NUM[te].copy()
            vtr = EVENT_STREAM[itr] > 0
            if vtr.any():
                mu, sd = en_tr[vtr].mean(axis=0), en_tr[vtr].std(axis=0)
                sd[sd < 1e-6] = 1.0
                en_tr = np.where(EVENT_STREAM[itr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
                en_va = np.where(EVENT_STREAM[iva][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
                en_te = np.where(EVENT_STREAM[te][:, :, None]  > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

            # Standardize 132 tabular features strictly on itr + build inductive k-NN
            X_tr, X_va = preprocess_fold(X_ALL_132[itr], X_ALL_132[iva], ALL_FEAT_COLS, LOG1P_COLS, scale=True)
            _,    X_te = preprocess_fold(X_ALL_132[itr], X_ALL_132[te],  ALL_FEAT_COLS, LOG1P_COLS, scale=True)
            X_tr = X_tr.astype(np.float32); X_va = X_va.astype(np.float32); X_te = X_te.astype(np.float32)

            tr_ni, tr_ns = build_inductive_knn(X_tr, X_tr, k=K_NBR, is_train=True)
            va_ni, va_ns = build_inductive_knn(X_tr, X_va, k=K_NBR, is_train=False)
            te_ni, te_ns = build_inductive_knn(X_tr, X_te, k=K_NBR, is_train=False)
            X_tr_gpu = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)

            dl_kw = dict(pin_memory=USE_AMP, num_workers=NUM_WORKERS_DL)
            tr_ld = DataLoader(TensorDataset(
                torch.tensor(EVENT_STREAM[itr].astype(np.int64)),
                torch.tensor(EVENT_METHOD[itr].astype(np.int64)),
                torch.tensor(en_tr),
                torch.tensor(OPCODE_SEQS[itr].astype(np.int64)),
                torch.tensor(X_tr),
                torch.tensor(tr_ni, dtype=torch.long),
                torch.tensor(tr_ns, dtype=torch.float32),
                torch.tensor(Y7[itr].astype(np.float32)),
            ), batch_size=BATCH_SIZE, shuffle=True, **dl_kw)
            va_ld = DataLoader(TensorDataset(
                torch.tensor(EVENT_STREAM[iva].astype(np.int64)),
                torch.tensor(EVENT_METHOD[iva].astype(np.int64)),
                torch.tensor(en_va),
                torch.tensor(OPCODE_SEQS[iva].astype(np.int64)),
                torch.tensor(X_va),
                torch.tensor(va_ni, dtype=torch.long),
                torch.tensor(va_ns, dtype=torch.float32),
            ), batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)
            te_ld = DataLoader(TensorDataset(
                torch.tensor(EVENT_STREAM[te].astype(np.int64)),
                torch.tensor(EVENT_METHOD[te].astype(np.int64)),
                torch.tensor(en_te),
                torch.tensor(OPCODE_SEQS[te].astype(np.int64)),
                torch.tensor(X_te),
                torch.tensor(te_ni, dtype=torch.long),
                torch.tensor(te_ns, dtype=torch.float32),
            ), batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)

            pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
            neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
            pw = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
            pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEVICE)

            torch.manual_seed(seed + f_num * 10 + sp_i)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + f_num * 10 + sp_i)

            model = DeFiGraphTabNet(
                tab_dim=X_tr.shape[1], d_model=96, n_num=EVENT_NUM.shape[-1],
                max_nodes=min(96, MAX_EVENTS),
            ).to(DEVICE)
            ema_model = copy.deepcopy(model).eval()
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2, fused=FUSED_OPT)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=EPOCHS_A, steps_per_epoch=max(1, len(tr_ld)))
            scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

            for ep in range(1, EPOCHS_A + 1):
                model.train()
                lsum, nb = 0.0, 0
                for bes, bem, ben, bop, bx, bni, bns, by in tr_ld:
                    bes = bes.to(DEVICE, non_blocking=True)
                    bem = bem.to(DEVICE, non_blocking=True)
                    ben = ben.to(DEVICE, non_blocking=True)
                    bop = bop.to(DEVICE, non_blocking=True)
                    bx  = bx.to(DEVICE, non_blocking=True)
                    bni = bni.to(DEVICE, non_blocking=True)
                    bns = bns.to(DEVICE, non_blocking=True)
                    by  = by.to(DEVICE, non_blocking=True)
                    bnx = X_tr_gpu[bni]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                        loss = asymmetric_loss(model(bes, bem, ben, bop, bx, bnx, bns), by, pos_weight=pos_weight)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt); scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    update_ema(ema_model, model, decay=0.992)
                    lsum += float(loss.item()); nb += 1
                if ep in (1, EPOCHS_A // 2, EPOCHS_A):
                    print(f"      [fold {f_num+1} inner {sp_i+1}/3 ep {ep:02d}/{EPOCHS_A}] "
                          f"loss={lsum/max(nb,1):.4f} | t={time.time()-t_sp:.1f}s | elapsed={_ts()}", flush=True)

            ema_model.eval()
            def _pred_gnet(ld):
                out = []
                with torch.no_grad():
                    for bes, bem, ben, bop, bx, bni, bns in ld:
                        bnx = X_tr_gpu[bni.to(DEVICE, non_blocking=True)]
                        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                            lg = ema_model(
                                bes.to(DEVICE, non_blocking=True), bem.to(DEVICE, non_blocking=True),
                                ben.to(DEVICE, non_blocking=True), bop.to(DEVICE, non_blocking=True),
                                bx.to(DEVICE, non_blocking=True), bnx, bns.to(DEVICE, non_blocking=True),
                            )
                        out.append(torch.sigmoid(lg).float().cpu().numpy())
                return np.vstack(out)

            tv_gnet[loc_va] = _pred_gnet(va_ld)
            te_gnet_sum += _pred_gnet(te_ld)
            print(f"    [fold {f_num+1} inner {sp_i+1}/3 DONE] inner_t={time.time()-t_sp:.1f}s", flush=True)

            del model, ema_model, opt, sched, scaler, X_tr_gpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        te_gnet = (te_gnet_sum / len(inner_splits)).astype(np.float32)
        np.savez(cache_path, tv_idx=tv, te_idx=te, tv_gnet=tv_gnet, te_gnet=te_gnet)
        print(f"  [STAGE A | fold {f_num+1}/{N_FOLDS} SAVED] fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)

    # Evaluate DeFiGraphTabNet standalone
    thr_g = tune_thresholds_maxmargin(tv_gnet, Y8[tv, 1:])
    y7_g = (te_gnet >= thr_g[None, :]).astype(int)
    oof_gnet_P7[te] = te_gnet
    oof_gnet_Y8[te] = np.column_stack([(y7_g.sum(axis=1) == 0).astype(int), y7_g])

rep_gnet = compute_report(
    Y8, oof_gnet_Y8,
    np.column_stack([np.prod(1.0 - np.clip(oof_gnet_P7, 0.0, 1.0), axis=1), oof_gnet_P7]),
)
os.makedirs(RESULT_DIR, exist_ok=True)
np.savez(f"{RESULT_DIR}/model7_defi_graphtabnet_oof.npz", P7=oof_gnet_P7, Y8=oof_gnet_Y8)
with open(f"{RESULT_DIR}/model7_defi_graphtabnet_report.json", "w") as fp:
    json.dump(rep_gnet, fp, indent=2)
pd.DataFrame(rep_gnet["per_label"]).T.to_csv(f"{RESULT_DIR}/model7_defi_graphtabnet_per_class.csv")

print("\n" + "-" * 78)
print(f"[STAGE A COMPLETE {_ts()}] DeFiGraphTabNet (alone): "
      f"Macro-F1={rep_gnet['macro_f1_present']:.4f} | mAP={rep_gnet['mAP_present']:.4f} | "
      f"SubsetAcc={rep_gnet['subset_acc']:.4f}")
print("-" * 78, flush=True)


# ============================================================================
# STAGE B: REGIME-AWARE MIXTURE-OF-EXPERTS (MoE) META-STACKER + LEARNED GATE
# ============================================================================
print(f"\n[STAGE B {_ts()}] Fitting Regime-Aware MoE Meta-Stacker (GBDT+SVM+Deep+GraphTabNet)...", flush=True)

REGIME_COLS = [c for c in ["n_total_events", "clean_code_bytes", "n_unique_senders"] if c in feat_df.columns]
REGIME_MAT = np.log1p(np.clip(feat_df[REGIME_COLS].to_numpy(dtype=np.float64), 0.0, None)) if REGIME_COLS else np.zeros((N, 1))

W4_GRID = [
    (0.45, 0.10, 0.20, 0.25), (0.50, 0.10, 0.25, 0.15), (0.40, 0.15, 0.20, 0.25),
    (0.35, 0.20, 0.20, 0.25), (0.55, 0.05, 0.20, 0.20), (0.30, 0.10, 0.30, 0.30),
    (0.45, 0.15, 0.15, 0.25), (0.60, 0.10, 0.15, 0.15), (0.35, 0.10, 0.25, 0.30),
    (0.50, 0.15, 0.20, 0.15),
]


def build_meta_features(p_gbdt, p_svm, p_deep, p_gnet, p_att_cls, idx):
    lg_g  = safe_logit(p_gbdt)
    lg_s  = safe_logit(p_svm)
    lg_d  = safe_logit(p_deep)
    lg_gn = safe_logit(p_gnet)
    stack4 = np.stack([lg_g, lg_s, lg_d, lg_gn], axis=0)  # [4, M, 7]
    disagree_std = stack4.std(axis=0)                     # [M, 7]
    gates = np.column_stack([
        safe_logit(p_att_cls),
        safe_logit(noisy_or(p_deep)),
        safe_logit(noisy_or(p_gnet)),
        np.max(p_gbdt, axis=1),
    ])
    return np.hstack([lg_g, lg_s, lg_d, lg_gn, disagree_std, gates, REGIME_MAT[idx]])


oof_moe_P7   = np.zeros((N, 7), dtype=np.float32)
oof_moe_Patt = np.zeros(N, dtype=np.float32)
oof_moe_Y8   = np.zeros((N, 8), dtype=int)

for f in FOLDS:
    f_num = f["fold"]; t_f = time.time()
    c_cls = np.load(f"{PRED_CLS_DIR}/seed{seed}_fold{f_num}.npz")
    d_dep = np.load(f"{PRED_DEEP_DIR}/seed{seed}_fold{f_num}.npz")
    g_net = np.load(f"{PRED_GMOE_DIR}/seed{seed}_fold{f_num}.npz")

    tv, te = c_cls["tv_idx"], c_cls["te_idx"]
    tv_gbdt, te_gbdt = c_cls["tv_gbdt"], c_cls["te_gbdt"]
    tv_svm,  te_svm  = c_cls["tv_svm"],  c_cls["te_svm"]
    tv_patt, te_patt = c_cls["tv_patt"], c_cls["te_patt"]
    tv_deep, te_deep = d_dep["tv_deep"], d_dep["te_deep"]
    tv_gnet, te_gnet = g_net["tv_gnet"], g_net["te_gnet"]

    # 1. Per-label AP-optimal 4-way convex logit fusion (strong linear anchor)
    tv_base = np.zeros((len(tv), 7), dtype=np.float64)
    te_base = np.zeros((len(te), 7), dtype=np.float64)
    for j in range(7):
        yj = Y8[tv, 1 + j]
        best_w = W4_GRID[0]
        if 0 < int(yj.sum()) < len(yj):
            best_ap = -1.0
            for w1, w2, w3, w4 in W4_GRID:
                pv = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j])
                           + w3 * safe_logit(tv_deep[:, j]) + w4 * safe_logit(tv_gnet[:, j]))
                ap = float(average_precision_score(yj, pv))
                if ap > best_ap:
                    best_ap, best_w = ap, (w1, w2, w3, w4)
        w1, w2, w3, w4 = best_w
        tv_base[:, j] = expit(w1 * safe_logit(tv_gbdt[:, j]) + w2 * safe_logit(tv_svm[:, j])
                              + w3 * safe_logit(tv_deep[:, j]) + w4 * safe_logit(tv_gnet[:, j]))
        te_base[:, j] = expit(w1 * safe_logit(te_gbdt[:, j]) + w2 * safe_logit(te_svm[:, j])
                              + w3 * safe_logit(te_deep[:, j]) + w4 * safe_logit(te_gnet[:, j]))

    # 2. Clone-grouped 4-fold inner-OOF Regime-Aware MoE Stacker (LightGBM depth-3 + L2 LR)
    M_tv = build_meta_features(tv_gbdt, tv_svm, tv_deep, tv_gnet, tv_patt, tv)
    M_te = build_meta_features(te_gbdt, te_svm, te_deep, te_gnet, te_patt, te)
    meta_splits = make_group_splits(tv, Y7[tv], n_splits=4, seed_val=seed + 1200 + f_num)

    tv_lgb_m = np.zeros_like(tv_base); te_lgb_m = np.zeros_like(te_base)
    tv_lr_m  = np.zeros_like(tv_base); te_lr_m  = np.zeros_like(te_base)

    for j in range(7):
        y = Y8[tv, 1 + j]
        pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos < 5 or neg < 5:
            tv_lgb_m[:, j] = tv_lr_m[:, j] = tv_base[:, j]
            te_lgb_m[:, j] = te_lr_m[:, j] = te_base[:, j]
            continue

        spw = float(np.sqrt(neg / max(pos, 1)))
        for ltr, lva in meta_splits:
            if y[ltr].sum() == 0 or y[ltr].sum() == len(ltr):
                tv_lgb_m[lva, j] = tv_lr_m[lva, j] = tv_base[lva, j]
                continue
            m_lgb = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=40, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=5.0, scale_pos_weight=spw, random_state=seed + j, n_jobs=-1, verbosity=-1,
            )
            m_lgb.fit(M_tv[ltr], y[ltr])
            tv_lgb_m[lva, j] = m_lgb.predict_proba(M_tv[lva])[:, 1]

            sc = StandardScaler()
            Xtr_s = sc.fit_transform(M_tv[ltr])
            Xva_s = sc.transform(M_tv[lva])
            m_lr = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500)
            m_lr.fit(Xtr_s, y[ltr])
            tv_lr_m[lva, j] = m_lr.predict_proba(Xva_s)[:, 1]

        m_lgb_full = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, scale_pos_weight=spw, random_state=seed + j, n_jobs=-1, verbosity=-1,
        )
        m_lgb_full.fit(M_tv, y)
        te_lgb_m[:, j] = m_lgb_full.predict_proba(M_te)[:, 1]

        sc_f = StandardScaler()
        m_lr_full = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500)
        m_lr_full.fit(sc_f.fit_transform(M_tv), y)
        te_lr_m[:, j] = m_lr_full.predict_proba(sc_f.transform(M_te))[:, 1]

    # Per-label inner-OOF optimal blend of (4-way base, LightGBM MoE, L2-LR MoE)
    tv_final = np.zeros_like(tv_base)
    te_final = np.zeros_like(te_base)
    META_GRID = [
        (0.50, 0.30, 0.20), (0.60, 0.25, 0.15), (0.40, 0.40, 0.20),
        (0.70, 0.15, 0.15), (0.50, 0.20, 0.30), (0.35, 0.45, 0.20),
        (0.80, 0.10, 0.10),
    ]
    for j in range(7):
        yj = Y8[tv, 1 + j]
        bw = META_GRID[0]
        if 0 < int(yj.sum()) < len(yj):
            bap = -1.0
            for wb, wl, wr in META_GRID:
                pv = expit(wb * safe_logit(tv_base[:, j]) + wl * safe_logit(tv_lgb_m[:, j]) + wr * safe_logit(tv_lr_m[:, j]))
                ap = float(average_precision_score(yj, pv))
                if ap > bap:
                    bap, bw = ap, (wb, wl, wr)
        wb, wl, wr = bw
        tv_final[:, j] = expit(wb * safe_logit(tv_base[:, j]) + wl * safe_logit(tv_lgb_m[:, j]) + wr * safe_logit(tv_lr_m[:, j]))
        te_final[:, j] = expit(wb * safe_logit(te_base[:, j]) + wl * safe_logit(te_lgb_m[:, j]) + wr * safe_logit(te_lr_m[:, j]))

    # 3. Learned Multimodal Stage-1 Benign-vs-Attack Gate (inner-OOF)
    y_att_tv = (Y8[tv, 0] == 0).astype(int)
    G_tv = np.column_stack([
        safe_logit(tv_patt), safe_logit(noisy_or(tv_deep)), safe_logit(noisy_or(tv_gnet)),
        np.sort(safe_logit(tv_final), axis=1)[:, -2:], tv_final.sum(axis=1),
    ])
    G_te = np.column_stack([
        safe_logit(te_patt), safe_logit(noisy_or(te_deep)), safe_logit(noisy_or(te_gnet)),
        np.sort(safe_logit(te_final), axis=1)[:, -2:], te_final.sum(axis=1),
    ])
    tv_patt_moe = np.zeros(len(tv), dtype=np.float64)
    if HAS_BENIGN and 0 < int(y_att_tv.sum()) < len(y_att_tv):
        for ltr, lva in meta_splits:
            if y_att_tv[ltr].sum() == 0 or y_att_tv[ltr].sum() == len(ltr):
                tv_patt_moe[lva] = tv_patt[lva]
                continue
            sc_g = StandardScaler()
            g_clf = LogisticRegression(C=0.5, max_iter=500)
            g_clf.fit(sc_g.fit_transform(G_tv[ltr]), y_att_tv[ltr])
            tv_patt_moe[lva] = g_clf.predict_proba(sc_g.transform(G_tv[lva]))[:, 1]
        sc_gf = StandardScaler()
        g_clf_f = LogisticRegression(C=0.5, max_iter=500)
        g_clf_f.fit(sc_gf.fit_transform(G_tv), y_att_tv)
        te_patt_moe = g_clf_f.predict_proba(sc_gf.transform(G_te))[:, 1]
    else:
        tv_patt_moe = 0.50 * tv_patt + 0.25 * noisy_or(tv_deep) + 0.25 * noisy_or(tv_gnet)
        te_patt_moe = 0.50 * te_patt + 0.25 * noisy_or(te_deep) + 0.25 * noisy_or(te_gnet)

    thr  = tune_thresholds_maxmargin(tv_final, Y8[tv, 1:])
    gate = tune_stage1_gate_maxmargin(tv_final, tv_patt_moe, Y8[tv], thr)
    y8_hat = decode_with_stage1_gate(te_final, te_patt_moe, thr, gate, HAS_BENIGN)

    oof_moe_P7[te]   = te_final
    oof_moe_Patt[te] = te_patt_moe
    oof_moe_Y8[te]   = y8_hat

    f1_fold = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                             for j in range(8) if int(Y8[te, j].sum()) > 0]))
    print(f"  [STAGE B | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_fold:.4f} | gate={gate:.2f} | "
          f"t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)

P8_moe = np.column_stack([1.0 - oof_moe_Patt, oof_moe_P7])
rep_moe = compute_report(Y8, oof_moe_Y8, P8_moe)

np.savez(f"{RESULT_DIR}/model8_defi_graph_moe_oof.npz", P7=oof_moe_P7, Patt=oof_moe_Patt, Y8=oof_moe_Y8)
with open(f"{RESULT_DIR}/model8_defi_graph_moe_report.json", "w") as fp:
    json.dump(rep_moe, fp, indent=2)
per_cls = pd.DataFrame(rep_moe["per_label"]).T
per_cls.index.name = "class"
per_cls.to_csv(f"{RESULT_DIR}/model8_defi_graph_moe_per_class.csv")

print("\n" + "=" * 78)
print(f"DeFi-GraphMoE CHAMPION HYBRID RESULTS  seed={seed}, N={N:,}, total={_ts()}")
print("=" * 78)
print(f"  Macro-F1 (present classes) : {rep_moe['macro_f1_present']:.4f}")
print(f"  Macro-F1 (all 8)           : {rep_moe['macro_f1_8']:.4f}")
print(f"  Micro-F1                   : {rep_moe['micro_f1']:.4f}")
print(f"  mAP (present)              : {rep_moe['mAP_present']:.4f}")
print(f"  Subset Accuracy            : {rep_moe['subset_acc']:.4f}")
print(f"  Hamming Loss               : {rep_moe['hamming_loss']:.4f}")

print("\n  PER-CLASS (F1 / Precision / Recall / AP / support)")
for name in LABELS8:
    d = rep_moe["per_label"][name]
    print(f"    {name:26s}  F1={d['f1']:.3f}  P={d['precision']:.3f}  "
          f"R={d['recall']:.3f}  AP={d['ap']:.3f}  support={d['support']:>5d}")

# Head-to-head comparison vs previous models if present
print("\n  HEAD-TO-HEAD VS PREVIOUS MODELS")
for lbl, fname in [
    ("Model 5 (Grand Fusion)",      "model5_fusion_report.json"),
    ("Model 6 (Fusion + X-Label)",  "model6_fusion_xlabel_report.json"),
    ("Model 7 (DeFiGraphTabNet)",   "model7_defi_graphtabnet_report.json"),
    ("Model 8 (DeFi-GraphMoE)",     "model8_defi_graph_moe_report.json"),
]:
    p = f"{RESULT_DIR}/{fname}"
    if os.path.exists(p):
        r = json.load(open(p))
        print(f"    {lbl:28s}  Macro-F1={r['macro_f1_present']:.4f}  "
              f"mAP={r['mAP_present']:.4f}  SubsetAcc={r['subset_acc']:.4f}")

print("\n[OK] CELL 14 (DeFi-GraphMoE) DONE.")
