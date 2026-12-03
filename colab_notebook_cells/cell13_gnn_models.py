# ============================================================================
# CELL 13 -- INDUCTIVE GRAPH NEURAL NETWORK MODELS (G1 & G2)
#   Pure PyTorch (no PyG wheel build needed), strictly leak-free under
#   clone-grouped 5-fold CV (seed=42, 82/18 clone-grouped inner validation):
#
#   G1. Per-Contract Interaction Graph GAT (EventGraphGAT)
#       Each contract's 5-stream event sequence is turned into a directed
#       interaction graph (temporal edges t<->t+1 + same-stream/same-method
#       co-occurrence edges + self-loops), processed by 2 multi-head GATv2
#       layers with edge-masked attention and attention+mean graph readout.
#
#   G2. Inductive k-NN Contract-Similarity GNN (GraphSAGE + Attention)
#       Builds a k-NN cosine-similarity graph (k=16) over standardized 132
#       tabular features strictly against the training split (itr): train
#       nodes aggregate from itr neighbors, val/test nodes inductively attach
#       to itr neighbors only (zero test-to-test or label leakage).
#
#   Auto-resumes if results/extra_g*_{report.json} already exist.
#   Runs in ~6-10 min total on L4 GPU. Depends on cell1_setup_load_cache.py.
# ============================================================================

import os, time, json, gc
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_AMP = torch.cuda.is_available()
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
FUSED_OPT = torch.cuda.is_available()
BATCH_SIZE = 128 if IS_FULL_DATASET else 64
EVAL_BATCH_SIZE = 256
NUM_WORKERS_DL = min(4, os.cpu_count() or 2) if USE_AMP else 0
T_GLOBAL = time.time()


def _ts():
    return f"{(time.time() - T_GLOBAL) / 60.0:5.1f}m"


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


def make_inner_split(tv, seed_val):
    rng = np.random.default_rng(seed_val)
    tv_grps = np.unique(GROUPS[tv])
    rng.shuffle(tv_grps)
    va_g = set(tv_grps[:max(1, int(0.18 * len(tv_grps)))].tolist())
    itr = np.array([i for i in tv if GROUPS[i] not in va_g], dtype=int)
    iva = np.array([i for i in tv if GROUPS[i] in va_g], dtype=int)
    return itr, iva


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


def save_outputs(prefix, title, oof_P7, oof_Y8, t_start):
    P8 = np.column_stack([np.prod(1.0 - np.clip(oof_P7, 0.0, 1.0), axis=1), oof_P7])
    rep = compute_report(Y8, oof_Y8, P8)
    os.makedirs(RESULT_DIR, exist_ok=True)
    np.savez(f"{RESULT_DIR}/{prefix}_oof.npz", P7=oof_P7, Y8=oof_Y8)
    with open(f"{RESULT_DIR}/{prefix}_report.json", "w") as fp:
        json.dump(rep, fp, indent=2)
    per_cls = pd.DataFrame(rep["per_label"]).T
    per_cls.index.name = "class"
    per_cls.to_csv(f"{RESULT_DIR}/{prefix}_per_class.csv")
    print(f"  [DONE {_ts()}] {title}: Macro-F1={rep['macro_f1_present']:.4f} | "
          f"mAP={rep['mAP_present']:.4f} | SubsetAcc={rep['subset_acc']:.4f} | "
          f"time={time.time()-t_start:.1f}s\n", flush=True)
    return rep


# ============================================================================
# G1: PER-CONTRACT INTERACTION GRAPH GAT (EventGraphGAT)
# ============================================================================
class DenseGATv2Layer(nn.Module):
    """Multi-head GATv2 layer over batched per-contract adjacency masks."""
    def __init__(self, d_model, n_heads=4, dropout=0.20):
        super().__init__()
        assert d_model % n_heads == 0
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
        # x: [B, L, D], adj_mask: [B, L, L] bool (True = edge exists)
        B, L, D = x.shape
        hl = self.w_l(x).view(B, L, self.h, self.dh).transpose(1, 2)  # [B, H, L, dh]
        hr = self.w_r(x).view(B, L, self.h, self.dh).transpose(1, 2)  # [B, H, L, dh]
        # GATv2 dynamic attention: a^T LeakyReLU(hl_i + hr_j)
        # Decompose via pairwise sum in fp32-safe chunks (L <= 128)
        e = F.leaky_relu(hl.unsqueeze(3) + hr.unsqueeze(2), negative_slope=0.2)  # [B, H, L, L, dh]
        scores = (e * self.a.unsqueeze(3)).sum(dim=-1)  # [B, H, L, L]
        scores = scores.masked_fill(~adj_mask.unsqueeze(1), -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, hr).transpose(1, 2).reshape(B, L, D)
        return self.norm(x + self.drop(F.gelu(self.out_proj(out))))


class EventGraphGAT(nn.Module):
    """Per-contract directed interaction graph GAT over the 5-stream event sequence."""
    def __init__(self, d_model=96, n_heads=4, method_buckets=1024, n_num=12, max_nodes=96):
        super().__init__()
        self.max_nodes = max_nodes
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.in_proj = nn.Sequential(
            nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        self.gat1 = DenseGATv2Layer(d_model, n_heads=n_heads, dropout=0.20)
        self.gat2 = DenseGATv2Layer(d_model, n_heads=n_heads, dropout=0.20)
        self.readout_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(0.25),
            nn.Linear(d_model * 2, 96), nn.GELU(), nn.Linear(96, 7),
        )

    @staticmethod
    def build_interaction_adj(ev_s, ev_m):
        # ev_s, ev_m: [B, L]
        B, L = ev_s.shape
        device = ev_s.device
        valid = (ev_s > 0)
        valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, L, L]

        # 1. Self-loops (always enabled so padding/single-node rows stay numerically valid)
        eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0).expand(B, L, L)
        # 2. Temporal bidirectional edges (t <-> t+1)
        idx = torch.arange(L, device=device)
        temp = ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() == 1).unsqueeze(0) & valid_pair
        # 3. Same-method interaction edges (excluding method=0)
        same_m = (ev_m.unsqueeze(2) == ev_m.unsqueeze(1)) & (ev_m.unsqueeze(2) > 0) & valid_pair
        # 4. Same-stream local window edges (|i-j| <= 8 within same stream)
        local_win = ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= 8).unsqueeze(0)
        same_s = (ev_s.unsqueeze(2) == ev_s.unsqueeze(1)) & local_win & valid_pair

        return eye | temp | same_m | same_s

    def forward(self, ev_s, ev_m, ev_n):
        ev_s = ev_s[:, :self.max_nodes]
        ev_m = ev_m[:, :self.max_nodes]
        ev_n = ev_n[:, :self.max_nodes, :]
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True

        adj = self.build_interaction_adj(ev_s, ev_m)
        h = self.in_proj(torch.cat([
            self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)
        ], dim=-1))
        h = self.gat1(h, adj)
        h = self.gat2(h, adj)

        w = torch.softmax(self.readout_attn(h).squeeze(-1).masked_fill(~safe_valid, -1e4), dim=1).unsqueeze(-1)
        g_attn = (h * w).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        g_mean = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([g_attn, g_mean], dim=1))


# ============================================================================
# G2: INDUCTIVE k-NN CONTRACT-SIMILARITY GNN (GraphSAGE + Attention)
# ============================================================================
def build_inductive_knn_features(X_tr, X_q, k=16, is_train=False):
    """Find top-k cosine neighbors of X_q strictly inside X_tr (leak-free)."""
    tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    q_t  = torch.tensor(X_q,  dtype=torch.float32, device=DEVICE)
    tr_n = F.normalize(tr_t, p=2, dim=1)
    q_n  = F.normalize(q_t,  p=2, dim=1)

    n_q = len(X_q)
    k_eff = min(k, len(X_tr) - (1 if is_train else 0))
    nbr_idx = np.zeros((n_q, k_eff), dtype=np.int64)
    nbr_sim = np.zeros((n_q, k_eff), dtype=np.float32)

    chunk = 1024
    with torch.no_grad():
        for start in range(0, n_q, chunk):
            end = min(n_q, start + chunk)
            sims = torch.matmul(q_n[start:end], tr_n.T)  # [C, N_tr]
            if is_train:
                rows = torch.arange(end - start, device=DEVICE)
                cols = torch.arange(start, end, device=DEVICE)
                sims[rows, cols] = -1e9  # exclude self
            vals, inds = torch.topk(sims, k=k_eff, dim=1)
            nbr_idx[start:end] = inds.cpu().numpy()
            nbr_sim[start:end] = vals.cpu().numpy()
    del tr_t, q_t, tr_n, q_n
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return nbr_idx, nbr_sim


class InductiveKNNGNN(nn.Module):
    """2-layer GraphSAGE + Attention-Weighted k-NN GNN over tabular contract profiles."""
    def __init__(self, in_dim, d_model=128, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        # Layer 1: Attention-weighted neighbor aggregation + GraphSAGE concat
        self.att1 = nn.Linear(d_model * 2 + 1, 1)
        self.sage1 = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        # Layer 2: Residual refinement over updated self + neighbor summary
        self.att2 = nn.Linear(d_model * 2 + 1, 1)
        self.sage2 = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, 96), nn.GELU(), nn.Linear(96, 7),
        )

    def _agg(self, h_self, h_nbr, sim, att_layer, sage_layer):
        # h_self: [B, D], h_nbr: [B, K, D], sim: [B, K, 1]
        B, K, D = h_nbr.shape
        hs_exp = h_self.unsqueeze(1).expand(B, K, D)
        logits = F.leaky_relu(att_layer(torch.cat([hs_exp, h_nbr, sim], dim=-1)).squeeze(-1), 0.2)
        alpha = torch.softmax(logits, dim=1).unsqueeze(-1)  # [B, K, 1]
        m = (h_nbr * alpha).sum(dim=1)
        return h_self + sage_layer(torch.cat([h_self, m], dim=-1))

    def forward(self, x_self, x_nbr, sim):
        # x_self: [B, F], x_nbr: [B, K, F], sim: [B, K]
        h_s = self.in_proj(x_self)
        h_n = self.in_proj(x_nbr)
        sim_u = sim.unsqueeze(-1)
        h_s = self._agg(h_s, h_n, sim_u, self.att1, self.sage1)
        h_s = self._agg(h_s, h_n, sim_u, self.att2, self.sage2)
        return self.head(h_s)


# ============================================================================
# RUN G1: PER-CONTRACT INTERACTION GRAPH GAT
# ============================================================================
gnn_reports = {}
prefix_g1, title_g1 = "extra_g1_event_gat", "G1. Per-Contract Interaction Graph GAT (EventGraphGAT)"
if os.path.exists(f"{RESULT_DIR}/{prefix_g1}_report.json"):
    gnn_reports["G1_event_gat"] = json.load(open(f"{RESULT_DIR}/{prefix_g1}_report.json"))
    print(f"[SKIP {_ts()}] {title_g1} already cached "
          f"(Macro-F1={gnn_reports['G1_event_gat']['macro_f1_present']:.4f})", flush=True)
else:
    t_m = time.time()
    epochs_g1 = 25
    print(f"\n{'='*78}\n[START {_ts()}] {title_g1}  (epochs={epochs_g1}, GPU={GPU_NAME})\n{'='*78}", flush=True)
    oof_P7 = np.zeros((N, 7), dtype=np.float32)
    oof_Y8 = np.zeros((N, 8), dtype=int)

    for f in FOLDS:
        f_num = f["fold"]; t_f = time.time()
        tv = np.array(f["trainval"], dtype=int); te = np.array(f["test"], dtype=int)
        itr, iva = make_inner_split(tv, SEED + 700 + f_num)

        en_tr, en_va, en_te = EVENT_NUM[itr].copy(), EVENT_NUM[iva].copy(), EVENT_NUM[te].copy()
        valid_tr = EVENT_STREAM[itr] > 0
        if valid_tr.any():
            mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
            sd[sd < 1e-6] = 1.0
            en_tr = np.where(EVENT_STREAM[itr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
            en_va = np.where(EVENT_STREAM[iva][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
            en_te = np.where(EVENT_STREAM[te][:, :, None]  > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

        dl_kw = dict(pin_memory=USE_AMP, num_workers=NUM_WORKERS_DL)
        tr_ld = DataLoader(TensorDataset(
            torch.tensor(EVENT_STREAM[itr].astype(np.int64)),
            torch.tensor(EVENT_METHOD[itr].astype(np.int64)),
            torch.tensor(en_tr),
            torch.tensor(Y7[itr].astype(np.float32)),
        ), batch_size=BATCH_SIZE, shuffle=True, **dl_kw)
        va_ld = DataLoader(TensorDataset(
            torch.tensor(EVENT_STREAM[iva].astype(np.int64)),
            torch.tensor(EVENT_METHOD[iva].astype(np.int64)),
            torch.tensor(en_va),
        ), batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)
        te_ld = DataLoader(TensorDataset(
            torch.tensor(EVENT_STREAM[te].astype(np.int64)),
            torch.tensor(EVENT_METHOD[te].astype(np.int64)),
            torch.tensor(en_te),
        ), batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)

        pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
        pw = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEVICE)

        torch.manual_seed(SEED + f_num)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + f_num)

        model = EventGraphGAT(d_model=96, n_heads=4, n_num=EVENT_NUM.shape[-1],
                              max_nodes=min(96, MAX_EVENTS)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2, fused=FUSED_OPT)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=epochs_g1, steps_per_epoch=max(1, len(tr_ld)))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        for ep in range(1, epochs_g1 + 1):
            model.train()
            lsum, nb = 0.0, 0
            for bes, bem, ben, by in tr_ld:
                bes, bem = bes.to(DEVICE, non_blocking=True), bem.to(DEVICE, non_blocking=True)
                ben, by  = ben.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model(bes, bem, ben), by, pos_weight=pos_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                lsum += float(loss.item()); nb += 1
            if ep in (1, epochs_g1 // 2, epochs_g1):
                print(f"    [G1 fold {f_num+1}/{N_FOLDS} ep {ep:02d}/{epochs_g1}] "
                      f"loss={lsum/max(nb,1):.4f} | fold_t={time.time()-t_f:.1f}s", flush=True)

        model.eval()
        def _pred_g1(ld):
            out = []
            with torch.no_grad():
                for bes, bem, ben in ld:
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                        lg = model(bes.to(DEVICE, non_blocking=True),
                                   bem.to(DEVICE, non_blocking=True),
                                   ben.to(DEVICE, non_blocking=True))
                    out.append(torch.sigmoid(lg).float().cpu().numpy())
            return np.vstack(out)

        p_va, p_te = _pred_g1(va_ld), _pred_g1(te_ld)
        thr = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_hat = (p_te >= thr[None, :]).astype(int)
        y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        oof_P7[te] = p_te; oof_Y8[te] = y8_hat

        f1_f = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                              for j in range(8) if int(Y8[te, j].sum()) > 0]))
        print(f"  [G1 EventGraphGAT | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_f:.4f} | "
              f"fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)
        del model, opt, sched, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gnn_reports["G1_event_gat"] = save_outputs(prefix_g1, title_g1, oof_P7, oof_Y8, t_m)


# ============================================================================
# RUN G2: INDUCTIVE k-NN CONTRACT-SIMILARITY GNN (GraphSAGE + Attention)
# ============================================================================
X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
prefix_g2, title_g2 = "extra_g2_knn_sage_gat", "G2. Inductive k-NN Similarity GNN (GraphSAGE+GAT, k=16)"
if os.path.exists(f"{RESULT_DIR}/{prefix_g2}_report.json"):
    gnn_reports["G2_knn_sage_gat"] = json.load(open(f"{RESULT_DIR}/{prefix_g2}_report.json"))
    print(f"[SKIP {_ts()}] {title_g2} already cached "
          f"(Macro-F1={gnn_reports['G2_knn_sage_gat']['macro_f1_present']:.4f})", flush=True)
else:
    t_m = time.time()
    epochs_g2, K_NBR = 35, 16
    print(f"\n{'='*78}\n[START {_ts()}] {title_g2}  (epochs={epochs_g2}, k={K_NBR}, GPU={GPU_NAME})\n{'='*78}", flush=True)
    oof_P7 = np.zeros((N, 7), dtype=np.float32)
    oof_Y8 = np.zeros((N, 8), dtype=int)

    for f in FOLDS:
        f_num = f["fold"]; t_f = time.time()
        tv = np.array(f["trainval"], dtype=int); te = np.array(f["test"], dtype=int)
        itr, iva = make_inner_split(tv, SEED + 800 + f_num)

        X_tr, X_va = preprocess_fold(X_ALL_132[itr], X_ALL_132[iva], ALL_FEAT_COLS, LOG1P_COLS, scale=True)
        _,    X_te = preprocess_fold(X_ALL_132[itr], X_ALL_132[te],  ALL_FEAT_COLS, LOG1P_COLS, scale=True)
        X_tr = X_tr.astype(np.float32); X_va = X_va.astype(np.float32); X_te = X_te.astype(np.float32)

        tr_nidx, tr_nsim = build_inductive_knn_features(X_tr, X_tr, k=K_NBR, is_train=True)
        va_nidx, va_nsim = build_inductive_knn_features(X_tr, X_va, k=K_NBR, is_train=False)
        te_nidx, te_nsim = build_inductive_knn_features(X_tr, X_te, k=K_NBR, is_train=False)

        X_tr_gpu = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
        tr_idx_t = torch.tensor(tr_nidx, dtype=torch.long)
        tr_sim_t = torch.tensor(tr_nsim, dtype=torch.float32)
        va_idx_t = torch.tensor(va_nidx, dtype=torch.long)
        va_sim_t = torch.tensor(va_nsim, dtype=torch.float32)
        te_idx_t = torch.tensor(te_nidx, dtype=torch.long)
        te_sim_t = torch.tensor(te_nsim, dtype=torch.float32)

        tr_ld = DataLoader(TensorDataset(
            torch.tensor(X_tr), tr_idx_t, tr_sim_t, torch.tensor(Y7[itr].astype(np.float32))
        ), batch_size=256, shuffle=True)
        va_ld = DataLoader(TensorDataset(torch.tensor(X_va), va_idx_t, va_sim_t), batch_size=512, shuffle=False)
        te_ld = DataLoader(TensorDataset(torch.tensor(X_te), te_idx_t, te_sim_t), batch_size=512, shuffle=False)

        pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
        pw = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEVICE)

        torch.manual_seed(SEED + f_num)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + f_num)

        model = InductiveKNNGNN(in_dim=X_tr.shape[1], d_model=128, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2, fused=FUSED_OPT)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=epochs_g2, steps_per_epoch=max(1, len(tr_ld)))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        for ep in range(1, epochs_g2 + 1):
            model.train()
            lsum, nb = 0.0, 0
            for bx, bni, bns, by in tr_ld:
                bx  = bx.to(DEVICE, non_blocking=True)
                bni = bni.to(DEVICE, non_blocking=True)
                bns = bns.to(DEVICE, non_blocking=True)
                by  = by.to(DEVICE, non_blocking=True)
                bnx = X_tr_gpu[bni]  # [B, K, F]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model(bx, bnx, bns), by, pos_weight=pos_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                lsum += float(loss.item()); nb += 1
            if ep in (1, epochs_g2 // 2, epochs_g2):
                print(f"    [G2 fold {f_num+1}/{N_FOLDS} ep {ep:02d}/{epochs_g2}] "
                      f"loss={lsum/max(nb,1):.4f} | fold_t={time.time()-t_f:.1f}s", flush=True)

        model.eval()
        def _pred_g2(ld):
            out = []
            with torch.no_grad():
                for bx, bni, bns in ld:
                    bx  = bx.to(DEVICE, non_blocking=True)
                    bni = bni.to(DEVICE, non_blocking=True)
                    bns = bns.to(DEVICE, non_blocking=True)
                    bnx = X_tr_gpu[bni]
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                        out.append(torch.sigmoid(model(bx, bnx, bns)).float().cpu().numpy())
            return np.vstack(out)

        p_va, p_te = _pred_g2(va_ld), _pred_g2(te_ld)
        thr = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_hat = (p_te >= thr[None, :]).astype(int)
        y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        oof_P7[te] = p_te; oof_Y8[te] = y8_hat

        f1_f = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                              for j in range(8) if int(Y8[te, j].sum()) > 0]))
        print(f"  [G2 InductiveKNNGNN | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_f:.4f} | "
              f"fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)
        del model, opt, sched, scaler, X_tr_gpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gnn_reports["G2_knn_sage_gat"] = save_outputs(prefix_g2, title_g2, oof_P7, oof_Y8, t_m)


# ============================================================================
# SUMMARY
# ============================================================================
gnn_df = pd.DataFrame([
    {
        "model": k,
        "macro_f1": r["macro_f1_present"],
        "micro_f1": r["micro_f1"],
        "mAP": r["mAP_present"],
        "subset_acc": r["subset_acc"],
        "hamming_loss": r["hamming_loss"],
    }
    for k, r in gnn_reports.items()
])
gnn_csv = f"{RESULT_DIR}/gnn_models_benchmark.csv"
gnn_df.to_csv(gnn_csv, index=False)

print("\n" + "=" * 78)
print(f"GNN MODELS SUMMARY  (seed={SEED}, N={N:,}, total={_ts()})")
print("=" * 78)
print(gnn_df.to_string(index=False))
print(f"\n  saved: {gnn_csv}")
print("\n[OK] CELL 13 (GNN MODELS G1 & G2) DONE.")
