# ============================================================================
# CELL 12 -- ALL EXTRA / ABLATION MODELS (10 MODELS IN ONE RESUMABLE RUNNER)
#   Runs every standalone/ablation model written across exp-01..exp-08 on the
#   exact same seed=42, 5-fold clone-grouped CV split (with 82/18 clone-grouped
#   inner validation for zero-leakage threshold tuning):
#     A1. LightGBM alone (132 features)
#     A2. XGBoost alone (132 features, GPU hist)
#     A3. CatBoost alone (132 features, GPU/CPU)
#     A4. Static TF-IDF Logistic Regression (t=0, opcodes + selectors)
#     A5. Static CatBoost (t=0, 22 static bytecode features)
#     A6. ClassifierChainEnsemble (8 random label orders, LightGBM)
#     A7. DeepBytecodeNet (3x Strided Conv1D + 2-Layer Transformer, bytecode only)
#     A8. Event Transformer (2-Layer Transformer + Attention Pool, 5-stream events)
#     A9. Event BiGRU alone (2-Layer BiGRU + Attention Pool, 5-stream events)
#     A10. HybridNet (4-Modality Cross-Modal Transformer: Event+Tab+Bytecode+Static)
#
#   Auto-resumes: skips any model whose results/extra_*_report.json already exists.
#   Prints live progress per model, fold, and epoch with elapsed wall-time.
#   Depends on variables set by cell1_setup_load_cache.py.
# ============================================================================

import os, time, json, gc
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             precision_score, recall_score)
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---- Device / AMP config ---------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_AMP = torch.cuda.is_available()
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
FUSED_OPT = torch.cuda.is_available()
BATCH_SIZE = 256 if IS_FULL_DATASET else 128
EVAL_BATCH_SIZE = 512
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


def save_model_outputs(prefix, title, oof_P7, oof_Y8, t_start):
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


def _fit_catboost_safe(X_tr, y_tr, X_eval, iterations, depth, spw, seed_val):
    cb_task = "GPU" if (len(X_tr) >= 2000 and torch.cuda.is_available()) else "CPU"
    gpu_kwargs = (
        {"devices": "0", "gpu_ram_part": 0.85, "boosting_type": "Plain"}
        if cb_task == "GPU" else {"thread_count": -1}
    )
    try:
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=depth,
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type=cb_task, random_seed=seed_val, verbose=0, **gpu_kwargs,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=0.04, depth=min(depth, 5),
            l2_leaf_reg=3.5, scale_pos_weight=spw, loss_function="Logloss",
            task_type="CPU", thread_count=-1, random_seed=seed_val, verbose=0,
        )
        cb.fit(X_tr, y_tr, verbose=False)
    return tuple(cb.predict_proba(x)[:, 1] for x in X_eval)


# ---- Neural architectures (EXP-05, EXP-06A/B, EXP-08) ----------------------
class DeepBytecodeNet(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        self.op_emb = nn.Embedding(258, 64, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(64, 96, kernel_size=7, stride=4, padding=3), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, d_model, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(0.25),
            nn.Linear(d_model * 2, 96), nn.GELU(), nn.Linear(96, 7),
        )

    def forward(self, op_ids):
        if self.training:
            mask = (torch.rand_like(op_ids.float()) < 0.05) & (op_ids > 0)
            op_ids = op_ids.masked_fill(mask, 0)
        x = self.conv(self.op_emb(op_ids).transpose(1, 2)).transpose(1, 2)
        x = self.transformer(x)
        w = torch.softmax(self.attn_pool(x).squeeze(-1), dim=1).unsqueeze(-1)
        return self.head(torch.cat([(x * w).sum(dim=1), x.mean(dim=1)], dim=1))


class DeepEventNet(nn.Module):
    def __init__(self, arch="bigru", d_model=128, method_buckets=1024, n_num=12):
        super().__init__()
        self.arch = arch
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.in_proj = nn.Sequential(
            nn.Linear(16 + 32 + 48, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20)
        )
        if arch == "transformer":
            enc = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
            )
            self.seq_enc = nn.TransformerEncoder(enc, num_layers=2)
        else:
            self.seq_enc = nn.GRU(
                d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25
            )
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(0.25),
            nn.Linear(d_model * 2, 96), nn.GELU(), nn.Linear(96, 7),
        )

    def forward(self, ev_s, ev_m, ev_n):
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True
        x = self.in_proj(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        if self.arch == "transformer":
            x = self.seq_enc(x, src_key_padding_mask=~safe_valid)
        else:
            x, _ = self.seq_enc(x)
        scores = self.attn_pool(x).squeeze(-1).masked_fill(~safe_valid, -1e4)
        vec_attn = (x * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        vec_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([vec_attn, vec_mean], dim=1))


class HybridNet(nn.Module):
    def __init__(self, bd_dim, st_dim, d_model=128, method_buckets=1024, n_num=12):
        super().__init__()
        # M0: Event BiGRU
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(method_buckets, 32, padding_idx=0)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 48), nn.LayerNorm(48), nn.GELU())
        self.ev_in = nn.Sequential(nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20))
        self.ev_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.ev_attn = nn.Linear(d_model, 1)
        # M1: Behavioral+Domain Tabular MLP
        self.bd_mlp = nn.Sequential(
            nn.Linear(bd_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        # M2: Bytecode Conv1D
        self.op_emb = nn.Embedding(258, 32, padding_idx=0)
        self.bc_conv = nn.Sequential(
            nn.Conv1d(32, 64, 7, stride=4, padding=3), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, d_model, 5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
        )
        # M3: Static Tabular MLP
        self.st_mlp = nn.Sequential(
            nn.Linear(st_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        # Cross-Modal Transformer over 4 modality tokens
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
        )
        self.xmodal = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 4), nn.Dropout(0.25),
            nn.Linear(d_model * 4, 128), nn.GELU(), nn.Linear(128, 7),
        )

    def forward(self, ev_s, ev_m, ev_n, x_bd, op_ids, x_st):
        safe_valid = (ev_s > 0).clone(); safe_valid[:, 0] = True
        ex = self.ev_in(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.num_proj(ev_n)], dim=-1))
        ex, _ = self.ev_gru(ex)
        ew = torch.softmax(self.ev_attn(ex).squeeze(-1).masked_fill(~safe_valid, -1e4), dim=1).unsqueeze(-1)
        m0 = (ex * ew).sum(dim=1)
        m1 = self.bd_mlp(x_bd)
        bx = self.bc_conv(self.op_emb(op_ids).transpose(1, 2)).mean(dim=-1)
        m2 = bx
        m3 = self.st_mlp(x_st)
        toks = self.xmodal(torch.stack([m0, m1, m2, m3], dim=1))
        return self.head(toks.reshape(toks.size(0), -1))


def train_eval_torch_model(model_fn, make_tensors_fn, epochs, prefix, title, lr=1.5e-3):
    rep_path = f"{RESULT_DIR}/{prefix}_report.json"
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path))
        print(f"[SKIP {_ts()}] {title} already cached (Macro-F1={rep['macro_f1_present']:.4f})", flush=True)
        return rep

    t_m = time.time()
    print(f"\n{'='*78}\n[START {_ts()}] {title}  (epochs={epochs}, device={GPU_NAME})\n{'='*78}", flush=True)
    oof_P7 = np.zeros((N, 7), dtype=np.float32)
    oof_Y8 = np.zeros((N, 8), dtype=int)

    for f in FOLDS:
        f_num = f["fold"]
        tv = np.array(f["trainval"], dtype=int)
        te = np.array(f["test"], dtype=int)
        itr, iva = make_inner_split(tv, SEED + 200 + f_num)
        tr_tensors, va_tensors, te_tensors = make_tensors_fn(itr, iva, te)

        tr_ds = TensorDataset(*tr_tensors, torch.tensor(Y7[itr].astype(np.float32)))
        va_ds = TensorDataset(*va_tensors)
        te_ds = TensorDataset(*te_tensors)
        dl_kw = dict(pin_memory=USE_AMP, num_workers=NUM_WORKERS_DL)
        tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, **dl_kw)
        va_ld = DataLoader(va_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)
        te_ld = DataLoader(te_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False, **dl_kw)

        pos_cnt = Y7[itr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(itr) - pos_cnt).astype(np.float32)
        pw = np.where(pos_cnt > 0, np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), 1.0)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEVICE)

        torch.manual_seed(SEED + f_num)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + f_num)

        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2, fused=FUSED_OPT)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, len(tr_ld)))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

        t_f = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            loss_sum, nb = 0.0, 0
            for batch in tr_ld:
                xs = [b.to(DEVICE, non_blocking=True) for b in batch[:-1]]
                by = batch[-1].to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = asymmetric_loss(model(*xs), by, pos_weight=pos_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                loss_sum += float(loss.item()); nb += 1
            if ep in (1, epochs // 2, epochs):
                print(f"    [fold {f_num+1}/{N_FOLDS} ep {ep:02d}/{epochs}] "
                      f"loss={loss_sum/max(nb,1):.4f} | fold_t={time.time()-t_f:.1f}s", flush=True)

        model.eval()
        def _pred(loader):
            out = []
            with torch.no_grad():
                for batch in loader:
                    xs = [b.to(DEVICE, non_blocking=True) for b in batch]
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                        out.append(torch.sigmoid(model(*xs)).float().cpu().numpy())
            return np.vstack(out)

        p_va, p_te = _pred(va_ld), _pred(te_ld)
        thr = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_hat = (p_te >= thr[None, :]).astype(int)
        y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        oof_P7[te] = p_te
        oof_Y8[te] = y8_hat

        f1_f = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                              for j in range(8) if int(Y8[te, j].sum()) > 0]))
        print(f"  [{title} | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_f:.4f} | "
              f"fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)
        del model, opt, sched, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return save_model_outputs(prefix, title, oof_P7, oof_Y8, t_m)


# ============================================================================
# PREPARE SHARED MATRICES
# ============================================================================
X_ALL_132 = feat_df[ALL_FEAT_COLS].to_numpy(dtype=np.float64)
STATIC_COLS = [c for c in ALL_FEAT_COLS if c in STATIC22]
STATIC_LOG  = [c for c in STATIC_COLS if c in LOG1P_COLS]
X_STATIC22  = feat_df[STATIC_COLS].to_numpy(dtype=np.float64)
X_BD110     = feat_df[BD_110_COLS].to_numpy(dtype=np.float64)
OP_TEXT     = corpus_df["op_seq"].fillna("").astype(str).tolist()
SEL_TEXT    = corpus_df["sel_seq"].fillna("").astype(str).tolist()

all_extra_reports = {}
print(f"[CELL 12] Running 10 extra/ablation models | N={N:,} | seed={SEED} | GPU={GPU_NAME}\n", flush=True)


# ============================================================================
# A1. LightGBM alone (132 features)
# ============================================================================
def run_tabular_model(prefix, title, X_mat, cols, log_cols, fit_predict_fn):
    rep_path = f"{RESULT_DIR}/{prefix}_report.json"
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path))
        print(f"[SKIP {_ts()}] {title} already cached (Macro-F1={rep['macro_f1_present']:.4f})", flush=True)
        return rep
    t_m = time.time()
    print(f"\n{'='*78}\n[START {_ts()}] {title}\n{'='*78}", flush=True)
    oof_P7 = np.zeros((N, 7), dtype=np.float32)
    oof_Y8 = np.zeros((N, 8), dtype=int)
    for f in FOLDS:
        f_num = f["fold"]
        t_f = time.time()
        tv = np.array(f["trainval"], dtype=int)
        te = np.array(f["test"], dtype=int)
        itr, iva = make_inner_split(tv, SEED + f_num)
        X_tr, X_va = preprocess_fold(X_mat[itr], X_mat[iva], cols, log_cols, scale=False)
        _,    X_te = preprocess_fold(X_mat[itr], X_mat[te],  cols, log_cols, scale=False)
        p_va, p_te = fit_predict_fn(X_tr, Y7[itr], X_va, X_te, f_num)
        thr = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_hat = (p_te >= thr[None, :]).astype(int)
        y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        oof_P7[te] = p_te
        oof_Y8[te] = y8_hat
        f1_f = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                              for j in range(8) if int(Y8[te, j].sum()) > 0]))
        print(f"  [{title} | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_f:.4f} | "
              f"fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)
    return save_model_outputs(prefix, title, oof_P7, oof_Y8, t_m)


def _fit_lgb(X_tr, Y_tr, X_va, X_te, f_num):
    p_va = np.zeros((len(X_va), 7), dtype=np.float32)
    p_te = np.zeros((len(X_te), 7), dtype=np.float32)
    for j in range(7):
        y = Y_tr[:, j]; pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos == 0: continue
        if neg == 0: p_va[:, j] = p_te[:, j] = 1.0; continue
        m = lgb.LGBMClassifier(
            n_estimators=700 if IS_FULL_DATASET else 400, learning_rate=0.04,
            num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=float(np.sqrt(neg / max(pos, 1))),
            random_state=SEED + j, n_jobs=-1, verbosity=-1,
        )
        m.fit(X_tr, y)
        p_va[:, j] = m.predict_proba(X_va)[:, 1]
        p_te[:, j] = m.predict_proba(X_te)[:, 1]
    return p_va, p_te


def _fit_xgb(X_tr, Y_tr, X_va, X_te, f_num):
    p_va = np.zeros((len(X_va), 7), dtype=np.float32)
    p_te = np.zeros((len(X_te), 7), dtype=np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for j in range(7):
        y = Y_tr[:, j]; pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos == 0: continue
        if neg == 0: p_va[:, j] = p_te[:, j] = 1.0; continue
        m = XGBClassifier(
            n_estimators=700 if IS_FULL_DATASET else 400, learning_rate=0.04,
            max_depth=6, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            scale_pos_weight=float(np.sqrt(neg / max(pos, 1))),
            tree_method="hist", device=dev, eval_metric="logloss",
            random_state=SEED + j, verbosity=0,
        )
        m.fit(X_tr, y)
        p_va[:, j] = m.predict_proba(X_va)[:, 1]
        p_te[:, j] = m.predict_proba(X_te)[:, 1]
    return p_va, p_te


def _fit_cb(X_tr, Y_tr, X_va, X_te, f_num):
    p_va = np.zeros((len(X_va), 7), dtype=np.float32)
    p_te = np.zeros((len(X_te), 7), dtype=np.float32)
    n_it = 700 if IS_FULL_DATASET else 400
    depth = 6 if IS_FULL_DATASET else 5
    for j in range(7):
        y = Y_tr[:, j]; pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos == 0: continue
        if neg == 0: p_va[:, j] = p_te[:, j] = 1.0; continue
        spw = float(np.sqrt(neg / max(pos, 1)))
        p_va[:, j], p_te[:, j] = _fit_catboost_safe(X_tr, y, (X_va, X_te), n_it, depth, spw, SEED + j)
    return p_va, p_te


def _fit_chains(X_tr, Y_tr, X_va, X_te, f_num, n_chains=8):
    p_va_sum = np.zeros((len(X_va), 7), dtype=np.float64)
    p_te_sum = np.zeros((len(X_te), 7), dtype=np.float64)
    rng = np.random.default_rng(SEED + 500 + f_num)
    for c_idx in range(n_chains):
        order = rng.permutation(7)
        X_tr_c, X_va_c, X_te_c = X_tr.copy(), X_va.copy(), X_te.copy()
        p_va_c = np.zeros((len(X_va), 7), dtype=np.float64)
        p_te_c = np.zeros((len(X_te), 7), dtype=np.float64)
        for j in order:
            y = Y_tr[:, j]; pos, neg = int(y.sum()), int(len(y) - y.sum())
            if pos == 0:
                pv = np.zeros(len(X_va)); pt = np.zeros(len(X_te))
            elif neg == 0:
                pv = np.ones(len(X_va)); pt = np.ones(len(X_te))
            else:
                m = lgb.LGBMClassifier(
                    n_estimators=400, learning_rate=0.05, num_leaves=31,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=float(np.sqrt(neg / max(pos, 1))),
                    random_state=SEED + c_idx * 17 + int(j), n_jobs=-1, verbosity=-1,
                )
                m.fit(X_tr_c, y)
                pv = m.predict_proba(X_va_c)[:, 1]
                pt = m.predict_proba(X_te_c)[:, 1]
            p_va_c[:, j] = pv; p_te_c[:, j] = pt
            X_tr_c = np.column_stack([X_tr_c, y.astype(np.float64)])
            X_va_c = np.column_stack([X_va_c, pv])
            X_te_c = np.column_stack([X_te_c, pt])
        p_va_sum += p_va_c; p_te_sum += p_te_c
        print(f"    [Chains fold {f_num+1} chain {c_idx+1}/{n_chains}] elapsed={_ts()}", flush=True)
    return (p_va_sum / n_chains).astype(np.float32), (p_te_sum / n_chains).astype(np.float32)


all_extra_reports["A1_lgb"] = run_tabular_model(
    "extra_a1_lgb", "A1. LightGBM alone (132 feat)", X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, _fit_lgb
)
all_extra_reports["A2_xgb"] = run_tabular_model(
    "extra_a2_xgb", "A2. XGBoost alone (132 feat)", X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, _fit_xgb
)
all_extra_reports["A3_cb"] = run_tabular_model(
    "extra_a3_cb", "A3. CatBoost alone (132 feat)", X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, _fit_cb
)


# ============================================================================
# A4. Static TF-IDF Logistic Regression (t=0, opcodes + selectors)
# ============================================================================
prefix_a4, title_a4 = "extra_a4_static_lr", "A4. Static TF-IDF Logistic Regression (t=0)"
if os.path.exists(f"{RESULT_DIR}/{prefix_a4}_report.json"):
    all_extra_reports["A4_static_lr"] = json.load(open(f"{RESULT_DIR}/{prefix_a4}_report.json"))
    print(f"[SKIP {_ts()}] {title_a4} already cached "
          f"(Macro-F1={all_extra_reports['A4_static_lr']['macro_f1_present']:.4f})", flush=True)
else:
    t_m = time.time()
    print(f"\n{'='*78}\n[START {_ts()}] {title_a4}\n{'='*78}", flush=True)
    oof_P7 = np.zeros((N, 7), dtype=np.float32)
    oof_Y8 = np.zeros((N, 8), dtype=int)
    for f in FOLDS:
        f_num = f["fold"]; t_f = time.time()
        tv = np.array(f["trainval"], dtype=int); te = np.array(f["test"], dtype=int)
        itr, iva = make_inner_split(tv, SEED + f_num)
        v_op  = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        v_sel = TfidfVectorizer(ngram_range=(1, 1), max_features=4000, sublinear_tf=True)
        X_tr_s = hstack([v_op.fit_transform([OP_TEXT[i] for i in itr]),
                         v_sel.fit_transform([SEL_TEXT[i] for i in itr])]).tocsr()
        X_va_s = hstack([v_op.transform([OP_TEXT[i] for i in iva]),
                         v_sel.transform([SEL_TEXT[i] for i in iva])]).tocsr()
        X_te_s = hstack([v_op.transform([OP_TEXT[i] for i in te]),
                         v_sel.transform([SEL_TEXT[i] for i in te])]).tocsr()
        p_va = np.zeros((len(iva), 7), dtype=np.float32)
        p_te = np.zeros((len(te), 7), dtype=np.float32)
        for j in range(7):
            y = Y7[itr, j]
            if y.sum() == 0: continue
            if y.sum() == len(y): p_va[:, j] = p_te[:, j] = 1.0; continue
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED + j)
            clf.fit(X_tr_s, y)
            p_va[:, j] = clf.predict_proba(X_va_s)[:, 1]
            p_te[:, j] = clf.predict_proba(X_te_s)[:, 1]
        thr = tune_thresholds_maxmargin(p_va, Y8[iva, 1:])
        y7_hat = (p_te >= thr[None, :]).astype(int)
        y8_hat = np.column_stack([(y7_hat.sum(axis=1) == 0).astype(int), y7_hat])
        oof_P7[te] = p_te; oof_Y8[te] = y8_hat
        f1_f = float(np.mean([f1_score(Y8[te, j], y8_hat[:, j], zero_division=0)
                              for j in range(8) if int(Y8[te, j].sum()) > 0]))
        print(f"  [{title_a4} | fold {f_num+1}/{N_FOLDS}] macro_F1={f1_f:.4f} | "
              f"fold_t={time.time()-t_f:.1f}s | elapsed={_ts()}", flush=True)
    all_extra_reports["A4_static_lr"] = save_model_outputs(prefix_a4, title_a4, oof_P7, oof_Y8, t_m)


# ============================================================================
# A5. Static CatBoost (t=0, 22 static bytecode features)
# ============================================================================
all_extra_reports["A5_static_cb"] = run_tabular_model(
    "extra_a5_static_cb", f"A5. Static CatBoost (t=0, {len(STATIC_COLS)} feat)",
    X_STATIC22, STATIC_COLS, STATIC_LOG, _fit_cb
)


# ============================================================================
# A6. ClassifierChainEnsemble (8 random label orders, LightGBM)
# ============================================================================
all_extra_reports["A6_chains"] = run_tabular_model(
    "extra_a6_chains", "A6. ClassifierChainEnsemble (8 chains, LGB)",
    X_ALL_132, ALL_FEAT_COLS, LOG1P_COLS, _fit_chains
)


# ============================================================================
# A7-A10. Deep Ablation Architectures (GPU AMP)
# ============================================================================
def _norm_events(itr, iva, te):
    en_tr, en_va, en_te = EVENT_NUM[itr].copy(), EVENT_NUM[iva].copy(), EVENT_NUM[te].copy()
    valid_tr = EVENT_STREAM[itr] > 0
    if valid_tr.any():
        mu, sd = en_tr[valid_tr].mean(axis=0), en_tr[valid_tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        en_tr = np.where(EVENT_STREAM[itr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
        en_va = np.where(EVENT_STREAM[iva][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
        en_te = np.where(EVENT_STREAM[te][:, :, None]  > 0, (en_te - mu) / sd, 0.0).astype(np.float32)
    return en_tr, en_va, en_te


# A7. DeepBytecodeNet (bytecode only, t=0)
def _tensors_bytecode(itr, iva, te):
    return (
        (torch.tensor(OPCODE_SEQS[itr].astype(np.int64)),),
        (torch.tensor(OPCODE_SEQS[iva].astype(np.int64)),),
        (torch.tensor(OPCODE_SEQS[te].astype(np.int64)),),
    )

all_extra_reports["A7_bytecode_net"] = train_eval_torch_model(
    lambda: DeepBytecodeNet(d_model=128 if IS_FULL_DATASET else 96),
    _tensors_bytecode, epochs=25, prefix="extra_a7_bytecode_net",
    title="A7. DeepBytecodeNet (Conv1D+Transformer, t=0)",
)


# A8. Event Transformer (5-stream events only)
def _tensors_events(itr, iva, te):
    en_tr, en_va, en_te = _norm_events(itr, iva, te)
    return (
        (torch.tensor(EVENT_STREAM[itr].astype(np.int64)), torch.tensor(EVENT_METHOD[itr].astype(np.int64)), torch.tensor(en_tr)),
        (torch.tensor(EVENT_STREAM[iva].astype(np.int64)), torch.tensor(EVENT_METHOD[iva].astype(np.int64)), torch.tensor(en_va)),
        (torch.tensor(EVENT_STREAM[te].astype(np.int64)),  torch.tensor(EVENT_METHOD[te].astype(np.int64)),  torch.tensor(en_te)),
    )

all_extra_reports["A8_event_trf"] = train_eval_torch_model(
    lambda: DeepEventNet(arch="transformer", d_model=128 if IS_FULL_DATASET else 96, n_num=EVENT_NUM.shape[-1]),
    _tensors_events, epochs=25, prefix="extra_a8_event_trf",
    title="A8. Event Transformer (5-stream events)",
)


# A9. Event BiGRU alone (5-stream events only)
all_extra_reports["A9_event_bigru"] = train_eval_torch_model(
    lambda: DeepEventNet(arch="bigru", d_model=128 if IS_FULL_DATASET else 96, n_num=EVENT_NUM.shape[-1]),
    _tensors_events, epochs=25, prefix="extra_a9_event_bigru",
    title="A9. Event BiGRU alone (5-stream events)",
)


# A10. HybridNet (4-Modality Cross-Modal Transformer)
def _tensors_hybrid(itr, iva, te):
    en_tr, en_va, en_te = _norm_events(itr, iva, te)
    bd_tr, bd_va = preprocess_fold(X_BD110[itr], X_BD110[iva], BD_110_COLS, LOG_110, scale=True)
    _,     bd_te = preprocess_fold(X_BD110[itr], X_BD110[te],  BD_110_COLS, LOG_110, scale=True)
    st_tr, st_va = preprocess_fold(X_STATIC22[itr], X_STATIC22[iva], STATIC_COLS, STATIC_LOG, scale=True)
    _,     st_te = preprocess_fold(X_STATIC22[itr], X_STATIC22[te],  STATIC_COLS, STATIC_LOG, scale=True)
    return (
        (torch.tensor(EVENT_STREAM[itr].astype(np.int64)), torch.tensor(EVENT_METHOD[itr].astype(np.int64)),
         torch.tensor(en_tr), torch.tensor(bd_tr.astype(np.float32)),
         torch.tensor(OPCODE_SEQS[itr].astype(np.int64)), torch.tensor(st_tr.astype(np.float32))),
        (torch.tensor(EVENT_STREAM[iva].astype(np.int64)), torch.tensor(EVENT_METHOD[iva].astype(np.int64)),
         torch.tensor(en_va), torch.tensor(bd_va.astype(np.float32)),
         torch.tensor(OPCODE_SEQS[iva].astype(np.int64)), torch.tensor(st_va.astype(np.float32))),
        (torch.tensor(EVENT_STREAM[te].astype(np.int64)),  torch.tensor(EVENT_METHOD[te].astype(np.int64)),
         torch.tensor(en_te), torch.tensor(bd_te.astype(np.float32)),
         torch.tensor(OPCODE_SEQS[te].astype(np.int64)),  torch.tensor(st_te.astype(np.float32))),
    )

all_extra_reports["A10_hybridnet"] = train_eval_torch_model(
    lambda: HybridNet(bd_dim=X_BD110.shape[1], st_dim=X_STATIC22.shape[1],
                      d_model=128 if IS_FULL_DATASET else 96, n_num=EVENT_NUM.shape[-1]),
    _tensors_hybrid, epochs=25, prefix="extra_a10_hybridnet",
    title="A10. HybridNet (4-Modality Cross-Modal Transformer)",
)


# ============================================================================
# FINAL SUMMARY TABLE (ALL 10 EXTRA ABLATION MODELS)
# ============================================================================
sum_rows = []
for key, rep in all_extra_reports.items():
    sum_rows.append({
        "model": key,
        "macro_f1": rep["macro_f1_present"],
        "micro_f1": rep["micro_f1"],
        "mAP": rep["mAP_present"],
        "subset_acc": rep["subset_acc"],
        "hamming_loss": rep["hamming_loss"],
    })
extra_df = pd.DataFrame(sum_rows).sort_values("macro_f1", ascending=False)
extra_csv = f"{RESULT_DIR}/extra_ablation_benchmark.csv"
extra_df.to_csv(extra_csv, index=False)

print("\n" + "=" * 78)
print(f"ALL 10 EXTRA / ABLATION MODELS SUMMARY  (seed={SEED}, N={N:,}, total={_ts()})")
print("=" * 78)
print(extra_df.to_string(index=False))
print(f"\n  saved: {extra_csv}")
print("\n[OK] CELL 12 (ALL 10 EXTRA ABLATION MODELS) DONE.")
