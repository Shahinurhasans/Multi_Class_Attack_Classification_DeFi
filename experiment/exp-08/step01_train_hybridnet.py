# ============================================================
# EXP-08 | STEP 1: HybridNet Multimodal Fusion + Query2Label (T4 GPU)
#   - 4 Modality Encoders fused via 2-Layer Cross-Modal Transformer:
#       M0: Event Sequence BiGRU (chronological 5-stream events)
#       M1: Behavioral Tabular MLP (78 fold-scaled features)
#       M2: Bytecode Conv1D Encoder (OPCODE_SEQS)
#       M3: Static Selector + Per-Fold SVD(24) MLP
#   - EXP-08A: HybridNet with Independent Head
#   - EXP-08B: HybridNet with Query2Label (7 learned label queries
#              cross-attending to the 4 modality tokens!)
#   - EXP-08C: HybridNet Query2Label + Modality Dropout (0.20) +
#              Early-Window Event Truncation Augmentation
# ============================================================

import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score

EXP08_DIR = "/kaggle/working/exp08"
EXP08_CACHE = os.path.join(EXP08_DIR, "cache")
EXP08_RESULTS = os.path.join(EXP08_DIR, "results")
os.makedirs(EXP08_CACHE, exist_ok=True)
os.makedirs(EXP08_RESULTS, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
print("EXP-08 HybridNet device:", DEVICE, "| AMP fp16:", USE_AMP)


# 1. Precompute strictly fold-safe static views (54 compact static + per-fold SVD 24)
STATIC_COMPACT_RAW = static_df[COMPACT_STATIC_COLS].to_numpy(dtype=np.float64)
STATIC_COMPACT_LOG = [c for c in COMPACT_STATIC_COLS if c in STATIC_LOG_COLS]

HYBRID_FOLD_DATA = {}
for f in GROUPED_FOLDS:
    tr, va, te = f["train"], f["val"], f["test"]
    key = (len(tr), len(va), int(te[0]))

    # Behavioral tabular (fold-standardized)
    Xb_tr, Xb_va, Xb_te = preprocess_fold(
        X_behav[tr], X_behav[va], X_behav[te],
        col_names=BEHAV_COLS, log_cols=BEHAV_LOG_COLS, scale=True,
    )

    # Compact static (fold-standardized) + per-fold TF-IDF SVD(24)
    Xs_tr, Xs_va, Xs_te = preprocess_fold(
        STATIC_COMPACT_RAW[tr], STATIC_COMPACT_RAW[va], STATIC_COMPACT_RAW[te],
        col_names=COMPACT_STATIC_COLS, log_cols=STATIC_COMPACT_LOG, scale=True,
    )
    vec_op = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True)
    vec_sel = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=10000, binary=True)
    T_tr = hstack([vec_op.fit_transform([OP_TEXT[i] for i in tr]), vec_sel.fit_transform([SEL_TEXT[i] for i in tr])]).tocsr()
    T_va = hstack([vec_op.transform([OP_TEXT[i] for i in va]), vec_sel.transform([SEL_TEXT[i] for i in va])]).tocsr()
    T_te = hstack([vec_op.transform([OP_TEXT[i] for i in te]), vec_sel.transform([SEL_TEXT[i] for i in te])]).tocsr()

    svd = TruncatedSVD(n_components=24, random_state=SEED)
    S_tr = svd.fit_transform(T_tr)
    S_va = svd.transform(T_va)
    S_te = svd.transform(T_te)
    s_mu, s_sd = S_tr.mean(axis=0), S_tr.std(axis=0)
    s_sd[s_sd < 1e-6] = 1.0
    S_tr, S_va, S_te = (S_tr - s_mu) / s_sd, (S_va - s_mu) / s_sd, (S_te - s_mu) / s_sd

    Xstat_tr = np.hstack([Xs_tr, S_tr]).astype(np.float32)
    Xstat_va = np.hstack([Xs_va, S_va]).astype(np.float32)
    Xstat_te = np.hstack([Xs_te, S_te]).astype(np.float32)

    # Event numerics standardized strictly on train valid events
    en_tr, en_va, en_te = EVENT_NUM[tr].copy(), EVENT_NUM[va].copy(), EVENT_NUM[te].copy()
    valid_tr = EVENT_STREAM[tr] > 0
    mu = en_tr[valid_tr].mean(axis=0)
    sd = en_tr[valid_tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    en_tr = np.where(EVENT_STREAM[tr][:, :, None] > 0, (en_tr - mu) / sd, 0.0).astype(np.float32)
    en_va = np.where(EVENT_STREAM[va][:, :, None] > 0, (en_va - mu) / sd, 0.0).astype(np.float32)
    en_te = np.where(EVENT_STREAM[te][:, :, None] > 0, (en_te - mu) / sd, 0.0).astype(np.float32)

    HYBRID_FOLD_DATA[key] = {
        "behav": (Xb_tr.astype(np.float32), Xb_va.astype(np.float32), Xb_te.astype(np.float32)),
        "static": (Xstat_tr, Xstat_va, Xstat_te),
        "ev_num": (en_tr, en_va, en_te),
    }

BEHAV_DIM = len(BEHAV_COLS)
STATIC_DIM = len(COMPACT_STATIC_COLS) + 24
print(f"Prepared 4-modality fold tensors: behav={BEHAV_DIM}, static+SVD={STATIC_DIM}, opcodes=2048, events=256x12")


# 2. HybridNet Architecture (4 Modality Encoders -> Cross-Modal Transformer -> Independent or Query2Label Head)
class HybridNet(nn.Module):
    def __init__(self, behav_dim, static_dim, d_model=96, head_type="q2l", mod_drop=0.15):
        super().__init__()
        self.d_model = d_model
        self.head_type = head_type
        self.mod_drop = mod_drop

        # Modality 0: Event Sequence BiGRU
        self.stream_emb = nn.Embedding(6, 16, padding_idx=0)
        self.method_emb = nn.Embedding(METHOD_BUCKETS, 24, padding_idx=0)
        self.ev_num_proj = nn.Sequential(nn.Linear(N_EVENT_NUM, 32), nn.LayerNorm(32), nn.GELU())
        self.ev_in = nn.Sequential(nn.Linear(16 + 24 + 32, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20))
        self.ev_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.ev_attn = nn.Linear(d_model, 1)
        self.ev_out = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU())

        # Modality 1: Behavioral Tabular MLP
        self.behav_mlp = nn.Sequential(
            nn.Linear(behav_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(128, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )

        # Modality 2: Bytecode Conv1D Encoder
        self.op_emb = nn.Embedding(258, 32, padding_idx=0)
        self.bc_conv = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(64, d_model, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=4, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
        )
        self.bc_attn = nn.Linear(d_model, 1)
        self.bc_out = nn.Sequential(nn.LayerNorm(d_model), nn.GELU())

        # Modality 3: Static Selector + SVD(24) MLP
        self.static_mlp = nn.Sequential(
            nn.Linear(static_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(128, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )

        # Cross-Modal Transformer Fusion over 4 Modality Tokens
        self.mod_type_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True,
        )
        self.fusion = nn.TransformerEncoder(fusion_layer, num_layers=2)

        # Output Head: Independent vs Query2Label Label-Attention
        if head_type == "q2l":
            self.label_queries = nn.Parameter(torch.randn(1, 7, d_model) * 0.05)
            self.q2l_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
            self.q2l_norm = nn.LayerNorm(d_model)
            self.q2l_fc_w = nn.Parameter(torch.randn(7, d_model) * 0.05)
            self.q2l_fc_b = nn.Parameter(torch.zeros(7))
        else:
            self.indep_head = nn.Sequential(
                nn.LayerNorm(d_model * 4), nn.Dropout(0.35),
                nn.Linear(d_model * 4, 96), nn.GELU(), nn.Dropout(0.20),
                nn.Linear(96, 7),
            )

    def forward(self, ev_s, ev_m, ev_n, x_behav, op_ids, x_static, active_mods=None, return_attn=False):
        # M0: Event Sequence
        safe_valid = (ev_s > 0).clone()
        safe_valid[:, 0] = True
        ex = self.ev_in(torch.cat([self.stream_emb(ev_s), self.method_emb(ev_m), self.ev_num_proj(ev_n)], dim=-1))
        ex, _ = self.ev_gru(ex)
        es = self.ev_attn(ex).squeeze(-1).masked_fill(~safe_valid, -1e4)
        e_attn = (ex * torch.softmax(es, dim=1).unsqueeze(-1)).sum(dim=1)
        mf = safe_valid.unsqueeze(-1).float()
        e_mean = (ex * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        tok_ev = self.ev_out(torch.cat([e_attn, e_mean], dim=1))

        # M1: Behavioral Tabular
        tok_beh = self.behav_mlp(x_behav)

        # M2: Bytecode Conv1D
        bx = self.bc_conv(self.op_emb(op_ids).transpose(1, 2)).transpose(1, 2)
        bw = torch.softmax(self.bc_attn(bx), dim=1)
        tok_bc = self.bc_out((bx * bw).sum(dim=1))

        # M3: Static Selector + SVD
        tok_stat = self.static_mlp(x_static)

        tokens = torch.stack([tok_ev, tok_beh, tok_bc, tok_stat], dim=1)  # [B, 4, D]

        # Optional deterministic ablation mask (for Step 2 leave-one-modality-out)
        if active_mods is not None:
            m_mask = torch.tensor(active_mods, dtype=tokens.dtype, device=tokens.device).view(1, 4, 1)
            tokens = tokens * m_mask
        elif self.training and self.mod_drop > 0:
            # Modality dropout: randomly drop individual modalities (never all 4)
            keep = (torch.rand(tokens.size(0), 4, 1, device=tokens.device) >= self.mod_drop).to(tokens.dtype)
            all_zero = (keep.sum(dim=1, keepdim=True) == 0)
            keep = torch.where(all_zero, torch.ones_like(keep), keep)
            tokens = tokens * keep

        tokens = self.fusion(tokens + self.mod_type_emb)  # [B, 4, D]

        if self.head_type == "q2l":
            q = self.label_queries.expand(tokens.size(0), -1, -1)  # [B, 7, D]
            attn_out, attn_w = self.q2l_attn(q, tokens, tokens, need_weights=True, average_attn_weights=True)
            h = self.q2l_norm(q + attn_out)  # [B, 7, D]
            logits = (h * self.q2l_fc_w.unsqueeze(0)).sum(dim=-1) + self.q2l_fc_b.unsqueeze(0)
            if return_attn:
                return logits, attn_w  # [B, 7, 4]
            return logits
        else:
            logits = self.indep_head(tokens.reshape(tokens.size(0), -1))
            if return_attn:
                return logits, None
            return logits


# 3. Fold trainer for HybridNet
def make_hybridnet_fn(head_type="q2l", mod_drop=0.15, early_aug=False, active_mods=None, epochs=55, batch_size=32, lr=1.2e-3, save_models_dict=None):
    def fold_fn(tr, va, te):
        torch.manual_seed(SEED + len(te))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + len(te))

        key = (len(tr), len(va), int(te[0]))
        Xb_tr, Xb_va, Xb_te = HYBRID_FOLD_DATA[key]["behav"]
        Xs_tr, Xs_va, Xs_te = HYBRID_FOLD_DATA[key]["static"]
        en_tr, en_va, en_te = HYBRID_FOLD_DATA[key]["ev_num"]

        es_tr = torch.tensor(EVENT_STREAM[tr].astype(np.int64), dtype=torch.long)
        es_va = torch.tensor(EVENT_STREAM[va].astype(np.int64), dtype=torch.long)
        es_te = torch.tensor(EVENT_STREAM[te].astype(np.int64), dtype=torch.long)
        em_tr = torch.tensor(EVENT_METHOD[tr].astype(np.int64), dtype=torch.long)
        em_va = torch.tensor(EVENT_METHOD[va].astype(np.int64), dtype=torch.long)
        em_te = torch.tensor(EVENT_METHOD[te].astype(np.int64), dtype=torch.long)
        op_tr = torch.tensor(OPCODE_SEQS[tr].astype(np.int64), dtype=torch.long)
        op_va = torch.tensor(OPCODE_SEQS[va].astype(np.int64), dtype=torch.long)
        op_te = torch.tensor(OPCODE_SEQS[te].astype(np.int64), dtype=torch.long)

        en_tr_t, en_va_t, en_te_t = torch.tensor(en_tr), torch.tensor(en_va), torch.tensor(en_te)
        xb_tr_t, xb_va_t, xb_te_t = torch.tensor(Xb_tr), torch.tensor(Xb_va), torch.tensor(Xb_te)
        xs_tr_t, xs_va_t, xs_te_t = torch.tensor(Xs_tr), torch.tensor(Xs_va), torch.tensor(Xs_te)
        y_tr_t = torch.tensor(Y7[tr].astype(np.float32))

        tr_loader = DataLoader(
            TensorDataset(es_tr, em_tr, en_tr_t, xb_tr_t, op_tr, xs_tr_t, y_tr_t),
            batch_size=batch_size, shuffle=True,
        )

        pos_cnt = Y7[tr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(tr) - pos_cnt).astype(np.float32)
        pos_weight = torch.tensor(np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0), dtype=torch.float32, device=DEVICE)

        model = HybridNet(BEHAV_DIM, STATIC_DIM, d_model=96, head_type=head_type, mod_drop=mod_drop).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader))
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

        best_val_map, best_state, patience_left = -1.0, None, 15

        for ep in range(epochs):
            model.train()
            for bes, bem, ben, bxb, bop, bxs, by in tr_loader:
                bes, bem, ben = bes.to(DEVICE), bem.to(DEVICE), ben.to(DEVICE)
                bxb, bop, bxs, by = bxb.to(DEVICE), bop.to(DEVICE), bxs.to(DEVICE), by.to(DEVICE)

                if ep < epochs - 5:
                    # 10% event/method dropout + 5% opcode masking
                    ev_drop = (torch.rand_like(bes.float()) < 0.10) & (bes > 0)
                    ev_drop[:, 0] = False
                    bes = bes.masked_fill(ev_drop, 0)
                    ben = ben.masked_fill(ev_drop.unsqueeze(-1), 0.0)
                    bem = bem.masked_fill((torch.rand_like(bem.float()) < 0.10) & (bem > 0), 0)
                    bop = bop.masked_fill((torch.rand_like(bop.float()) < 0.05) & (bop > 0), 257)

                    # Optional early-window event truncation augmentation
                    if early_aug and np.random.rand() < 0.20:
                        k_cut = int(np.random.choice([5, 15, 50]))
                        bes[:, k_cut:] = 0
                        bem[:, k_cut:] = 0
                        ben[:, k_cut:, :] = 0.0

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    logits = model(bes, bem, ben, bxb, bop, bxs, active_mods=active_mods)
                    loss = asymmetric_loss(logits, by, pos_weight=pos_weight)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(
                    es_va.to(DEVICE), em_va.to(DEVICE), en_va_t.to(DEVICE),
                    xb_va_t.to(DEVICE), op_va.to(DEVICE), xs_va_t.to(DEVICE), active_mods=active_mods,
                )).cpu().numpy()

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
            P7_va = torch.sigmoid(model(
                es_va.to(DEVICE), em_va.to(DEVICE), en_va_t.to(DEVICE),
                xb_va_t.to(DEVICE), op_va.to(DEVICE), xs_va_t.to(DEVICE), active_mods=active_mods,
            )).cpu().numpy()
            logits_te, attn_te = model(
                es_te.to(DEVICE), em_te.to(DEVICE), en_te_t.to(DEVICE),
                xb_te_t.to(DEVICE), op_te.to(DEVICE), xs_te_t.to(DEVICE), active_mods=active_mods, return_attn=True,
            )
            P7_te = torch.sigmoid(logits_te).cpu().numpy()
            if save_models_dict is not None and attn_te is not None:
                save_models_dict[key] = attn_te.cpu().numpy()
        return P7_va, P7_te

    return fold_fn


def wrap_store_s8(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        store_dict[(len(tr), len(va), int(te[0]))] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-08 STEP 1 ----------------
st_08a, st_08b, st_08c = {}, {}, {}
Q2L_ATTN_OOF = {}

res_08a = run_cv(
    "exp08a_hybridnet_indep",
    wrap_store_s8(make_hybridnet_fn(head_type="indep", mod_drop=0.15, early_aug=False), st_08a),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp08a_hybridnet_indep", "grouped_cv", "hybridnet_indep_4mod", res_08a)
np.save(os.path.join(EXP08_CACHE, "oof_exp08a_indep.npy"), res_08a["oof_P7"])

res_08b = run_cv(
    "exp08b_hybridnet_q2l",
    wrap_store_s8(make_hybridnet_fn(head_type="q2l", mod_drop=0.15, early_aug=False, save_models_dict=Q2L_ATTN_OOF), st_08b),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp08b_hybridnet_q2l", "grouped_cv", "hybridnet_q2l_4mod", res_08b)
np.save(os.path.join(EXP08_CACHE, "oof_exp08b_q2l.npy"), res_08b["oof_P7"])

res_08c = run_cv(
    "exp08c_hybridnet_q2l_aug",
    wrap_store_s8(make_hybridnet_fn(head_type="q2l", mod_drop=0.20, early_aug=True), st_08c),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp08c_hybridnet_q2l_aug", "grouped_cv", "hybridnet_q2l_earlyaug", res_08c)
np.save(os.path.join(EXP08_CACHE, "oof_exp08c_q2l_aug.npy"), res_08c["oof_P7"])

runs_08 = [
    ("exp06c_event_bigru_tab (ref)", res_06c),
    ("exp08a_hybridnet_indep", res_08a),
    ("exp08b_hybridnet_q2l", res_08b),
    ("exp08c_hybridnet_q2l_aug", res_08c),
]
rows_08 = []
for name, r in runs_08:
    p = r["pooled"]
    rows_08.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

df08 = pd.DataFrame(rows_08)
df08.to_csv(os.path.join(EXP08_RESULTS, "exp08_hybridnet_comparison.csv"), index=False)
print("\n=== EXP-08: MULTIMODAL HYBRIDNET ON T4 GPU (HONEST GROUPED CV) ===")
print(df08.to_string(index=False))

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "06c_bigru_tab": res_06c["pooled"]["per_label"][lbl]["f1"],
        "08a_indep": res_08a["pooled"]["per_label"][lbl]["f1"],
        "08b_q2l": res_08b["pooled"]["per_label"][lbl]["f1"],
        "08c_q2l_aug": res_08c["pooled"]["per_label"][lbl]["f1"],
        "08b_ap": res_08b["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1: EXP-08 HYBRIDNET VARIANTS ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-08 Step 1 OK!")
