# ============================================================
# EXP-05 | STEP 2: Deep Bytecode & Selector Neural Encoders (GPU, t = 0)
#   - EXP-05A: BytecodeEncoder (Opcode Emb -> 3x Strided Conv1D -> 2-Layer
#              Transformer -> Attention Pool) with 5% opcode masking + ASL
#   - EXP-05C: BytecodeEncoder + SelectorSetEncoder (DeepSets mean+max pool)
#   - Trained on Kaggle T4 GPU (AMP fp16, AdamW, OneCycleLR, early stopping
#     on inner-val mAP) under the exact same frozen GROUPED_FOLDS
#   - Saves OOF probabilities to EXP05_CACHE for EXP-11 ensembling
# ============================================================

import copy
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
print("EXP-05 training device:", DEVICE, "| AMP fp16:", USE_AMP)


# 1. Asymmetric Multi-Label Loss (ASL) — handles imbalanced multi-label cleanly
def asymmetric_loss(logits, targets, pos_weight=None, gamma_neg=2.0, gamma_pos=0.0, clip=0.05):
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = 1.0 - probs
    if clip > 0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)

    los_pos = targets * torch.log(xs_pos.clamp(min=1e-7))
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))

    if pos_weight is not None:
        los_pos = los_pos * pos_weight

    if gamma_neg > 0 or gamma_pos > 0:
        pt0 = xs_pos * targets
        pt1 = xs_neg * (1.0 - targets)
        pt = pt0 + pt1
        one_sided_gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
        one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
        loss = -(los_pos + los_neg) * one_sided_w
    else:
        loss = -(los_pos + los_neg)

    return loss.mean()


# 2. Compact Bytecode + Optional Selector Neural Network
class DeepBytecodeNet(nn.Module):
    def __init__(self, use_selectors=True, d_model=128, sel_buckets=16384):
        super().__init__()
        self.use_selectors = use_selectors
        self.op_emb = nn.Embedding(258, 64, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(64, 96, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Conv1d(96, d_model, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)

        head_in = d_model
        if use_selectors:
            self.sel_emb = nn.Embedding(sel_buckets, 64, padding_idx=0)
            self.sel_proj = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.30),
            )
            head_in += 64

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(0.35),
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 7),
        )

    def forward(self, op_ids, sel_ids):
        # Bytecode branch: [B, 2048] -> [B, 64, 2048] -> [B, 128, 32] -> [B, 32, 128]
        x = self.op_emb(op_ids).transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        x = self.transformer(x)
        w = torch.softmax(self.attn_pool(x), dim=1)
        bc_vec = (x * w).sum(dim=1)

        if self.use_selectors:
            se = self.sel_emb(sel_ids)  # [B, 128, 64]
            mask = (sel_ids > 0).unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            s_mean = (se * mask).sum(dim=1) / denom
            se_masked = se.masked_fill(mask == 0, -1e4)
            s_max = se_masked.max(dim=1).values
            s_max = torch.where(mask.sum(dim=1) > 0, s_max, torch.zeros_like(s_max))
            sel_vec = self.sel_proj(torch.cat([s_mean, s_max], dim=1))
            feat = torch.cat([bc_vec, sel_vec], dim=1)
        else:
            feat = bc_vec

        return self.head(feat)


# 3. Fold trainer for DeepBytecodeNet (strictly honest inner-val early stopping)
def make_deep_bytecode_fn(use_selectors=True, epochs=50, batch_size=32, lr=1.5e-3):
    def fold_fn(tr, va, te):
        torch.manual_seed(SEED + len(te))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + len(te))

        op_tr = torch.tensor(OPCODE_SEQS[tr].astype(np.int64), dtype=torch.long)
        op_va = torch.tensor(OPCODE_SEQS[va].astype(np.int64), dtype=torch.long)
        op_te = torch.tensor(OPCODE_SEQS[te].astype(np.int64), dtype=torch.long)

        sel_tr = torch.tensor(SEL_HASH_IDS[tr].astype(np.int64), dtype=torch.long)
        sel_va = torch.tensor(SEL_HASH_IDS[va].astype(np.int64), dtype=torch.long)
        sel_te = torch.tensor(SEL_HASH_IDS[te].astype(np.int64), dtype=torch.long)

        y_tr = torch.tensor(Y7[tr].astype(np.float32), dtype=torch.float32)

        tr_loader = DataLoader(TensorDataset(op_tr, sel_tr, y_tr), batch_size=batch_size, shuffle=True)

        # Mild clipped positive weights for imbalanced multi-label
        pos_cnt = Y7[tr].sum(axis=0).astype(np.float32)
        neg_cnt = (len(tr) - pos_cnt).astype(np.float32)
        pw = np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 5.0)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEVICE)

        model = DeepBytecodeNet(use_selectors=use_selectors, d_model=128, sel_buckets=SEL_NUM_BUCKETS).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader))
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

        best_val_map = -1.0
        best_state = None
        patience_left = 14

        for ep in range(epochs):
            model.train()
            for bop, bsel, by in tr_loader:
                bop = bop.to(DEVICE)
                bsel = bsel.to(DEVICE)
                by = by.to(DEVICE)

                # Training-only augmentation: 5% random opcode masking (token 257) + 10% selector dropout
                if ep < epochs - 5:
                    op_mask = (torch.rand_like(bop.float()) < 0.05) & (bop > 0)
                    bop = bop.masked_fill(op_mask, 257)
                    if use_selectors:
                        sel_drop = (torch.rand_like(bsel.float()) < 0.10) & (bsel > 0)
                        bsel = bsel.masked_fill(sel_drop, 0)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    logits = model(bop, bsel)
                    loss = asymmetric_loss(logits, by, pos_weight=pos_weight, gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

            # Evaluate inner validation mAP
            model.eval()
            with torch.no_grad():
                val_logits = model(op_va.to(DEVICE), sel_va.to(DEVICE))
                p_va = torch.sigmoid(val_logits).cpu().numpy()

            aps = []
            for j in range(7):
                if Y7[va, j].sum() > 0:
                    aps.append(average_precision_score(Y7[va, j], p_va[:, j]))
            val_map = float(np.mean(aps)) if aps else 0.0

            if val_map > best_val_map + 1e-4:
                best_val_map = val_map
                best_state = copy.deepcopy(model.state_dict())
                patience_left = 14
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            P7_va = torch.sigmoid(model(op_va.to(DEVICE), sel_va.to(DEVICE))).cpu().numpy()
            P7_te = torch.sigmoid(model(op_te.to(DEVICE), sel_te.to(DEVICE))).cpu().numpy()
        return P7_va, P7_te

    return fold_fn


def wrap_store_s5(fn, store_dict):
    def wrapped(tr, va, te):
        p_va, p_te = fn(tr, va, te)
        store_dict[(len(tr), len(va), int(te[0]))] = (p_va, p_te)
        return p_va, p_te
    return wrapped


# ---------------- RUN EXP-05 STEP 2 ----------------
st_05a, st_05c = {}, {}

res_05a = run_cv(
    "exp05a_deep_bytecode_only",
    wrap_store_s5(make_deep_bytecode_fn(use_selectors=False, epochs=50, lr=1.5e-3), st_05a),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp05a_deep_bytecode_only", "grouped_cv_t0", "cnn_tf_opcodes", res_05a)
np.save(os.path.join(EXP05_CACHE, "oof_exp05a_bytecode.npy"), res_05a["oof_P7"])

res_05c = run_cv(
    "exp05c_deep_bytecode_sel",
    wrap_store_s5(make_deep_bytecode_fn(use_selectors=True, epochs=50, lr=1.5e-3), st_05c),
    GROUPED_FOLDS, Y8, GROUPS, tune_thr=True,
)
save_exp_result("exp05c_deep_bytecode_sel", "grouped_cv_t0", "cnn_tf_opcodes_sel", res_05c)
np.save(os.path.join(EXP05_CACHE, "oof_exp05c_bc_sel.npy"), res_05c["oof_P7"])

# Also check static blend: Classical Static SVM (EXP-02B) + Deep Static Net (EXP-05C)
def fit_predict_05d_static_hybrid(tr, va, te):
    key = (len(tr), len(va), int(te[0]))
    p_va = 0.65 * st_svm[key][0] + 0.35 * st_05c[key][0]
    p_te = 0.65 * st_svm[key][1] + 0.35 * st_05c[key][1]
    return p_va, p_te

res_05d = run_cv("exp05d_static_svm_plus_deep", fit_predict_05d_static_hybrid, GROUPED_FOLDS, Y8, GROUPS, tune_thr=True)
save_exp_result("exp05d_static_svm_plus_deep", "grouped_cv_t0", "svm_plus_deep_t0", res_05d)
np.save(os.path.join(EXP05_CACHE, "oof_exp05d_static_hybrid.npy"), res_05d["oof_P7"])

runs_05 = [
    ("exp02b_tfidf_svm (ref t=0)", res_02b),
    ("exp05a_deep_bytecode_only", res_05a),
    ("exp05c_deep_bytecode_sel", res_05c),
    ("exp05d_static_svm_plus_deep", res_05d),
]
rows_05 = []
for name, r in runs_05:
    p = r["pooled"]
    rows_05.append({
        "experiment": name,
        "macro_f1_8": p["macro_f1_8"],
        "ci95": r["ci95"],
        "mAP_8": p["mAP_8"],
        "micro_f1": p["micro_f1"],
        "subset_acc": p["subset_acc"],
        "hamming": p["hamming_loss"],
        "sec": r["elapsed_sec"],
    })

df05 = pd.DataFrame(rows_05)
df05.to_csv(os.path.join(EXP05_RESULTS, "exp05_deep_static_comparison.csv"), index=False)
print("\n=== EXP-05: DEEP BYTECODE & SELECTOR ENCODERS (t = 0, HONEST GROUPED CV) ===")
print(df05.to_string(index=False))

cls_rows = []
for lbl in LABELS8:
    cls_rows.append({
        "class": lbl,
        "02b_svm": res_02b["pooled"]["per_label"][lbl]["f1"],
        "05a_op_net": res_05a["pooled"]["per_label"][lbl]["f1"],
        "05c_op_sel": res_05c["pooled"]["per_label"][lbl]["f1"],
        "05d_hybrid_t0": res_05d["pooled"]["per_label"][lbl]["f1"],
        "05d_ap": res_05d["pooled"]["per_label"][lbl]["ap"],
    })
print("\n=== PER-CLASS F1 AT DEPLOYMENT TIME (t = 0) ===")
print(pd.DataFrame(cls_rows).to_string(index=False))
print("\nEXP-05 Step 2 OK! EXP-05 COMPLETE!")
