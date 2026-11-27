"""Hybrid classifier: bytecode, behaviour and tabular branches joined by attention fusion."""
import torch
from torch import nn

from common import METHOD_BUCKETS, MAX_EVENTS, N_EVENT_FEATURES

OPCODE_VOCAB = 258  # 0 padding, 1-256 opcodes, 257 mask token
MASK_OPCODE = 257


def encoder_layer(d, heads, dropout):
    return nn.TransformerEncoderLayer(
        d, heads, d * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
    )


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, valid=None):
        scores = self.score(x).squeeze(-1)
        if valid is not None:
            scores = scores.masked_fill(~valid, -1e4)
        return (x * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)


class BytecodeBranch(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.embed = nn.Embedding(OPCODE_VOCAB, 32, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(32, d, 7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(d, d, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d, d, 5, stride=2, padding=2),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.encoder = encoder_layer(d, 4, dropout)
        self.pool = AttentionPool(d)

    def forward(self, opcodes):
        x = self.conv(self.embed(opcodes).transpose(1, 2)).transpose(1, 2)
        valid = (opcodes[:, ::8] > 0)[:, : x.size(1)]
        # The always-valid CLS token keeps destroyed contracts (no code) from producing NaNs.
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        valid = torch.cat([torch.ones(len(x), 1, dtype=torch.bool, device=x.device), valid], dim=1)
        return self.pool(self.encoder(x, src_key_padding_mask=~valid), valid)


class BehaviourBranch(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.type_embed = nn.Embedding(6, 8, padding_idx=0)
        self.method_embed = nn.Embedding(METHOD_BUCKETS + 1, 24, padding_idx=0)
        self.numeric = nn.Linear(N_EVENT_FEATURES, 32)
        self.project = nn.Linear(64, d)
        self.position = nn.Embedding(MAX_EVENTS + 1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.encoder = nn.TransformerEncoder(encoder_layer(d, 4, dropout), 2, enable_nested_tensor=False)
        self.pool = AttentionPool(d)

    def forward(self, types, methods, numeric, valid):
        x = torch.cat([self.type_embed(types), self.method_embed(methods), self.numeric(numeric)], dim=-1)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = self.project(x) + self.position(positions + 1)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        valid = torch.cat([torch.ones(len(x), 1, dtype=torch.bool, device=x.device), valid], dim=1)
        return self.pool(self.encoder(x, src_key_padding_mask=~valid), valid)


class HybridNet(nn.Module):
    def __init__(self, n_classes, tabular_dim, branches, d=64, dropout=0.2, branch_dropout=0.15):
        super().__init__()
        self.branches = list(branches)
        self.branch_dropout = branch_dropout
        if "bytecode" in self.branches:
            self.bytecode = BytecodeBranch(d, dropout)
        if "behaviour" in self.branches:
            self.behaviour = BehaviourBranch(d, dropout)
        if "tabular" in self.branches:
            self.tabular = nn.Sequential(nn.Linear(tabular_dim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.branch_embed = nn.Parameter(torch.zeros(1, len(self.branches), d))
        self.fusion = encoder_layer(d, 4, dropout)
        self.pool = AttentionPool(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, n_classes))

    def forward(self, batch):
        tokens = []
        for name in self.branches:
            if name == "bytecode":
                tokens.append(self.bytecode(batch["opcodes"]))
            elif name == "behaviour":
                tokens.append(self.behaviour(batch["types"], batch["methods"], batch["numeric"], batch["valid"]))
            else:
                tokens.append(self.tabular(batch["tabular"]))
        x = torch.stack(tokens, dim=1)
        if self.training and len(tokens) > 1:
            # Hide a whole branch sometimes, so the model cannot lean on one input alone.
            keep = torch.rand(x.shape[:2], device=x.device) > self.branch_dropout
            keep[keep.sum(dim=1) == 0, 0] = True
            x = x * keep.unsqueeze(-1)
        return self.head(self.pool(self.fusion(x + self.branch_embed)))
