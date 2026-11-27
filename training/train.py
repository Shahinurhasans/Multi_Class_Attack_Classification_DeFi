"""Train the hybrid model and its ablations on grouped cross-validation and a temporal split.

Mixed precision is off on purpose: GTX 16xx cards are known to produce NaNs with float16.

Usage: python train.py [--experiments full,bytecode,behaviour,tabular] [--epochs 60]
                       [--exclude exploit_contract] [--tag _no_exploit]
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from common import (
    RESULTS_DIR,
    audited_removals,
    cv_splits,
    fold_metrics,
    load_processed,
    summarize,
    tabular_matrix,
    temporal_split,
)
from model import MASK_OPCODE, HybridNet

EXPERIMENTS = {
    "full": ["bytecode", "behaviour", "tabular"],
    "bytecode": ["bytecode"],
    "behaviour": ["behaviour"],
    "tabular": ["tabular"],
}


def scaled_tensors(arrays, tabular, train, device):
    """Scaling statistics come from the training rows only."""
    valid = arrays["types"] > 0
    train_events = arrays["numeric"][train][valid[train]]
    if len(train_events) == 0:
        train_events = np.zeros((1, arrays["numeric"].shape[-1]), dtype=np.float32)
    ev_mean, ev_std = train_events.mean(0), train_events.std(0) + 1e-6
    numeric = (arrays["numeric"] - ev_mean) / ev_std * valid[..., None]
    tab_mean, tab_std = tabular[train].mean(0), tabular[train].std(0) + 1e-6
    return {
        "opcodes": torch.as_tensor(arrays["opcodes"].astype(np.int64), device=device),
        "types": torch.as_tensor(arrays["types"].astype(np.int64), device=device),
        "methods": torch.as_tensor(arrays["methods"].astype(np.int64), device=device),
        "numeric": torch.as_tensor(numeric, dtype=torch.float32, device=device),
        "valid": torch.as_tensor(valid, device=device),
        "tabular": torch.as_tensor((tabular - tab_mean) / tab_std, dtype=torch.float32, device=device),
    }


def augment(batch):
    """Training only: mask some opcodes, method ids and whole events."""
    out = dict(batch)
    opcodes = batch["opcodes"].clone()
    opcodes[(torch.rand_like(opcodes, dtype=torch.float32) < 0.05) & (opcodes > 0)] = MASK_OPCODE
    out["opcodes"] = opcodes
    methods = batch["methods"].clone()
    methods[torch.rand_like(methods, dtype=torch.float32) < 0.10] = 0
    out["methods"] = methods
    out["valid"] = batch["valid"] & (torch.rand_like(batch["numeric"][..., 0]) > 0.10)
    return out


@torch.no_grad()
def predict(model, data, idx, device, batch_size=32):
    model.eval()
    probs = []
    for start in range(0, len(idx), batch_size):
        chunk = torch.as_tensor(idx[start : start + batch_size], device=device)
        probs.append(model({k: v[chunk] for k, v in data.items()}).softmax(-1).cpu().numpy())
    return np.concatenate(probs)


def fit(branches, arrays, tabular, y, train, val, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = scaled_tensors(arrays, tabular, train, device)
    labels = torch.as_tensor(y.copy(), device=device)
    n_classes = int(y.max()) + 1
    counts = np.bincount(y[train], minlength=n_classes).clip(min=1)
    weights = torch.as_tensor(len(train) / (n_classes * counts), dtype=torch.float32, device=device)
    model = HybridNet(n_classes, tabular.shape[1], branches).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(train) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.1)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(train)
        for start in range(0, len(order), args.batch_size):
            chunk = torch.as_tensor(order[start : start + args.batch_size], device=device)
            logits = model(augment({k: v[chunk] for k, v in data.items()}))
            loss = criterion(logits, labels[chunk])
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        val_pred = predict(model, data, val, device).argmax(1)
        val_f1 = f1_score(y[val], val_pred, labels=np.unique(y[val]), average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, data, best_f1, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="full,bytecode,behaviour,tabular")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-folds", type=int, default=5, help="use 1 for a quick smoke test")
    parser.add_argument("--skip-temporal", action="store_true")
    parser.add_argument("--exclude", default="", help="comma-separated class names to drop")
    parser.add_argument("--drop-audited", action="store_true", help="drop rows the label audit marked for removal")
    parser.add_argument("--seeds", type=int, default=1, help="models averaged per fold")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)

    meta, arrays = load_processed(
        exclude_classes=[c for c in args.exclude.split(",") if c],
        exclude_addresses=audited_removals() if args.drop_audited else (),
    )
    y = meta["label"].to_numpy()
    groups = meta["group"].to_numpy()
    class_names = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    tabular = tabular_matrix(meta)
    folds = cv_splits(y, groups)[: args.max_folds]
    out_path = RESULTS_DIR / f"deep{args.tag}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for name in args.experiments.split(","):
        branches = EXPERIMENTS[name]
        tested = np.zeros(len(y), dtype=bool)
        oof, fold_results = np.zeros((len(y), len(class_names))), []
        for fold, (tr, va, te) in enumerate(folds):
            start = time.time()
            probs, val_scores = [], []
            for s in range(args.seeds):
                model, data, val_f1, _ = fit(branches, arrays, tabular, y, tr, va, fold + 1000 * s, args, device)
                probs.append(predict(model, data, te, device))
                val_scores.append(val_f1)
                del model, data
                torch.cuda.empty_cache()
            prob = np.mean(probs, axis=0)
            oof[te], tested[te] = prob, True
            fold_results.append(fold_metrics(y[te], prob.argmax(1), prob))
            print(f"cv/{name} fold {fold}: val_f1={np.mean(val_scores):.3f} "
                  f"test_f1={fold_results[-1]['macro_f1']:.3f} acc={fold_results[-1]['accuracy']:.3f} "
                  f"{time.time() - start:.0f}s", flush=True)
        np.savez(RESULTS_DIR / f"oof_deep{args.tag}_{name}.npz", prob=oof, y=y, tested=tested)
        results[f"cv/{name}"] = summarize(y[tested], oof[tested].argmax(1), oof[tested], class_names, fold_results)
        r = results[f"cv/{name}"]
        print(f"cv/{name}: macro_f1={r['macro_f1_fold_mean']:.3f}+-{r['macro_f1_fold_std']:.3f} "
              f"accuracy={r['accuracy']:.3f} mcc={r['mcc']:.3f} pooled_ci95={r['macro_f1_ci95']}", flush=True)
        out_path.write_text(json.dumps(results, indent=2))

    if not args.skip_temporal and "full" in args.experiments.split(","):
        has_year = meta["creation_year"].notna().to_numpy()
        tr, va, te = temporal_split(y, groups, meta["creation_year"].fillna(-1).to_numpy())
        te = te[has_year[te]]
        model, data, val_f1, epoch = fit(EXPERIMENTS["full"], arrays, tabular, y, tr, va, 0, args, device)
        prob = predict(model, data, te, device)
        results["temporal/full"] = summarize(y[te], prob.argmax(1), prob, class_names)
        r = results["temporal/full"]
        print(f"temporal/full: macro_f1={r['macro_f1']:.3f} accuracy={r['accuracy']:.3f} "
              f"(train {len(tr)}, val {len(va)}, test {len(te)})", flush=True)
        out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
