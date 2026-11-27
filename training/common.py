"""Shared paths, leak-free feature list, splits and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(r"D:\DEFI____FINAL\DATASET")
RAW_DIR = BASE / "RAW_DATASET" / "DEMO"
PROCESSED_DIR = BASE / "PROCESSED_DEMO"
RESULTS_DIR = BASE / "RESULTS_DEMO"

N_LABELS = 9
MAX_OPCODES = 2048
MAX_EVENTS = 512
METHOD_BUCKETS = 4096
N_EVENT_FEATURES = 10

# Allow-list, not a deny-list: a new column in the master CSV stays out until
# someone decides it is safe. Excluded on purpose: identifiers, candidate_*,
# code_group, creator, collection metadata (data_is_partial, cap_applied,
# window_end_block, *_truncated), verification status (has_source, compiler,
# implementation*, is_proxy), absolute time and gas price (era leakage).
COUNT_FEATURES = [
    "bytecode_size",
    "total_tx_count",
    "successful_tx_count",
    "failed_tx_count",
    "internal_tx_count",
    "erc20_tx_count",
    "erc721_tx_count",
    "erc1155_tx_count",
    "contract_creation_count",
    "approval_count",
    "total_gas_used",
    "zero_value_tx_count",
    "avg_time_between_tx_sec",
    "std_time_between_tx_sec",
    "active_span_days",
    "unique_receivers_count",
    "unique_senders_count",
    "unique_erc20_tokens_count",
    "unique_erc721_tokens_count",
    "unique_erc1155_tokens_count",
    "unique_method_ids_count",
    "unique_approved_contracts_count",
    "most_common_method_count",
    "total_value_sent_eth",
    "total_value_received_eth",
]
RATIO_FEATURES = ["failed_tx_ratio", "sent_to_received_value_ratio", "fan_out_ratio"]


def tabular_matrix(meta: pd.DataFrame) -> np.ndarray:
    """Log-scale the counts and pass the ratios through. Scaling is done per fold."""
    counts = meta[COUNT_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    ratios = meta[RATIO_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
    ratios = ratios.replace([np.inf, -np.inf], 0).clip(-1e6, 1e6)
    return np.hstack([np.log1p(counts.to_numpy(float)), np.log1p(ratios.abs().to_numpy(float))]).astype(np.float32)


def connected_groups(meta: pd.DataFrame) -> np.ndarray:
    """Contracts sharing bytecode or a deployer must stay on one side of a split."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in meta.itertuples():
        node = f"addr:{row.address}"
        find(node)
        for key in (f"code:{row.code_group}", f"creator:{row.creator}"):
            if not key.endswith(":nan") and not key.endswith(":"):
                parent[find(node)] = find(key)
    roots = [find(f"addr:{a}") for a in meta["address"]]
    return pd.factorize(pd.Series(roots))[0]


def cv_splits(y, groups, n_splits=5, seed=42):
    """Outer test folds, each with an inner validation fold carved from its training part."""
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold, (trainval, test) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold)
        tr, va = next(inner.split(np.zeros(len(trainval)), y[trainval], groups[trainval]))
        folds.append((trainval[tr], trainval[va], test))
    return folds


def temporal_split(y, groups, years, cutoff=2023, seed=42):
    """Train up to `cutoff`, test after it. Train rows sharing a group with test are dropped."""
    years = np.asarray(years, dtype=float)
    test = np.where(years > cutoff)[0]
    test_groups = set(groups[test].tolist())
    trainval = np.array(
        [i for i in np.where(years <= cutoff)[0] if groups[i] not in test_groups], dtype=int
    )
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = next(inner.split(np.zeros(len(trainval)), y[trainval], groups[trainval]))
    return trainval[tr], trainval[va], test


def fold_metrics(y_true, y_pred, y_prob=None):
    """Macro scores over the classes present in this test set."""
    present = np.unique(y_true)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_prob is not None:
        scores = [average_precision_score(y_true == c, y_prob[:, c]) for c in present]
        out["macro_pr_auc"] = float(np.mean(scores))
    return out


def summarize(y_true, y_pred, y_prob, class_names, fold_results=None, n_boot=2000, seed=0):
    """Pooled out-of-fold report, with a bootstrap interval because the test sets are small."""
    labels = list(range(len(class_names)))
    report = fold_metrics(y_true, y_pred, y_prob)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        boot.append(f1_score(y_true[idx], y_pred[idx], labels=np.unique(y_true), average="macro", zero_division=0))
    report["macro_f1_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    report["per_class"] = {
        class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i in labels
    }
    report["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    if fold_results:
        for key in ("macro_f1", "accuracy", "mcc"):
            values = [fr[key] for fr in fold_results]
            report[f"{key}_fold_mean"] = float(np.mean(values))
            report[f"{key}_fold_std"] = float(np.std(values))
    return report


def audited_removals():
    audit = pd.read_csv(Path(__file__).with_name("flash_label_audit.csv"))
    return audit.loc[audit["action"] == "remove", "address"].str.lower().tolist()


def load_processed(processed_dir=PROCESSED_DIR, exclude_classes=(), exclude_addresses=()):
    """Excluded rows are dropped here, and the remaining labels renumbered from 0."""
    meta = pd.read_parquet(processed_dir / "meta.parquet")
    arrays = np.load(processed_dir / "arrays.npz")
    unknown = set(exclude_classes) - set(meta["class_name"])
    if unknown:
        raise ValueError(f"unknown classes: {sorted(unknown)}")
    missing = set(exclude_addresses) - set(meta["address"])
    if missing:
        raise ValueError(f"unknown addresses: {sorted(missing)}")
    keep = ~(meta["class_name"].isin(exclude_classes) | meta["address"].isin(exclude_addresses)).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    meta["label"] = np.unique(meta["label"], return_inverse=True)[1]
    return meta, {k: arrays[k][keep] for k in arrays.files}
