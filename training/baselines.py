"""LightGBM baselines on the same splits as the deep model.

year_only shows how far time alone goes, and shuffled_labels must stay near chance:
if it does not, the split or the features are broken.

Usage: python baselines.py [--exclude exploit_contract] [--tag _no_exploit]
"""
import argparse
import json

import lightgbm as lgb
import numpy as np

from common import (
    MAX_EVENTS,
    RESULTS_DIR,
    audited_removals,
    cv_splits,
    fold_metrics,
    load_processed,
    summarize,
    tabular_matrix,
    temporal_split,
)


def fit_predict(X, y, train, test, seed):
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=3,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        class_weight="balanced",
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(X[train], y[train])
    prob = np.zeros((len(test), int(y.max()) + 1))
    prob[:, model.classes_] = model.predict_proba(X[test])
    return prob


def behaviour_summary(arrays):
    """Per-contract summary of the event sequence: feature means and spreads, plus event-type shares."""
    valid = arrays["types"] > 0
    counts = valid.sum(axis=1, keepdims=True).clip(min=1)
    mean = (arrays["numeric"] * valid[..., None]).sum(axis=1) / counts
    spread = np.sqrt((((arrays["numeric"] - mean[:, None, :]) ** 2) * valid[..., None]).sum(axis=1) / counts)
    shares = np.stack([(arrays["types"] == t).sum(axis=1) / counts[:, 0] for t in range(1, 6)], axis=1)
    return np.hstack([mean, spread, shares, counts / MAX_EVENTS]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude", default="", help="comma-separated class names to drop")
    parser.add_argument("--drop-audited", action="store_true", help="drop rows the label audit marked for removal")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta, arrays = load_processed(
        exclude_classes=[c for c in args.exclude.split(",") if c],
        exclude_addresses=audited_removals() if args.drop_audited else (),
    )
    y = meta["label"].to_numpy()
    groups = meta["group"].to_numpy()
    class_names = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    tabular = tabular_matrix(meta)
    year = meta[["creation_year"]].to_numpy(float)

    features = {
        "year_only": (year, y),
        "tabular": (tabular, y),
        "tabular_opcode_hist": (np.hstack([tabular, arrays["hist"]]), y),
        "tabular_behaviour": (np.hstack([tabular, behaviour_summary(arrays)]), y),
    }
    shuffled = np.random.default_rng(7).permutation(y)
    features["shuffled_labels"] = (np.hstack([tabular, arrays["hist"]]), shuffled)

    results = {}
    folds = cv_splits(y, groups)
    for name, (X, target) in features.items():
        oof, fold_results = np.zeros((len(y), len(class_names))), []
        for fold, (tr, va, te) in enumerate(folds):
            train = np.concatenate([tr, va])
            prob = fit_predict(X, target, train, te, seed=fold)
            oof[te] = prob
            fold_results.append(fold_metrics(y[te] if name != "shuffled_labels" else target[te], prob.argmax(1), prob))
        truth = target
        np.savez(RESULTS_DIR / f"oof_lgbm{args.tag}_{name}.npz", prob=oof, y=truth)
        results[f"cv/{name}"] = summarize(truth, oof.argmax(1), oof, class_names, fold_results)
        r = results[f"cv/{name}"]
        print(f"cv/{name:22s} macro_f1={r['macro_f1_fold_mean']:.3f}+-{r['macro_f1_fold_std']:.3f} "
              f"accuracy={r['accuracy']:.3f} mcc={r['mcc']:.3f}", flush=True)

    has_year = meta["creation_year"].notna().to_numpy()
    tr, va, te = temporal_split(y, groups, meta["creation_year"].fillna(-1).to_numpy())
    te = te[has_year[te]]
    for name in ("tabular", "tabular_opcode_hist", "tabular_behaviour"):
        X = features[name][0]
        prob = fit_predict(X, y, np.concatenate([tr, va]), te, seed=0)
        results[f"temporal/{name}"] = summarize(y[te], prob.argmax(1), prob, class_names)
        r = results[f"temporal/{name}"]
        print(f"temporal/{name:16s} macro_f1={r['macro_f1']:.3f} accuracy={r['accuracy']:.3f} "
              f"(train {len(tr) + len(va)}, test {len(te)})", flush=True)

    (RESULTS_DIR / f"baselines{args.tag}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
