"""Average the hybrid and LightGBM out-of-fold predictions, with fixed equal weights.

Weights are not tuned, because tuning them on these predictions would leak the test folds.

Usage: python ensemble.py --tag _clean8 [--lgbm tabular]
"""
import argparse
import json

import numpy as np

from common import RESULTS_DIR, audited_removals, cv_splits, fold_metrics, load_processed, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--exclude", default="")
    parser.add_argument("--drop-audited", action="store_true")
    parser.add_argument("--lgbm", default="tabular")
    args = parser.parse_args()

    meta, _ = load_processed(
        exclude_classes=[c for c in args.exclude.split(",") if c],
        exclude_addresses=audited_removals() if args.drop_audited else (),
    )
    y = meta["label"].to_numpy()
    class_names = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    deep = np.load(RESULTS_DIR / f"oof_deep{args.tag}_full.npz")
    lgbm = np.load(RESULTS_DIR / f"oof_lgbm{args.tag}_{args.lgbm}.npz")
    assert (deep["y"] == y).all() and (lgbm["y"] == y).all(), "predictions are not aligned with the labels"

    prob = (deep["prob"] + lgbm["prob"]) / 2
    fold_results = [
        fold_metrics(y[te], prob[te].argmax(1), prob[te]) for _, _, te in cv_splits(y, meta["group"].to_numpy())
    ]
    report = summarize(y, prob.argmax(1), prob, class_names, fold_results)
    (RESULTS_DIR / f"ensemble{args.tag}.json").write_text(json.dumps(report, indent=2))
    print(f"ensemble{args.tag}: macro_f1={report['macro_f1_fold_mean']:.3f}+-{report['macro_f1_fold_std']:.3f} "
          f"accuracy={report['accuracy']:.3f} mcc={report['mcc']:.3f} pooled_ci95={report['macro_f1_ci95']}")
    for name, scores in report["per_class"].items():
        print(f"  {name:26s} n={scores['support']:3d} P={scores['precision']:.2f} R={scores['recall']:.2f} F1={scores['f1']:.2f}")


if __name__ == "__main__":
    main()
