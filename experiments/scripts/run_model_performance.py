#!/usr/bin/env python
"""Detector performance on the held-out test sets.

Uses the same load() and build_models() as the sensitivity, robustness and fidelity runs, with
the same seed and split, and compares the accuracy with the value those runs recorded.

Usage:
    python run_model_performance.py --dataset cicids
    python run_model_performance.py --dataset simargl"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, _SCRIPTS)

from run_fidelity_correction import OUT, build_models, load          # noqa: E402

log = logging.getLogger("perf")

# Both multi-class averagings are recorded; the paper reports the macro average.
AVERAGES = ("macro", "weighted")
REPORTED = "macro"


def recorded_accuracy(dataset, model, seed):
    """Accuracy this model already recorded in the sensitivity run, if present."""
    path = os.path.join(_GEN, "results", f"sens_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    g = df[df.model == model]
    return float(g.accuracy.iloc[0]) if len(g) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    Xtr, Xte, ytr, yte = load(args.dataset, args.seed)
    yte = np.asarray(yte)
    log.info("%s: train %s, test %s, %d classes",
             args.dataset, Xtr.shape, Xte.shape, len(np.unique(ytr)))

    rows = []
    for name, model in build_models(args.seed).items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc = float((pred == yte).mean())

        prior = recorded_accuracy(args.dataset, name, args.seed)
        if prior is not None and abs(prior - acc) > 5e-4:
            raise SystemExit(
                f"{name} on {args.dataset}: accuracy {acc:.4f} does not reproduce the "
                f"{prior:.4f} recorded by the sensitivity run. The loader or the model "
                f"configuration has changed; fix that before regenerating any table.")

        row = dict(dataset=args.dataset, model=name, n_test=len(yte),
                   n_features=Xte.shape[1], accuracy=acc,
                   reported_average=REPORTED, seed=args.seed)
        for av in AVERAGES:
            prec, rec, f1, _ = precision_recall_fscore_support(
                yte, pred, average=av, zero_division=0)
            row[f"precision_{av}"] = float(prec)
            row[f"recall_{av}"] = float(rec)
            row[f"f1_{av}"] = float(f1)
        rows.append(row)
        log.info("  %-20s acc=%.4f  macro %.4f/%.4f/%.4f  weighted %.4f/%.4f/%.4f  (%.0fs)",
                 name, acc, row["precision_macro"], row["recall_macro"], row["f1_macro"],
                 row["precision_weighted"], row["recall_weighted"], row["f1_weighted"],
                 time.time() - t0)

    out = os.path.join(OUT, f"model_performance_{args.dataset}_seed{args.seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
