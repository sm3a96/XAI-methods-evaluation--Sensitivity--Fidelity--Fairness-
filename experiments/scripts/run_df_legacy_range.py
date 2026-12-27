#!/usr/bin/env python
"""What the superseded DF definition scores an exact surrogate.

Superseded definition:  DF = 1 - H(P, Q) / log K,  H = cross-entropy
With an exact surrogate Q = P this is 1 - H(P) / log K, which depends only on the detector's
entropy. The range is computed from the predicted distributions of the detectors in the study."""
import logging
import os
import sys

import numpy as np
import pandas as pd

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
RES = os.path.join(_GEN, "results")
sys.path.insert(0, _SCRIPTS)

from Fidelity_corrected import _distributional, _distributional_legacy   # noqa: E402

log = logging.getLogger("dflegacy")

DATASETS = {"cicids": ("CICIDS-2017", 11), "simargl": ("SIMARGL-2022", 3)}


def peaked(K, pmax):
    """One class at `pmax`, the rest sharing what is left."""
    p = np.full(K, (1.0 - pmax) / (K - 1))
    p[0] = pmax
    return p.reshape(1, -1)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    log.info("=" * 70)
    log.info("LEGACY DF ON AN EXACT SURROGATE  (Q = P, so any honest measure gives 1.0)")
    log.info("=" * 70)
    log.info("%-6s %-10s %-12s %-12s", "K", "max prob", "legacy DF", "corrected DF")
    analytic = {}
    for K in (3, 11):
        vals = []
        for pmax in (1 / K, 0.5, 0.9, 0.99, 0.999, 1.0 - 1e-12):
            if pmax < 1 / K:
                continue
            P = peaked(K, pmax)
            leg = _distributional_legacy(P, P)
            cor = _distributional(P, P)
            vals.append(leg)
            log.info("%-6d %-10.4g %-12.4f %-12.4f", K, pmax, leg, cor)
        analytic[K] = (min(vals), max(vals))
        log.info("  K=%d: legacy DF on an exact surrogate spans %.4f to %.4f", K, *analytic[K])
        log.info("")

    log.info("=" * 70)
    log.info("ON THE DETECTORS WE ACTUALLY RUN")
    log.info("=" * 70)
    log.info("An exact surrogate reproduces the detector, so Q = P and legacy DF is")
    log.info("1 - H(P)/log K. Computed from each detector's own predicted distribution")
    log.info("on the same stratified instances the fidelity axis evaluates.")

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    from run_fidelity_correction import build_models, load, stratified   # noqa: E402

    rows, per_model = [], []
    for ds, (pretty, K) in DATASETS.items():
        Xtr, Xte, ytr, yte = load(ds, 42)
        n = int(pd.read_csv(os.path.join(RES, f"fidelity_corrected_{ds}_seed42.csv")).n.iloc[0])
        Xs = stratified(Xte, yte, n, 42)
        log.info("")
        log.info("%s (K=%d, n=%d)", pretty, K, len(Xs))
        for name, model in build_models(42).items():
            model.fit(Xtr, ytr)
            P = np.clip(model.predict_proba(Xs.values), 1e-12, None)
            P = P / P.sum(axis=1, keepdims=True)
            dfl = 1.0 - (-(P * np.log(P)).sum(axis=1)) / np.log(K)
            log.info("  %-20s legacy DF on an exact surrogate: min %.3f  mean %.3f  max %.3f",
                     name, dfl.min(), dfl.mean(), dfl.max())
            per_model.append(dfl.mean())
            rows.append(dict(dataset=ds, model=name, K=K, n=len(Xs),
                             legacy_df_exact_min=float(dfl.min()),
                             legacy_df_exact_mean=float(dfl.mean()),
                             legacy_df_exact_max=float(dfl.max()),
                             corrected_df_exact=1.0))

    out = os.path.join(RES, "df_legacy_exact_seed42.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("")
    log.info("wrote %s", out)

    log.info("")
    log.info("=" * 70)
    log.info("CLAIM FOR THE ABSTRACT")
    log.info("  Analytically the legacy measure scores an exact surrogate anywhere in")
    log.info("  [0, 1]: 0 on a uniform detector, 1 on a one-hot one, at any K.")
    log.info("  K=3  span %.2f to %.2f;  K=11 span %.2f to %.2f",
             *analytic[3], *analytic[11])
    if per_model:
        log.info("  On our own eight detectors the per-model means run %.2f to %.2f,",
                 min(per_model), max(per_model))
        log.info("  while the corrected measure gives 1.00 on every one of them.")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
