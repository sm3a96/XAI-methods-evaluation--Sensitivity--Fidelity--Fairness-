"""Neighbourhood fidelity of the average detector output over LIME's fitting points.

The fidelity test fits LIME to 100 points around the input and scores it on 100 others. This script
scores the plain mean of the detector output over the same 100 fitting points on the same held-out
points, over five data splits. Writes results/rev_average.csv.
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

from rev_run import MODELS, RES, pick, repair, state


def cell(ds, seed, name, sigma=0.05, n=100):
    st = state(ds, seed, name)
    idx = pick(st["yb"], 1000, seed)
    pts = []
    for pos, i in enumerate(idx):
        x = st["B"][int(i)][None]
        rng = np.random.default_rng(seed + pos)
        pts += [x + rng.normal(0, sigma, (n, x.shape[1])), x + rng.normal(0, sigma, (n, x.shape[1]))]
    P = st["proba"](np.vstack(pts)).reshape(len(idx), 2, n, -1)
    lime, mean = [], []
    for pos, i in enumerate(idx):
        x, Xf, Xe = st["B"][int(i)][None], pts[2 * pos], pts[2 * pos + 1]
        Pf, Pe = P[pos]
        w = np.exp(-(np.linalg.norm(Xf - x, axis=1) ** 2) / x.shape[1])
        L = repair(Ridge(alpha=1.0).fit(Xf, Pf, sample_weight=w).predict(Xe))
        lime.append(1 - np.abs(Pe - L).mean())
        mean.append(1 - np.abs(Pe - Pf.mean(0)).mean())
    return dict(ds=ds, seed=seed, model=name, n=len(idx), lime_nf=np.mean(lime), average_nf=np.mean(mean))


if __name__ == "__main__":
    jobs = [(d, s, m) for d in ("cicids", "simargl") for m in MODELS for s in range(42, 47)]
    df = pd.DataFrame(Parallel(n_jobs=10)(delayed(cell)(*j) for j in jobs))
    df.to_csv(os.path.join(RES, "rev_average.csv"), index=False)
    print((df.assign(gap=df.lime_nf - df.average_nf).groupby(["ds", "model"]).gap.mean()).round(4).to_string())
