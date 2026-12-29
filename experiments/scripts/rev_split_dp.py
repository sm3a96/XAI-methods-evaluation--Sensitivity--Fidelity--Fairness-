"""Change in the predicted probability under Gaussian noise, separately for the perturbations that
keep the predicted class and those that change it. Rebuilds the perturbations of rev_run.py from their
seeds, stops if the mean over all of them differs from the stored value, and writes rev_split_dp.csv."""
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from rev_core import MODELS, RES, CACHE
from rev_run import light, fitted


def cell(ds, seed, name):
    s = pd.read_csv(os.path.join(RES, f"rev_sens_{ds}_{seed}_{name}.csv")); s = s[s.kind == "gauss"]
    L = light(ds, seed); m = fitted(ds, seed, name)
    if hasattr(m, "n_jobs"): m.set_params(n_jobs=1)
    out = []
    for r in s.itertuples():
        i, n = int(r.instance), int(r.n); x = L["B"][i]
        X = x + np.random.default_rng([seed, i, 0]).normal(0, 0.01, (n, len(x)))
        p0 = m.predict_proba(x[None])[0]; c = int(p0.argmax()); P = m.predict_proba(X)
        d = np.abs(P[:, c] - p0[c]); same = P.argmax(1) == c
        assert c == r.pred and same.sum() == r.n_same and abs(d.mean() - r.dp_pred) < 1e-6, (ds, seed, name, i, d.mean(), r.dp_pred)
        out.append(dict(ds=ds, seed=seed, model=name, instance=i, n=n, n_same=int(same.sum()), dp_all=d.mean(),
                        dp_same=d[same].mean() if same.any() else np.nan, dp_diff=d[~same].mean() if (~same).any() else np.nan))
    return out


if __name__ == "__main__":
    jobs = [(d, s, m) for d in ("cicids", "simargl") for s in range(42, 47) for m in MODELS]
    rows = [r for c in Parallel(n_jobs=8)(delayed(cell)(*j) for j in jobs) for r in c]
    d = pd.DataFrame(rows); d.to_csv(os.path.join(RES, "rev_split_dp.csv"), index=False)
    k = ["ds", "model"]; g = d.groupby([*k, "seed"])[["dp_all", "dp_same", "dp_diff"]].mean().groupby(k).mean()
    print(len(d), "instances, every stored mean reproduced"); print(g.round(4)); print(d.groupby(k)[["dp_same", "dp_diff"]].count())
