#!/usr/bin/env python
"""
Sensitivity and explanation robustness for ALL models, saving PER-INSTANCE values.

SHAP and LIME are measured on the same instances, so the comparison is paired and a
Wilcoxon signed-rank test applies.
"""
import argparse, json, os, sys, time, warnings
from joblib import Parallel, delayed
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"   # RF inside 7 workers otherwise thrashes

_SCRIPTS = os.path.dirname(os.path.abspath(__file__)); _GEN = os.path.dirname(_SCRIPTS)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, _SCRIPTS)
from run_fidelity_correction import build_models, load, explainer_for, stratified, OUT
from lime.lime_tabular import LimeTabularExplainer

TARGETS = {"cicids": ["Destination Port", "Flow Duration", "Total Fwd Packets", "PSH Flag Count"],
           "simargl": ["L4_DST_PORT", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "TCP_FLAGS"]}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
ap.add_argument("--n-sens", type=int, default=150)
ap.add_argument("--n-rob", type=int, default=250)
ap.add_argument("--n-perturb", type=int, default=50)
ap.add_argument("--sigma", type=float, default=0.01)
ap.add_argument("--lime-samples", type=int, default=5000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--jobs", type=int, default=7)
a = ap.parse_args()

def cs(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n > 1e-12 else np.nan

Xtr, Xte, ytr, yte = load(a.dataset, a.seed)
cols = list(Xtr.columns); d = len(cols)
Xs = stratified(Xte, yte, a.n_sens, a.seed)
Xr = stratified(Xte, yte, a.n_rob, a.seed) if a.n_rob else None
sens_rows, rob_rows = [], []

for name, model in build_models(a.seed).items():
    t0 = time.time(); model.fit(Xtr, ytr)
    acc = float((model.predict(Xte) == np.asarray(yte)).mean())
    expl = explainer_for(name, model, Xtr.sample(200, random_state=a.seed))
    # LimeTabularExplainer stores the whole training array (~220 MB here), and joblib
    # re-pickles it to every worker for every task, which dominated the runtime.
    # LIME uses this reference only for per-feature statistics and discretiser bins,
    # so a large random subsample is statistically equivalent and far lighter.
    _ref = Xtr.sample(n=min(50000, len(Xtr)), random_state=a.seed).values
    lime = LimeTabularExplainer(_ref, mode="classification", feature_names=cols,
                                discretize_continuous=True,
                                kernel_width=np.sqrt(d) * 0.75, random_state=a.seed)

    K = int(pd.Series(ytr).nunique())

    # The manuscript evaluates ALL class predictions per instance, not only the
    # predicted class. Both explainers return every class from one computation, so
    # this costs no extra model calls: we take the full (d, K) attribution matrix.
    def sv(x, _=None):
        v = np.asarray(expl.shap_values(np.atleast_2d(x)))
        if v.ndim == 3:
            return v[0]                      # (d, K)
        return np.column_stack([-v[0], v[0]])

    def lv(x, _=None):
        e = lime.explain_instance(np.asarray(x).ravel(), model.predict_proba,
                                  labels=list(range(K)), num_features=d,
                                  num_samples=a.lime_samples)
        W = np.zeros((d, K))
        for k in range(K):
            for j, val in e.local_exp.get(k, []):
                W[j, k] = val
        return W

    def _cs_cols(A, B):
        """Mean cosine similarity over the K class columns."""
        return float(np.nanmean([cs(A[:, k], B[:, k]) for k in range(A.shape[1])]))

    def sens_one(i):
        x = Xs.iloc[i].values; c = int(model.predict(np.atleast_2d(x))[0])
        r = np.random.default_rng(a.seed + i); out = {}
        for meth, fn in (("shap", sv), ("lime", lv)):
            G0 = fn(x); dl, sm = [], []
            for _ in range(a.n_perturb):
                Gp = fn(x + r.normal(0, a.sigma, d))
                dl.append(float(np.abs(Gp - G0).mean())); sm.append(_cs_cols(G0, Gp))
            out[meth] = (float(np.mean(dl)), float(np.nanmean(sm)), float(np.std(dl)))
        return i, out

    for i, o in Parallel(n_jobs=a.jobs, batch_size=max(1, len(Xs)//a.jobs))(delayed(sens_one)(i) for i in range(len(Xs))):
        sens_rows.append(dict(dataset=a.dataset, model=name, accuracy=round(acc, 4), instance=i,
                              shap_mad=o["shap"][0], shap_cs=o["shap"][1], shap_sd=o["shap"][2],
                              lime_mad=o["lime"][0], lime_cs=o["lime"][1], lime_sd=o["lime"][2]))
    print(f"{name}: sensitivity {len(Xs)} instances, {time.time()-t0:.0f}s", flush=True)

    t1 = time.time()
    for feat in (TARGETS[a.dataset] if a.n_rob else []):
        col = next((c_ for c_ in cols if c_.strip().lower().replace(" ", "_") ==
                    feat.strip().lower().replace(" ", "_")), None)
        if col is None: continue
        j = cols.index(col); med = float(Xtr[col].median())

        def rob_one(i):
            x = Xr.iloc[i].values.copy(); c = int(model.predict(np.atleast_2d(x))[0])
            xm = x.copy(); xm[j] = med; out = {}
            for meth, fn in (("shap", sv), ("lime", lv)):
                G0 = fn(x); Gm = fn(xm)
                out[meth] = (float(np.abs(Gm - G0).mean()), _cs_cols(G0, Gm))
            return i, out

        for i, o in Parallel(n_jobs=a.jobs, batch_size=max(1, len(Xr)//a.jobs))(delayed(rob_one)(i) for i in range(len(Xr))):
            rob_rows.append(dict(dataset=a.dataset, model=name, feature=feat, instance=i,
                                 shap_mad=o["shap"][0], shap_cs=o["shap"][1],
                                 lime_mad=o["lime"][0], lime_cs=o["lime"][1]))
    print(f"{name}: robustness 4 features, {time.time()-t1:.0f}s", flush=True)

pd.DataFrame(sens_rows).to_csv(os.path.join(OUT, f"sens_perinstance_{a.dataset}_seed{a.seed}" + ("" if a.sigma==0.01 else f"_sig{a.sigma}") + ".csv"), index=False)
pd.DataFrame(rob_rows).to_csv(os.path.join(OUT, f"rob_perinstance_{a.dataset}_seed{a.seed}" + ("" if a.sigma==0.01 else f"_sig{a.sigma}") + ".csv"), index=False)
print("wrote per-instance CSVs", flush=True)
