#!/usr/bin/env python
"""Sensitivity and explanation robustness for XGBoost at the default learning rate."""
import argparse, json, os, sys, time, warnings

# --- paths (results, tables and figures live under 02_Experiments) ---
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN     = os.path.dirname(_SCRIPTS)
_RESEARCH= os.path.dirname(_GEN)
from joblib import Parallel, delayed
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_fidelity_correction import build_models, load, explainer_for, stratified, OUT
from lime.lime_tabular import LimeTabularExplainer


TARGETS = {"cicids": ["Destination Port", "Flow Duration", "Total Fwd Packets", "PSH Flag Count"],
           "simargl": ["L4_DST_PORT", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "TCP_FLAGS"]}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
ap.add_argument("--n-sens", type=int, default=100)
ap.add_argument("--n-rob", type=int, default=200)
ap.add_argument("--n-perturb", type=int, default=50)
ap.add_argument("--sigma", type=float, default=0.01)
ap.add_argument("--lime-samples", type=int, default=5000)   # matches XAI_Methods/LIME.py
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--jobs", type=int, default=9)
a = ap.parse_args()

def cs(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n > 1e-12 else np.nan

Xtr, Xte, ytr, yte = load(a.dataset, a.seed)
d = Xtr.shape[1]; cols = list(Xtr.columns)
model = build_models(a.seed)["XGBoost"]; model.fit(Xtr, ytr)
acc = float((model.predict(Xte) == np.asarray(yte)).mean())
print(f"[{a.dataset}] XGB accuracy = {acc:.4f}", flush=True)
expl = explainer_for("XGBoost", model, Xtr.sample(200, random_state=a.seed))
# Match XAI_Methods/LIME.py exactly, or these numbers are not comparable to the
# main run: 5000 samples, discretisation ON, kernel width 0.75*sqrt(d).
# (The manuscript states sqrt(d); the code uses 0.75*sqrt(d). The code is what ran.)
lime = LimeTabularExplainer(Xtr.values, mode="classification", feature_names=cols,
                            discretize_continuous=True,
                            kernel_width=np.sqrt(len(cols)) * 0.75,
                            random_state=a.seed)
rng = np.random.default_rng(a.seed)

def shap_vec(x, c):
    v = np.asarray(expl.shap_values(np.atleast_2d(x)))
    return v[0, :, c] if v.ndim == 3 else v[0]

def lime_vec(x, c):
    e = lime.explain_instance(np.asarray(x).ravel(), model.predict_proba, labels=(c,),
                              num_features=d, num_samples=a.lime_samples)
    w = np.zeros(d)
    for j, val in e.local_exp[c]:
        w[j] = val
    return w

# ---------------- sensitivity ----------------
Xs = stratified(Xte, yte, a.n_sens, a.seed)
rows = []
t0 = time.time()
def _sens_one(i, meth):
    x = Xs.iloc[i].values; c = int(model.predict(np.atleast_2d(x))[0])
    fn = shap_vec if meth == "SHAP" else lime_vec
    r = np.random.default_rng(a.seed + i)
    g0 = fn(x, c)
    deltas, sims = [], []
    for _ in range(a.n_perturb):
        gp = fn(x + r.normal(0, a.sigma, d), c)
        deltas.append(np.abs(gp - g0).mean()); sims.append(cs(g0, gp))
    return float(np.mean(deltas)), float(np.nanmean(sims)), float(np.std(deltas))

for meth in ("SHAP", "LIME"):
    _t = time.time()
    out = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(_sens_one)(i, meth) for i in range(len(Xs)))
    mads = [o[0] for o in out]; css = [o[1] for o in out]; sds = [o[2] for o in out]
    rows.append(dict(dataset=a.dataset, model="XGBoost", method=meth, accuracy=round(acc, 4),
                     n=len(Xs), sigma=a.sigma, n_perturb=a.n_perturb,
                     mad_mean=float(np.mean(mads)), mad_sd=float(np.std(mads)),
                     cs_mean=float(np.nanmean(css)), cs_sd=float(np.nanstd(css)),
                     sd_mean=float(np.mean(sds)), sd_sd=float(np.std(sds)),
                     stable_pct=float(100*np.mean(np.array(css) > 0.95))))
    print(json.dumps(rows[-1]) + f"  [{time.time()-_t:.0f}s]", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, f"sensitivity_xgb_{a.dataset}_seed{a.seed}.csv"), index=False)
print(f"sensitivity done in {time.time()-t0:.0f}s", flush=True)

# ---------------- explanation robustness ----------------
Xr = stratified(Xte, yte, a.n_rob, a.seed) if a.n_rob else None
rows = []
for feat in (TARGETS[a.dataset] if Xr is not None else []):
    col = next((c for c in cols if c.strip().lower().replace(" ", "_") ==
                feat.strip().lower().replace(" ", "_")), None)
    if col is None:
        print(f"  ! {feat} not found", flush=True); continue
    j = cols.index(col); med = float(Xtr[col].median())
    def _rob_one(i, meth, j, med):
        x = Xr.iloc[i].values.copy(); c = int(model.predict(np.atleast_2d(x))[0])
        fn = shap_vec if meth == "SHAP" else lime_vec
        g0 = fn(x, c); xm = x.copy(); xm[j] = med
        gm = fn(xm, c)
        return float(np.abs(gm - g0).mean()), cs(g0, gm)

    for meth in ("SHAP", "LIME"):
        out = Parallel(n_jobs=a.jobs, backend="loky")(
            delayed(_rob_one)(i, meth, j, med) for i in range(len(Xr)))
        mads = [o[0] for o in out]; css = [o[1] for o in out]
        rows.append(dict(dataset=a.dataset, model="XGBoost", feature=feat, method=meth,
                         n=len(Xr), mad_mean=float(np.mean(mads)), mad_sd=float(np.std(mads)),
                         cs_mean=float(np.nanmean(css)), cs_sd=float(np.nanstd(css))))
        print(json.dumps(rows[-1]), flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, f"robustness_xgb_{a.dataset}_seed{a.seed}.csv"), index=False)
print("robustness done", flush=True)
