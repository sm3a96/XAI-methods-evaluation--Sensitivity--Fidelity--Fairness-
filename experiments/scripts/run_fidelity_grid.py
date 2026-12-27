#!/usr/bin/env python
"""Neighbourhood fidelity across the parameter grid: four perturbation scales, three
neighbourhood sizes and three LIME kernel widths."""
import argparse, os, sys, time, warnings

# --- paths (results, tables and figures live under 02_Experiments) ---
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN     = os.path.dirname(_SCRIPTS)
_RESEARCH= os.path.dirname(_GEN)
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Fidelity_corrected import fidelity_holdout
from run_fidelity_correction import build_models, load, explainer_for, stratified, OUT


GRID = ([("Perturbation Scale", f"sigma={s}", dict(sigma=s)) for s in (0.005, 0.01, 0.02, 0.05)] +
        [("Neighbourhood Size", f"n_perturb={n}", dict(n_fit=n, n_eval=n)) for n in (50, 100, 200)] +
        [("Kernel Width", f"kernel={k}sqrt(d)", dict(kernel_mult=k)) for k in (0.5, 1.0, 2.0)])

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
ap.add_argument("--n-instances", type=int, default=150)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

Xtr, Xte, ytr, yte = load(a.dataset, a.seed)
bg = Xtr.sample(n=200, random_state=a.seed); bgm = Xtr.mean().values
Xs = stratified(Xte, yte, a.n_instances, a.seed)
d = Xtr.shape[1]
log = open(os.path.join(OUT, f"progress_grid.{a.dataset}.log"), "a", buffering=1)

rows = []
for name, model in build_models(a.seed).items():
    model.fit(Xtr, ytr)
    acc = float((model.predict(Xte) == np.asarray(yte)).mean())
    expl = explainer_for(name, model, bg)
    for test, param, kw in GRID:
        t0 = time.time()
        kw = dict(kw); km = kw.pop("kernel_mult", 1.0)
        s, l = [], []
        for i in range(len(Xs)):
            r = fidelity_holdout(model, expl, Xs.iloc[i].values, bgm,
                                 kernel_width=km * np.sqrt(d), seed=a.seed + i,
                                 **{**dict(sigma=0.05, n_fit=100, n_eval=100), **kw})
            s.append(r["shap"]); l.append(r["lime"])
        rows.append(dict(dataset=a.dataset, model=name, accuracy=round(acc, 4), test=test,
                         parameter=param, n=len(s),
                         shap_mean=float(np.mean(s)), lime_mean=float(np.mean(l)),
                         lime_advantage=float(np.mean(l) - np.mean(s))))
        m = f"{name:20s} {test:20s} {param:20s} SHAP={np.mean(s):.4f} LIME={np.mean(l):.4f} adv={np.mean(l)-np.mean(s):+.4f} ({time.time()-t0:.0f}s)"
        print(m, flush=True); log.write(m + "\n")

p = os.path.join(OUT, f"fidelity_grid_{a.dataset}_seed{a.seed}.csv")
pd.DataFrame(rows).to_csv(p, index=False)
print("wrote", p, flush=True)
