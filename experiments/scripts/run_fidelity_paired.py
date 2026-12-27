#!/usr/bin/env python
"""Per-instance fidelity, saved as paired arrays for the statistical tests."""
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


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
ap.add_argument("--n-instances", type=int, default=1000)
ap.add_argument("--sigma", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

Xtr, Xte, ytr, yte = load(a.dataset, a.seed)
bg = Xtr.sample(n=200, random_state=a.seed); bgm = Xtr.mean().values
Xs = stratified(Xte, yte, a.n_instances, a.seed)
rows = []
for name, model in build_models(a.seed).items():
    t0 = time.time(); model.fit(Xtr, ytr)
    expl = explainer_for(name, model, bg)
    for i in range(len(Xs)):
        r = fidelity_holdout(model, expl, Xs.iloc[i].values, bgm,
                             sigma=a.sigma, n_fit=100, n_eval=100, seed=a.seed + i)
        rows.append(dict(dataset=a.dataset, model=name, instance=i,
                         shap=r["shap"], lime=r["lime"],
                         shap_df=r["shap_df"], lime_df=r["lime_df"]))
    print(f"{name}: {len(Xs)} instances in {time.time()-t0:.0f}s", flush=True)

p = os.path.join(OUT, f"fidelity_paired_{a.dataset}_seed{a.seed}.csv")
pd.DataFrame(rows).to_csv(p, index=False)
print("wrote", p, flush=True)
