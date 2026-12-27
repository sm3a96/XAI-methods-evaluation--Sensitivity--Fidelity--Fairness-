#!/usr/bin/env python
"""Reproducibility floor: agreement between two explanations of the same unperturbed instance.

A stability threshold above the floor of a method cannot be met on average, because part of the
measured instability is the explainer's own sampling."""
import argparse, os, sys, warnings, json

import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "XAI_Methods"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_fidelity_correction import build_models, load, explainer_for, stratified, OUT
from lime.lime_tabular import LimeTabularExplainer


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
ap.add_argument("--n-instances", type=int, default=120)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lime-samples", type=int, default=5000)
a = ap.parse_args()

def cs(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n > 1e-12 else np.nan

Xtr, Xte, ytr, yte = load(a.dataset, a.seed)
bg = Xtr.sample(n=200, random_state=a.seed)
Xs = stratified(Xte, yte, a.n_instances, a.seed)
d = Xtr.shape[1]
rows = []
for name, model in build_models(a.seed).items():
    model.fit(Xtr, ytr)
    expl = explainer_for(name, model, bg)
    lime = LimeTabularExplainer(Xtr.values, mode="classification",
                                feature_names=list(Xtr.columns),
                                discretize_continuous=False, random_state=None)
    K = len(np.unique(ytr))
    s_cs, l_cs = [], []
    for i in range(len(Xs)):
        x = Xs.iloc[i].values.reshape(1, -1)
        c = int(model.predict(x)[0])
        # SHAP twice on the identical input
        A = np.asarray(expl.shap_values(x)); B = np.asarray(expl.shap_values(x))
        gA = A[0, :, c] if A.ndim == 3 else A[0]
        gB = B[0, :, c] if B.ndim == 3 else B[0]
        s_cs.append(cs(gA, gB))
        # LIME twice on the identical input
        def lv():
            e = lime.explain_instance(x.ravel(), model.predict_proba,
                                      labels=(c,), num_features=d,
                                      num_samples=a.lime_samples)
            w = np.zeros(d)
            for j, val in e.local_exp[c]:
                w[j] = val
            return w
        l_cs.append(cs(lv(), lv()))
    rows.append(dict(dataset=a.dataset, model=name, n=len(s_cs),
                     shap_selfcs_mean=float(np.nanmean(s_cs)),
                     shap_selfcs_p05=float(np.nanpercentile(s_cs, 5)),
                     lime_selfcs_mean=float(np.nanmean(l_cs)),
                     lime_selfcs_p05=float(np.nanpercentile(l_cs, 5))))
    print(json.dumps(rows[-1]), flush=True)

p = os.path.join(OUT, f"threshold_calibration_{a.dataset}_seed{a.seed}.csv")
pd.DataFrame(rows).to_csv(p, index=False)
print("wrote", p, flush=True)
