"""Table of the additional checks: five data splits, realistic noise, and perturbations that keep the predicted class.
CICIDS-2017 and the 27-feature SIMARGL-2022. Reads the rev_* files; writes rev_checks.csv, rev_checks_counts.csv and the table rows (tables/rows_checks.tex)."""
import numpy as np, pandas as pd
from rev_summary import load, R
DS = {"cicids": "CICIDS-2017", "simargl": "SIMARGL-2022"}
M = {"DecisionTree": "DT", "LogisticRegression": "LR", "RandomForest": "RF", "XGBoost": "XGB"}

def means(d, a, b, k=("ds", "model")):
    return d.groupby([*k, "seed"])[[a, b]].mean()

s = load("sens"); s = s[s.ds.isin(DS)].copy(); s["kept"] = 100 * s.n_same / s.n
g = s[s.kind == "gauss"]; rows, cnt = [], []
for (ds, m), h in g.groupby(["ds", "model"]):
    q = h.groupby("seed")[["shap_cs", "lime_cs", "floor_cs", "kept", "shap_cs_same", "lime_cs_same"]].mean()
    r = {"ds": ds, "model": m, "splits": len(q), "shap_sd": q.shap_cs.std(ddof=1), "lime_sd": q.lime_cs.std(ddof=1), **q.mean().to_dict()}
    for kd in ("real1", "real05"):
        w = s[(s.kind == kd) & (s.ds == ds) & (s.model == m)].groupby("seed")[["shap_cs", "lime_cs", "kept"]].mean().mean()
        r.update({f"{kd}_shap": w.shap_cs, f"{kd}_lime": w.lime_cs, f"{kd}_kept": w.kept})
    rows.append(r)
t = pd.DataFrame(rows); t.to_csv(f"{R}/rev_checks.csv", index=False)

def count(name, d, a, b, k=("ds", "model")):
    q = means(d, a, b, k); hi = q[a] > q[b]; mm = q.groupby(list(k)).mean()
    cnt.append(dict(claim=name, split_cells=int(hi.sum()), of=len(hi), all_splits=int(hi.groupby(list(k)).all().sum()), on_average=int((mm[a] > mm[b]).sum()), cells=len(mm)))
count("Gaussian noise: SHAP CS higher", g, "shap_cs", "lime_cs")
count("same class: SHAP CS higher", g, "shap_cs_same", "lime_cs_same")
for kd in ("real1", "real05"): count(f"{kd}: SHAP CS higher", s[s.kind == kd], "shap_cs", "lime_cs")
f = load("fid"); f = f[f.ds.isin(DS)]; nl = f.model != "LogisticRegression"
count("fidelity, nonlinear: LIME NF higher", f[nl], "lime_nf", "shap_nf"); count("fidelity, linear: SHAP NF higher", f[~nl], "shap_nf", "lime_nf")
r = load("rob"); r = r[r.ds.isin(DS)]; count("robustness: SHAP CS higher", r, "shap_cs", "lime_cs", ("ds", "model", "feature"))
c = pd.DataFrame(cnt); c.to_csv(f"{R}/rev_checks_counts.csv", index=False)

if __name__ == "__main__":
    out = []
    b = lambda x, y: (f"\\textbf{{{x:.3f}}}" if x > y else f"{x:.3f}")
    for ds in DS:
        out.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\")
        for _, x in t[t.ds == ds].iterrows():
            out.append(f"{M[x.model]} & {b(x.shap_cs, x.lime_cs)} $\\pm$ {x.shap_sd:.3f} & {b(x.lime_cs, x.shap_cs)} $\\pm$ {x.lime_sd:.3f} & {x.floor_cs:.3f} & {b(x.real05_shap, x.real05_lime)} & {b(x.real05_lime, x.real05_shap)} & {x.kept:.1f} & {b(x.shap_cs_same, x.lime_cs_same)} & {b(x.lime_cs_same, x.shap_cs_same)} \\\\")
        if ds == "cicids": out.append("\\midrule")
    open(f"{R}/../tables/rows_checks.tex", "w").write("\n".join(out) + "\n")
