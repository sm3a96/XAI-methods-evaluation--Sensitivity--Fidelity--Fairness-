"""SIMARGL-2022, 19 features: test records whose feature values also occur in the training set.
Results on all test instances against the instances left when these records are removed. Writes rev_overlap.csv."""
import numpy as np, pandas as pd
from rev_core import load_split, fitted, MODELS, RES
from rev_summary import load
DS, rows, ov = "simargl_noid", [], {}
key = lambda X: [r.tobytes() for r in np.round(np.ascontiguousarray(X.values, dtype=float), 9) + 0.0]
for sd in range(42, 47):
    A, B, _, yb, names, *_ = load_split(DS, sd); seen = set(key(A)); m = np.array([k in seen for k in key(B)]); ov[sd] = m; y = np.array(yb)
    rows += [("overlap records", sd, "", m.sum(), len(m)), ("overlap malware", sd, "", m[[names[z] == "Malware" for z in y]].sum(), 171)]
    for n in MODELS:
        ok = fitted(DS, sd, n).predict(B.values) == y; rows.append(("accuracy", sd, n, 100 * ok.mean(), 100 * ok[~m].mean()))
for part, a, b in (("sens", "shap_cs", "lime_cs"), ("rob", "shap_cs", "lime_cs"), ("fid", "shap_nf", "lime_nf")):
    d = load(part); d = d[d.ds == DS]; d = d[d.kind == "gauss"] if part == "sens" else d
    keep = np.array([not ov[s][i] for s, i in zip(d.seed, d.instance)]); g = ["model"] + (["feature"] if part == "rob" else [])
    u, w = d.groupby(g)[[a, b]].mean(), d[keep].groupby(g)[[a, b]].mean()
    for i in u.index:
        for c in (a, b): rows.append((f"{part} {c} {'' if part != 'rob' else i[1]}", "", i if part != "rob" else i[0], u.loc[i, c], w.loc[i, c]))
    print(part, "cells with the same order:", ((u[a] > u[b]) == (w[a] > w[b])).sum(), "of", len(u))
r = pd.DataFrame(rows, columns=["what", "seed", "model", "all", "without_overlap"]); r.to_csv(f"{RES}/rev_overlap.csv", index=False)
q = r[r.what == "accuracy"].groupby("model")[["all", "without_overlap"]].mean(); print(q.round(2), (q["all"] - q.without_overlap).max())
