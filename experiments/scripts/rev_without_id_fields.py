"""
Which SIMARGL-2022 fields identify the class by themselves?

Malware was captured on a separate network on other days, so addresses, flow counters and
clocks can name the class without describing the traffic. For each field: accuracy of a
depth-8 tree on that field alone, and detector accuracy with and without the group.
"""
import numpy as np, pandas as pd, os
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from rev_core import load_split, fitted, MODELS, SIM_ID, RES, TARGETS

one, det, perm = [], [], []
for s in (42, 43, 44, 45, 46):
    for ds in ("simargl", "simargl_noid"):
        A, B, ya, yb, names, *_ = load_split(ds, s)
        if ds == "simargl":
            for c in A.columns:
                t = DecisionTreeClassifier(random_state=s, max_depth=8).fit(A[[c]], ya)
                one.append(dict(seed=s, feature=c, group="identifier/time/label" if c in SIM_ID else "traffic",
                                acc=(t.predict(B[[c]]) == yb).mean(),
                                malware_recall=(t.predict(B[[c]])[yb == names.index("Malware")] == names.index("Malware")).mean()))
        for m in MODELS:
            M = fitted(ds, s, m, A.values, ya)
            det.append(dict(dataset=ds, seed=s, model=m, d=A.shape[1], n_test=len(B), acc=(M.predict(B.values) == yb).mean()))
            pi = permutation_importance(M, B.values, yb, n_repeats=5, random_state=s, n_jobs=1, scoring="accuracy").importances_mean
            o = np.argsort(-pi)
            for r, j in enumerate(o):
                if r < 3 or A.columns[j] in TARGETS["simargl"]:
                    perm.append(dict(dataset=ds, seed=s, model=m, rank=r + 1, feature=A.columns[j], drop=pi[j]))
one, det, perm = map(pd.DataFrame, (one, det, perm))
one.to_csv(os.path.join(RES, "rev_simargl_single_field.csv"), index=False)
det.to_csv(os.path.join(RES, "rev_simargl_accuracy_with_without_ids.csv"), index=False)
perm.to_csv(os.path.join(RES, "rev_simargl_permutation.csv"), index=False)
print(one.groupby(["group", "feature"])[["acc", "malware_recall"]].mean().sort_values("acc", ascending=False).round(3).to_string())
print(det.groupby(["dataset", "model"]).acc.agg(["mean", "min", "max"]).round(4).to_string())
print(perm[perm["rank"] <= 3].groupby(["dataset", "model", "feature"])["drop"].agg(["size", "mean"]).round(4).to_string())
print(perm[perm.feature.isin(TARGETS["simargl"])].groupby(["dataset", "feature", "model"])["drop"].mean().unstack().round(4).to_string())
