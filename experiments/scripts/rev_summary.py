"""Five-split summary: means over splits and wins per split. Reads rev_* files only."""
import glob, os, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
M = ["DecisionTree", "LogisticRegression", "RandomForest", "XGBoost"]
def load(part):
    f = [x for ds in ("cicids", "simargl_noid", "simargl") for x in glob.glob(f"{R}/rev_{part}_{ds}_4[2-6]_*.csv")]
    return pd.concat([pd.read_csv(x) for x in f if os.path.basename(x).split("_")[-1][:-4] in M])
def wins(d, a, b, extra=()):
    k = ["ds", "model", *extra]
    s = d.groupby(k + ["seed"])[[a, b]].mean()
    o = s.groupby(k).agg(["mean", "min", "max"]).round(4)
    o["wins_a"] = (s[a] > s[b]).groupby(k).sum(); o["splits"] = s[a].groupby(k).size()
    return o
if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    s = load("sens")
    out = {}
    for kind in s.kind.unique():
        g = s[s.kind == kind]; out[f"sens_{kind}_cs"] = wins(g, "shap_cs", "lime_cs")
        if g.floor_cs.notna().any(): out[f"sens_{kind}_floor"] = wins(g, "floor_cs", "lime_cs")
    r = load("rob"); out["rob_cs"] = wins(r, "shap_cs", "lime_cs", ("feature",))
    f = load("fid")
    for m in ("nf", "tvf"): out[f"fid_{m}"] = wins(f, f"shap_{m}", f"lime_{m}")
    for k, v in out.items(): print("\n==", k); print(v.to_string())
    # the counts the paper states: main setting = CICIDS-2017 and the 27-feature SIMARGL-2022
    main = ("cicids", "simargl"); c = []
    cell = lambda d, a, b, k=("ds", "model"): d[d.ds.isin(main)].groupby(list(k))[[a, b]].mean().pipe(lambda q: (int((q[a] > q[b]).sum()), len(q)))
    c.append(("sensitivity cells where SHAP CS is higher", *cell(s[s.kind == "gauss"], "shap_cs", "lime_cs")))
    c.append(("robustness tests where SHAP CS is higher", *cell(r, "shap_cs", "lime_cs", ("ds", "model", "feature"))))
    c.append(("fidelity cells where LIME NF is higher", *cell(f, "lime_nf", "shap_nf")))
    pd.DataFrame(c, columns=["claim", "count", "of"]).to_csv(f"{R}/rev_claim_counts.csv", index=False)
