"""Tables and text values for the added checks on CICIDS-2017 and the 27-feature SIMARGL-2022.
Reads the rev_* files and the seed-42 per-instance files; writes rev_r2_values.csv and the LaTeX rows in tables/rows_*.tex."""
import glob, sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from rev_summary import load, R, M
SH = dict(zip(M, ("DT", "LR", "RF", "XGB"))); DS = {"cicids": "CICIDS-2017", "simargl": "SIMARGL-2022"}
V, T = [], {}
def add(part, ds, m, metric, x): V.append((part, ds, SH.get(m, m), metric, float(x)))
def two(a, b, k=3, low=False):
    f = lambda x: f"{x:.{k}f}"; w = (a < b) if low else (a > b)
    if f(a) == f(b): return f"{f(a)} & {f(b)}"
    return f"\\textbf{{{f(a)}}} & {f(b)}" if w else f"{f(a)} & \\textbf{{{f(b)}}}"
def cells(d, cols, extra=()):                      # mean of the split means
    k = ["ds", "model", *extra]; return d.groupby([*k, "seed"])[cols].mean().groupby(k).mean()

# 1. sources of the change under Gaussian noise
s = load("sens"); s = s[s.ds.isin(DS) & (s.kind == "gauss")].copy(); s["above"] = 100 * (s.floor_cs > 0.9)
c = ["dp_pred", "shap_cs", "lime_cs", "shap_cs_diff", "lime_cs_diff", "crn_cs", "above", "shap_cs_pred", "lime_cs_pred", "shap_rho_pred", "lime_rho_pred", "shap_top5_pred", "lime_top5_pred", "floor_cs"]
g = cells(s, c); T["sources"] = []
dp = cells(pd.read_csv(f"{R}/rev_split_dp.csv"), ["dp_same", "dp_diff"])      # from rev_split_dp.py
for ds in DS:
    T["sources"].append(f"\\multicolumn{{14}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\")
    for m in M:
        x = g.loc[(ds, m)]
        n = s[(s.ds == ds) & (s.model == m)].shap_cs_diff.notna().sum(); df = two(x.shap_cs_diff, x.lime_cs_diff) if n >= 10 else "-- & --"      # a mean over fewer than ten instances is not shown
        chg = f"{dp.dp_diff[(ds, m)]:.3f}" if n >= 10 else "--"
        for q in ("dp_same", "dp_diff"): add("sources", ds, m, q, dp.loc[(ds, m), q])
        T["sources"].append(f"{SH[m]} & {x.dp_pred:.3f} & {dp.dp_same[(ds, m)]:.3f} & {chg} & {df} & {x.crn_cs:.3f} & {x.above:.1f} & {two(x.shap_cs_pred, x.lime_cs_pred)} & {two(x.shap_rho_pred, x.lime_rho_pred)} & {two(x.shap_top5_pred, x.lime_top5_pred)} \\\\")
        for q in c: add("sources", ds, m, q, x[q])
        add("sources", ds, m, "instances with a class change", n)
add("sources", "", "", "largest rise fixed seed", (g.crn_cs - g.lime_cs).max()); add("sources", "", "", "largest CS fixed seed", g.crn_cs.max())
sp = s.groupby(["ds", "model", "seed"])[c].mean()
for q in ("cs_pred", "rho_pred", "top5_pred"):
    add("sources", "", "", f"cells SHAP ahead {q}", (g[f"shap_{q}"] > g[f"lime_{q}"]).sum()); add("sources", "", "", f"split-cells of 40 SHAP ahead {q}", (sp[f"shap_{q}"] > sp[f"lime_{q}"]).sum())
add("sources", "", "", "cells SHAP ahead of LIME with fixed seed", (g.shap_cs > g.crn_cs).sum())

z = load("sens"); z = z[z.ds.isin(DS) & (z.kind == "real05")]; z = cells(z, ["shap_cs_pred", "lime_cs_pred"])
for (d, m), x in z.iterrows(): add("sources", d, m, "realistic noise shap_cs_pred", x.shap_cs_pred); add("sources", d, m, "realistic noise lime_cs_pred", x.lime_cs_pred)
add("sources", "", "", "cells SHAP ahead cs_pred realistic noise", (z.shap_cs_pred > z.lime_cs_pred).sum())

# 2. LIME variants (three splits)
f = [p for ds in DS for p in glob.glob(f"{R}/rev_lime_{ds}_4[2-4]_*.csv")]; L = pd.concat(map(pd.read_csv, f)); assert len(f) == 24, len(f)
X = pd.concat([pd.read_csv(f"{R}/rev_cross.csv").query("ds == 'cicids'"), pd.read_csv(f"{R}/rev_cross_simargl27.csv")])
l = L.groupby(["ds", "model", "variant"])[["floor", "noise"]].mean(); o = X.groupby(["ds", "model", "variant"]).cross.mean()
add("lime", "", "", "noise values missing", L.noise.isna().sum())
for i, z in L[L.noise.isna()].groupby(["ds", "seed", "model", "variant"]).size().items(): add("lime", i[0], i[2], f"missing {i[1]} {i[3]}", z)
order = [(d, m) for d in DS for m in M]; row = lambda v: " & ".join(f"{v(k):.3f}" for k in order); T["lime"] = []
for v, lab in (("SHAP", "SHAP"), ("default", "LIME, default"), ("samples_25000", "LIME, 25,000 samples"), ("mean_of_10", "LIME, mean of ten runs"), ("no_discretisation", "LIME, no discretisation")):
    if v != "SHAP": T["lime"].append(f"{lab} & Floor & {row(lambda k: l.loc[(*k, v), 'floor'])} \\\\")
    T["lime"].append(f"{lab if v == 'SHAP' else ''} & Noise & {row(lambda k: l.loc[(*k, v), 'noise'])} \\\\")
    if v in ("SHAP", "default", "no_discretisation"): T["lime"].append(f" & Other & {row(lambda k: o.loc[(*k, v)])} \\\\")
    for k in order:
        add("lime", *k, f"{v} floor", l.loc[(*k, v), "floor"]); add("lime", *k, f"{v} noise", l.loc[(*k, v), "noise"])
        if v in ("SHAP", "default", "no_discretisation"): add("lime", *k, f"{v} other", o.loc[(*k, v)])
n = l.noise.unstack("variant")
for v in ("samples_25000", "mean_of_10"): add("lime", "", "", f"largest rise {v}", (n[v] - n.default).max()); add("lime", "", "", f"cells below SHAP {v}", (n[v] < n.SHAP).sum())
add("lime", "", "", "cells no_discretisation above SHAP", (n.no_discretisation > n.SHAP).sum())

# 3. the detector under the median replacement
r = load("rob"); r = r[r.ds.isin(DS)].copy(); r["flip"] = 100 * r.flip.astype(float); r["changed"] = r.changed.astype(bool); r["dp"] = 100 * r.dp_pred
g = cells(r, ["dp", "flip"], ("feature",)); u = r[r.changed].groupby(["ds", "model", "feature"])[["dp", "flip", "shap_cs", "lime_cs"]].mean(); T["replace"] = []
ch = 100 * r.groupby(["ds", "feature"]).changed.mean()
from rev_core import TARGETS
for ds in DS:
    T["replace"].append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\")
    for ft in TARGETS[ds]:
        T["replace"].append(ft.replace("_", "\\_") + f" & {ch[(ds, ft)]:.1f} & " + " & ".join(f"{g.loc[(ds, m, ft), 'dp']:.1f} & {g.loc[(ds, m, ft), 'flip']:.1f}" for m in M) + " \\\\")
        add("replace", ds, "", f"{ft} changed flows share", ch[(ds, ft)])
        for m in M:
            for q in ("dp", "flip"): add("replace", ds, m, f"{ft} {q}", g.loc[(ds, m, ft), q]); add("replace", ds, m, f"{ft} changed flows {q}", u.loc[(ds, m, ft), q])
for ds in DS: add("replace", ds, "", "largest dp", g.loc[ds].dp.max()); add("replace", ds, "", "largest flip", g.loc[ds].flip.max()); add("replace", ds, "", "largest flip changed flows", u.loc[ds].flip.max()); add("replace", ds, "", "largest dp changed flows", u.loc[ds].dp.max())
add("replace", "", "", "pairs SHAP ahead changed flows", (u.shap_cs > u.lime_cs).sum())
q = r.groupby(["ds", "model", "feature"])[["shap_cs", "lime_cs", "crn_cs"]].mean(); add("replace", "", "", "pairs SHAP ahead fixed seed", (q.shap_cs > q.crn_cs).sum()); add("replace", "", "", "pairs SHAP ahead", (q.shap_cs > q.lime_cs).sum())
p = pd.read_csv(f"{R}/rev_simargl_permutation.csv"); p = 100 * p[p.feature.isin(TARGETS["simargl"])].groupby(["dataset", "model", "feature"])["drop"].mean()
for i, x in p.items(): add("permutation", i[0], i[1], i[2], x)

# 4. fidelity over five splits
f = load("fid"); f19 = f[f.ds == "simargl_noid"]; f = f[f.ds.isin(DS)].copy(); lg = np.log(f.K)
f["trunc_s"] = 100.0 * (f.shap_kl > lg); f["trunc_l"] = 100.0 * (f.lime_kl > lg)
c = [a + b for a in ("shap", "lime", "const") for b in ("_nf", "_tvf", "_kl", "_kl_eps3")] + ["trunc_s", "trunc_l", "shap_neg", "lime_neg", "shap_tvf_raw", "lime_tvf_raw", "shap_sub_nf", "shap_sub_tvf", "shap_t0.01_tvf", "shap_t0.1_tvf", "shap_t0.5_tvf", "near_zero", "shap_sumoff", "lime_sumoff"]
g = cells(f, c); sp = f.groupby(["ds", "model", "seed"])[c].mean(); T["fid"] = []
for ds in DS:
    T["fid"].append(f"\\multicolumn{{13}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\")
    for m in M:
        x = g.loc[(ds, m)]
        T["fid"].append(f"{SH[m]} & {two(x.shap_nf, x.lime_nf)} & {x.const_nf:.3f} & {two(x.shap_tvf, x.lime_tvf)} & {x.const_tvf:.3f} & {two(x.shap_kl, x.lime_kl, low=True)} & {x.trunc_s:.1f} & {x.trunc_l:.1f} & {100*x.shap_neg:.1f} & {100*x.lime_neg:.1f} \\\\")
        for q in c: add("fid", ds, m, q, x[q])
for a in ("nf", "tvf", "kl", "kl_eps3"):
    w = (g[f"shap_{a}"] < g[f"lime_{a}"]) if a[0] != "k" else (g[f"shap_{a}"] > g[f"lime_{a}"]); z = (sp[f"shap_{a}"] < sp[f"lime_{a}"]) if a[0] != "k" else (sp[f"shap_{a}"] > sp[f"lime_{a}"])
    add("fid", "", "", f"cells LIME ahead {a}", w.sum()); add("fid", "", "", f"split-cells of 40 LIME ahead {a}", z.sum())
w = g.shap_tvf_raw < g.lime_tvf_raw; add("fid", "", "", "cells LIME ahead tvf raw", w.sum())
for t in ("0.01", "0.1", "0.5"): add("fid", "", "", f"largest TVF change tolerance {t}", (g[f"shap_t{t}_tvf"] - g.shap_tvf).abs().max()); add("fid", "", "", f"cells LIME ahead tolerance {t}", (g[f"shap_t{t}_tvf"] < g.lime_tvf).sum())
add("fid", "", "", "largest TVF change LIME repair", (g.lime_tvf_raw - g.lime_tvf).abs().max())
K = pd.read_csv(f"{R}/rev_validity_known_models.csv"); K = K[K.tol == 1e-6].groupby("model").median(numeric_only=True)
for m, y in K.iterrows(): add("known", "", "", f"{m} ratio", y.local_err_shap); add("known", "", "", f"{m} gradient", y.local_err_gradient); add("known", "", "", f"{m} constant", y.local_err_constant)

# 5. counts, recall and CS per class
from rev_core import load_split, fitted
from sklearn.metrics import recall_score, accuracy_score
rc, ac = [], []
for ds in ("cicids", "simargl"):
    for sd in range(42, 47):
        A, B, ya, yb, names, *_ = load_split(ds, sd)
        for m in M:
            y = fitted(ds, sd, m).predict(B.values); ac.append((ds, m, sd, 100 * accuracy_score(yb, y)))
            rc += [(ds, m, sd, k, 100 * v) for k, v in enumerate(recall_score(yb, y, average=None, labels=range(len(names)), zero_division=0))]
    N = pd.Series(names); add("class", ds, "", "test records", len(yb)); T[f"names_{ds}"] = names; T[f"test_{ds}"] = np.bincount(yb).tolist()
rc = pd.DataFrame(rc, columns=["ds", "model", "seed", "y", "recall"]).groupby(["ds", "y", "model"]).recall.mean()
for i, x in pd.DataFrame(ac, columns=["ds", "model", "seed", "acc"]).groupby(["ds", "model"]).acc.mean().items(): add("class", *i, "accuracy five splits", x)
k = load("cls"); k = k[k.ds.isin(DS)]; cl = k.groupby(["ds", "y", "model"])[["shap_cs", "lime_cs", "shap_cs_pred", "lime_cs_pred"]].mean()
rel = pd.read_csv(f"{R}/rev_release_counts.csv", encoding="utf-8", encoding_errors="replace"); fl = pd.concat([pd.read_csv(f"{R}/rev_sample_flow_{d}.csv", encoding_errors="replace") for d in DS])
cnt = lambda d, ds, st: d[(d.dataset == ds) & (d.step == st)].set_index("label").n
T["class"] = []
for ds in DS:
    T["class"].append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\"); raw = cnt(fl, ds, "raw") if ds == "cicids" else cnt(rel, ds, "release"); cle = cnt(fl, ds, "cleaned_deduplicated"); us, te = cnt(rel, ds, "used"), cnt(rel, ds, "test"); names = T[f"names_{ds}"]
    for lab in raw.sort_values(ascending=False).index:
        if lab in ("TOTAL", "FILES"): continue
        nm = "Benign" if lab == "BENIGN" else lab.replace(" \ufffd ", " ").replace("Sql Injection", "SQL Injection")
        i = [j for j, z in enumerate(names) if z == lab or (z[:10] == "Web Attack" and lab[:10] == "Web Attack" and z.split()[-1] == lab.split()[-1])]
        a = f"{nm} & {raw[lab]:,} & " + (f"{cle[lab]:,}" if lab in cle.index else "--")
        if i and lab in us.index:
            x = cl.loc[(ds, i[0])].mean(); rr = rc.loc[(ds, i[0])]
            T["class"].append(f"{a} & {us[lab]:,} & {te[lab]:,} & {rr.min():.1f} & {two(x.shap_cs, x.lime_cs)} & {two(x.shap_cs_pred, x.lime_cs_pred)} \\\\")
            for m in M: add("class", ds, m, f"recall {nm}", rr[m])
            add("class", ds, "", f"lowest recall {nm}", rr.min())
            for q in x.index: add("class", ds, "", f"{nm} {q}", x[q])
        else: T["class"].append(a + " & -- & -- & -- & -- & -- & -- & -- \\\\")
    q = cl.loc[ds]; add("class", ds, "", "class-detector pairs", len(q)); add("class", ds, "", "pairs SHAP ahead", (q.shap_cs > q.lime_cs).sum()); add("class", ds, "", "pairs SHAP ahead predicted", (q.shap_cs_pred > q.lime_cs_pred).sum())

# 6. paired tests at seed 42: sign test, exact McNemar, medians
TIE = 0.0      # as in the tables: only an exactly equal score is a tie
def sign(d): d = d[np.isfinite(d)]; w, q = int((d > TIE).sum()), int((d < -TIE).sum()); return w, q, len(d) - w - q, binomtest(w, w + q).pvalue if w + q else 1.0
for ds in DS:
    a = pd.read_csv(f"{R}/sens_perinstance_{ds}_seed42.csv"); b = pd.read_csv(f"{R}/rob_perinstance_{ds}_seed42.csv"); c_ = pd.read_csv(f"{R}/fidelity_paired_{ds}_seed42.csv")
    for m in M:
        x = a[a.model == m]; w, q, t, p = sign((x.shap_cs - x.lime_cs).values); add("sign", ds, m, "sens wins", w); add("sign", ds, m, "sens losses", q); add("sign", ds, m, "sens p", p); add("sign", ds, m, "sens median diff", (x.shap_cs - x.lime_cs).median())
        for th in (0.88, 0.90, 0.92):
            h, k_ = x.shap_cs > th, x.lime_cs > th; e, z = int((h & ~k_).sum()), int((~h & k_).sum()); pv = binomtest(e, e + z).pvalue if e + z else 1.0
            add("mcnemar", ds, m, f"SHAP only {th}", e); add("mcnemar", ds, m, f"LIME only {th}", z); add("mcnemar", ds, m, f"p {th}", pv)
        for ft, y in b[b.model == m].groupby("feature"): w, q, t, p = sign((y.shap_cs - y.lime_cs).values); add("sign", ds, m, f"rob {ft} wins", w); add("sign", ds, m, f"rob {ft} losses", q); add("sign", ds, m, f"rob {ft} p", p)
        y = c_[c_.model == m]
        for n_, i, j in (("NF", "lime", "shap"), ("DF", "lime_df", "shap_df")): d = (y[i] - y[j]).values; w, q, t, p = sign(d); add("sign", ds, m, f"{n_} LIME wins", w); add("sign", ds, m, f"{n_} SHAP wins", q); add("sign", ds, m, f"{n_} ties", t); add("sign", ds, m, f"{n_} p", p); add("sign", ds, m, f"{n_} median LIME-SHAP", np.nanmedian(d)); add("sign", ds, m, f"{n_} mean LIME-SHAP", np.nanmean(d))

q = pd.DataFrame(V, columns=["part", "ds", "model", "metric", "value"]).query("part == 'sign'")
for lab, k in (("sens", "sens p"), ("rob", "rob .* p"), ("NF", "NF p"), ("DF", "DF p")): add("sign", "", "", f"largest p {lab}", q[q.metric.str.fullmatch(k)].value.max())
add("sign", "", "", "rob pairs SHAP ahead", sum(q[(q.ds == e.ds) & (q.model == e.model) & (q.metric == e.metric)].value.iloc[0] > q[(q.ds == e.ds) & (q.model == e.model) & (q.metric == e.metric.replace("wins", "losses"))].value.iloc[0] for e in q[q.metric.str.fullmatch("rob .* wins")].itertuples()))

# 7. SIMARGL-2022 without the eight identifier, address, time and label fields
a = load("sens"); a = a[(a.ds == "simargl_noid") & (a.kind == "gauss")].groupby("model")[["shap_cs", "lime_cs"]].mean(); b = load("rob"); b = b[b.ds == "simargl_noid"].groupby(["model", "feature"])[["shap_cs", "lime_cs"]].mean(); d = f19.groupby("model")[["shap_nf", "lime_nf"]].mean()
add("without ids", "simargl", "", "sens cells SHAP ahead", (a.shap_cs > a.lime_cs).sum()); add("without ids", "simargl", "", "rob pairs SHAP ahead", (b.shap_cs > b.lime_cs).sum()); add("without ids", "simargl", "", "NF cells LIME ahead", (d.lime_nf > d.shap_nf).sum())
for (e, m), x in pd.read_csv(f"{R}/rev_simargl_accuracy_with_without_ids.csv").groupby(["dataset", "model"]).acc.mean().items(): add("without ids", e, m, "accuracy", 100 * x)

pd.DataFrame(V, columns=["part", "ds", "model", "metric", "value"]).to_csv(f"{R}/rev_r2_values.csv", index=False)
if __name__ == "__main__":
    for k in ("sources", "lime", "replace", "fid", "class"): open(f"{R}/../tables/rows_{k}.tex", "w").write("\n".join(T[k]) + "\n")
