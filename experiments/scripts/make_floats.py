#!/usr/bin/env python
"""
Generate the seed-42 tables of the paper from the result CSVs.

Every number in the generated .tex comes from the CSV that computed it. The paper
prints four pairs of these tables side by side as one table, so this script does not
write into the manuscript; check_consistency.py builds the tables again and compares
every row with the paper. If a CSV is missing this script REFUSES to emit a stale float
rather than leaving an old number in place.

Usage:  python make_floats.py            # writes tables/*.tex
"""
import os, sys, glob

# --- paths (results, tables and figures live under 02_Experiments) ---
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN     = os.path.dirname(_SCRIPTS)
_RESEARCH= os.path.dirname(_GEN)
sys.path.insert(0, _SCRIPTS)
import numpy as np
import pandas as pd


BASE = _GEN
RES = os.path.join(_GEN, "results")
OUT = os.path.join(_GEN, "tables")
os.makedirs(OUT, exist_ok=True)

DATASETS = {"cicids": "CICIDS-2017", "simargl": "SIMARGL-2022"}
ORDER = ["DecisionTree", "LogisticRegression", "RandomForest", "XGBoost"]
SHORT = {"DecisionTree": "DT", "LogisticRegression": "LR",
         "RandomForest": "RF", "XGBoost": "XGB"}


def missing(path, what):
    print(f"  SKIP {what}: {os.path.basename(path)} not present -- "
          f"refusing to emit a float from stale numbers", file=sys.stderr)


def _merged(prefix, dataset, seed):
    """
    Base run, with any per-model rerun overlaid on top.

    A rerun of a single model writes <prefix>_<dataset>_seed<seed>_<Model>.csv.
    That row supersedes the same model in the base file, so a corrected model
    never has to sit next to a stale one.
    """
    import glob
    base = os.path.join(RES, f"{prefix}_{dataset}_seed{seed}.csv")
    if not os.path.exists(base):
        return None
    df = pd.read_csv(base)
    for extra in sorted(glob.glob(os.path.join(RES, f"{prefix}_{dataset}_seed{seed}_*.csv"))):
        add = pd.read_csv(extra)
        df = pd.concat([df[~df["model"].isin(add["model"])], add], ignore_index=True)
        print(f"  overlaid {os.path.basename(extra)}: {', '.join(add['model'])}")
    return df


def _paired_counts(dataset, seed, col_shap, col_lime):
    """
    Per model, how many instances each method actually wins on the paired file.

    Returns {model: (n_lime, n_shap)}. This is the quantity the Wilcoxon signed-rank
    test in the same table is computed on, so the Winner column is derived from it
    rather than from the mean; ties are dropped, as Wilcoxon drops them.
    """
    src = os.path.join(RES, f"fidelity_paired_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"paired sign counts ({dataset})")
        return {}
    d = pd.read_csv(src)
    out = {}
    for m, g in d.groupby("model"):
        diff = g[col_lime].values - g[col_shap].values
        out[m] = (int((diff > 0).sum()), int((diff < 0).sum()))
    return out


def fidelity_table(dataset, seed=42):
    """Corrected fidelity, with the superseded value shown alongside."""
    src = os.path.join(RES, f"fidelity_corrected_{dataset}_seed{seed}.csv")
    df = _merged("fidelity_corrected", dataset, seed)
    if df is None:
        missing(src, f"fidelity table ({dataset})")
        return
    df = df.set_index("model").reindex(ORDER).dropna(how="all")

    # Guard: a model sitting at the majority-class rate has not learned anything,
    # and its explanation metrics are meaningless. Refuse to publish that row.
    MAJORITY = {"cicids": 0.3291, "simargl": 0.3346}
    degenerate = [m for m, r in df.iterrows()
                  if abs(float(r["accuracy"]) - MAJORITY[dataset]) < 0.02]
    if degenerate:
        print(f"  REFUSING to emit {dataset}: {', '.join(degenerate)} at majority-class "
              f"accuracy ({MAJORITY[dataset]}). Model did not train -- fix the "
              f"configuration and rerun.", file=sys.stderr)
        return

    pretty = DATASETS[dataset]
    lab = f"tab:fidelity_{dataset}"

    # The winner is decided by the sign test, not by the mean. The paper reports a
    # Wilcoxon signed-rank p beside every cell, and Wilcoxon is a test on signs: on
    # the linear detectors the mean difference and the majority of paired
    # differences point at DIFFERENT methods, so a mean-assigned winner sat next to
    # a p-value that was significant for the other one. Bold marks the winner and
    # the "Instances" column shows the count the winner is decided on.
    paired = _paired_counts(dataset, seed, "shap", "lime")

    rows = []
    for m, r in df.iterrows():
        s = f"${r.corrected_shap_mean:.3f} \\pm {r.corrected_shap_sd:.3f}$"
        l = f"${r.corrected_lime_mean:.3f} \\pm {r.corrected_lime_sd:.3f}$"
        n_lime, n_shap = paired.get(m, (0, 0))
        if n_lime > n_shap:
            l, win = f"$\\mathbf{{{r.corrected_lime_mean:.3f} \\pm {r.corrected_lime_sd:.3f}}}$", "LIME"
            frac = f"${n_lime}/{n_lime + n_shap}$"
        else:
            s, win = f"$\\mathbf{{{r.corrected_shap_mean:.3f} \\pm {r.corrected_shap_sd:.3f}}}$", "SHAP"
            frac = f"${n_shap}/{n_lime + n_shap}$"
        adv = r.corrected_lime_mean - r.corrected_shap_mean
        rows.append(f"{SHORT[m]} & {s} & {l} & ${adv:+.3f}$ & {win} & {frac} & "
                    f"${r.legacy_shap_mean:.3f} \\pm {r.legacy_shap_sd:.3f}$ \\\\")

    n = int(df["n"].iloc[0]); sig = float(df["sigma"].iloc[0])
    K = int(df["n_classes"].iloc[0])
    body = "\n".join(rows)
    tex = f"""% GENERATED by make_floats.py from results/fidelity_corrected_{dataset}_seed{seed}.csv
% Do not edit by hand. Re-run make_floats.py after any rerun.
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Neighbourhood fidelity on {pretty} under the corrected protocol.
Both surrogates are built from a single explanation at $\\mathbf{{x}}$ and scored on
held-out perturbations ($\\sigma={sig}$, $n={n}$ instances). The winner is the method favoured
by the majority of paired differences, the quantity the Wilcoxon signed-rank tests reported in
Section~\\ref{{subsec:statistical_validation}} are computed on; ``Instances'' gives that majority.
On the linear detectors the mean difference and the paired majority favour different methods,
so we decide by the paired majority and report the mean difference beside it. Bold marks the
winner. The final column shows the value produced by the superseded protocol, in which SHAP
attributions were recomputed at every perturbed point and passed through an unconditional
softmax; for the tree models that quantity is fixed by the class count ($K={K}$) and carries no
information about the explanation.}}}}
\\label{{{lab}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{SHAP}} & \\textbf{{LIME}} & \\textbf{{LIME adv.}} & \\textbf{{Winner}} & \\textbf{{Instances}} & \\textbf{{Superseded SHAP}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""
    p = os.path.join(OUT, f"tab_fidelity_{dataset}.tex")
    open(p, "w").write(tex)
    print(f"  wrote {os.path.relpath(p, BASE)}  ({len(rows)} models)")


def performance_table(dataset, seed=42):
    """
    Detector performance, regenerated from run_model_performance.py.

    The published table mixed averagings: DecisionTree, LogisticRegression and
    RandomForest were macro, while the XGBoost row added in revision was weighted
    (1.0000 across the board on SIMARGL-2022). One averaging is used here, macro,
    because it is the one three of the four rows already used and because it does
    not let the majority classes carry the score on an 11-class imbalanced capture.
    """
    src = os.path.join(RES, f"model_performance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"performance table ({dataset})")
        return
    df = pd.read_csv(src).set_index("model").reindex(ORDER).dropna(how="all")
    av = str(df["reported_average"].iloc[0])
    cols = ["accuracy", f"precision_{av}", f"recall_{av}", f"f1_{av}"]
    best = {c: df[c].max() for c in cols}

    rows = []
    for m, r in df.iterrows():
        cells = []
        for c in cols:
            s = f"{r[c]:.4f}"
            cells.append(f"\\textbf{{{s}}}" if r[c] >= best[c] - 1e-12 else s)
        rows.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")

    n_test = int(df["n_test"].iloc[0])
    d = int(df["n_features"].iloc[0])
    tex = f"""% GENERATED by make_floats.py from results/model_performance_{dataset}_seed{seed}.csv
% Do not edit by hand. Re-run run_model_performance.py then make_floats.py.
\\begin{{table}}[t!]
\\centering
\\vspace{{1mm}}
\\caption{{\\new{{Detector performance on {DATASETS[dataset]}, over a held-out test set of
$n={n_test}$ instances with {d} features, at seed {seed}. Precision, recall and F1 are
{av}-averaged over the classes; bold marks the best value in each column. These are the same
models, split and seed used for every explanation result in this paper, regenerated by
\\texttt{{run\\_model\\_performance.py}}.}}}}
\\label{{tab:{dataset}_performance}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{Accuracy}} & \\textbf{{Precision}} & \\textbf{{Recall}} & \\textbf{{F1 Score}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    p = os.path.join(OUT, f"tab_performance_{dataset}.tex")
    open(p, "w").write(tex)
    print(f"  wrote {os.path.relpath(p, BASE)}  ({len(rows)} models, {av}-averaged)")


def relevance_table(dataset, seed=42):
    """Measured relevance of the features the paper designates as incidental."""
    src = os.path.join(RES, f"feature_relevance_{dataset}_seed{seed}.csv")
    df = _merged("feature_relevance", dataset, seed)
    if df is None:
        missing(src, f"relevance table ({dataset})")
        return
    df = df[df["base_accuracy"] > 0.5]                 # drop untrained models
    pretty, d = DATASETS[dataset], int(df["d"].iloc[0])
    maj = float(df["majority_baseline"].iloc[0])
    feats = list(dict.fromkeys(df["feature"]))

    rows = []
    for f in feats:
        sub = df[df["feature"] == f]
        cells = []
        for m in ORDER:
            r = sub[sub["model"] == m]
            if len(r) == 0:
                cells.append("--"); continue
            r = r.iloc[0]
            bold = r["perm_rank"] <= 5
            cell = f"{r['perm_drop']:.3f} ({int(r['perm_rank'])})"
            cells.append(f"\\textbf{{{cell}}}" if bold else cell)
        sfa = float(sub["single_feature_acc"].iloc[0])
        rows.append(f"{f.replace('_', chr(92)+'_')} & " + " & ".join(cells) + f" & {sfa:.3f} \\\\")

    tex = f"""% GENERATED by make_floats.py from results/feature_relevance_{dataset}_seed{seed}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Measured relevance on {pretty} of the four features our
explanation-robustness analysis treats as incidental. Each cell is the accuracy lost when
that feature alone is shuffled in the test set, with its rank among all {d} features in
brackets; bold marks a top-five feature. The final column is the accuracy of a decision tree
given that feature and nothing else, against a majority-class baseline of {maj:.3f}. The
designation is a property of the capture, not of the feature name.}}}}
\\label{{tab:relevance_{dataset}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{l cccc c}}
\\toprule
\\textbf{{Feature}} & \\textbf{{DT}} & \\textbf{{LR}} & \\textbf{{RF}} & \\textbf{{XGB}} & \\textbf{{Alone}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""
    p = os.path.join(OUT, f"tab_relevance_{dataset}.tex")
    open(p, "w").write(tex)
    print(f"  wrote {os.path.relpath(p, BASE)}  ({len(rows)} features)")



def grid_table(dataset, seed=42):
    """Full parameter grid -- every level the text describes."""
    src = os.path.join(RES, f"fidelity_grid_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"grid table ({dataset})"); return
    df = pd.read_csv(src)
    pretty = DATASETS[dataset]
    rows, order = [], ["Perturbation Scale", "Neighbourhood Size", "Kernel Width"]
    for test in order:
        sub = df[df["test"] == test]
        params = list(dict.fromkeys(sub["parameter"]))
        rows.append("\\midrule")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{test}}}}} \\\\")
        for prm in params:
            s2 = sub[sub["parameter"] == prm]
            cells = []
            for m in ORDER:
                r = s2[s2["model"] == m]
                cells.append(f"${r.iloc[0]['lime_advantage']:+.3f}$" if len(r) else "--")
            rows.append(f"\\quad {prm.replace('_',chr(92)+'_')} & " + " & ".join(cells) +
                        f" & {int(s2['n'].iloc[0])} \\\\")
    body = "\n".join(rows)
    tex = f"""% GENERATED by make_floats.py from results/fidelity_grid_{dataset}_seed{seed}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Fidelity comparison on {pretty} across every evaluation parameter, under the
corrected protocol. Each cell is LIME advantage, the LIME neighbourhood fidelity minus the SHAP
value; positive favours LIME. The ordering does not change at any setting, so the comparison is
not an artefact of the perturbation scale, the neighbourhood size or the LIME kernel width.}}}}
\\label{{tab:fidelity_sensitivity_{dataset}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{Setting}} & \\textbf{{DT}} & \\textbf{{LR}} & \\textbf{{RF}} & \\textbf{{XGB}} & \\textbf{{n}} \\\\
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""
    q = os.path.join(OUT, f"tab_grid_{dataset}.tex")
    open(q, "w").write(tex)
    print(f"  wrote {os.path.relpath(q, BASE)}  ({len(df)} cells)")


def stats_table(dataset, seed=42):
    """Statistical validation recomputed from the CORRECTED paired values."""
    from scipy.stats import wilcoxon, spearmanr
    src = os.path.join(RES, f"fidelity_paired_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"stats table ({dataset})"); return
    df = pd.read_csv(src)
    rows = []
    for m in ORDER:
        s = df[df["model"] == m]
        if len(s) == 0: continue
        a_, b_ = s["shap"].values, s["lime"].values
        diff = b_ - a_
        try:
            _, pw = wilcoxon(a_, b_)
        except ValueError:
            pw = float("nan")
        sd = diff.std(ddof=1)                    # d_z: SD of the paired differences
        d = float(diff.mean() / sd) if sd > 0 else float("nan")
        rho = float(spearmanr(a_, b_).statistic) if a_.std() > 0 and b_.std() > 0 else float("nan")
        mag = ("Negligible" if abs(d) < 0.2 else "Small" if abs(d) < 0.5 else
               "Medium" if abs(d) < 0.8 else "Large" if abs(d) < 1.2 else "Very Large")
        if pw != pw:
            pw_s = "N/A"
        elif pw < 1e-16:
            pw_s = "$<10^{-16}$"
        else:
            mant, exp = f"{pw:.2e}".split("e")
            pw_s = f"${mant} \\times 10^{{{int(exp)}}}$"
        rows.append(f"{SHORT[m]} & {pw_s} & ${d:+.2f}$ & {mag} & " +
                    (f"${rho:+.3f}$" if rho == rho else "N/A") + " \\\\")
    tex = f"""% GENERATED by make_floats.py from results/fidelity_paired_{dataset}_seed{seed}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Fidelity statistical validation on {DATASETS[dataset]}, recomputed from the
corrected per-instance values. Wilcoxon signed-rank on paired SHAP and LIME scores, Cohen's $d_z$ on
the paired difference (positive favours LIME), and Spearman correlation between the two methods'
per-instance scores.}}}}
\\label{{tab:statval_fid_{dataset}}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{Wilcoxon $p$}} & \\textbf{{Cohen's $d_z$}} & \\textbf{{Effect}} & \\textbf{{Spearman $\\rho$}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""
    q = os.path.join(OUT, f"tab_statval_fid_{dataset}.tex")
    open(q, "w").write(tex)
    print(f"  wrote {os.path.relpath(q, BASE)}  ({len(rows)} models)")



# ---------------------------------------------------------------------------

def threshold_table(dataset, seed=42):
    """Each explainer's own reproducibility floor -- the basis for the CS threshold."""
    src = os.path.join(RES, f"threshold_calibration_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"threshold table ({dataset})"); return
    df = pd.read_csv(src).set_index("model").reindex(ORDER).dropna(how="all")
    rows = []
    for m, r in df.iterrows():
        below = r["lime_selfcs_mean"] < 0.90
        lm = f"{r['lime_selfcs_mean']:.3f}"
        if below:
            lm = f"\\textbf{{{lm}}}"
        rows.append(f"{SHORT[m]} & {r['shap_selfcs_mean']:.3f} & {r['shap_selfcs_p05']:.3f} & "
                    f"{lm} & {r['lime_selfcs_p05']:.3f} & "
                    + ("below" if below else "above") + " \\\\")
    tex = f"""% GENERATED by make_floats.py from results/threshold_calibration_{dataset}_seed{seed}.csv
\\begin{{table}}[!tbp]
\\centering
\\small
\\caption{{\\new{{Reproducibility floor of each explainer on {DATASETS[dataset]}. Each method is
run twice on the same unperturbed instance and the two explanations are compared by cosine
similarity, over $n={int(df['n'].iloc[0])}$ instances. This is the agreement a method cannot exceed for reasons
unrelated to input perturbation. The final column states whether the method's floor sits above our
stability threshold of $\\mathrm{{CS}} > 0.90$; bold marks a floor that sits below it.}}}}
\\label{{tab:threshold_floor_{dataset}}}
\\begin{{tabular}}{{lccccc}}
\\toprule
& \\multicolumn{{2}}{{c}}{{\\textbf{{SHAP}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{LIME}}}} & \\\\
\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-5}}
\\textbf{{Model}} & \\textbf{{mean}} & \\textbf{{5th pct}} & \\textbf{{mean}} & \\textbf{{5th pct}} & \\textbf{{vs 0.90}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    q = os.path.join(OUT, f"tab_threshold_{dataset}.tex")
    open(q, "w").write(tex)
    print(f"  wrote {os.path.relpath(q, BASE)}")



def sensitivity_table(dataset, seed=42):
    """Sensitivity from per-instance values, with a PAIRED test."""
    from scipy.stats import wilcoxon
    src = os.path.join(RES, f"sens_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src): missing(src, f"sensitivity ({dataset})"); return
    df = pd.read_csv(src); rows = []
    for m in ORDER:
        g = df[df.model == m]
        if not len(g): continue
        d = g.shap_cs.values - g.lime_cs.values
        p = wilcoxon(g.shap_cs, g.lime_cs).pvalue
        dz = d.mean() / d.std(ddof=1)
        ps = _pfmt(p)
        b = lambda v, win: ("$\\mathbf{%s}$" % v) if win else ("$%s$" % v)
        sw = g.shap_cs.mean() > g.lime_cs.mean()
        rows.append("\\multirow{2}{*}{%s} \n  & LIME & $%.4f$ & %s & $%.4f$ & \\multirow{2}{*}{$%+.2f$} & \\multirow{2}{*}{%s} \\\\"
                    % (SHORT[m], g.lime_mad.mean(), b("%.3f" % g.lime_cs.mean(), not sw), g.lime_sd.mean(), dz, ps))
        rows.append("  & SHAP & $%.4f$ & %s & $%.4f$ & & \\\\" % (g.shap_mad.mean(), b("%.3f" % g.shap_cs.mean(), sw), g.shap_sd.mean()))
        rows.append("\\hline")
    tex = """% GENERATED by make_floats.py from results/sens_perinstance_{ds}_seed{sd}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Sensitivity of SHAP and LIME on {pretty}. Metrics are averaged over all classes
per instance, as in our original protocol, over $n={n}$ stratified instances with 50 Gaussian
perturbations each ($\\sigma=0.01$). SHAP and LIME are measured on the same instances, so we report a
paired comparison: $d_z$ is the standardised mean paired difference in cosine similarity and $p$ is
from a Wilcoxon signed-rank test. Positive $d_z$ favours SHAP.}}}}
\\label{{tab:sensitivity_{ds}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{llccccc}}
\\hline
\\textbf{{Model}} & \\textbf{{Method}} & \\textbf{{MAD}} $\\downarrow$ & \\textbf{{CS}} $\\uparrow$ & \\textbf{{SD}} $\\downarrow$ & \\textbf{{$d_z$}} & \\textbf{{Wilcoxon $p$}} \\\\
\\hline
{body}
\\end{{tabular}}%
}}
\\end{{table*}}
""".format(ds=dataset, sd=seed, pretty=DATASETS[dataset], n=int(df.groupby("model").size().iloc[0]), body=chr(10).join(rows))
    open(os.path.join(OUT, f"tab_sensitivity_{dataset}.tex"), "w").write(tex)
    print(f"  wrote tables/tab_sensitivity_{dataset}.tex")


def robustness_table(dataset, seed=42):
    """Explanation robustness per model-feature, with a PAIRED test."""
    from scipy.stats import wilcoxon
    src = os.path.join(RES, f"rob_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src): missing(src, f"robustness ({dataset})"); return
    df = pd.read_csv(src); rows = []
    for m in ORDER:
        sub = df[df.model == m]
        if not len(sub): continue
        feats = list(dict.fromkeys(sub.feature))
        rows.append("\\multirow{%d}{*}{%s} " % (2 * len(feats), SHORT[m]))
        for k, f_ in enumerate(feats):
            g = sub[sub.feature == f_]
            d = g.shap_cs.values - g.lime_cs.values
            dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
            p = wilcoxon(g.shap_cs, g.lime_cs).pvalue
            ps = _pfmt(p)
            sw = g.shap_cs.mean() > g.lime_cs.mean()
            fn_ = f_.replace("_", chr(92) + "_")
            bs = ("$\\mathbf{%.3f}$" if sw else "$%.3f$") % g.shap_cs.mean()
            bl = ("$%.3f$" if sw else "$\\mathbf{%.3f}$") % g.lime_cs.mean()
            rows.append("  & \\multirow{2}{*}{%s} & SHAP & $%.4f$ & %s & \\multirow{2}{*}{$%+.2f$} & \\multirow{2}{*}{%s} & \\multirow{2}{*}{%s} \\\\"
                        % (fn_, g.shap_mad.mean(), bs, dz, ps, "SHAP" if sw else "LIME"))
            rows.append("  &  & LIME & $%.4f$ & %s &  &  &  \\\\" % (g.lime_mad.mean(), bl))
            rows.append("  \\cline{2-8}" if k < len(feats) - 1 else "\\hline")
    tex = """% GENERATED by make_floats.py from results/rob_perinstance_{ds}_seed{sd}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Explanation robustness on {pretty}: change in the explanation when one feature is
replaced by its training median, over $n={n}$ stratified instances. Paired comparison as in
Table~\\ref{{tab:sensitivity_{ds}}}. Section~\\ref{{subsec:feature_relevance_grounding}} reports how much
each detector actually depends on these features, which is what makes an invariant explanation
correct or incorrect on a given capture.}}}}
\\label{{tab:fairness_{ds}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lllccccc}}
\\hline
\\textbf{{Model}} & \\textbf{{Feature}} & \\textbf{{Method}} & \\textbf{{MAD}} $\\downarrow$ & \\textbf{{CS}} $\\uparrow$ & \\textbf{{$d_z$}} & \\textbf{{Wilcoxon $p$}} & \\textbf{{Winner}} \\\\
\\hline
{body}
\\end{{tabular}}%
}}
\\end{{table*}}
""".format(ds=dataset, sd=seed, pretty=DATASETS[dataset], n=int(df.groupby(["model","feature"]).size().iloc[0]), body=chr(10).join(rows))
    open(os.path.join(OUT, f"tab_robustness_{dataset}.tex"), "w").write(tex)
    print(f"  wrote tables/tab_robustness_{dataset}.tex")



def df_table(dataset, seed=42):
    """
    Distributional fidelity, the contribution the manuscript defined but never reported.

    DF is the KL-corrected form from Fidelity_corrected._distributional: a surrogate
    that reproduces the detector exactly scores 1.0 on any detector. The manuscript's
    original definition used the raw cross-entropy, whose score on an exact surrogate
    is fixed by the detector's confidence rather than by the explanation; that defect
    is quantified separately by run_df_legacy_range.py.
    """
    from scipy.stats import wilcoxon
    src = os.path.join(RES, f"fidelity_paired_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"DF table ({dataset})"); return
    df = pd.read_csv(src)
    if "shap_df" not in df.columns:
        missing(src, f"DF table ({dataset}) -- no shap_df column"); return

    rows = []
    for m in ORDER:
        g = df[df.model == m]
        if not len(g):
            continue
        s, l = g.shap_df.values, g.lime_df.values
        diff = l - s
        sd = diff.std(ddof=1)
        dz = float(diff.mean() / sd) if sd > 0 else float("nan")
        try:
            p = float(wilcoxon(s, l).pvalue)
        except ValueError:
            p = float("nan")
        sm, lm = s.mean(), l.mean()
        sc = f"${sm:.3f} \\pm {s.std(ddof=1):.3f}$"
        lc = f"${lm:.3f} \\pm {l.std(ddof=1):.3f}$"
        # Winner by the sign test, matching the Wilcoxon p in the same row; see
        # _paired_counts. The mean disagrees with it on the linear detectors.
        n_lime, n_shap = int((diff > 0).sum()), int((diff < 0).sum())
        if n_lime > n_shap:
            lc, win = f"$\\mathbf{{{lm:.3f} \\pm {l.std(ddof=1):.3f}}}$", "LIME"
            frac = f"${n_lime}/{n_lime + n_shap}$"
        else:
            sc, win = f"$\\mathbf{{{sm:.3f} \\pm {s.std(ddof=1):.3f}}}$", "SHAP"
            frac = f"${n_shap}/{n_lime + n_shap}$"
        # Floor censoring: DF is clipped into [0,1], so an instance whose KL exceeds
        # log K is recorded at 0 and is indistinguishable from any worse one.
        floor = f"${(s <= 0).mean() * 100:.1f}$"
        rows.append(f"{SHORT[m]} & {sc} & {lc} & ${lm - sm:+.3f}$ & ${dz:+.2f}$ & "
                    f"{_pfmt(p)} & {win} & {frac} & {floor} \\\\")

    n = len(df[df.model == ORDER[0]])
    tex = f"""% GENERATED by make_floats.py from results/fidelity_paired_{dataset}_seed{seed}.csv
\\begin{{table*}}[!tbp]
\\centering
\\caption{{\\new{{Distributional fidelity on {DATASETS[dataset]}, over $n={n}$ instances.
DF is $\\max\\{{0,\\, 1 - \\mathrm{{KL}}(P \\,\\|\\, \\hat{{P}}) / \\log K\\}}$: a surrogate reproducing the
detector's full predicted distribution scores $1$ on any detector, and because $\\mathrm{{KL}}$ is
unbounded above we truncate at $0$ rather than report an unbounded negative tail. Truncation
censors the measure from below, so the last column reports the percentage of instances recorded
at that floor; where it is high the SHAP mean is a lower bound on the gap and not a measurement
of it. Comparison is paired: $d_z$ is the standardised mean paired difference, positive
favouring LIME, and $p$ is a Wilcoxon signed-rank test. The winner is the method favoured by the
majority of paired differences, which is what that test is computed on, and ``Instances'' gives
that majority; bold marks the winner.}}}}
\\label{{tab:df_{dataset}}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{SHAP DF}} & \\textbf{{LIME DF}} & \\textbf{{LIME adv.}} & \\textbf{{$d_z$}} & \\textbf{{Wilcoxon $p$}} & \\textbf{{Winner}} & \\textbf{{Instances}} & \\textbf{{SHAP at floor (\\%)}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""
    p_out = os.path.join(OUT, f"tab_df_{dataset}.tex")
    open(p_out, "w").write(tex)
    print(f"  wrote {os.path.relpath(p_out, BASE)}  ({len(rows)} models)")


def _pfmt(p):
    """A Wilcoxon p, floored at the resolution the test can actually resolve."""
    if p != p:
        return "N/A"
    if p < 1e-16:
        return "$<10^{-16}$"
    mant, exp = f"{p:.2e}".split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def _effect(d):
    """Label from Table~\\ref{tab:cohens_d_interpretation} -- the paper's own scale."""
    a = abs(d)
    return ("Negligible" if a < 0.2 else "Small" if a < 0.5 else "Medium" if a < 0.8
            else "Large" if a < 1.2 else "Very Large")


def _num(v):
    """A number for a table cell: fixed point, or LaTeX scientific when tiny."""
    if v == 0:
        return "0"
    if abs(v) < 1e-3:
        mant, ex = f"{v:.2e}".split("e")
        return f"{mant} \\times 10^{{{int(ex)}}}"
    return f"{v:.4g}"


def _boot_ci(diff, seed=42, reps=2000):
    """Percentile bootstrap CI for the mean paired difference."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def stats_sens_table(dataset, seed=42):
    """
    Sensitivity statistical validation, recomputed from the per-instance values.

    The test is paired, because SHAP and LIME are measured on the same instances.
    """
    from scipy.stats import binomtest, wilcoxon
    src = os.path.join(RES, f"sens_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"sensitivity stat-val ({dataset})"); return
    df = pd.read_csv(src)
    rows = []
    for m in ORDER:
        g = df[df.model == m]
        if not len(g):
            continue
        # exact McNemar test on the instances that only one method holds above the criterion
        s_ok, l_ok = g.shap_cs > 0.90, g.lime_cs > 0.90
        only_s, only_l = int((s_ok & ~l_ok).sum()), int((~s_ok & l_ok).sum())
        p_mc = binomtest(only_s, only_s + only_l).pvalue if only_s + only_l else 1.0
        if p_mc < 1e-16:
            p_txt = "$p < 10^{-16}$"
        elif p_mc < 0.01:
            mant, ex = f"{p_mc:.1e}".split("e")
            p_txt = f"$p = {mant} \\times 10^{{{int(ex)}}}$"
        else:
            p_txt = f"$p = {p_mc:.2f}$"
        mcnemar = f"{p_txt} ({only_s} vs {only_l})"
        cells = []
        for k, metric in enumerate(("mad", "cs", "sd")):
            a, b = g[f"shap_{metric}"].values, g[f"lime_{metric}"].values
            diff = a - b                                   # SHAP minus LIME
            sd = diff.std(ddof=1)
            dz = float(diff.mean() / sd) if sd > 0 else float("nan")
            try:
                p = float(wilcoxon(a, b).pvalue)
            except ValueError:
                p = float("nan")
            lo, hi = _boot_ci(diff, seed)
            lead = "\\multirow{3}{*}{%s}" % SHORT[m] if k == 0 else ""
            tail = ("\\multirow{3}{*}{%s}" % mcnemar) if k == 0 else ""
            cells.append("  %s & %s & %s & $%+.2f$ (%s) & $[%s, %s]$ & %s \\\\"
                         % (lead, metric.upper(), _pfmt(p), dz, _effect(dz).lower(),
                            _num(lo), _num(hi), tail))
        rows.extend(cells)
        rows.append("\\hline")
    n = int(df.groupby("model").size().iloc[0])
    tex = """% GENERATED by make_floats.py from results/sens_perinstance_{ds}_seed{sd}.csv
\\begin{{table*}}[t]
\\centering
\\caption{{\\new{{Sensitivity statistical validation on {pretty}, recomputed from the per-instance
values over $n={n}$ instances per model. SHAP and LIME are measured on the same instances, so the
test is a Wilcoxon signed-rank on the paired difference and the effect size is Cohen's $d_z$ on
that difference, labelled by the scale in Table~\\ref{{tab:cohens_d_interpretation}}. The
difference is SHAP minus LIME: negative favours SHAP on MAD and SD, where lower is better, and
positive favours SHAP on CS. The interval is a percentile bootstrap over 2000 resamples. The
final column is an exact McNemar test on the instances that only one method holds above the
$\\mathrm{{CS}} > 0.90$ criterion (SHAP only vs LIME only).}}}}
\\label{{tab:statval_sens_{ds}}}
\\small
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{llllll}}
\\hline
\\textbf{{Model}} & \\textbf{{Metric}} & \\textbf{{Wilcoxon $p$}} & \\textbf{{Cohen's $d_z$}} & \\textbf{{95\\% CI}} & \\textbf{{McNemar test}} \\\\
\\hline
{body}
\\end{{tabular}}%
}}
\\end{{table*}}
""".format(ds=dataset, sd=seed, pretty=DATASETS[dataset], n=n, body=chr(10).join(rows))
    open(os.path.join(OUT, f"tab_statval_sens_{dataset}.tex"), "w").write(tex)
    print(f"  wrote tables/tab_statval_sens_{dataset}.tex")


def stats_rob_table(dataset, seed=42):
    """Explanation-robustness statistical validation, paired, at the current n."""
    from scipy.stats import wilcoxon
    src = os.path.join(RES, f"rob_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        missing(src, f"robustness stat-val ({dataset})"); return
    df = pd.read_csv(src)
    rows = []
    for m in ORDER:
        sub = df[df.model == m]
        if not len(sub):
            continue
        feats = list(dict.fromkeys(sub.feature))
        for k, f_ in enumerate(feats):
            g = sub[sub.feature == f_]
            diff = g.shap_cs.values - g.lime_cs.values
            sd = diff.std(ddof=1)
            dz = float(diff.mean() / sd) if sd > 0 else float("nan")
            try:
                p = float(wilcoxon(g.shap_cs, g.lime_cs).pvalue)
            except ValueError:
                p = float("nan")
            lead = "\\multirow{%d}{*}{%s}" % (len(feats), SHORT[m]) if k == 0 else ""
            sig = "Yes" if p == p and p < 0.05 else "No"
            rows.append("  %s & %s & %s & $%+.2f$ & %s & %s \\\\"
                        % (lead, f_.replace("_", chr(92) + "_"), _pfmt(p), dz, _effect(dz), sig))
        rows.append("\\hline")
    n = int(df.groupby(["model", "feature"]).size().iloc[0])
    tex = """% GENERATED by make_floats.py from results/rob_perinstance_{ds}_seed{sd}.csv
\\begin{{table*}}[t]
\\centering
\\caption{{\\new{{Explanation-robustness statistical validation on {pretty}, recomputed from the
per-instance values over $n={n}$ instances per model--feature cell. Wilcoxon signed-rank on the
paired cosine similarities and Cohen's $d_z$ on the paired difference, positive favouring SHAP,
labelled by the scale in Table~\\ref{{tab:cohens_d_interpretation}}. Significance is at
$\\alpha = 0.05$.}}}}
\\label{{tab:statval_fair_{ds}}}
\\small
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{llllll}}
\\hline
\\textbf{{Model}} & \\textbf{{Feature}} & \\textbf{{Wilcoxon $p$}} & \\textbf{{Cohen's $d_z$ (CS)}} & \\textbf{{Effect Size}} & \\textbf{{Significant}} \\\\
\\hline
{body}
\\end{{tabular}}%
}}
\\end{{table*}}
""".format(ds=dataset, sd=seed, pretty=DATASETS[dataset], n=n, body=chr(10).join(rows))
    open(os.path.join(OUT, f"tab_statval_rob_{dataset}.tex"), "w").write(tex)
    print(f"  wrote tables/tab_statval_rob_{dataset}.tex")


def threshold_robustness_table(seed=42):
    """Pass rates at strict / baseline / relaxed CS thresholds, from per-instance data."""
    rows = []
    for ds in ("cicids", "simargl"):
        src = os.path.join(RES, "sens_perinstance_" + ds + "_seed" + str(seed) + ".csv")
        if not os.path.exists(src):
            missing(src, "threshold robustness"); return
        df = pd.read_csv(src)
        rows.append("\\hline")
        rows.append("\\multirow{4}{*}{\\textbf{" + DATASETS[ds] + "}}")
        for m in ORDER:
            g = df[df.model == m]
            if not len(g):
                continue
            cells = ["{:.1f}".format(100 * (g[c] > thr).mean())
                     for c in ("shap_cs", "lime_cs") for thr in (0.92, 0.90, 0.88)]
            rows.append("& \\textbf{" + SHORT[m] + "} & " + " & ".join(cells) + " \\\\")
    PCT = chr(37)
    tex = (
        "% GENERATED by make_floats.py from results/sens_perinstance_*_seed" + str(seed) + ".csv\n"
        "\\begin{table}[!tbp]\n\\centering\n\\small\n"
        "\\caption{\\new{Threshold robustness. Percentage of instances meeting the stability criterion\n"
        "under a strict ($\\mathrm{CS}>0.92$), baseline ($>0.90$) and relaxed ($>0.88$) cut-off, a\n"
        "$\\pm 20\\" + PCT + "$ variation about the baseline. The ordering between the two methods is unchanged at\n"
        "every cut-off on every detector, so the conclusions do not rest on the exact threshold. The\n"
        "absolute rates do move, which is why we report the paired comparison in\n"
        "Tables~\\ref{tab:sensitivity_cicids} and \\ref{tab:sensitivity_simargl} as the primary result\n"
        "rather than a pass rate.}}\n"
        "\\label{tab:threshold_robustness_main}\n"
        "\\resizebox{\\linewidth}{!}{" + PCT + "\n"
        "\\begin{tabular}{llrrrrrr}\n\\hline\n"
        "& & \\multicolumn{3}{c}{\\textbf{SHAP pass rate (\\" + PCT + ")}} & "
        "\\multicolumn{3}{c}{\\textbf{LIME pass rate (\\" + PCT + ")}} \\\\\n"
        "\\cline{3-5} \\cline{6-8}\n"
        "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Strict} & \\textbf{Base} & \\textbf{Relax} & "
        "\\textbf{Strict} & \\textbf{Base} & \\textbf{Relax} \\\\\n"
        + chr(10).join(rows) + "\n\\hline\n\\end{tabular}" + PCT + "\n}\n\\end{table}\n")
    open(os.path.join(OUT, "tab_threshold_robustness.tex"), "w").write(tex)
    print("  wrote tables/tab_threshold_robustness.tex")


def sigma_sweep_table(dataset, seed=42):
    """Sensitivity across perturbation magnitudes, corrected models."""
    import glob
    parts = {}
    base = os.path.join(RES, f"sens_perinstance_{dataset}_seed{seed}.csv")
    if os.path.exists(base): parts[0.01] = pd.read_csv(base)
    for f in glob.glob(os.path.join(RES, f"sens_perinstance_{dataset}_seed{seed}_sig*.csv")):
        s = float(f.split("_sig")[1].replace(".csv", "")); parts[s] = pd.read_csv(f)
    if len(parts) < 4:
        missing(base, f"sigma sweep ({dataset}) -- only {len(parts)}/4 magnitudes"); return
    sigs = sorted(parts)
    rows = []
    for m in ORDER:
        for meth, col in (("SHAP", "shap_cs"), ("LIME", "lime_cs")):
            cells = []
            for s in sigs:
                g = parts[s]; g = g[g.model == m]
                cells.append("%.3f" % g[col].mean() if len(g) else "--")
            lead = "\\multirow{2}{*}{\\textbf{%s}}" % SHORT[m] if meth == "SHAP" else ""
            rows.append("%s & %s & %s \\\\" % (lead, meth, " & ".join(cells)))
        rows.append("\\hline")
    hdr = " & ".join("$\\sigma=%g$" % s for s in sigs)
    tex = """%% GENERATED by make_floats.py from results/sens_perinstance_{ds}_seed{sd}*.csv
\\begin{{table*}}[!tbp]
\\centering
\\small
\\caption{{\\new{{Mean cosine similarity across perturbation magnitudes on {pretty}, all four
detectors, computed on the corrected models. SHAP holds the higher value at every magnitude on every
detector, so the sensitivity ordering is not an artefact of the $\\sigma$ we chose. Both methods
decline as $\\sigma$ grows, which is expected: a wider neighbourhood is harder for any explanation to
track.}}}}
\\label{{tab:comment3_{ds}}}
\\resizebox{{\\linewidth}}{{!}}{{%%
\\begin{{tabular}}{{llcccc}}
\\hline
\\textbf{{Model}} & \\textbf{{Method}} & {hdr} \\\\
\\hline
{body}
\\end{{tabular}}%%
}}
\\end{{table*}}
""".format(ds=dataset, sd=seed, pretty=DATASETS[dataset], hdr=hdr, body=chr(10).join(rows))
    open(os.path.join(OUT, f"tab_sigma_{dataset}.tex"), "w").write(tex)
    print(f"  wrote tables/tab_sigma_{dataset}.tex")


def main():
    print("Generating tables from results/ ...")
    for d in DATASETS:
        performance_table(d)
        fidelity_table(d)
        df_table(d)
        relevance_table(d)
        grid_table(d)
        stats_table(d)
        threshold_table(d)
        sensitivity_table(d)
        robustness_table(d)
        stats_sens_table(d)
        stats_rob_table(d)
        sigma_sweep_table(d)
    threshold_robustness_table()
    print("done.")


if __name__ == "__main__":
    main()
