#!/usr/bin/env python
"""
Every value the paper is allowed to quote, computed from the result CSVs.

the paper may state a number only if that number appears here. Each entry
carries the CSV it came from and a label, so a failing prose token can be
reported next to the value that should replace it.

Nothing in this module reads the paper.
It supplies the values to `check_prose_numbers.py`.
"""
import glob
import logging
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

log = logging.getLogger(__name__)

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
RES = os.path.join(_GEN, "results")

DATASETS = {"cicids": "CICIDS-2017", "simargl": "SIMARGL-2022"}
ORDER = ["DecisionTree", "LogisticRegression", "RandomForest", "XGBoost"]
SHORT = {"DecisionTree": "DT", "LogisticRegression": "LR",
         "RandomForest": "RF", "XGBoost": "XGB"}

# The stability criterion the paper commits to in Section 4.3. One definition,
# used for every "stable (%)" the paper reports.
STABILITY_CS = 0.90


class Registry:
    """Claimable values, each tagged with its provenance."""

    def __init__(self):
        self._values = []          # (float value, label, source csv)
        self._pvalues = []         # (float p, label, source csv)

    def add(self, value, label, source):
        if value is None:
            return
        v = float(value)
        if not np.isfinite(v):
            return
        self._values.append((v, label, source))

    def add_p(self, p, label, source):
        if p is None or not np.isfinite(p):
            return
        self._pvalues.append((float(p), label, source))

    # -- lookup -------------------------------------------------------------

    def match(self, token, decimals):
        """
        Values that round to `token` at the precision the paper printed it.

        Matching at the printed precision is the whole point: prose that says
        0.568 is claiming the CSV mean rounds to 0.568, and nothing more.

        The test is a half-unit band rather than `round(v, decimals) == token`,
        because binary floats put values like 0.9015 on the wrong side of an
        exact round() and the check then reports a correct number as a defect.
        """
        tol = 0.5 * 10 ** (-decimals) + 1e-12
        hits = []
        for v, label, src in self._values:
            if abs(v - token) <= tol:
                hits.append((v, label, src))
            elif abs(v * 100 - token) <= tol:            # same value as a percentage
                hits.append((v, label + " (as %)", src))
        return hits

    def nearest(self, token, k=3):
        """Closest claimable values, for the failure report."""
        scored = []
        for v, label, src in self._values:
            for cand, note in ((v, ""), (v * 100, " (as %)")):
                if cand == 0 and token != 0:
                    continue
                scored.append((abs(cand - token), cand, label + note, src))
        scored.sort(key=lambda r: r[0])
        seen, out = set(), []
        for _, cand, label, src in scored:
            key = (round(cand, 4), label)
            if key in seen:
                continue
            seen.add(key)
            out.append((cand, label, src))
            if len(out) == k:
                break
        return out

    def p_floor_ok(self, exponent):
        """Is a p-value of 10**exponent reachable by any test we actually ran?"""
        return any(p > 0 and np.log10(p) <= exponent + 1 for p, _, _ in self._pvalues)

    def match_p(self, p):
        return [(q, label, src) for q, label, src in self._pvalues
                if q > 0 and abs(np.log10(q) - np.log10(p)) < 0.5]

    def __len__(self):
        return len(self._values)


def merged(prefix, ds, seed=42):
    """
    Base run with any per-model rerun overlaid, exactly as `make_floats._merged` does.

    A rerun of one model writes <prefix>_<ds>_seed<seed>_<Model>.csv and supersedes
    that model's row.
    """
    base = os.path.join(RES, f"{prefix}_{ds}_seed{seed}.csv")
    if not os.path.exists(base):
        return None, None
    df = pd.read_csv(base)
    src = os.path.basename(base)
    for extra in sorted(glob.glob(os.path.join(RES, f"{prefix}_{ds}_seed{seed}_*.csv"))):
        add = pd.read_csv(extra)
        df = pd.concat([df[~df["model"].isin(add["model"])], add], ignore_index=True)
        src += " + " + os.path.basename(extra)
    return df, src


def _paired(a, b):
    """Wilcoxon p and Cohen's d_z for two paired vectors."""
    d = np.asarray(b, float) - np.asarray(a, float)
    sd = d.std(ddof=1)
    dz = float(d.mean() / sd) if sd > 0 else float("nan")
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:                       # all differences zero
        p = float("nan")
    return p, dz


def _add_sensitivity(reg, ds, seed=42):
    src = f"sens_perinstance_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("sensitivity CSV missing for %s", ds)
        return
    df = pd.read_csv(path)
    reg.add(len(df[df.model == ORDER[0]]), f"{ds} sensitivity n per model", src)
    for m in ORDER:
        g = df[df.model == m]
        if not len(g):
            continue
        tag = f"{ds}/{SHORT[m]} sensitivity"
        for meth in ("shap", "lime"):
            for metric in ("mad", "cs", "sd"):
                reg.add(g[f"{meth}_{metric}"].mean(), f"{tag} {meth.upper()} {metric.upper()} mean", src)
            reg.add((g[f"{meth}_cs"] > STABILITY_CS).mean() * 100,
                    f"{tag} {meth.upper()} stable% (CS>{STABILITY_CS})", src)
            # the +-20% threshold-robustness cut-offs the paper also reports
            for thr in (0.92, 0.88):
                reg.add((g[f"{meth}_cs"] > thr).mean() * 100,
                        f"{tag} {meth.upper()} pass% (CS>{thr})", src)
        p, dz = _paired(g.lime_cs.values, g.shap_cs.values)
        reg.add(dz, f"{tag} paired d_z (CS, +favours SHAP)", src)
        reg.add_p(p, f"{tag} Wilcoxon p", src)
        # MAD and SD are tested too, and the summary quotes the one comparison
        # that does not reach significance, so those p-values must be claimable
        # as plain numbers and not only through the p-value channel.
        for metric in ("mad", "sd"):
            pm, dzm = _paired(g[f"lime_{metric}"].values, g[f"shap_{metric}"].values)
            reg.add(dzm, f"{tag} paired d_z ({metric.upper()})", src)
            reg.add_p(pm, f"{tag} {metric.upper()} Wilcoxon p", src)
            reg.add(pm, f"{tag} {metric.upper()} Wilcoxon p (as a quoted value)", src)
        reg.add(float(g.accuracy.iloc[0]), f"{ds}/{SHORT[m]} accuracy", src)

    # ranges the prose quotes as intervals
    cs = df.groupby("model")[["shap_cs", "lime_cs"]].mean()
    reg.add(cs.shap_cs.min(), f"{ds} SHAP CS across models, min", src)
    reg.add(cs.shap_cs.max(), f"{ds} SHAP CS across models, max", src)
    trees_only = cs.reindex([m for m in ORDER if m != "LogisticRegression"]).dropna()
    if len(trees_only):
        reg.add(trees_only.shap_cs.min(), f"{ds} tree SHAP CS, min", src)
        reg.add(trees_only.shap_cs.max(), f"{ds} tree SHAP CS, max", src)
        reg.add(trees_only.lime_cs.min(), f"{ds} tree LIME CS, min", src)
        reg.add(trees_only.lime_cs.max(), f"{ds} tree LIME CS, max", src)
    # total perturbation-explanation evaluations behind the sensitivity axis
    n_inst = len(df[df.model == ORDER[0]])
    reg.add(n_inst * 50 * len(ORDER), f"{ds} sensitivity evaluations (n x 50 x 4 models)", src)
    reg.add(n_inst * 50 * len(ORDER) * 2, "sensitivity evaluations, both datasets", src)
    stable = df.groupby("model").apply(
        lambda g: (g.shap_cs > STABILITY_CS).mean() * 100, include_groups=False)
    trees = [m for m in ORDER if m != "LogisticRegression"]
    tree_stable = stable.reindex(trees).dropna()
    if len(tree_stable):
        reg.add(tree_stable.min(), f"{ds} tree SHAP stable%, min", src)
        reg.add(tree_stable.max(), f"{ds} tree SHAP stable%, max", src)
    dzs = []
    for m in ORDER:
        g = df[df.model == m]
        if len(g):
            dzs.append(_paired(g.lime_cs.values, g.shap_cs.values)[1])
    if dzs:
        reg.add(min(dzs), f"{ds} sensitivity d_z min", src)
        reg.add(max(dzs), f"{ds} sensitivity d_z max", src)


def _add_robustness(reg, ds, seed=42):
    src = f"rob_perinstance_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("robustness CSV missing for %s", ds)
        return
    df = pd.read_csv(path)
    reg.add(int(df.groupby(["model", "feature"]).size().iloc[0]), f"{ds} robustness n per cell", src)
    cs_all = {"shap": [], "lime": []}
    for (m, f_), g in df.groupby(["model", "feature"]):
        tag = f"{ds}/{SHORT.get(m, m)}/{f_} robustness"
        for meth in ("shap", "lime"):
            reg.add(g[f"{meth}_mad"].mean(), f"{tag} {meth.upper()} MAD", src)
            reg.add(g[f"{meth}_cs"].mean(), f"{tag} {meth.upper()} CS", src)
            cs_all[meth].append(g[f"{meth}_cs"].mean())
        p, dz = _paired(g.lime_cs.values, g.shap_cs.values)
        reg.add(dz, f"{tag} paired d_z", src)
        reg.add_p(p, f"{tag} Wilcoxon p", src)
    for meth in ("shap", "lime"):
        if cs_all[meth]:
            reg.add(min(cs_all[meth]), f"{ds} {meth.upper()} robustness CS min", src)
            reg.add(max(cs_all[meth]), f"{ds} {meth.upper()} robustness CS max", src)

    # per-model ranges across the four features -- the form the prose quotes
    for m, g in df.groupby("model"):
        per_feat = g.groupby("feature")[["shap_cs", "lime_cs", "shap_mad", "lime_mad"]].mean()
        tag = f"{ds}/{SHORT.get(m, m)} robustness across features"
        for meth in ("shap", "lime"):
            reg.add(per_feat[f"{meth}_cs"].min(), f"{tag} {meth.upper()} CS min", src)
            reg.add(per_feat[f"{meth}_cs"].max(), f"{tag} {meth.upper()} CS max", src)
            reg.add(per_feat[f"{meth}_mad"].min(), f"{tag} {meth.upper()} MAD min", src)
            reg.add(per_feat[f"{meth}_mad"].max(), f"{tag} {meth.upper()} MAD max", src)
        dzs = [_paired(gg.lime_cs.values, gg.shap_cs.values)[1]
               for _, gg in g.groupby("feature")]
        reg.add(min(dzs), f"{tag} d_z min", src)
        reg.add(max(dzs), f"{tag} d_z max", src)


def _add_fidelity(reg, ds, seed=42):
    df, src = merged("fidelity_corrected", ds, seed)
    if df is not None:
        reg.add(int(df.n.iloc[0]), f"{ds} fidelity n", src)
        reg.add(float(df.sigma.iloc[0]), f"{ds} fidelity sigma", src)
        reg.add(int(df.n_classes.iloc[0]), f"{ds} class count K", src)
        advs = []
        for _, r in df.iterrows():
            tag = f"{ds}/{SHORT.get(r.model, r.model)} fidelity"
            reg.add(r.corrected_shap_mean, f"{tag} SHAP NF mean", src)
            reg.add(r.corrected_shap_sd, f"{tag} SHAP NF sd", src)
            reg.add(r.corrected_lime_mean, f"{tag} LIME NF mean", src)
            reg.add(r.corrected_lime_sd, f"{tag} LIME NF sd", src)
            reg.add(r.legacy_shap_mean, f"{tag} summed SHAP NF", src)
            adv = r.corrected_lime_mean - r.corrected_shap_mean
            reg.add(adv, f"{tag} LIME advantage", src)
            advs.append(adv)
            reg.add(float(r.accuracy), f"{ds}/{SHORT.get(r.model, r.model)} accuracy", src)
        if advs:
            reg.add(max(advs), f"{ds} largest LIME fidelity advantage", src)

    src = f"fidelity_paired_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    for m in ORDER:
        g = df[df.model == m]
        if not len(g):
            continue
        tag = f"{ds}/{SHORT[m]} fidelity"
        reg.add(len(g), f"{tag} paired n", src)
        for col, name in (("shap", "SHAP NF"), ("lime", "LIME NF"),
                          ("shap_df", "SHAP DF"), ("lime_df", "LIME DF")):
            if col in g:
                reg.add(g[col].mean(), f"{tag} {name} mean", src)
                reg.add(g[col].std(ddof=1), f"{tag} {name} sd", src)
        p, dz = _paired(g.shap.values, g.lime.values)
        reg.add(dz, f"{tag} paired d_z (NF, +favours LIME)", src)
        reg.add_p(p, f"{tag} NF Wilcoxon p", src)
        # the check reads numbers without their sign, so a negative d_z in prose
        # can only match on magnitude
        reg.add(abs(dz), f"{tag} |d_z| (NF)", src)
        if "shap_df" in g:
            p, dz = _paired(g.shap_df.values, g.lime_df.values)
            reg.add(dz, f"{tag} paired d_z (DF, +favours LIME)", src)
            reg.add_p(p, f"{tag} DF Wilcoxon p", src)
        if g.shap.std() > 0 and g.lime.std() > 0:
            reg.add(float(spearmanr(g.shap, g.lime).statistic), f"{tag} Spearman rho", src)


def _add_threshold(reg, ds, seed=42):
    src = f"threshold_calibration_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    reg.add(int(df.n.iloc[0]), f"{ds} threshold-calibration n", src)
    for _, r in df.iterrows():
        tag = f"{ds}/{SHORT.get(r.model, r.model)} reproducibility floor"
        for meth in ("shap", "lime"):
            reg.add(r[f"{meth}_selfcs_mean"], f"{tag} {meth.upper()} mean", src)
            reg.add(r[f"{meth}_selfcs_p05"], f"{tag} {meth.upper()} 5th pct", src)


def _add_relevance(reg, ds, seed=42):
    df, src = merged("feature_relevance", ds, seed)
    if df is None:
        return
    df = df[df["base_accuracy"] > 0.5]          # drop any untrained-model row
    reg.add(int(df.d.iloc[0]), f"{ds} feature count d", src)
    reg.add(float(df.majority_baseline.iloc[0]), f"{ds} majority baseline", src)
    for _, r in df.iterrows():
        tag = f"{ds}/{SHORT.get(r.model, r.model)}/{r.feature}"
        reg.add(r.perm_drop, f"{tag} permutation drop", src)
        reg.add(int(r.perm_rank), f"{tag} permutation rank", src)
        reg.add(r.single_feature_acc, f"{tag} single-feature accuracy", src)


def _add_performance(reg, ds, seed=42):
    src = f"model_performance_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("performance CSV missing for %s -- run run_model_performance.py", ds)
        return
    df = pd.read_csv(path)
    reg.add(int(df.n_test.iloc[0]), f"{ds} test-set size", src)
    reg.add(int(df.n_features.iloc[0]), f"{ds} feature count after preprocessing", src)
    for _, r in df.iterrows():
        tag = f"{ds}/{SHORT.get(r.model, r.model)}"
        reg.add(r.accuracy, f"{tag} accuracy", src)
        for av in ("macro", "weighted"):
            for metric in ("precision", "recall", "f1"):
                reg.add(r[f"{metric}_{av}"], f"{tag} {metric} ({av})", src)
    reg.add(df.accuracy.max(), f"{ds} best accuracy", src)
    reg.add(df.accuracy.min(), f"{ds} lowest accuracy", src)


def _add_df_legacy(reg, seed=42):
    """What the cross-entropy DF definition scores an exact surrogate."""
    src = f"df_legacy_exact_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("legacy-DF CSV missing -- run run_df_legacy_range.py")
        return
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        tag = f"{r.dataset}/{SHORT.get(r.model, r.model)} legacy DF on an exact surrogate"
        reg.add(r.legacy_df_exact_min, f"{tag}, min", src)
        reg.add(r.legacy_df_exact_mean, f"{tag}, mean", src)
        reg.add(r.legacy_df_exact_max, f"{tag}, max", src)
    reg.add(df.legacy_df_exact_min.min(), "legacy DF on an exact surrogate, lowest per-instance", src)
    reg.add(df.legacy_df_exact_max.max(), "legacy DF on an exact surrogate, highest per-instance", src)
    reg.add(df.legacy_df_exact_mean.min(), "legacy DF on an exact surrogate, lowest per-model mean", src)
    reg.add(df.legacy_df_exact_mean.max(), "legacy DF on an exact surrogate, highest per-model mean", src)


def _add_floor_and_signs(reg, seed=42):
    """
    The sign counts the Winner column is decided on, and the DF truncation floor.

    Both are quoted in prose in Section~\\ref{subsec:df_defect} and in the fidelity
    findings, so both need a CSV behind them like any other reported number.
    """
    src = f"df_floor_and_signs_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("floor/sign CSV missing -- run run_df_floor_and_signs.py")
        return
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        cell = f"{r.dataset}/{SHORT.get(r.model, r.model)}"
        for axis in ("nf", "df"):
            reg.add(r[f"{axis}_lime_wins"], f"{cell} {axis.upper()} instances won by LIME", src)
            reg.add(r[f"{axis}_shap_wins"], f"{cell} {axis.upper()} instances won by SHAP", src)
            reg.add(r[f"{axis}_decided"], f"{cell} {axis.upper()} instances with a decided sign", src)
            reg.add(abs(r[f"{axis}_mean_adv"]), f"{cell} {axis.upper()} mean paired difference", src)
        reg.add(r.df_shap_floor_pct, f"{cell} percentage of SHAP DF instances at the truncation floor", src)
        reg.add(r.df_lime_floor_pct, f"{cell} percentage of LIME DF instances at the truncation floor", src)
    sim = df[df.dataset == "simargl"]
    tree = sim[sim.model != "LogisticRegression"]
    reg.add(tree.df_shap_floor_pct.min(), "SIMARGL non-linear SHAP DF floor, lowest", src)
    reg.add(tree.df_shap_floor_pct.max(), "SIMARGL non-linear SHAP DF floor, highest", src)


def _add_grid(reg, ds, seed=42):
    src = f"fidelity_grid_{ds}_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        reg.add(r.lime_advantage,
                f"{ds}/{SHORT.get(r.model, r.model)} grid {r.test}={r.parameter} LIME adv", src)
        reg.add(int(r.n), f"{ds} grid n ({r.test}={r.parameter})", src)
    reg.add(len(dict.fromkeys(df.parameter)), f"{ds} grid settings count", src)
    # how far LIME's advantage moves within each swept parameter -- the form the
    # parameter-sensitivity prose quotes ("moves by at most X on any model")
    for test, sub in df.groupby("test"):
        spread = sub.groupby("model").lime_advantage.agg(lambda s: s.max() - s.min())
        reg.add(spread.max(), f"{ds} largest swing in LIME advantage across {test}", src)
        reg.add(spread.min(), f"{ds} smallest swing in LIME advantage across {test}", src)
        reg.add(sub.lime_advantage.min(), f"{ds} {test} LIME advantage, min", src)
        reg.add(sub.lime_advantage.max(), f"{ds} {test} LIME advantage, max", src)


def _add_sigma_sweep(reg, ds, seed=42):
    # Total perturbation-explanation evaluations behind the magnitude sweep:
    # the baseline run plus every sigma variant, times 50 perturbations, times
    # the four detectors. The variants use a smaller n than the baseline, so the
    # count cannot be inferred from either file alone.
    per_model, sweep_n = [], []
    base = os.path.join(RES, f"sens_perinstance_{ds}_seed{seed}.csv")
    if os.path.exists(base):
        per_model.append(len(pd.read_csv(base).groupby("model").get_group(ORDER[0])))
    for p in sorted(glob.glob(os.path.join(RES, f"sens_perinstance_{ds}_seed{seed}_sig*.csv"))):
        n = int(pd.read_csv(p).groupby("model").size().iloc[0])
        per_model.append(n)
        sweep_n.append(n)
    if per_model:
        reg.add(sum(per_model) * 50 * len(ORDER),
                f"{ds} magnitude-sweep evaluations", "sens_perinstance_*.csv")
        reg.add(sum(per_model) * 50 * len(ORDER) * 2,
                "magnitude-sweep evaluations, both datasets", "sens_perinstance_*.csv")
        reg.add(sum(per_model) * 50 * len(ORDER) * 2 * 2,
                "magnitude-sweep evaluations, both datasets and both methods",
                "sens_perinstance_*.csv")
    if sweep_n:
        reg.add(sweep_n[0], f"{ds} magnitude-sweep n per model", "sens_perinstance_*_sig*.csv")

    for path in sorted(glob.glob(os.path.join(RES, f"sens_perinstance_{ds}_seed{seed}_sig*.csv"))):
        src = os.path.basename(path)
        sigma = src.split("_sig")[1].replace(".csv", "")
        df = pd.read_csv(path)
        reg.add(float(sigma), f"{ds} sweep sigma level", src)
        for m in ORDER:
            g = df[df.model == m]
            if not len(g):
                continue
            for meth in ("shap", "lime"):
                reg.add(g[f"{meth}_cs"].mean(),
                        f"{ds}/{SHORT[m]} sigma={sigma} {meth.upper()} CS", src)


def _add_xgb_lr(reg, seed=42):
    """Accuracy by XGBoost learning rate -- what Appendix A cites."""
    src = f"xgb_learning_rate_cicids_seed{seed}.csv"
    path = os.path.join(RES, src)
    if not os.path.exists(path):
        log.warning("xgb learning-rate CSV missing")
        return
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        reg.add(float(r.accuracy),
                f"cicids XGB accuracy at eta={r.learning_rate}, n={r.n_estimators}", src)
        reg.add(float(r.learning_rate), "XGB learning rate", src)
    reg.add(float(df.majority_baseline.iloc[0]), "cicids majority-class baseline", src)


def _add_revision_counts(reg):
    """Win counts over five splits, written by rev_summary.py."""
    src = os.path.join(RES, "rev_claim_counts.csv")
    if not os.path.exists(src):
        return
    for _, r in pd.read_csv(src).iterrows():
        reg.add(int(r["count"]), r["claim"], src)
        reg.add(int(r["of"]), f"{r['claim']} (total)", src)
    _add_record_counts(reg)


def _add_record_counts(reg):
    """Records per class and per preparation step, written by rev_data.py and rev_release_counts.py."""
    for name in ("rev_sample_flow_cicids.csv", "rev_sample_flow_simargl.csv", "rev_release_counts.csv"):
        src = os.path.join(RES, name)
        if not os.path.exists(src):
            continue
        d = pd.read_csv(src, encoding="utf-8", encoding_errors="replace")
        for _, r in d[d.label != "FILES"].iterrows():
            reg.add(int(r["n"]), f"{r['dataset']} {r['step']} {r['label']}", src)
        for (ds, step), n in d[~d.label.isin(["TOTAL", "FILES"])].groupby(["dataset", "step"]).n.sum().items():
            reg.add(int(n), f"{ds} {step} total", src)


# The check matches a number to its topic by words in the label; the column names of
# rev_r2_values.csv are short, so the words are added here.
SPLIT_TOPIC = {"_nf": "NF", "_tvf": "TVF", "_kl": "KL", "shap_cs": "CS", "lime_cs": "CS", "crn_cs": "CS",
               "floor": "floor", "lime ": "CS", "top5": "rank", "rho": "rank rho", "pairs SHAP": "CS count",
               "cells SHAP": "CS count", "split-cells": "CS NF TVF count", "_neg": "negative output",
               "trunc": "DF floor truncated", " dp": "moves", "flip": "changed predictions", "sens ": "CS", "rob ": "CS"}


def _add_split_values(reg):
    """Values over several data splits, written by rev_r2_tables.py, rev_checks.py and rev_overlap.py."""
    name = "rev_r2_values.csv"
    for _, r in pd.read_csv(os.path.join(RES, name), keep_default_na=False).iterrows():
        cell = "/".join(x for x in (r.ds, r.model) if x)
        what = " ".join(v for k, v in SPLIT_TOPIC.items() if k in f"{r.part} {r.metric}")
        if r.part == "replace" and "changed flows" in r.metric:
            cell = r.model                       # the feature name already identifies the dataset
        tag = f"{cell} {r.part} {r.metric} {what}".strip()
        reg.add(r.value, tag, name)
        if float(r.value) < 0:                   # the check reads numbers without their sign
            reg.add(-float(r.value), tag + " (magnitude)", name)
        if r.metric.endswith(" p") or r.metric.startswith("largest p"):
            reg.add_p(float(r.value), tag, name)

    for col in ("shap_neg", "lime_neg"):         # shares quoted over all cells
        g = pd.read_csv(os.path.join(RES, name)).query("part == 'fid' and metric == @col").value
        reg.add(100 * g.max(), f"negative output {col}, largest", name)

    name = "rev_checks.csv"
    d = pd.read_csv(os.path.join(RES, name))
    for _, r in d.iterrows():
        for col in d.columns[3:]:
            what = col if col.endswith("kept") else f"CS {col}"
            reg.add(r[col], f"{r.ds}/{SHORT[r.model]} checks {what}", name)
    # the same columns over a group of detectors, for ranges in the text
    trees = d[d.model != "LogisticRegression"]
    for col in ("kept", "shap_cs_same", "lime_cs_same", "floor_cs"):
        reg.add(trees[col].min(), f"checks tree CS {col}, min", name)
        reg.add(trees[col].max(), f"checks tree CS {col}, max", name)

    name = "rev_overlap.csv"
    d = pd.read_csv(os.path.join(RES, name))
    for col in d.select_dtypes("number").columns:
        reg.add(d[col].min(), f"overlap {col}, min", name)
        reg.add(d[col].max(), f"overlap {col}, max", name)


def _add_runtime(reg):
    """Time and peak memory per method, and how many times faster SHAP is."""
    name = "runtime.csv"
    d = pd.read_csv(os.path.join(RES, name))
    names = {"CICIDS2017": "cicids", "Simargl2022": "simargl"}
    for _, r in d.iterrows():
        tag = f"{names[r.dataset]}/{r.model} runtime {r.method}"
        reg.add(r.avg_time_per_instance_ms, f"{tag} ms", name)
    for meth, g in d.groupby("method"):
        reg.add(g.peak_memory_mb.min(), f"peak memory {meth}, min", name)
        reg.add(g.peak_memory_mb.max(), f"peak memory {meth}, max", name)
    w = d.pivot(index=["dataset", "model"], columns="method", values="avg_time_per_instance_ms")
    faster = (w.LIME / w.SHAP)[w.LIME > w.SHAP]
    reg.add(faster.min(), "runtime ratio, smallest above one", name)
    reg.add(faster.max(), "runtime ratio, largest", name)


def _add_average(reg):
    """Distance in NF between LIME and the mean detector output, written by rev_average.py."""
    d = pd.read_csv(os.path.join(RES, "rev_average.csv"))
    gap = (d.lime_nf - d.average_nf).groupby([d.ds, d.model]).mean().abs().max()
    reg.add(np.ceil(gap * 1000) / 1000, "LIME advantage over the average output, largest NF gap, rounded up", "rev_average.csv")


def build(seed=42):
    """The values the paper may state: the seed-42 files, and the files over several splits."""
    reg = Registry()
    for ds in DATASETS:
        _add_performance(reg, ds, seed)
        _add_sensitivity(reg, ds, seed)
        _add_robustness(reg, ds, seed)
        _add_fidelity(reg, ds, seed)
        _add_threshold(reg, ds, seed)
        _add_relevance(reg, ds, seed)
        _add_grid(reg, ds, seed)
        _add_sigma_sweep(reg, ds, seed)
    _add_xgb_lr(reg, seed)
    _add_floor_and_signs(reg, seed)
    _add_df_legacy(reg, seed)
    _add_revision_counts(reg)
    _add_split_values(reg)
    _add_runtime(reg)
    _add_average(reg)
    for ds, k in (("cicids", 11), ("simargl", 3)):
        reg.add(1 - 2 / k, f"{ds} NF lower bound, 1 - 2/K", "derived")
    return reg


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    r = build()
    log.info("registry holds %d claimable values and %d p-values",
             len(r), len(r._pvalues))
