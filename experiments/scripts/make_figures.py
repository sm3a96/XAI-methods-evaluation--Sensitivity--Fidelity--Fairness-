#!/usr/bin/env python
"""
Regenerate the fidelity figures from the corrected result CSVs.

Palettes were validated for colour-vision deficiency rather than chosen by eye:
  SHAP/LIME pair   #2a78d6 / #eb6834   worst CVD dE 30.3, worst normal dE 33.6
  four-model set   slots 1,2,3,6       worst CVD dE  9.5, worst normal dE 15.6
(all-pairs, deuteranopia/protanopia/tritanopia, OKLab x100; floor 15 normal, 8 CVD)

Every figure also carries a non-colour encoding: hatch on bars, marker shape on
lines, so identity never rests on hue alone.
"""
import os

# --- paths (results, tables and figures live under 02_Experiments) ---
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN     = os.path.dirname(_SCRIPTS)
_RESEARCH= os.path.dirname(_GEN)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = _GEN
RES, FIG = os.path.join(_GEN, "results"), os.path.join(_GEN, "figures")
os.makedirs(FIG, exist_ok=True)

SHAP_C, LIME_C = "#2a78d6", "#eb6834"
MODEL_C = {"DecisionTree": "#2a78d6", "LogisticRegression": "#eb6834",
           "RandomForest": "#1baf7a", "XGBoost": "#008300"}
MARK = {"DecisionTree": "o", "LogisticRegression": "s",
        "RandomForest": "^", "XGBoost": "D"}
SHORT = {"DecisionTree": "DT", "LogisticRegression": "LR",
         "RandomForest": "RF", "XGBoost": "XGB"}
ORDER = list(SHORT)
DATASETS = {"cicids": "CICIDS-2017", "simargl": "SIMARGL-2022"}

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8a86", "axes.linewidth": 0.8,
    "grid.color": "#e2e2df", "grid.linewidth": 0.6,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def _per_model(prefix, dataset, seed=42):
    """Seed-42 values, with the file of a single rerun detector in place of its old rows."""
    import glob
    base = os.path.join(RES, f"{prefix}_{dataset}_seed{seed}.csv")
    if not os.path.exists(base):
        return None
    df = pd.read_csv(base)
    for extra in sorted(glob.glob(os.path.join(RES, f"{prefix}_{dataset}_seed{seed}_*.csv"))):
        add = pd.read_csv(extra)
        df = pd.concat([df[~df.model.isin(add.model)], add], ignore_index=True)
    return df


def fig_fidelity_bars():
    """SHAP vs LIME neighbourhood fidelity, one panel per dataset."""
    dfs = {d: _per_model("fidelity_corrected", d) for d in DATASETS}
    if any(v is None for v in dfs.values()):
        print("  SKIP fidelity bars: missing CSV"); return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (d, pretty) in zip(axes, DATASETS.items()):
        df = dfs[d].set_index("model").reindex(ORDER)
        x = np.arange(len(ORDER)); w = 0.36
        ax.bar(x - w/2, df.corrected_shap_mean, w, yerr=df.corrected_shap_sd,
               color=SHAP_C, label="SHAP", capsize=2.5,
               error_kw=dict(lw=0.8, ecolor="#4a4a47"))
        ax.bar(x + w/2, df.corrected_lime_mean, w, yerr=df.corrected_lime_sd,
               color=LIME_C, label="LIME", hatch="///", edgecolor="white",
               linewidth=0.6, capsize=2.5, error_kw=dict(lw=0.8, ecolor="#4a4a47"))
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in ORDER])
        ax.set_title(pretty, pad=6)
        ax.set_ylim(0.55, 1.12)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        for xi, m in zip(x, ORDER):
            adv = df.loc[m, "corrected_lime_mean"] - df.loc[m, "corrected_shap_mean"]
            if abs(adv) >= 0.02:
                # sit the label clear of the taller error bar, not the taller bar
                top = max(df.loc[m, "corrected_shap_mean"] + df.loc[m, "corrected_shap_sd"],
                          df.loc[m, "corrected_lime_mean"] + df.loc[m, "corrected_lime_sd"])
                ax.text(xi, min(top + 0.018, 1.09), f"{adv:+.02f}", ha="center",
                        fontsize=7.5, color="#4a4a47")
    axes[0].set_ylabel("Neighbourhood fidelity")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.06), columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIG, "fidelity_corrected_both.png"))
    plt.close(fig)
    print("  wrote Figures/fidelity_corrected_both.png")


def fig_grid(dataset):
    """Figs 9-10: LIME advantage across every evaluation parameter."""
    df = _per_model("fidelity_grid", dataset)
    if df is None:
        print(f"  SKIP grid figure ({dataset}): no CSV"); return
    tests = ["Perturbation Scale", "Neighbourhood Size", "Kernel Width"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, test in zip(axes, tests):
        sub = df[df["test"] == test]
        params = list(dict.fromkeys(sub["parameter"]))
        xs = np.arange(len(params))
        for m in ORDER:
            s = sub[sub["model"] == m].set_index("parameter").reindex(params)
            ax.plot(xs, s["lime_advantage"], marker=MARK[m], color=MODEL_C[m],
                    lw=1.8, ms=5, label=SHORT[m], markeredgecolor="white",
                    markeredgewidth=0.6)
        ax.axhline(0, color="#8a8a86", lw=0.9, ls=(0, (4, 3)))
        ax.set_xticks(xs)
        ax.set_xticklabels([p.split("=")[-1].replace("sqrt(d)", r"$\sqrt{d}$")
                            for p in params])
        ax.set_title(test, pad=6)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel("LIME advantage")
    fig.suptitle(f"{DATASETS[dataset]}: LIME advantage by setting",
                 fontsize=9.5, y=1.08)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.03), columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ("CICIDS2017_fidelity_sensitivity_analysis_ALL_MODELS_FINAL.png"
           if dataset == "cicids" else "fidelity_sensitivity_analysis_ALL_MODELS_FINAL.png")
    fig.savefig(os.path.join(FIG, out)); plt.close(fig)
    print(f"  wrote Figures/{out}")


# --- per-model panels ------------------------------------------------------

SENS_NAMES = {
    ("cicids", "DecisionTree"): "Sens_CICIDS_DT.png",
    ("cicids", "LogisticRegression"): "Sens_CIC_LR.png",
    ("cicids", "RandomForest"): "Sens_CIC_RF.png",
    ("cicids", "XGBoost"): "Sen_CIC_XGB.png",
    ("simargl", "DecisionTree"): "Sen_Sim_DT.png",
    ("simargl", "LogisticRegression"): "Sen_Sim_LR.png",
    ("simargl", "RandomForest"): "Sen_Sim_RF.png",
    ("simargl", "XGBoost"): "Sen_Sim_xgb.png",
}
ROB_PREFIX = {"cicids": "CICIDS2017", "simargl": "Simargl2022"}
ROB_MODEL = {"DecisionTree": {"cicids": "DesionTree", "simargl": "DecisionTree"},
             "LogisticRegression": {"cicids": "LogisticRegression",
                                    "simargl": "LinearRegression"},
             "RandomForest": {"cicids": "RandomForest", "simargl": "RandomForest"},
             "XGBoost": {"cicids": "XGBoost", "simargl": "XGBoost"}}


def _box_pair(ax, shap_vals, lime_vals, label):
    """One metric, two methods, drawn as distributions rather than two bare means."""
    bp = ax.boxplot([shap_vals, lime_vals], positions=[0, 1], widths=0.52,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="#2b2b28", linewidth=1.3),
                    whiskerprops=dict(color="#8a8a86", linewidth=0.9),
                    capprops=dict(color="#8a8a86", linewidth=0.9))
    for patch, colour, hatch in zip(bp["boxes"], (SHAP_C, LIME_C), ("//", "\\\\")):
        patch.set_facecolor(colour)
        patch.set_alpha(0.72)
        patch.set_edgecolor("white")          # 2px surface gap between fills
        patch.set_linewidth(1.6)
        patch.set_hatch(hatch)
    rng = np.random.default_rng(0)
    for i, vals in enumerate((shap_vals, lime_vals)):
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)), vals, s=3.2,
                   color="#2b2b28", alpha=0.24, linewidths=0, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["SHAP", "LIME"])
    ax.set_title(label, pad=5)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def fig_sensitivity_panel(dataset, model, seed=42):
    """MAD, CS and SD distributions for one detector, matching the figure caption."""
    src = os.path.join(RES, f"sens_perinstance_{dataset}_seed{seed}.csv")
    if not os.path.exists(src):
        print(f"  SKIP sensitivity panel {dataset}/{model}: no per-instance CSV")
        return
    g = pd.read_csv(src)
    g = g[g.model == model]
    if not len(g):
        print(f"  SKIP sensitivity panel {dataset}/{model}: model absent")
        return

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5))
    for ax, (col, label) in zip(axes, (("mad", "MAD $\\downarrow$"),
                                       ("cs", "Cosine similarity $\\uparrow$"),
                                       ("sd", "SD $\\downarrow$"))):
        _box_pair(ax, g[f"shap_{col}"].values, g[f"lime_{col}"].values, label)
    axes[1].axhline(0.90, color="#8a8a86", linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    axes[1].annotate("stability criterion", xy=(1.42, 0.90), fontsize=7,
                     color="#6b6b66", va="bottom", ha="right")
    fig.suptitle(f"{DATASETS[dataset]}: {SHORT[model]}, $n={len(g)}$ instances, "
                 f"50 perturbations at $\\sigma=0.01$", fontsize=9, y=1.05)
    fig.tight_layout()
    out = SENS_NAMES[(dataset, model)]
    fig.savefig(os.path.join(FIG, out))
    plt.close(fig)
    print(f"  wrote Figures/{out}")


def fig_robustness_panel(dataset, model, seed=42):
    """Per-feature MAD and cosine similarity for one detector."""
    src = os.path.join(RES, f"rob_perinstance_{dataset}_seed{seed}.csv")
    d = pd.read_csv(src) if os.path.exists(src) else None
    if d is None:
        print(f"  SKIP robustness panel {dataset}/{model}: no per-instance CSV")
        return
    d = d[d.model == model]
    if not len(d):
        print(f"  SKIP robustness panel {dataset}/{model}: model absent")
        return
    feats = list(dict.fromkeys(d.feature))
    short = [f.replace("_", " ").replace("MILLISECONDS", "MS").title() for f in feats]
    x = np.arange(len(feats))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, (col, label, better) in zip(
            axes, (("mad", "MAD $\\downarrow$", "lower"),
                   ("cs", "Cosine similarity $\\uparrow$", "higher"))):
        for k, (meth, colour, hatch) in enumerate((("shap", SHAP_C, "//"),
                                                   ("lime", LIME_C, "\\\\"))):
            means = np.array([d[d.feature == f][f"{meth}_{col}"].mean() for f in feats])
            errs = np.array([d[d.feature == f][f"{meth}_{col}"].std(ddof=1) for f in feats])
            # MAD and CS are bounded below at 0; a symmetric SD bar on a skewed
            # distribution otherwise draws a whisker into impossible territory.
            lower = np.minimum(errs, means)
            ax.bar(x + (k - 0.5) * 0.38, means, width=0.34,
                   yerr=np.vstack([lower, errs]), capsize=2,
                   color=colour, alpha=0.85, hatch=hatch,
                   edgecolor="white", linewidth=1.4,
                   error_kw=dict(ecolor="#6b6b66", lw=0.8),
                   label=meth.upper() if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=18, ha="right")
        ax.set_title(label, pad=5)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[1].axhline(0.90, color="#8a8a86", linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    axes[0].set_ylim(bottom=0)
    n = int(d.groupby("feature").size().iloc[0])
    fig.suptitle(f"{DATASETS[dataset]}: {SHORT[model]}, $n={n}$ instances per feature",
                 fontsize=9, y=1.06)
    fig.tight_layout()
    # figure-level and below the panels: an in-axes legend lands either on a tall
    # error bar or on the panel title, depending on the detector
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2,
               columnspacing=1.4, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    out = f"{ROB_PREFIX[dataset]}_{ROB_MODEL[model][dataset]}_Explanation_Robustness_Scores.png"
    fig.savefig(os.path.join(FIG, out))
    plt.close(fig)
    print(f"  wrote Figures/{out}")


if __name__ == "__main__":
    print("Regenerating figures from results/ ...")
    fig_fidelity_bars()
    for d in DATASETS:
        fig_grid(d)
    for d in DATASETS:
        for m in ORDER:
            fig_sensitivity_panel(d, m)
            fig_robustness_panel(d, m)
    print("done.")
