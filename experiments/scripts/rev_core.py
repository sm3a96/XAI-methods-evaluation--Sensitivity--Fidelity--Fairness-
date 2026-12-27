"""
Shared pieces for the multi-seed runs: fitted detectors, explainers and metrics.

FastLime draws its neighbourhood with the lime library's own sampler and solves the same
weighted ridge problem, once for all classes instead of twice per class. With every feature
kept (as the paper does) feature selection only reorders columns, so the coefficients are
the library's. test_fast_lime() checks this.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_data import load_raw, scale, CACHE, GEN
from run_fidelity_correction import build_models, explainer_for
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import pairwise_distances

RES = os.path.join(GEN, "results")
MODELS = ["DecisionTree", "LogisticRegression", "RandomForest", "XGBoost"]
# Identifier, address, clock and label-derived fields of SIMARGL-2022 (see rev_leakage.py)
SIM_ID = ["FLOW_ID", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FIRST_SWITCHED", "LAST_SWITCHED",
          "ANALYSIS_TIMESTAMP", "TOTAL_FLOWS_EXP", "ANOMALY"]
TARGETS = {"cicids": ["Destination Port", "Flow Duration", "Total Fwd Packets", "PSH Flag Count"],
           "simargl": ["L4_DST_PORT", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "TCP_FLAGS"]}
TARGETS["simargl_noid"] = TARGETS["simargl"]


def load_split(ds, seed):
    """Scaled split. ds 'simargl_noid' is SIMARGL without the SIM_ID fields."""
    Xtr, Xte, ytr, yte, names = load_raw("simargl" if ds.startswith("simargl") else ds, seed)
    if ds == "simargl_noid":
        Xtr, Xte = Xtr.drop(columns=SIM_ID), Xte.drop(columns=SIM_ID)
    A, B, sc = scale(Xtr, Xte)
    return A, B, ytr, yte, names, sc, Xtr, Xte


def fitted(ds, seed, name, Xtr=None, ytr=None):
    p = os.path.join(CACHE, "models", f"{ds}_{seed}_{name}.joblib")
    if os.path.exists(p):
        return joblib.load(p)
    if ytr is None:
        A, _, ytr, *_ = load_split(ds, seed); Xtr = A.values
    os.makedirs(os.path.dirname(p), exist_ok=True)
    m = build_models(seed)[name].fit(Xtr, ytr)
    joblib.dump(m, p)
    return m


class FastLime:
    def __init__(self, ref, cols, discretize=True, n_samples=5000, width=0.75, alpha=1.0):
        self.d, self.n, self.alpha = len(cols), n_samples, alpha
        self.kw = np.sqrt(self.d) * width
        self.ex = LimeTabularExplainer(ref, mode="classification", feature_names=list(cols),
                                       discretize_continuous=discretize, kernel_width=self.kw,
                                       random_state=0)

    def __call__(self, x, proba, seed):
        ex = self.ex
        ex.random_state = np.random.RandomState(seed)
        if ex.discretizer is not None:             # the discretiser keeps its own state
            ex.discretizer.random_state = np.random.RandomState(seed + 1_000_003)
        data, inverse = ex._LimeTabularExplainer__data_inverse(np.asarray(x, float).ravel(), self.n)
        S = (data - ex.scaler.mean_) / ex.scaler.scale_
        dist = np.sqrt(((S - S[0]) ** 2).sum(1))
        w = np.sqrt(np.exp(-(dist ** 2) / self.kw ** 2))
        P = proba(inverse)
        W = w[:, None] / w.sum()
        mx, my = (S * W).sum(0), (P * W).sum(0)
        A, B = S - mx, P - my
        G = (A * w[:, None]).T @ A
        G[np.diag_indices_from(G)] += self.alpha
        return np.linalg.solve(G, (A * w[:, None]).T @ B)      # (d, K)


def shap_matrix(expl, X):
    """(n, d, K) attributions for a batch."""
    v = expl.shap_values(np.atleast_2d(np.asarray(X, float)))
    if isinstance(v, list):
        v = np.stack(v, axis=2)
    v = np.asarray(v)
    return v if v.ndim == 3 else np.stack([-v, v], axis=2)


def cosine(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n > 1e-12 else np.nan


def compare(G0, G1, c, k=5):
    """All agreement measures between two (d, K) explanations; c is the predicted class at x."""
    css = [cosine(G0[:, j], G1[:, j]) for j in range(G0.shape[1])]
    a, b = G0[:, c], G1[:, c]
    ra, rb = rankdata(np.abs(a)), rankdata(np.abs(b))
    top = lambda v: set(np.argsort(-np.abs(v), kind="stable")[:k])
    s = np.abs(a).sum()
    return dict(mad=float(np.abs(G1 - G0).mean()),
                cs=float(np.nanmean(css)) if np.any(np.isfinite(css)) else np.nan,
                cs_pred=cosine(a, b),
                rho_pred=float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan,
                top5_pred=len(top(a) & top(b)) / k,
                rel_l1_pred=float(np.abs(b - a).sum() / s) if s > 1e-12 else np.nan)


def pick(y, n, seed):
    """Row positions of a stratified sample, the paper's rule (n capped by the smallest class)."""
    from sklearn.model_selection import StratifiedShuffleSplit
    y = pd.Series(y)
    n = int(min(n, max(10, y.value_counts().min())))
    sp = StratifiedShuffleSplit(n_splits=1, test_size=n, random_state=seed)
    return next(sp.split(np.zeros(len(y)), y))[1]
