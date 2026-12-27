#!/usr/bin/env python
"""Neighbourhood fidelity under the corrected protocol, with the superseded value beside it."""
import argparse, json, os, sys, time, warnings

# --- paths (results, tables and figures live under 02_Experiments) ---
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN     = os.path.dirname(_SCRIPTS)
_RESEARCH= os.path.dirname(_GEN)
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, _SCRIPTS)

import shap
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

from Fidelity_corrected import fidelity_holdout, legacy_shap_fidelity


OUT = os.path.join(_GEN, "results")
os.makedirs(OUT, exist_ok=True)


def build_models(seed):
    """Hyperparameters as reported in Appendix A (library defaults, XGBoost at eta=0.3).
    """
    return {
        "DecisionTree": DecisionTreeClassifier(random_state=seed),
        "LogisticRegression": LogisticRegression(penalty="l2", solver="lbfgs", C=1.0,
                                                 max_iter=100, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.3, max_depth=6,
                                 objective="multi:softmax", tree_method="hist",
                                 random_state=seed, verbosity=0),
    }


def load(dataset, seed):
    if dataset == "cicids":
        from CICIDS2017 import data_preprocessing
    else:
        from Simargl import data_preprocessing
    le, X, y, X_train, X_test, y_train, y_test, df = data_preprocessing()
    sc = StandardScaler()
    X_train = pd.DataFrame(sc.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(sc.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train, X_test, y_train, y_test


def stratified(X, y, n, seed):
    y = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    n = int(min(n, max(10, y.value_counts().min())))
    sp = StratifiedShuffleSplit(n_splits=1, test_size=n, random_state=seed)
    for _, idx in sp.split(X, y):
        return X.iloc[idx].copy()
    return X.iloc[:n].copy()


class XGBNativeExplainer:
    """
    shap 0.49.1 cannot parse XGBoost 3.x multiclass models: base_score is stored
    as a vector ("[5E-1,5E-1,5E-1]") and TreeExplainer calls float() on it.
    XGBoost computes exact TreeSHAP itself via pred_contribs, so we use that and
    expose the small part of the shap explainer interface our code needs.
    Verified against local accuracy: |sum(phi) + bias - margin| < 1e-7.
    """

    def __init__(self, model):
        from xgboost import DMatrix
        self._booster = model.get_booster()
        self._DMatrix = DMatrix
        # The booster was trained from a DataFrame, so it carries feature names and
        # rejects a nameless DMatrix. Our fidelity loop passes raw numpy, so the
        # names have to be re-attached on every call.
        self._names = self._booster.feature_names
        self.expected_value = None          # filled on first call

    def _dm(self, X):
        import numpy as _np
        if hasattr(X, "columns"):
            return self._DMatrix(X)
        return self._DMatrix(_np.asarray(X), feature_names=self._names)

    def shap_values(self, X, check_additivity=False):
        import numpy as _np
        c = _np.asarray(self._booster.predict(self._dm(X), pred_contribs=True))
        if c.ndim == 2:                      # binary: (n, d+1)
            phi, bias = c[:, :-1], c[:, -1]
            self.expected_value = _np.array([-bias.mean(), bias.mean()])
            return _np.stack([-phi, phi], axis=2)
        phi, bias = c[:, :, :-1], c[:, :, -1]      # (n, K, d), (n, K)
        self.expected_value = bias.mean(axis=0)
        return _np.transpose(phi, (0, 2, 1))        # -> (n, d, K)


def explainer_for(name, model, X_train_bg):
    if name == "LogisticRegression":
        return shap.LinearExplainer(model, X_train_bg)
    if name == "XGBoost":
        e = XGBNativeExplainer(model)
        e.shap_values(X_train_bg.iloc[:2])          # populate expected_value
        return e
    return shap.TreeExplainer(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
    ap.add_argument("--n-instances", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bg", type=int, default=200, help="background rows for LinearExplainer")
    ap.add_argument("--models", default="", help="comma-separated subset, e.g. XGBoost")
    a = ap.parse_args()

    t0 = time.time()
    X_train, X_test, y_train, y_test = load(a.dataset, a.seed)
    n_classes = int(pd.Series(y_train).nunique())
    print(f"[{a.dataset}] train={X_train.shape} test={X_test.shape} classes={n_classes}", flush=True)

    bg = X_train.sample(n=min(a.bg, len(X_train)), random_state=a.seed)
    bg_mean = X_train.mean().values
    X_s = stratified(X_test, y_test, a.n_instances, a.seed)

    _LOGF = open(os.path.join(OUT, f"progress_{os.path.basename(__file__)}.{a.dataset}.log"), "a", buffering=1)
    def _log(m):
        print(m, flush=True); _LOGF.write(m + "\n")

    # ---- preflight: every model/explainer must survive one instance before we
    # commit to the long loop.
    _log("preflight: checking each model/explainer on one instance ...")
    _fitted = {}
    for name, model in build_models(a.seed).items():
        model.fit(X_train.iloc[:3000], y_train.iloc[:3000] if hasattr(y_train, "iloc")
                  else np.asarray(y_train)[:3000])
        e = explainer_for(name, model, bg)
        xr = X_s.iloc[0].values
        legacy_shap_fidelity(model, e, xr, sigma=a.sigma, n_perturb=5, seed=1)
        fidelity_holdout(model, e, xr, bg_mean, sigma=a.sigma, n_fit=10, n_eval=10, seed=1)
        _log(f"  preflight OK: {name}")
    _log("preflight passed for all four models\n")

    _only = [s for s in a.models.split(",") if s]
    rows = []
    for name, model in build_models(a.seed).items():
        if _only and name not in _only:
            continue
        ts = time.time()
        model.fit(X_train, y_train)
        acc = float((model.predict(X_test) == np.asarray(y_test)).mean())
        expl = explainer_for(name, model, bg)
        legacy, new_shap, new_lime = [], [], []
        for i in range(len(X_s)):
            xr = X_s.iloc[i].values
            try:
                legacy.append(legacy_shap_fidelity(model, expl, xr, sigma=a.sigma,
                                                   n_perturb=100, seed=a.seed + i))
                r = fidelity_holdout(model, expl, xr, bg_mean, sigma=a.sigma,
                                     n_fit=100, n_eval=100, seed=a.seed + i)
                new_shap.append(r["shap"]); new_lime.append(r["lime"])
            except Exception as e:                       # keep going, record nothing
                print(f"   ! {name} instance {i}: {type(e).__name__}: {e}", flush=True)
        rec = dict(
            dataset=a.dataset, model=name, n_classes=n_classes, accuracy=round(acc, 4),
            n=len(new_shap), sigma=a.sigma,
            legacy_shap_mean=float(np.mean(legacy)), legacy_shap_sd=float(np.std(legacy)),
            corrected_shap_mean=float(np.mean(new_shap)), corrected_shap_sd=float(np.std(new_shap)),
            corrected_lime_mean=float(np.mean(new_lime)), corrected_lime_sd=float(np.std(new_lime)),
            secs=round(time.time() - ts, 1),
        )
        rec["corrected_lime_advantage"] = round(rec["corrected_lime_mean"] - rec["corrected_shap_mean"], 4)
        rows.append(rec)
        _log(json.dumps(rec))

    df = pd.DataFrame(rows)
    suffix = ("_" + "_".join(_only)) if _only else ""
    p = os.path.join(OUT, f"fidelity_corrected_{a.dataset}_seed{a.seed}{suffix}.csv")
    df.to_csv(p, index=False)
    print(f"\nwrote {p}   total {time.time()-t0:.0f}s", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
