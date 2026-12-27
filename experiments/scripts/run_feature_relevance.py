#!/usr/bin/env python
"""How much each detector depends on the features treated as operationally irrelevant.

Measurements per feature:
  1. permutation importance: accuracy lost when the feature is shuffled in the test set
  2. rank of that loss among all features
  3. single-feature accuracy: accuracy of a decision tree trained on that feature alone"""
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

from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_fidelity_correction import build_models, load, explainer_for, OUT


# The features the manuscript designates as operationally irrelevant.
TARGETS = {
    "cicids": ["Destination Port", "Flow Duration", "Total Fwd Packets", "PSH Flag Count"],
    "simargl": ["L4_DST_PORT", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "TCP_FLAGS"],
}


def resolve(cols, wanted):
    """Match manuscript feature names against the real column names."""
    norm = {c.strip().lower().replace(" ", "_"): c for c in cols}
    out = {}
    for w in wanted:
        k = w.strip().lower().replace(" ", "_")
        if k in norm:
            out[w] = norm[k]
        else:
            hit = [c for c in cols if k[:12] in c.strip().lower().replace(" ", "_")]
            out[w] = hit[0] if hit else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cicids", choices=["cicids", "simargl"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perm-sample", type=int, default=20000)
    ap.add_argument("--shap-sample", type=int, default=300)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--models", default="", help="comma-separated subset")
    a = ap.parse_args()

    X_train, X_test, y_train, y_test = load(a.dataset, a.seed)
    cols = list(X_train.columns)
    mapping = resolve(cols, TARGETS[a.dataset])
    print(f"[{a.dataset}] feature name resolution: {json.dumps(mapping, indent=0)}", flush=True)

    # Subsample the test set: permutation importance is O(n * d * repeats).
    n_perm = min(a.perm_sample, len(X_test))
    idx = np.random.default_rng(a.seed).choice(len(X_test), n_perm, replace=False)
    Xp, yp = X_test.iloc[idx], np.asarray(y_test)[idx]

    # ---- Measurement 2: single-feature accuracy (the Engelen test) ----------
    single = {}
    for w, col in mapping.items():
        if col is None:
            continue
        t = DecisionTreeClassifier(random_state=a.seed, max_depth=8)
        t.fit(X_train[[col]], y_train)
        single[w] = float((t.predict(X_test[[col]]) == np.asarray(y_test)).mean())
    majority = float(pd.Series(y_test).value_counts(normalize=True).max())
    print(f"[{a.dataset}] majority-class baseline = {majority:.4f}", flush=True)
    print(f"[{a.dataset}] single-feature accuracy = "
          f"{json.dumps({k: round(v,4) for k,v in single.items()})}", flush=True)

    _LOGF = open(os.path.join(OUT, f"progress_{os.path.basename(__file__)}.{a.dataset}.log"), "a", buffering=1)
    def _log(m):
        print(m, flush=True); _LOGF.write(m + "\n")

    _only = [s for s in a.models.split(",") if s]
    rows = []
    for name, model in build_models(a.seed).items():
        if _only and name not in _only:
            continue
        t0 = time.time()
        model.fit(X_train, y_train)
        base_acc = float((model.predict(Xp) == yp).mean())

        # ---- Measurement 1: permutation importance --------------------------
        pi = permutation_importance(model, Xp, yp, n_repeats=a.n_repeats,
                                    random_state=a.seed, n_jobs=1,
                                    scoring="accuracy")
        order = np.argsort(-pi.importances_mean)
        rank_of = {cols[j]: int(r + 1) for r, j in enumerate(order)}

        # ---- Measurement 3: global SHAP importance --------------------------
        bg = X_train.sample(n=min(200, len(X_train)), random_state=a.seed)
        expl = explainer_for(name, model, bg)
        sp = StratifiedShuffleSplit(n_splits=1, test_size=min(a.shap_sample, 500),
                                    random_state=a.seed)
        for _, si in sp.split(X_test, y_test):
            Xs = X_test.iloc[si]
        sv = expl.shap_values(Xs)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            gm = np.abs(sv).mean(axis=(0, 2))          # (n,d,K) -> d
        elif isinstance(sv, list):
            gm = np.mean([np.abs(np.asarray(s)).mean(axis=0) for s in sv], axis=0)
        else:
            gm = np.abs(sv).mean(axis=0)
        gm = np.asarray(gm).ravel()
        shap_rank = {cols[j]: int(r + 1) for r, j in enumerate(np.argsort(-gm))}

        for w, col in mapping.items():
            if col is None:
                continue
            j = cols.index(col)
            rows.append(dict(
                dataset=a.dataset, model=name, feature=w, column=col,
                d=len(cols), base_accuracy=round(base_acc, 4),
                perm_drop=float(pi.importances_mean[j]),
                perm_sd=float(pi.importances_std[j]),
                perm_rank=rank_of[col],
                shap_global=float(gm[j]), shap_rank=shap_rank[col],
                single_feature_acc=single.get(w), majority_baseline=round(majority, 4),
            ))
        print(f"  {name}: base={base_acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        for r in rows[-4:]:
            print(f"     {r['feature']:32s} perm_drop={r['perm_drop']:+.5f} "
                  f"(rank {r['perm_rank']}/{r['d']})  shap_rank={r['shap_rank']}/{r['d']}", flush=True)

    df = pd.DataFrame(rows)
    suffix = ("_" + "_".join(_only)) if _only else ""
    p = os.path.join(OUT, f"feature_relevance_{a.dataset}_seed{a.seed}{suffix}.csv")
    df.to_csv(p, index=False)
    print(f"\nwrote {p}", flush=True)


if __name__ == "__main__":
    main()
