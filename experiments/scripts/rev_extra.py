"""Supporting runs. Parts:
lime   LIME variants: default, no discretisation, five times the samples, mean of ten runs
sweep  sensitivity at four noise levels
grid   fidelity at other noise levels, neighbourhood sizes and kernel widths
perf   detector scores per split and per class
cross  CS between the explanations of different instances (does the explanation depend on the input?)
sumprot  score of the summed-attribution protocol"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, time
from itertools import combinations
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from rev_core import load_split, fitted, FastLime, shap_matrix, compare, pick, MODELS, RES
from rev_run import state, repair, _base_vector, _detect_link

DS = tuple(os.environ.get("DS", "cicids,simargl_noid").split(","))
TAG = os.environ.get("TAG", "")      # suffix of the files that hold all datasets
JOBS = int(os.environ.get("JOBS", 6))


def lime_one(ds, seed, name, i, P=10, R=5):
    st = state(ds, seed, name); x = st["B"][i]; pr = st["proba"]; c = int(pr(x[None])[0].argmax())
    if "variants" not in st:
        st["variants"] = dict(default=(st["lime"], 1), no_discretisation=(FastLime(st["ref"], st["cols"], discretize=False), 1),
                              samples_25000=(FastLime(st["ref"], st["cols"], n_samples=25000), 1), mean_of_10=(st["lime"], 10))
    rng = np.random.default_rng([seed, i, 7]); X = x + rng.normal(0, 0.01, (P, len(x))); out = []
    s0 = shap_matrix(st["expl"], x)[0]; G = shap_matrix(st["expl"], X)
    out.append(dict(variant="SHAP", floor=1.0, noise=np.mean([compare(s0, g, c)["cs"] for g in G]), noise_pred=np.mean([compare(s0, g, c)["cs_pred"] for g in G])))
    for v, (L, m) in st["variants"].items():
        k = [(seed * 7919 + i * 104729) % 1_000_000_007]
        def e(z):
            r = 0
            for _ in range(m):
                k[0] += 1; r = r + L(z, pr, k[0])
            return r / m
        a = e(x); f = [compare(a, e(x), c) for _ in range(R)]; n = [compare(a, e(z), c) for z in X]
        out.append(dict(variant=v, floor=np.mean([q["cs"] for q in f]), noise=np.mean([q["cs"] for q in n]), noise_pred=np.mean([q["cs_pred"] for q in n])))
    return [dict(ds=ds, seed=seed, model=name, instance=i, **o) for o in out]


def sweep_one(ds, seed, name, i, P=50):
    st = state(ds, seed, name); x = st["B"][i]; pr = st["proba"]; c = int(pr(x[None])[0].argmax())
    s0 = shap_matrix(st["expl"], x)[0]; b = (seed * 7919 + i * 104729) % 1_000_000_007; l0 = st["lime"](x, pr, b); out = []
    for q, s in enumerate((0.005, 0.01, 0.02, 0.05)):
        X = x + np.random.default_rng([seed, i, q, 3]).normal(0, s, (P, len(x))); G = shap_matrix(st["expl"], X)
        out.append(dict(ds=ds, seed=seed, model=name, instance=i, sigma=s, shap_cs=np.mean([compare(s0, g, c)["cs"] for g in G]),
                        lime_cs=np.mean([compare(l0, st["lime"](z, pr, b + 1 + q * P + j), c)["cs"] for j, z in enumerate(X)])))
    return out


def grid_one(ds, seed, name, i, pos):
    st = state(ds, seed, name); x = st["B"][i][None]; d = x.shape[1]; p0 = st["proba"](x)[0]
    phi = shap_matrix(st["expl"], x)[0]; anchor = _base_vector(st["expl"], st["K"]) + phi.sum(0); link = _detect_link(anchor, p0)
    den = x[0] - st["b_expl"]; ok = np.abs(den) > 1e-6; W = np.zeros((d, st["K"])); W[ok] = phi[ok] / den[ok, None]; out = []
    for par, vals in (("sigma", (0.005, 0.01, 0.02, 0.05)), ("n_perturb", (50, 100, 200)), ("kernel", (0.5, 1.0, 2.0))):
        for v in vals:
            s, n, k = (v if par == "sigma" else 0.05), (v if par == "n_perturb" else 100), (v if par == "kernel" else 1.0)
            rng = np.random.default_rng(seed + pos); Xf, Xe = x + rng.normal(0, s, (n, d)), x + rng.normal(0, s, (n, d))
            P = st["proba"](Xe); w = np.exp(-(np.linalg.norm(Xf - x, axis=1) ** 2) / (k * k * d))
            L = repair(Ridge(alpha=1.0).fit(Xf, st["proba"](Xf), sample_weight=w).predict(Xe))
            Z = anchor + (Xe - x) @ W; Q = repair(Z) if link == "identity" else softmax(Z, 1)
            out.append(dict(ds=ds, seed=seed, model=name, instance=i, param=par, value=v,
                            shap_nf=1 - np.abs(P - Q).mean(), lime_nf=1 - np.abs(P - L).mean()))
    return out


def cross_one(ds, seed, name, idx):
    """Mean CS over all pairs of different instances. A value near the CS under noise means that the explanation hardly depends on x."""
    st = state(ds, seed, name); X = st["B"][idx]; nd = FastLime(st["ref"], st["cols"], discretize=False); pr = st["proba"]; k = seed * 7919
    G = dict(SHAP=[shap_matrix(st["expl"], x)[0] for x in X], default=[st["lime"](x, pr, k + i) for i, x in enumerate(X)],
             no_discretisation=[nd(x, pr, k + i) for i, x in enumerate(X)])
    pr_cls = [int(pr(x[None])[0].argmax()) for x in X]
    return [dict(ds=ds, seed=seed, model=name, variant=v, i=int(idx[a]), j=int(idx[b]), cross=compare(g[a], g[b], pr_cls[a])["cs"], min_scale=nd.ex.scaler.scale_.min())
            for v, g in G.items() for a, b in combinations(range(len(X)), 2)]


def cross(seeds, n):
    jobs = [(ds, s, m, pick(load_split(ds, s)[3], n, s)) for ds in DS for s in seeds for m in MODELS]
    r = sum(Parallel(n_jobs=JOBS, batch_size=1)(delayed(cross_one)(*j) for j in jobs), [])
    pd.DataFrame(r).to_csv(f"{RES}/rev_cross{TAG}.csv", index=False); print("cross", len(r), flush=True)


def run(part, seeds, n):
    fn = dict(lime=lime_one, sweep=sweep_one, grid=grid_one)[part]
    for ds in DS:
        for seed in seeds:
            *_, = load = load_split(ds, seed); yb = load[3]; idx = pick(yb, n, seed)
            for name in MODELS:
                out = os.path.join(RES, f"rev_{part}_{ds}_{seed}_{name}.csv")
                if os.path.exists(out): continue
                t = time.time(); a = lambda p, i: (ds, seed, name, int(i)) + ((p,) if part == "grid" else ())
                r = sum(Parallel(n_jobs=JOBS, batch_size=1)(delayed(fn)(*a(p, i)) for p, i in enumerate(idx)), [])
                pd.DataFrame(r).to_csv(out, index=False); print(part, ds, seed, name, f"{time.time()-t:.0f}s", flush=True)


def perf(seeds):
    rows, cl, sp = [], [], []
    for ds in DS:
        for seed in seeds:
            A, B, ya, yb, names, *_ = load_split(ds, seed)
            idx = pick(yb, 1000, seed); rng = np.random.default_rng(seed)
            for name in MODELS:
                m = fitted(ds, seed, name); p = m.predict(B.values); q = precision_recall_fscore_support(yb, p, average="macro", zero_division=0)
                rows.append(dict(ds=ds, seed=seed, model=name, accuracy=accuracy_score(yb, p), precision=q[0], recall=q[1], f1=q[2]))
                r = precision_recall_fscore_support(yb, p, average=None, labels=range(len(names)), zero_division=0)
                cl += [dict(ds=ds, seed=seed, model=name, label=names[k], recall=r[1][k], f1=r[2][k], n=int(r[3][k])) for k in range(len(names))]
                X = np.repeat(B.values[idx], 100, 0); X = X + rng.normal(0, 0.05, X.shape); P = m.predict_proba(X)
                Q = softmax(P, 1) if name in ("DecisionTree", "RandomForest") else P
                s = 1 - np.abs(P - Q).mean(1).reshape(-1, 100).mean(1)
                sp.append(dict(ds=ds, seed=seed, model=name, summed_nf=s.mean(), sd=s.std(ddof=1)))
            print("perf", ds, seed, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/rev_performance.csv", index=False); pd.DataFrame(cl).to_csv(f"{RES}/rev_performance_class.csv", index=False)
    pd.DataFrame(sp).to_csv(f"{RES}/rev_summed_protocol.csv", index=False)


if __name__ == "__main__":
    part = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]
    perf(seeds) if part == "perf" else cross(seeds, int(sys.argv[3])) if part == "cross" else run(part, seeds, int(sys.argv[3]))
