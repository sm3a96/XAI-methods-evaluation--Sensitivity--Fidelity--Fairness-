"""
Multi-seed evaluation: sensitivity, class-balanced sensitivity, robustness and fidelity.

Every row is one instance (or one instance and feature). Both explainers see the same noise.
LIME is run three ways so its own sampling can be separated from the effect of the input:
  floor  the same input explained again with a new LIME seed
  ind    perturbed input, new LIME seed   (what a user sees)
  crn    perturbed input, the same LIME seed as the original (input effect only)
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse, time
import joblib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.linear_model import Ridge
from rev_core import (load_split, fitted, FastLime, shap_matrix, compare, pick, explainer_for,
                      MODELS, TARGETS, RES, CACHE)
from rev_data import RAW_DIR
from Fidelity_corrected import _detect_link, _base_vector

S = {}                        # one state per worker process
EPS = 1e-9
TIMING = ("duration", "iat", "active", "idle")
RATES = ("fwd packets/s", "bwd packets/s")
SIZES = ("length of", "packet length", "segment size", "subflow fwd bytes", "subflow bwd bytes", "average packet size")


def light(ds, seed):
    """What a worker needs from the split, stored once so workers never load the full table."""
    p = os.path.join(CACHE, f"light_{ds}_{seed}.joblib")
    if os.path.exists(p):
        return joblib.load(p)
    A, B, ya, yb, names, sc, Ra, Rb = load_split(ds, seed)
    L = dict(cols=list(A.columns), names=names, B=B.values, yb=yb, sc=sc, Rb=Rb.values,
             bg=A.sample(200, random_state=seed), ref=A.sample(min(50000, len(A)), random_state=seed).values,
             med=A.median().values, mean=A.mean().values, lo=Ra.min().values, hi=Ra.max().values,
             integral=np.all(Ra.values == np.round(Ra.values), axis=0))
    joblib.dump(L, p)
    return L


def state(ds, seed, name):
    key = (ds, seed, name)
    if S.get("key") == key:
        return S
    L = light(ds, seed); m = fitted(ds, seed, name)
    if hasattr(m, "n_jobs"):
        m.set_params(n_jobs=1)
    expl = explainer_for(name, m, L["bg"])
    S.clear(); S.update(L)
    S.update(key=key, m=m, K=len(L["names"]), expl=expl, proba=m.predict_proba, lime=FastLime(L["ref"], L["cols"]),
             b_expl=np.asarray(expl.mean).ravel() if name == "LogisticRegression" else L["mean"])
    if ds.startswith("simargl"):
        S["raw_unit"] = simargl_units(L["cols"])
    return S


def simargl_units(cols):
    """The stored SIMARGL file is already standardised. Recover the affine map back to raw units
    from the 571 malware flows, which are in both the raw capture and the stored file."""
    raw = pd.read_csv(os.path.join(RAW_DIR, "Simargl2022", "malware-03-25-2022-17-57-07.csv"))
    b = pd.read_pickle(os.path.join(CACHE, "simargl_balanced_42.pkl"))
    names = pd.read_csv(os.path.join(CACHE, "simargl_classes.csv")).iloc[:, 0].tolist()
    z = b[b["__y"] == names.index("Malware")].sort_values("FLOW_ID"); r = raw.sort_values("FLOW_ID")
    out = {}
    for c in ("FLOW_DURATION_MILLISECONDS", "IN_BYTES", "OUT_BYTES"):
        s, i = np.polyfit(z[c].values, r[c].values.astype(float), 1)
        err = np.abs(z[c].values * s + i - r[c].values).max()
        assert err < 1e-3 * max(1, r[c].max()), (c, err)
        out[c] = (s, i)
    return out


def feature_aware(st, i, n, rel, rng):
    """Jitter that keeps a flow valid: one factor for all times, one for all sizes, rates follow
    the times, whole numbers stay whole, values stay in the training range. Ports, flags,
    protocol, packet counts, window sizes and header lengths are not touched."""
    x = np.repeat(st["Rb"][i][None], n, 0).astype(float)
    t, b = 1 + rng.normal(0, rel, (n, 1)), 1 + rng.normal(0, rel, (n, 1))
    low = [c.lower() for c in st["cols"]]
    if "raw_unit" in st:
        for c, (s, o) in st["raw_unit"].items():
            j = st["cols"].index(c)
            r = np.round((x[:, [j]] * s + o) * (t if "DURATION" in c else b))
            x[:, [j]] = (np.maximum(r, 0) - o) / s
    else:
        for j, c in enumerate(low):
            f = None
            if c in RATES: f = 1 / t
            elif any(k in c for k in TIMING): f = t
            elif "variance" in c: f = b ** 2
            elif any(k in c for k in SIZES) and "header" not in c: f = b
            if f is not None:
                v = x[:, [j]] * f
                x[:, [j]] = np.round(v) if st["integral"][j] else v
        x = np.clip(x, np.minimum(st["lo"], st["Rb"][i]), np.maximum(st["hi"], st["Rb"][i]))
    return (x - st["sc"].mean_) / st["sc"].scale_


def agg(rows, prefix):
    d = pd.DataFrame(rows)
    out = {f"{prefix}_{c}": float(np.nanmean(d[c])) if d[c].notna().any() else np.nan for c in d}
    out[f"{prefix}_sd"] = float(np.std(d["mad"], ddof=1)) if len(d) > 1 else np.nan
    return out


def sens_one(ds, seed, name, i, P, R, kinds):
    st = state(ds, seed, name); x = st["B"][i]; d = len(x)
    p0 = st["proba"](x[None])[0]; c = int(p0.argmax())
    s0 = shap_matrix(st["expl"], x)[0]
    base = 10_000 * (seed * 1000 + i % 1000)
    base = (base + i) % (2**31 - 10_000_000)
    l0 = st["lime"](x, st["proba"], base)
    floor = agg([compare(l0, st["lime"](x, st["proba"], base + 1 + r), c) for r in range(R)], "floor")
    rows = []
    for kind in kinds:
        rng = np.random.default_rng([seed, i, {"gauss": 0, "real1": 1, "real05": 2}[kind]])
        n = P if kind == "gauss" else min(P, 20)
        X = x + rng.normal(0, 0.01, (n, d)) if kind == "gauss" else \
            feature_aware(st, i, n, {"real1": 0.01, "real05": 0.05}[kind], rng)
        Pp = st["proba"](X); same = Pp.argmax(1) == c
        G = shap_matrix(st["expl"], X)
        sh = [compare(s0, G[q], c) for q in range(n)]
        ind = [compare(l0, st["lime"](X[q], st["proba"], base + 1000 + q), c) for q in range(n)]
        crn = [compare(l0, st["lime"](X[q], st["proba"], base), c) for q in range(n)] if kind == "gauss" and R > 5 else None
        rec = dict(ds=ds, seed=seed, model=name, kind=kind, instance=i, y=int(st["yb"][i]), pred=c, n=n,
                   n_same=int(same.sum()), tv=float(0.5 * np.abs(Pp - p0).sum(1).mean()),
                   dp_pred=float(np.abs(Pp[:, c] - p0[c]).mean()), moved=float((np.abs(X - x) > 1e-12).any(1).mean()))
        rec.update(agg(sh, "shap")); rec.update(agg(ind, "lime")); rec.update(floor)
        if crn: rec.update(agg(crn, "crn"))
        for lab, mask in (("same", same), ("diff", ~same)):
            for nm, L in (("shap", sh), ("lime", ind)):
                v = [L[q]["cs"] for q in np.flatnonzero(mask)]; w = [L[q]["cs_pred"] for q in np.flatnonzero(mask)]
                rec[f"{nm}_cs_{lab}"] = float(np.nanmean(v)) if len(v) else np.nan
                rec[f"{nm}_cs_pred_{lab}"] = float(np.nanmean(w)) if len(w) else np.nan
        rows.append(rec)
    return rows


def rob_one(ds, seed, name, i):
    st = state(ds, seed, name); x = st["B"][i]; rows = []
    p0 = st["proba"](x[None])[0]; c = int(p0.argmax())
    s0 = shap_matrix(st["expl"], x)[0]; base = (seed * 100_003 + i * 17) % (2**31 - 100)
    l0 = st["lime"](x, st["proba"], base)
    fl = compare(l0, st["lime"](x, st["proba"], base + 7), c)
    for f in TARGETS[ds]:
        j = st["cols"].index(f); xm = x.copy(); xm[j] = st["med"][j]
        p1 = st["proba"](xm[None])[0]
        rec = dict(ds=ds, seed=seed, model=name, feature=f, instance=i, y=int(st["yb"][i]), pred=c,
                   changed=bool(abs(xm[j] - x[j]) > 1e-12), flip=bool(p1.argmax() != c),
                   tv=float(0.5 * np.abs(p1 - p0).sum()), dp_pred=float(abs(p1[c] - p0[c])), floor_cs=fl["cs"])
        rec.update({f"shap_{k}": v for k, v in compare(s0, shap_matrix(st["expl"], xm)[0], c).items()})
        rec.update({f"lime_{k}": v for k, v in compare(l0, st["lime"](xm, st["proba"], base + 1), c).items()})
        rec.update({f"crn_{k}": v for k, v in compare(l0, st["lime"](xm, st["proba"], base), c).items()})
        rows.append(rec)
    return rows


def repair(Z):
    Q = np.clip(Z, 0, None)
    return Q / np.clip(Q.sum(1, keepdims=True), EPS, None)


def kl(P, Q, eps=EPS):
    p, q = np.clip(P, eps, None), np.clip(Q, eps, None)
    return (p * (np.log(p) - np.log(q))).sum(1)


def fid_one(ds, seed, name, i, pos, sigma=0.05, n=100):
    st = state(ds, seed, name); x = st["B"][i][None]; d = x.shape[1]; K = st["K"]
    rng = np.random.default_rng(seed + pos)                 # the paper's per-instance seed
    Xf, Xe = x + rng.normal(0, sigma, (n, d)), x + rng.normal(0, sigma, (n, d))
    P, p0 = st["proba"](Xe), st["proba"](x)[0]
    w = np.exp(-(np.linalg.norm(Xf - x, axis=1) ** 2) / d)
    L = Ridge(alpha=1.0).fit(Xf, st["proba"](Xf), sample_weight=w).predict(Xe)
    phi = shap_matrix(st["expl"], x)[0]
    anchor = _base_vector(st["expl"], K) + phi.sum(0); link = _detect_link(anchor, p0)
    rec = dict(ds=ds, seed=seed, model=name, instance=i, y=int(st["yb"][i]), pred=int(p0.argmax()), K=K, link=link)

    def shap_raw(b, tol):
        den = x[0] - b; ok = np.abs(den) > tol
        W = np.zeros((d, K)); W[ok] = phi[ok] / den[ok, None]
        Z = anchor + (Xe - x) @ W
        return (Z, repair(Z)) if link == "identity" else (softmax(Z, 1), softmax(Z, 1))

    def score(tag, Q, raw=None):
        a = np.abs(P - Q); k = kl(P, Q)
        rec.update({f"{tag}_nf": 1 - a.mean(), f"{tag}_tvf": 1 - 0.5 * a.sum(1).mean(), f"{tag}_kl": k.mean(),
                    f"{tag}_kl_eps3": kl(P, Q, 1e-3).mean(), f"{tag}_agree": (P.argmax(1) == Q.argmax(1)).mean()})
        if raw is not None:
            rec.update({f"{tag}_neg": (raw < -1e-9).any(1).mean(), f"{tag}_over": (raw > 1 + 1e-9).any(1).mean(),
                        f"{tag}_sumoff": (np.abs(raw.sum(1) - 1) > 1e-6).mean(),
                        f"{tag}_clipped_mass": np.clip(-raw, 0, None).sum(1).mean(),
                        f"{tag}_tvf_raw": 1 - 0.5 * np.abs(P - raw).sum(1).mean()})

    Z, Q = shap_raw(st["b_expl"], 1e-6); score("shap", Q, Z)
    score("shap_sub", shap_raw(st["mean"], 1e-6)[1])        # training mean for every model
    for tol in (0.01, 0.1, 0.5):
        score(f"shap_t{tol}", shap_raw(st["b_expl"], tol)[1])
    rec["near_zero"] = float((np.abs(x[0] - st["b_expl"]) < 0.01).mean())
    score("lime", repair(L), L)
    score("const", np.repeat(p0[None], n, 0))               # the trivial surrogate that never moves
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--parts", default="sens,cls,rob,fid"); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--jobs", type=int, default=15); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--P", type=int, default=50); ap.add_argument("--R", type=int, default=10); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for seed in map(int, a.seeds.split(",")):
        A, B, ya, yb, names, *_ = load_split(a.ds, seed)
        light(a.ds, seed)
        for name in a.models.split(","):
            fitted(a.ds, seed, name, A.values, ya)
            for part in a.parts.split(","):
                out = os.path.join(RES, f"rev_{part}_{a.ds}_{seed}_{name}{a.tag}.csv")
                if os.path.exists(out): continue
                t = time.time()
                if part == "cls":
                    r = np.random.default_rng(seed)
                    idx = np.concatenate([r.permutation(np.flatnonzero(yb == k))[:15] for k in range(len(names))])
                else:
                    idx = pick(yb, {"sens": 150, "rob": 250, "fid": 1000}[part], seed)
                if a.limit: idx = idx[:a.limit]
                run = Parallel(n_jobs=a.jobs, batch_size=max(1, len(idx) // (a.jobs * 3)))
                if part == "sens":
                    rows = sum(run(delayed(sens_one)(a.ds, seed, name, int(i), a.P, a.R, ("gauss", "real1", "real05")) for i in idx), [])
                elif part == "cls":
                    rows = sum(run(delayed(sens_one)(a.ds, seed, name, int(i), 20, 5, ("gauss",)) for i in idx), [])
                elif part == "rob":
                    rows = sum(run(delayed(rob_one)(a.ds, seed, name, int(i)) for i in idx), [])
                else:
                    rows = run(delayed(fid_one)(a.ds, seed, name, int(i), q) for q, i in enumerate(idx))
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"{a.ds} seed {seed} {name} {part}: {len(rows)} rows {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
