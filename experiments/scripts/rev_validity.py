"""
When does phi_j / (x_j - b_j) equal a local slope? Models whose behaviour is known exactly.

For an additive model f = sum g_j(x_j) with independent background, phi_j = g_j(x_j) - E[g_j(B_j)].
  linear         phi_j / (x_j - b_j) = beta_j when b is the background mean: exact
  additive       in general neither the derivative at x_j nor the secant slope from b_j to x_j
  interaction    the product x1*x2 is shared between features, so neither slope is a derivative
  step (tree)    the derivative is zero almost everywhere, the ratio is not
Exact Shapley values are enumerated over all coalitions with a 200-row background.
"""
import itertools, math, os
import numpy as np, pandas as pd
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rng = np.random.default_rng(42); d = 4; BG = rng.normal(0, 1, (200, d)); XS = rng.normal(0, 1, (200, d))
beta = np.array([1.5, -2.0, 0.7, 0.0])
F = {
 "linear": (lambda X: X @ beta, lambda x: beta),
 "additive_nonlinear": (lambda X: np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.7 * X[:, 2],
                        lambda x: np.array([2 * np.cos(2 * x[0]), 2 * x[1], 0.7, 0.0])),
 "interaction": (lambda X: X[:, 0] * X[:, 1] + 0.7 * X[:, 2], lambda x: np.array([x[1], x[0], 0.7, 0.0])),
 "step": (lambda X: (X[:, 0] > 0).astype(float) + 0.5 * (X[:, 1] > 0.5), lambda x: np.zeros(4)),
}
def shapley(f, x):
    v = {}
    for r in range(d + 1):
        for T in itertools.combinations(range(d), r):
            Z = BG.copy(); Z[:, list(T)] = x[list(T)]; v[T] = f(Z).mean()
    phi = np.zeros(d)
    for j in range(d):
        for T, val in v.items():
            if j not in T:
                w = math.factorial(len(T)) * math.factorial(d - len(T) - 1) / math.factorial(d)
                phi[j] += w * (v[tuple(sorted(T + (j,)))] - val)
    return phi, v[()]
rows = []
for name, (f, grad) in F.items():
    for i, x in enumerate(XS):
        phi, base = shapley(f, x); den = x - BG.mean(0)
        E = x + np.random.default_rng(i).normal(0, 0.05, (100, d)); y, y0 = f(E), f(x[None])[0]
        for tol in (1e-6, 0.01, 0.1):
            w = np.where(np.abs(den) > tol, phi / np.where(den == 0, 1, den), 0.0)
            rows.append(dict(model=name, tol=tol, instance=i, slope_err=np.abs(w - grad(x)).max(),
                 local_err_shap=np.abs(y0 + (E - x) @ w - y).mean(), local_err_gradient=np.abs(y0 + (E - x) @ grad(x) - y).mean(),
                 local_err_constant=np.abs(y0 - y).mean(), max_slope=np.abs(w).max()))
D = pd.DataFrame(rows); D.to_csv(os.path.join(RES, "rev_validity_known_models.csv"), index=False)
print(D.groupby(["model", "tol"])[["slope_err", "local_err_shap", "local_err_gradient", "local_err_constant", "max_slope"]].agg(["median", "max"]).round(4).to_string())
