"""Fidelity of local surrogates, scored on held-out points.

Both surrogates are built from one explanation at x and scored on perturbations that neither
was fitted on. The SHAP surrogate keeps the attributions at x fixed, because adding the
attributions of each new point returns the detector's own output (local accuracy) and cannot
disagree with it. The link follows the output space of the explainer. The original protocol is
kept in this module as well, so that the two can be compared."""

import numpy as np

from scipy.special import softmax
from sklearn.linear_model import Ridge


__all__ = [
    "shap_local_linear",
    "fidelity_holdout",
    "legacy_shap_fidelity",
]

_EPS = 1e-9


def _as_class_list(sv, n_classes_hint=None):
    """Normalise the several shapes shap returns into a list of (n, d) arrays."""
    if isinstance(sv, list):
        return [np.asarray(a, dtype=float) for a in sv]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:                       # (n, d, K)
        return [sv[:, :, c] for c in range(sv.shape[2])]
    if sv.ndim == 2:                       # (n, d) binary
        return [-sv, sv]
    raise ValueError(f"unexpected shap_values shape {sv.shape}")


def _base_vector(explainer, n_classes):
    b = np.asarray(explainer.expected_value, dtype=float).ravel()
    if b.size == 1 and n_classes == 2:
        return np.array([-b[0], b[0]])
    if b.size < n_classes:
        b = np.pad(b, (0, n_classes - b.size))
    return b[:n_classes]


def _detect_link(scores, proba_at_x):
    """
    Decide whether the explainer's additive scores live in probability space or
    in margin/logit space, by checking which mapping reproduces predict_proba(x).
    Returns 'identity' or 'softmax'. This replaces the unconditional softmax.
    """
    s = np.asarray(scores, dtype=float).ravel()
    p = np.asarray(proba_at_x, dtype=float).ravel()
    if np.abs(s - p).max() < 1e-3:
        return "identity"
    if np.abs(softmax(s) - p).max() < 1e-3:
        return "softmax"
    # Fall back on the space that is at least normalised.
    return "identity" if abs(s.sum() - 1.0) < 1e-2 else "softmax"


def _apply(link, z):
    z = np.atleast_2d(z)
    if link == "identity":
        z = np.clip(z, 0.0, None)
        return z / np.clip(z.sum(axis=1, keepdims=True), _EPS, None)
    return softmax(z, axis=1)


def shap_local_linear(explainer, x_row, background_mean, proba_at_x):
    """
    Build a local linear predictor from ONE SHAP explanation computed at x.

    phi_{j,c} is the contribution of feature j to class c at x. Reading SHAP as a
    local linear model gives slope  w_{j,c} = phi_{j,c} / (x_j - b_j), which for
    LinearExplainer recovers the model coefficient exactly. Features sitting on
    the background value carry no identifiable slope and are given zero.

    Returns (anchor_scores, slopes, link) where the surrogate is
        g(x~) = link( anchor + slopes^T (x~ - x) )
    and g(x) == predict_proba(x) by construction.
    """
    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    try:
        sv = explainer.shap_values(x, check_additivity=False)
    except TypeError:
        sv = explainer.shap_values(x)
    sv_list = _as_class_list(sv)
    K = len(sv_list)
    base = _base_vector(explainer, K)

    anchor = np.array([base[c] + sv_list[c][0].sum() for c in range(K)], dtype=float)
    link = _detect_link(anchor, proba_at_x)

    denom = x.ravel() - np.asarray(background_mean, dtype=float).ravel()
    safe = np.abs(denom) > 1e-6
    slopes = np.zeros((x.shape[1], K), dtype=float)
    for c in range(K):
        phi = sv_list[c][0]
        slopes[safe, c] = phi[safe] / denom[safe]
    return anchor, slopes, link


def _distributional(P_true, P_sur):
    """
    Distributional fidelity, corrected.

    The manuscript defined DF from the raw cross-entropy,
        DF = 1 - (1/log K) * H(P_true, P_sur).
    Cross-entropy of a distribution with itself is its entropy, not zero, so under
    that definition a PERFECT surrogate scores 1 - H(P_true)/log K. The score is
    then governed by how confident the detector is rather than by how well the
    explanation reproduces it: a near-deterministic detector scores near 1 whatever
    the surrogate does, and an uncertain one is penalised even when the surrogate is
    exact. Verified: _distributional_legacy(P, P) = 0.27 for a three-class P.

    We use the KL divergence instead, which is the cross-entropy with the true
    distribution's own entropy removed:
        DF = 1 - KL(P_true || P_sur) / log K
    A surrogate that reproduces the detector exactly scores 1.0 on any detector, and
    the worst case (all mass on the wrong class) scores 0.
    """
    K = P_true.shape[1]
    p = np.clip(P_true, _EPS, None)
    q = np.clip(P_sur, _EPS, None)
    kl = (p * (np.log(p) - np.log(q))).sum(axis=1)
    return 1.0 - float(kl.mean()) / np.log(K)


def _distributional_legacy(P_true, P_sur):
    """The superseded DF definition, kept for comparison."""
    K = P_true.shape[1]
    ce = -(P_true * np.log(np.clip(P_sur, _EPS, None))).sum(axis=1)
    return 1.0 - float(ce.mean()) / np.log(K)


def fidelity_holdout(
    model, shap_explainer, x_row, background_mean,
    sigma=0.01, n_fit=100, n_eval=100, kernel_width=None, seed=0,
):
    """
    Symmetric neighbourhood fidelity for SHAP and LIME.

    Both surrogates are built from information available at x only, then scored
    on `n_eval` held-out perturbations that neither surrogate was fitted on.
    Returns {'shap': NF, 'lime': NF} with NF = 1 - MAE over classes.
    """
    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    d = x.shape[1]
    rng = np.random.default_rng(seed)

    X_fit = x + rng.normal(0, sigma, size=(n_fit, d))
    X_eval = x + rng.normal(0, sigma, size=(n_eval, d))

    P_eval = np.asarray(model.predict_proba(X_eval), dtype=float)
    p_at_x = np.asarray(model.predict_proba(x), dtype=float).ravel()

    # ---- SHAP: one explanation at x, extrapolated to the held-out points ----
    anchor, slopes, link = shap_local_linear(shap_explainer, x, background_mean, p_at_x)
    shap_scores = anchor[None, :] + (X_eval - x) @ slopes
    P_shap = _apply(link, shap_scores)
    nf_shap = 1.0 - np.abs(P_eval - P_shap).mean()
    df_shap = _distributional(P_eval, P_shap)

    # ---- LIME: ridge fitted on X_fit only, scored on X_eval ----
    if kernel_width is None:
        kernel_width = np.sqrt(d)
    w = np.exp(-(np.linalg.norm(X_fit - x, axis=1) ** 2) / (kernel_width ** 2))
    P_fit = np.asarray(model.predict_proba(X_fit), dtype=float)
    P_lime = np.zeros_like(P_eval)
    for c in range(P_eval.shape[1]):
        r = Ridge(alpha=1.0, fit_intercept=True)
        r.fit(X_fit, P_fit[:, c], sample_weight=w)
        P_lime[:, c] = r.predict(X_eval)
    P_lime = np.clip(P_lime, 0.0, None)
    P_lime /= np.clip(P_lime.sum(axis=1, keepdims=True), _EPS, None)
    nf_lime = 1.0 - np.abs(P_eval - P_lime).mean()
    df_lime = _distributional(P_eval, P_lime)

    return {
        "shap": float(np.clip(nf_shap, 0, 1)),
        "lime": float(np.clip(nf_lime, 0, 1)),
        "shap_df": float(np.clip(df_shap, 0, 1)),
        "lime_df": float(np.clip(df_lime, 0, 1)),
        "link": link,
    }


def legacy_shap_fidelity(model, shap_explainer, x_row, sigma=0.01, n_perturb=100, seed=0):
    """
    The ORIGINAL Fidelity.py computation, kept so the defect can be demonstrated
    rather than asserted: recompute SHAP at every perturbed point, sum, softmax
    unconditionally, score in-sample.
    """
    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    rng = np.random.default_rng(seed)
    X_pert = x + rng.normal(0, sigma, size=(n_perturb, x.shape[1]))
    P_true = np.asarray(model.predict_proba(X_pert), dtype=float)
    try:
        sv = shap_explainer.shap_values(X_pert, check_additivity=False)
    except TypeError:
        sv = shap_explainer.shap_values(X_pert)
    sv_list = _as_class_list(sv)
    K = len(sv_list)
    base = _base_vector(shap_explainer, K)
    logits = np.column_stack([base[c] + sv_list[c].sum(axis=1) for c in range(K)])
    P_sur = softmax(logits, axis=1)                      # <-- the unconditional link
    return float(np.clip(1.0 - np.abs(P_true - P_sur).mean(), 0, 1))
