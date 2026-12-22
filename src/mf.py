"""52x52 element-pair matrix completion (low-rank with main effects).

Unseen (A,B) pairs are predictable since each element co-occurs elsewhere; the
bilinear form mu + alpha_a + beta_b + u_a.v_b maps directly to QUBO. ALS + L2.
"""

from __future__ import annotations

import numpy as np


def fit_als(a_idx, b_idx, vals, n_a, n_b, k=6, lam=1.0, iters=60, seed=0):
    """Fit M ~ mu + alpha_a + beta_b + u_a.v_b on observed cells via ALS.

    Returns (mu, alpha, beta, U, V); use predict_matrix for the full matrix.
    """
    a_idx = np.asarray(a_idx)
    b_idx = np.asarray(b_idx)
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        raise ValueError("没有观测格子")

    rng = np.random.default_rng(seed)
    mu = float(vals.mean())
    alpha = np.zeros(n_a)
    beta = np.zeros(n_b)
    U = 0.01 * rng.standard_normal((n_a, k))
    V = 0.01 * rng.standard_normal((n_b, k))

    # precompute row/column groupings of observed indices
    order_a = np.argsort(a_idx, kind="stable")
    order_b = np.argsort(b_idx, kind="stable")
    a_sorted, b_sorted, v_sorted = a_idx[order_a], b_idx[order_a], vals[order_a]
    splits_a = np.searchsorted(a_sorted, np.arange(n_a + 1))
    b_sorted2, a_sorted2, v_sorted2 = b_idx[order_b], a_idx[order_b], vals[order_b]
    splits_b = np.searchsorted(b_sorted2, np.arange(n_b + 1))

    reg = lam * np.eye(k + 1)

    for _ in range(iters):
        # ---- row step: fix V, beta; solve [alpha_a, u_a] per a ----
        for a in range(n_a):
            lo, hi = splits_a[a], splits_a[a + 1]
            if lo == hi:
                alpha[a], U[a] = 0.0, 0.0
                continue
            bs = b_sorted[lo:hi]
            D = np.empty((hi - lo, k + 1))
            D[:, 0] = 1.0
            D[:, 1:] = V[bs]
            t = v_sorted[lo:hi] - beta[bs] - mu
            x = np.linalg.solve(D.T @ D + reg, D.T @ t)
            alpha[a], U[a] = x[0], x[1:]

        # ---- column step: fix U, alpha; solve [beta_b, v_b] per b ----
        for b in range(n_b):
            lo, hi = splits_b[b], splits_b[b + 1]
            if lo == hi:
                beta[b], V[b] = 0.0, 0.0
                continue
            as_ = a_sorted2[lo:hi]
            D = np.empty((hi - lo, k + 1))
            D[:, 0] = 1.0
            D[:, 1:] = U[as_]
            t = v_sorted2[lo:hi] - alpha[as_] - mu
            x = np.linalg.solve(D.T @ D + reg, D.T @ t)
            beta[b], V[b] = x[0], x[1:]

    return mu, alpha, beta, U, V


def predict_matrix(params, n_a, n_b):
    """Full n_a x n_b prediction matrix."""
    mu, alpha, beta, U, V = params
    return mu + alpha[:, None] + beta[None, :] + U @ V.T


def fit_predict(a_idx, b_idx, vals, n_a, n_b, k=6, lam=1.0, iters=60, seed=0):
    params = fit_als(a_idx, b_idx, vals, n_a, n_b, k=k, lam=lam, iters=iters, seed=seed)
    return predict_matrix(params, n_a, n_b), params


def cv_pick_rank(a_idx, b_idx, vals, n_a, n_b, ks=(0, 2, 4, 6, 8, 12), lam=1.0, n_splits=4, seed=0):
    """K-fold CV over observed cells to pick rank and regularization."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(vals))
    folds = np.array_split(perm, n_splits)
    best = None
    log = []
    for k in ks:
        for lm in ([lam] if k == 0 else [lam * 0.3, lam, lam * 3.0]):
            errs = []
            for f in folds:
                mask = np.ones(len(vals), bool)
                mask[f] = False
                params = fit_als(a_idx[mask], b_idx[mask], vals[mask], n_a, n_b,
                                 k=k, lam=max(lm, 1e-6), iters=40)
                pred = predict_matrix(params, n_a, n_b)[a_idx[f], b_idx[f]]
                errs.append(np.mean((vals[f] - pred) ** 2))
            rmse = float(np.sqrt(np.mean(errs)))
            log.append({"k": k, "lam": lm, "cv_rmse": rmse})
            if best is None or rmse < best["cv_rmse"]:
                best = {"k": k, "lam": max(lm, 1e-6), "cv_rmse": rmse}
    return best, log
