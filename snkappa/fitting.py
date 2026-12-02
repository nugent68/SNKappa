"""Weighted regression helpers shared by the batch scripts and the paper.

np.polyfit's weight convention: w multiplies the UNSQUARED residual, i.e. it
minimizes sum_i (w_i (y_i - p(x_i)))^2. Inverse-variance weighting therefore
requires w = 1/sigma (NOT 1/sigma^2, which silently applies sigma^-4 weights
and over-weights the lowest-error points).

Cell fixed effects. The Hubble residuals are de-meaned within
source-redshift cells (Delta z_s = 0.05, per compilation), so the
regressor must be projected onto the same cells: de-meaning the response
alone leaves the between-cell variance of kappa in the denominator of the
slope and attenuates it. Every helper therefore takes `cells` (one label
per supernova); when given, the fit carries a free intercept per cell,
i.e. x and y are both inverse-variance de-meaned within cells on the
sample being fit (re-done inside every bootstrap resample).
"""

from __future__ import annotations

import numpy as np


def cell_codes(cells):
    """Dense integer codes 0..K-1 for arbitrary cell labels."""
    return np.unique(np.asarray(cells), return_inverse=True)[1]


def demean_cells(v, sigma, cells):
    """Subtract the inverse-variance weighted mean of v within each cell.
    v may be 1-D or (n, k)."""
    v = np.asarray(v, dtype=float)
    w = 1.0 / np.asarray(sigma, dtype=float) ** 2
    codes = cell_codes(cells)
    sw = np.bincount(codes, w)
    if v.ndim == 1:
        return v - (np.bincount(codes, w * v) / sw)[codes]
    out = v.copy()
    for j in range(v.shape[1]):
        out[:, j] -= (np.bincount(codes, w * v[:, j]) / sw)[codes]
    return out


def _fe_slope(x, y, w, codes):
    """Slope of y on x with a free intercept per cell (w = 1/sigma^2)."""
    codes = np.unique(codes, return_inverse=True)[1]
    sw = np.bincount(codes, w)
    xd = x - (np.bincount(codes, w * x) / sw)[codes]
    yd = y - (np.bincount(codes, w * y) / sw)[codes]
    return float(np.sum(w * xd * yd) / np.sum(w * xd * xd))


def weighted_slope(x, y, sigma, cells=None):
    """Inverse-variance weighted linear fit; returns (slope, intercept).
    With `cells` the intercept is free per cell and 0.0 is returned in
    its place."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if cells is not None:
        return _fe_slope(x, y, 1.0 / sigma ** 2, cell_codes(cells)), 0.0
    b, a = np.polyfit(x, y, 1, w=1.0 / sigma)
    return float(b), float(a)


def fe_coeffs(X, y, sigma, cells):
    """Inverse-variance WLS coefficients of y on the columns of X with a
    free intercept per cell."""
    Xd = demean_cells(np.asarray(X, float), sigma, cells)
    yd = demean_cells(y, sigma, cells)
    w = 1.0 / np.asarray(sigma, dtype=float)
    beta, *_ = np.linalg.lstsq(Xd * w[:, None], yd * w, rcond=None)
    return beta


def permutation_slopes(x, y, sigma, cells, n_perm, rng, batch=1000,
                       paired=False):
    """Null distribution of the cell-fixed-effects slope under shuffles
    within each cell. Returns the n_perm null slopes.

    paired=False: y is shuffled among supernovae while x and the weights
    stay in place (the spatial structure of kappa is preserved). Where
    the uncertainties differ within a cell this moves residuals onto
    weights that are not theirs, which widens the null: conservative.

    paired=True: each residual moves together with its own uncertainty,
    i.e. x is shuffled against fixed (y, sigma) pairs. This is the exact
    permutation test of "x independent of (y, sigma) within cells".
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = 1.0 / np.asarray(sigma, dtype=float) ** 2
    codes = cell_codes(cells)
    sw = np.bincount(codes, w)
    order = np.argsort(codes, kind="stable")
    cs = codes[order].astype(float)
    if paired:
        yd = y - (np.bincount(codes, w * y) / sw)[codes]
        ws, xs = w[order], x[order]
        wy = (w * yd)[order]
        starts = np.flatnonzero(np.r_[True, np.diff(codes[order]) != 0])
        out = np.empty(n_perm)
        for k0 in range(0, n_perm, batch):
            nb = min(batch, n_perm - k0)
            idx = np.argsort(cs[None, :] + rng.random((nb, cs.size)), axis=1)
            xp = xs[idx]
            # sum_w xd yd = sum_w x yd (yd is weighted-mean-free per cell);
            # sum_w xd^2 = sum_w x^2 - sum_cells (sum_w x)^2 / W_cell
            swx = np.add.reduceat(xp * ws[None, :], starts, axis=1)
            den = (xp * xp) @ ws - (swx * swx / sw[None, :]).sum(axis=1)
            out[k0:k0 + nb] = (xp @ wy) / den
        return out
    xd = x - (np.bincount(codes, w * x) / sw)[codes]
    ys = y[order]
    g = (w * xd)[order] / np.sum(w * xd * xd)
    out = np.empty(n_perm)
    for k0 in range(0, n_perm, batch):
        nb = min(batch, n_perm - k0)
        # integer cell code + uniform key: sorting shuffles within cells
        idx = np.argsort(cs[None, :] + rng.random((nb, cs.size)), axis=1)
        out[k0:k0 + nb] = ys[idx] @ g
    return out


def gls_coeffs(X, y, C, cho=None):
    """Generalized least squares for an arbitrary design matrix X with
    Cov(y) = C. Returns (beta, cov_beta). Pass a precomputed
    scipy cho_factor via `cho` to reuse the factorization (e.g. inside
    permutation loops)."""
    import scipy.linalg as sla
    X = np.asarray(X, float); y = np.asarray(y, float)
    cf = sla.cho_factor(np.asarray(C, float), lower=True) \
        if cho is None else cho
    CiX = sla.cho_solve(cf, X)
    A = X.T @ CiX
    beta = np.linalg.solve(A, CiX.T @ y)
    return beta, np.linalg.inv(A)


def gls_slope(x, y, C, cells=None):
    """Generalized least squares slope with intercept: y = b x + a,
    Cov(y) = C (full matrix). Returns (b, sigma_b) from the parameter
    covariance (X^T C^-1 X)^-1 via Cholesky solves. With C diagonal this
    reproduces the weighted fit exactly; with the released SN stat+syst
    covariance it is the fit the compilations' READMEs require. With
    `cells` the single intercept is replaced by one per cell (the
    covariance-weighted projection onto the cells)."""
    x = np.asarray(x, float)
    if cells is None:
        D = np.ones((x.size, 1))
    else:
        codes = cell_codes(cells)
        D = np.zeros((x.size, codes.max() + 1))
        D[np.arange(x.size), codes] = 1.0
    beta, cov_p = gls_coeffs(np.column_stack([x, D]), y, C)
    return float(beta[0]), float(np.sqrt(cov_p[0, 0]))


def two_component_slopes(x1, x2, y, sigma, rng, n_boot=2000, cells=None):
    """Weighted fit y = b1*x1 + b2*x2 + c (rows scaled by 1/sigma, i.e.
    inverse-variance WLS); returns ((b1, err1), (b2, err2)) with bootstrap
    errors. Used to fit separate lensing amplitudes for the galaxy-halo
    and cluster tiers of the convergence prediction. With `cells`, c is
    free per cell."""
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    w = 1.0 / sigma
    codes = None if cells is None else cell_codes(cells)
    X = np.column_stack([x1, x2] if cells is not None
                        else [x1, x2, np.ones_like(x1)])

    def solve(Xs, ys, ws, cs=None):
        if cs is not None:
            return fe_coeffs(Xs, ys, 1.0 / ws, cs)
        beta, *_ = np.linalg.lstsq(Xs * ws[:, None], ys * ws, rcond=None)
        return beta

    b = solve(X, y, w, codes)
    n = y.size
    boot = np.empty((n_boot, 2))
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        boot[k] = solve(X[i], y[i], w[i],
                        None if codes is None else codes[i])[:2]
    return ((float(b[0]), float(boot[:, 0].std())),
            (float(b[1]), float(boot[:, 1].std())))


def bootstrap_slope(x, y, sigma, rng, n_boot=2000, cells=None):
    """(slope, bootstrap error) for the inverse-variance weighted fit;
    with `cells`, the fit with a free intercept per cell."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = 1.0 / np.asarray(sigma, dtype=float)
    n = x.size
    boot = np.empty(n_boot)
    if cells is not None:
        codes = cell_codes(cells)
        w2 = w * w
        b = _fe_slope(x, y, w2, codes)
        for k in range(n_boot):
            i = rng.integers(0, n, n)
            boot[k] = _fe_slope(x[i], y[i], w2[i], codes[i])
        return b, float(boot.std())
    b = float(np.polyfit(x, y, 1, w=w)[0])
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        boot[k] = np.polyfit(x[i], y[i], 1, w=w[i])[0]
    return b, float(boot.std())
