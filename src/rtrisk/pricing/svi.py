"""Raw SVI smile (Gatheral 2004) in total-variance space and the digital prices it implies.

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2)),   k = ln(K / F)

Fitting is done in normalised coordinates x = k / s0, y = w / s0^2 (s0 = ATM total stdev), which
keeps the problem well-conditioned from a 5-minute 0DTE smile to a 7-day one. The map back to raw
parameters is exact: a = s0^2 a~, b = s0 b~, m = s0 m~, sigma = s0 sigma~, rho unchanged.

Digital (cash-or-nothing call, undiscounted) with the smile:
    P(S_T >= K) = -dC/dK = N(d2) - phi(d2) * w'(k) / (2 sqrt(w)),   d2 = -k/sqrt(w) - sqrt(w)/2
The second term is the skew correction: with SPX's negative skew (w' < 0 near the money) it makes
an up-digital worth more than N(d2).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .black import npdf

PARAMS = ("a", "b", "rho", "m", "sigma")
X0 = np.array([0.5, 0.5, -0.5, 0.2, 1.0])  # normalised default start: w~(0) ~ 1
LOWER = np.array([-10.0, 0.0, -0.999, -10.0, 1e-3])
UPPER = np.array([10.0, 50.0, 0.999, 10.0, 20.0])


def w(p, k):
    a, b, rho, m, sig = p
    d = k - m
    return a + b * (rho * d + np.sqrt(d * d + sig * sig))


def w1(p, k):
    _, b, rho, m, sig = p
    d = k - m
    return b * (rho + d / np.sqrt(d * d + sig * sig))


def w2(p, k):
    _, b, _, m, sig = p
    d = k - m
    return b * sig * sig / (d * d + sig * sig) ** 1.5


def g(p, k):
    """Gatheral's butterfly function; the implied density is >= 0 iff g(k) >= 0."""
    ww, d1w, d2w = w(p, k), w1(p, k), w2(p, k)
    return (1 - k * d1w / (2 * ww)) ** 2 - d1w ** 2 / 4 * (1 / ww + 0.25) + d2w / 2


def digital(p, k):
    """Undiscounted P(S_T >= K) for k = ln(K/F); k = -inf gives 1, +inf gives 0.

    p may hold arrays (one parameter set per row) that broadcast against k.
    """
    k = np.asarray(k, dtype=float)
    kf = np.where(np.isfinite(k), k, 0.0)
    s = np.sqrt(np.maximum(w(p, kf), 1e-300))
    d2 = -kf / s - 0.5 * s
    val = ndtr(d2) - npdf(d2) * w1(p, kf) / (2 * s)
    val = np.where(np.isposinf(k), 0.0, val)
    return np.where(np.isneginf(k), 1.0, val)


def to_raw(pn, s0: float) -> np.ndarray:
    a, b, rho, m, sig = pn
    return np.array([s0 * s0 * a, s0 * b, rho, s0 * m, s0 * sig])


def to_norm(p, s0: float) -> np.ndarray:
    a, b, rho, m, sig = p
    return np.array([a / (s0 * s0), b / s0, rho, m / s0, sig / s0])


def fit(x, y, err, x0=None, err_floor: float = 0.01):
    """Weighted robust least squares of normalised SVI to (x, y) points.

    err is the half bid/ask spread expressed in y units; points are weighted by 1/err so wide
    quotes count less, and a soft-L1 loss limits the pull of stale or off-market quotes.
    A penalty keeps the minimum variance a + b*sigma*sqrt(1-rho^2) non-negative.
    Returns (normalised params, result).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    e = np.maximum(np.asarray(err, float), err_floor)

    def resid(p):
        a, b, rho, _, sig = p
        r = (w(p, x) - y) / e
        min_var = a + b * sig * np.sqrt(1 - rho * rho)
        return np.append(r, 100.0 * max(0.0, -min_var))

    def jac(p):
        a, b, rho, m, sig = p
        d = x - m
        R = np.sqrt(d * d + sig * sig)
        J = np.empty((len(x) + 1, 5))
        J[:-1, 0] = 1.0
        J[:-1, 1] = rho * d + R
        J[:-1, 2] = b * d
        J[:-1, 3] = -b * (rho + d / R)
        J[:-1, 4] = b * sig / R
        J[:-1] /= e[:, None]
        q = np.sqrt(1 - rho * rho)
        J[-1] = 0.0
        if a + b * sig * q < 0:
            J[-1] = -100.0 * np.array([1.0, sig * q, -b * sig * rho / q, 0.0, b * q])
        return J

    kw = dict(jac=jac, bounds=(LOWER, UPPER), loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=400)
    start = np.clip(X0 if x0 is None else np.asarray(x0, float), LOWER + 1e-9, UPPER - 1e-9)
    res = least_squares(resid, start, **kw)
    if x0 is not None and res.cost > 0.5 * len(x):  # warm start stuck: retry from the default
        cold = least_squares(resid, X0, **kw)
        if cold.cost < res.cost * 0.98:
            res = cold
    return res.x, res
