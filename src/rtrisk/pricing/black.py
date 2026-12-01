"""Black-76 in total-standard-deviation form.

Everything is undiscounted (forward prices) and parameterised by the total standard deviation
s = sigma * sqrt(T), so no day-count convention enters the pricing: the smile is fitted and used
in total-variance space w = s^2, and T is only needed to quote an annualised vol for display.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def npdf(x):
    return np.exp(-0.5 * np.square(x)) / SQRT_2PI


def d1_d2(F, K, s):
    k = np.log(K / F)
    d1 = -k / s + 0.5 * s
    return d1, d1 - s


def call(F, K, s):
    d1, d2 = d1_d2(F, K, s)
    return F * ndtr(d1) - K * ndtr(d2)


def put(F, K, s):
    d1, d2 = d1_d2(F, K, s)
    return K * ndtr(-d2) - F * ndtr(-d1)


def vega_s(F, K, s):
    """d(price)/ds, identical for calls and puts: F*phi(d1) = K*phi(d2)."""
    _, d2 = d1_d2(F, K, s)
    return K * npdf(d2)


def digital_flat(F, K, s):
    """P(S_T >= K) with no smile: N(d2)."""
    return ndtr(d1_d2(F, K, s)[1])


def implied_stdev(price, F, K, is_call, lo: float = 1e-7, hi: float = 2.0, iters: int = 64):
    """Vectorised bisection for the total stdev s that reproduces an undiscounted price.

    Returns NaN where the price is outside the no-arbitrage bounds (below intrinsic or above
    the asset/strike), so bad quotes drop out instead of producing garbage vols.
    """
    price, F, K = (np.asarray(x, dtype=float) for x in (price, F, K))
    is_call = np.asarray(is_call, dtype=bool)
    price, F, K, is_call = np.broadcast_arrays(price, F, K, is_call)
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = np.where(is_call, F, K)
    valid = np.isfinite(price) & (price > intrinsic) & (price < upper)

    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        model = np.where(is_call, call(F, K, mid), put(F, K, mid))
        too_high = model > price
        b = np.where(too_high, mid, b)
        a = np.where(too_high, a, mid)
    out = 0.5 * (a + b)
    return np.where(valid, out, np.nan)
