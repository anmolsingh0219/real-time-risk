"""Valuation, Greeks and scenario revaluation off the fitted SVI smile.

Instruments (all undiscounted; at <= 1 day the discount factor is 1 - O(1e-4)):
  * Kalshi contract paying $1 if lo <= S_T < hi:   value = Up(lo) - Up(hi),  Up(K) = P(S_T >= K)
  * SPX call spread C(K-h) - C(K+h), $100 multiplier: one spread of width 2h = 10 replicates
    1,000 Kalshi "above K" contracts except when the close lands within +/- h of K (pin risk)
  * MES future ($5 per index point): linear delta hedge

The smile state per row is (F, T, SVI params). Bumps:
  dF     forward move. Smile is sticky-moneyness by default (w is a function of k = ln K/F, so the
         smile slides with the forward); sticky="strike" keeps each strike's vol instead.
  dvol   parallel shift of annualised implied vol: s(k) -> s(k) + dvol * sqrt(T)
  dt     time elapsed (years) at constant implied vol: s(k) -> s(k) * sqrt((T - dt) / T);
         at or past expiry, instruments pay their intrinsic value.

Digital with smile, written in total stdev s(k) = sqrt(w(k)):
  Up(K) = N(d2) - phi(d2) * s'(k),   d2 = -k/s - s/2    (s' = w' / 2s; skew term)
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from ..pricing import black, svi

YEAR_MIN = 365.0 * 24 * 60
CS_HALF_WIDTH = 5.0
SPX_MULT = 100.0
MES_MULT = 5.0


def _smile(p, k):
    s = np.sqrt(np.maximum(svi.w(p, k), 1e-300))
    return s, svi.w1(p, k) / (2 * s)


def _bumped_smile(p, k_eval, T, dvol, dt):
    s, s1 = _smile(p, k_eval)
    T1 = np.maximum(T - dt, 0.0)
    scale = np.sqrt(T1 / T)
    return s * scale + dvol * np.sqrt(T1), s1 * scale, T1


def up_prob(K, F, T, p, dF=0.0, dvol=0.0, dt=0.0, sticky: str = "moneyness"):
    """P(S_T >= K) under the (bumped) SVI smile. K may contain +/-inf."""
    K = np.asarray(K, dtype=float)
    F1 = F + dF
    fin = np.isfinite(K)
    Kf = np.where(fin, K, F1)
    k1 = np.log(Kf / F1)
    k_eval = k1 if sticky == "moneyness" else np.log(Kf / F)
    s, s1, T1 = _bumped_smile(p, k_eval, T, dvol, dt)
    live = T1 > 0
    s = np.where(live, np.maximum(s, 1e-12), 1.0)
    d2 = -k1 / s - 0.5 * s
    val = np.where(live, ndtr(d2) - black.npdf(d2) * s1, (F1 >= Kf).astype(float))
    val = np.where(fin, val, np.where(np.isneginf(K), 1.0, 0.0))
    return np.clip(val, 0.0, 1.0)


def kalshi_value(lo, hi, F, T, p, **bump):
    """Fair value of one Kalshi contract ($1 payout) paying if lo <= S_T < hi."""
    return up_prob(lo, F, T, p, **bump) - up_prob(hi, F, T, p, **bump)


def call_value(K, F, T, p, dF=0.0, dvol=0.0, dt=0.0, sticky: str = "moneyness"):
    """Undiscounted call price (index points) under the (bumped) SVI smile."""
    K = np.asarray(K, dtype=float)
    F1 = F + dF
    k1 = np.log(K / F1)
    k_eval = k1 if sticky == "moneyness" else np.log(K / F)
    s, _, T1 = _bumped_smile(p, k_eval, T, dvol, dt)
    live = T1 > 0
    px = black.call(F1, K, np.where(live, np.maximum(s, 1e-12), 1.0))
    return np.where(live, px, np.maximum(F1 - K, 0.0))


def spread_value(K, F, T, p, **bump):
    """$ value of one SPX call spread C(K-h) - C(K+h) (long), $100 multiplier."""
    h = CS_HALF_WIDTH
    return SPX_MULT * (call_value(K - h, F, T, p, **bump) - call_value(K + h, F, T, p, **bump))


def spread_payoff(K, S):
    h = CS_HALF_WIDTH
    return SPX_MULT * (np.maximum(S - K + h, 0.0) - np.maximum(S - K - h, 0.0))


def greeks(value_fn, F, T, p, s0, **kw) -> dict:
    """Bump-and-reprice Greeks of value_fn(F, T, p, **bumps) (vectorised over rows).

    delta  $ per index point          gamma  $ per point^2
    vega   $ per +1 vol point (0.01)  theta  $ per minute (constant implied vol)
    The forward bump is a tenth of the remaining stdev (s0 * F), so it stays meaningful from
    the open (~40 points) to the last minutes (~1 point) without drowning in fit noise.
    """
    h = np.maximum(0.1 * s0 * F, 0.25)
    v0 = value_fn(F=F, T=T, p=p, **kw)
    vu = value_fn(F=F, T=T, p=p, dF=h, **kw)
    vd = value_fn(F=F, T=T, p=p, dF=-h, **kw)
    vv_u = value_fn(F=F, T=T, p=p, dvol=0.005, **kw)
    vv_d = value_fn(F=F, T=T, p=p, dvol=-0.005, **kw)
    vt = value_fn(F=F, T=T, p=p, dt=1.0 / YEAR_MIN, **kw)
    return {"value": v0, "delta": (vu - vd) / (2 * h), "gamma": (vu - 2 * v0 + vd) / h ** 2,
            "vega": vv_u - vv_d, "theta": vt - v0}  # vega: +/-0.5 vol pt bump = per vol point


def params_of(df) -> tuple:
    return tuple(df[c].to_numpy() for c in svi.PARAMS)
