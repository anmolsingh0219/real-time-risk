"""Minute-by-minute SVI smiles for SPXW expiries, built from Databento 1-minute quotes.

Pipeline for one trading day:
  1. load_chain     quotes + definitions -> one row per (ts, expiry, strike) with call and put bid/ask
  2. estimate_rate  discount rate from put-call parity on the longest expiry (C - P = D (F - K))
  3. forwards       F per (ts, expiry) = median of K + (C - P)/D over the 7 strikes nearest the money
  4. smile_points   out-of-the-money mids -> implied total stdev s(k), with a bid/ask error bar
  5. fit_day        SVI per (ts, expiry), warm-started from the previous minute
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from .. import config, storage
from . import black, svi

log = logging.getLogger(__name__)

DEFAULT_RATE = 0.04        # fallback if parity regression fails; D only matters at the 1e-4 level here
PARITY_STRIKES = 7         # strikes nearest the money used for the forward
MIN_POINTS = 8             # minimum smile points to attempt a fit
FIT_STDEVS = 6.0           # smile points used in the fit (ATM stdevs from the forward);
                           # beyond ~6 the 5-10c lottery quotes add noise, not information
MIN_BID = 0.05             # one SPXW tick. Dropping tick-floor quotes was tested and made
                           # wing arbitrage worse (they anchor the wings), so they stay in
CORE_STDEVS = 3.0         # fit quality is scored within this many ATM stdevs of the forward
YEAR_MINUTES = 365.0 * 24 * 60
SESSION = (9 * 60 + 31, 16 * 60)  # ET minutes of day: first full 1-min bar .. the 4pm close


def expiry_close(expiry: pd.Series) -> pd.Series:
    """16:00 ET on the expiry date (SPXW PM settlement = the official close), as UTC."""
    return (pd.to_datetime(expiry) + pd.Timedelta(hours=16)).dt.tz_localize(config.ET).dt.tz_convert("UTC")


def load_chain(day: date, underlying: str = "SPX") -> pd.DataFrame:
    tag = f"{underlying}_{day:%Y%m%d}"
    qf, dfile = storage.latest_tagged("option_quotes", tag), storage.latest_tagged("option_defs", tag)
    if qf is None or dfile is None:
        raise FileNotFoundError(f"no option quotes/definitions for {tag} (run databento-backfill)")
    q = pd.read_parquet(qf, columns=["ts_recv", "instrument_id", "bid_px_00", "ask_px_00",
                                     "bid_sz_00", "ask_sz_00"])
    d = (pd.read_parquet(dfile, columns=["instrument_id", "instrument_class", "strike_price", "expiration"])
         .drop_duplicates("instrument_id", keep="last"))
    # expiry is stored as 00:00 UTC on the expiry date: take the UTC date, never convert to ET first
    d["expiry"] = pd.to_datetime(d["expiration"], utc=True).dt.tz_localize(None).dt.normalize()
    q = q.merge(d[["instrument_id", "instrument_class", "strike_price", "expiry"]], on="instrument_id")
    q = q.rename(columns={"ts_recv": "ts", "strike_price": "strike", "bid_px_00": "bid",
                          "ask_px_00": "ask", "bid_sz_00": "bid_sz", "ask_sz_00": "ask_sz"})
    et = q["ts"].dt.tz_convert(config.ET)
    mod = et.dt.hour * 60 + et.dt.minute
    q = q[(mod >= SESSION[0]) & (mod <= SESSION[1])]

    keys = ["ts", "expiry", "strike"]
    cols = ["bid", "ask", "bid_sz", "ask_sz"]
    calls = q[q["instrument_class"] == "C"].set_index(keys)[cols].add_prefix("c_")
    puts = q[q["instrument_class"] == "P"].set_index(keys)[cols].add_prefix("p_")
    wide = calls.join(puts, how="outer").reset_index()
    close = expiry_close(wide["expiry"])
    wide["T"] = (close - wide["ts"]).dt.total_seconds() / 60 / YEAR_MINUTES
    wide = wide[wide["T"] > 0]
    wide["dte"] = (wide["expiry"] - pd.Timestamp(day)).dt.days
    return wide.sort_values(keys, ignore_index=True)


def _two_sided(df: pd.DataFrame, side: str, max_spread: float | None = None) -> pd.Series:
    b, a = df[f"{side}_bid"], df[f"{side}_ask"]
    ok = (b > 0) & (a > b)
    if max_spread is not None:
        ok &= (a - b) <= max_spread
    return ok


def estimate_rate(chain: pd.DataFrame) -> float:
    """Median r implied by regressing C - P on K for the longest expiry (>= 2 days out)."""
    x = chain[chain["T"] >= 2 / 365]
    if x.empty:
        return DEFAULT_RATE
    x = x[x["expiry"] == x["expiry"].max()]
    x = x[_two_sided(x, "c", 2.0) & _two_sided(x, "p", 2.0)]
    rates = []
    for ts in x["ts"].unique()[::15]:
        g = x[x["ts"] == ts]
        if len(g) < 20:
            continue
        diff = (g["c_bid"] + g["c_ask"]) / 2 - (g["p_bid"] + g["p_ask"]) / 2
        slope, _ = np.polyfit(g["strike"], diff, 1)
        if 0 < -slope <= 1:
            rates.append(-np.log(-slope) / g["T"].iloc[0])
    r = float(np.median(rates)) if rates else DEFAULT_RATE
    return r if 0.0 <= r <= 0.10 else DEFAULT_RATE


def forwards(chain: pd.DataFrame, rate: float) -> pd.DataFrame:
    x = chain[_two_sided(chain, "c") & _two_sided(chain, "p")].copy()
    x["D"] = np.exp(-rate * x["T"])
    x["diff"] = (x["c_bid"] + x["c_ask"]) / 2 - (x["p_bid"] + x["p_ask"]) / 2
    x["absdiff"] = x["diff"].abs()
    x = x.sort_values(["ts", "expiry", "absdiff"])
    x = x[x.groupby(["ts", "expiry"]).cumcount() < PARITY_STRIKES]
    x["Fk"] = x["strike"] + x["diff"] / x["D"]
    f = x.groupby(["ts", "expiry"]).agg(F=("Fk", "median"), D=("D", "first"), T=("T", "first"),
                                         dte=("dte", "first"), n_parity=("Fk", "size"))
    return f[f["n_parity"] >= 3].reset_index()


def smile_points(chain: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """OTM option per strike (puts below F, calls above) -> implied total stdev + error bar."""
    p = chain.merge(fwd[["ts", "expiry", "F", "D"]], on=["ts", "expiry"])
    is_call = p["strike"].to_numpy() >= p["F"].to_numpy()
    bid = np.where(is_call, p["c_bid"], p["p_bid"])
    ask = np.where(is_call, p["c_ask"], p["p_ask"])
    ok = (bid >= MIN_BID) & (ask > bid)
    p, bid, ask, is_call = p[ok].copy(), bid[ok], ask[ok], is_call[ok]
    F, K, D = p["F"].to_numpy(), p["strike"].to_numpy(), p["D"].to_numpy()
    mid = (bid + ask) / 2 / D
    s = black.implied_stdev(mid, F, K, is_call)
    k = np.log(K / F)
    with np.errstate(divide="ignore", invalid="ignore"):
        vega = black.vega_s(F, K, s)
        err_w = s * (ask - bid) / D / vega          # half-spread * dw/dprice = (ask-bid)/2 * 2s/vega
    p = p.assign(is_call=is_call, bid=bid / D, ask=ask / D, mid=mid, k=k, s=s, err_w=err_w)
    p = p[np.isfinite(p["s"]) & np.isfinite(p["err_w"])]
    return p[["ts", "expiry", "dte", "T", "F", "D", "strike", "is_call", "bid", "ask", "mid", "k", "s", "err_w"]]


def _fit_group(g: pd.DataFrame, x0):
    g = g.sort_values("k")
    k, s = g["k"].to_numpy(), g["s"].to_numpy()
    if len(k) < MIN_POINTS or k.min() >= 0 or k.max() <= 0:
        return None
    s0 = float(np.interp(0.0, k, s))
    x, y, e = k / s0, (s / s0) ** 2, g["err_w"].to_numpy() / s0 ** 2
    keep = np.abs(x) <= FIT_STDEVS
    if keep.sum() < MIN_POINTS:
        return None
    x, y, e = x[keep], y[keep], e[keep]
    pn, res = svi.fit(x, y, e, x0=x0)
    p = svi.to_raw(pn, s0)
    fitted_s = np.sqrt(np.maximum(svi.w(p, k[keep]), 0))
    F = g["F"].iloc[0]
    K = g["strike"].to_numpy()[keep]
    is_call = g["is_call"].to_numpy()[keep]
    model_px = np.where(is_call, black.call(F, K, fitted_s), black.put(F, K, fitted_s))
    tol = 1e-9
    inside = (model_px >= g["bid"].to_numpy()[keep] - tol) & (model_px <= g["ask"].to_numpy()[keep] + tol)
    rel_err = fitted_s / s0 - np.sqrt(y)
    # quality is judged on the core |x| <= CORE_STDEVS, where Kalshi strikes live; the deep wings
    # (5-10c lottery quotes, IV mostly noise) are down-weighted in the fit and reported separately
    core = np.abs(x) <= CORE_STDEVS
    kgrid = np.linspace(k[keep].min() - 0.5 * s0, k[keep].max() + 0.5 * s0, 200)
    kcore = np.linspace(-(CORE_STDEVS + 1) * s0, (CORE_STDEVS + 1) * s0, 200)
    return pn, {
        "s0": s0, **dict(zip(svi.PARAMS, p)),
        "n_points": int(keep.sum()), "n_core": int(core.sum()),
        "k_min": float(k[keep].min()), "k_max": float(k[keep].max()),
        "rmse_rel": float(np.sqrt(np.mean(rel_err[core] ** 2))) if core.any() else np.nan,
        "rmse_rel_all": float(np.sqrt(np.mean(rel_err ** 2))),
        "rmse_spreads": float(np.sqrt(np.mean(((svi.w(pn, x) - y) / np.maximum(e, 1e-12)) ** 2))),
        "inside_spread": float(inside[core].mean()) if core.any() else np.nan,
        "inside_spread_all": float(inside.mean()),
        "g_min": float(svi.g(p, kcore).min()),
        # the digital is a tail integral, so wing arbitrage beyond the core can still push it out
        # of [0, 1] or make it non-monotone inside the core: check it directly where Kalshi prices
        "digital_ok": bool(np.all((up := svi.digital(p, kcore)) >= -1e-6) & np.all(up <= 1 + 1e-6)
                           & np.all(np.diff(up) <= 1e-6)),
        "g_min_all": float(svi.g(p, kgrid).min()),
        "converged": bool(res.success),
    }


def fit_day(day: date, every: int = 1, expiries=None, underlying: str = "SPX",
            return_points: bool = False):
    """SVI fits for every `every`-th minute and each expiry (default: all loaded, <= 7 DTE)."""
    chain = load_chain(day, underlying)
    rate = estimate_rate(chain)
    if expiries is not None:
        chain = chain[chain["expiry"].isin(pd.to_datetime(list(expiries)))]
    et = chain["ts"].dt.tz_convert(config.ET)
    chain = chain[(et.dt.hour * 60 + et.dt.minute) % every == 0]
    fwd = forwards(chain, rate)
    pts = smile_points(chain, fwd)

    rows, last = [], {}
    for (exp, ts), g in pts.groupby(["expiry", "ts"], sort=True):
        out = _fit_group(g, last.get(exp))
        if out is None:
            continue
        pn, stats = out
        last[exp] = pn
        f = g.iloc[0]
        rows.append({"day": pd.Timestamp(day), "ts": ts, "expiry": exp, "dte": int(f["dte"]),
                     "T": float(f["T"]), "F": float(f["F"]), "D": float(f["D"]), "rate": rate,
                     "atm_vol": stats["s0"] / np.sqrt(f["T"]), **stats})
    params = pd.DataFrame(rows)
    if not params.empty:
        # QC on the core: converged, enough points, RMSE < 5% of ATM vol, no butterfly arbitrage,
        # and a digital that is a valid, decreasing probability
        params["ok"] = (params["converged"] & (params["n_core"] >= 6) & (params["rmse_rel"] < 0.05)
                        & (params["g_min"] >= 0) & params["digital_ok"])
    log.info("%s: %d fits, rate %.4f", day, len(params), rate)
    return (params, pts) if return_points else params
