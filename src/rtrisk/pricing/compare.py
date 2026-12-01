"""Option-implied prices for Kalshi S&P 500 contracts vs Kalshi's own quotes.

Every Kalshi 4pm S&P contract pays $1 if lo <= close < hi:
    KXINXU  greater_or_equal  "above 7599.9999"           lo = 7600, hi = inf
    KXINX   between           "7700 to 7724.9999"         lo = 7700, hi = 7725
    KXINX   greater / less    tails                       (lo, inf) / (-inf, hi)
so its fair (undiscounted) value is Dig(lo) - Dig(hi), with Dig(K) = P(S_T >= K) from the SVI fit
of the SPXW expiry that settles on the same 4pm close. Two option-implied prices are computed:
    p_svi  smile-consistent digital from the fitted SVI (the model)
    p_cs   model-free call spread (C(K-5) - C(K+5)) / 10 on raw mids (a check on the fit)
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from .. import config, storage
from . import surface, svi

log = logging.getLogger(__name__)

SERIES = ("KXINX", "KXINXU")
CS_HALF_WIDTH = 5.0   # SPXW strike spacing near the money


def kalshi_contracts(settled: pd.DataFrame | None = None) -> pd.DataFrame:
    s = storage.read("kalshi_settled") if settled is None else settled
    s = s[s["series"].isin(SERIES)].drop_duplicates("ticker", keep="last").copy()
    close_et = s["close_time"].dt.tz_convert(config.ET)
    s = s[(close_et.dt.hour == 16) & (close_et.dt.minute == 0)]
    s["expiry"] = close_et[s.index].dt.tz_localize(None).dt.normalize()
    st = s["strike_type"]
    lo = np.where(st.isin(["greater_or_equal", "greater", "between"]), s["floor_strike"], -np.inf)
    hi = np.where(st.isin(["less", "between"]), s["cap_strike"], np.inf)
    # "7724.9999"-style bounds are integers in disguise: the index prints to 2 decimals
    s["lo"] = np.round(pd.to_numeric(lo, errors="coerce").astype(float), 2)
    s["hi"] = np.round(pd.to_numeric(hi, errors="coerce").astype(float), 2)
    s["outcome"] = (s["result"] == "yes").astype(float)
    s.loc[~s["result"].isin(["yes", "no"]), "outcome"] = np.nan
    return s[["ticker", "series", "event_ticker", "strike_type", "lo", "hi", "expiry",
              "close_time", "outcome", "expiration_value"]].reset_index(drop=True)


def kalshi_quotes_at(grid: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """As-of join: Kalshi YES bid/ask at each (ts, ticker) from the last 1-min candle <= ts.

    Kalshi only emits a candle in minutes where the quote or a trade changed, so carrying the
    last candle forward is the correct state of the book.
    """
    c = candles[candles["ticker"].isin(grid["ticker"].unique())]
    c = c[["ticker", "end_ts", "yes_bid_close", "yes_ask_close", "volume", "open_interest"]]
    c = c.dropna(subset=["yes_bid_close", "yes_ask_close"]).sort_values("end_ts")
    c["end_ts"] = c["end_ts"].astype("datetime64[ns, UTC]")
    g = grid.sort_values("ts").copy()
    g["ts"] = g["ts"].astype("datetime64[ns, UTC]")
    out = pd.merge_asof(g, c, left_on="ts", right_on="end_ts", by="ticker", direction="backward")
    return out.rename(columns={"yes_bid_close": "k_bid", "yes_ask_close": "k_ask",
                               "end_ts": "k_quote_ts", "volume": "k_volume", "open_interest": "k_oi"})


def _callspread_digital(chain: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """Model-free Dig(K) = (C(K-h) - C(K+h)) / 2h from undiscounted call-equivalent mids.

    Below the forward the call is synthesised from the (more liquid) OTM put by parity.
    """
    c = chain.merge(fwd[["ts", "expiry", "F", "D"]], on=["ts", "expiry"])
    use_call = c["strike"] >= c["F"]
    cb, ca = c["c_bid"], c["c_ask"]
    pb, pa = c["p_bid"], c["p_ask"]
    ok = np.where(use_call, (cb > 0) & (ca > cb), (pb > 0) & (pa > pb))
    cmid = np.where(use_call, (cb + ca) / 2 / c["D"], (pb + pa) / 2 / c["D"] + (c["F"] - c["strike"]))
    c = c.assign(cmid=np.where(ok, cmid, np.nan))[["ts", "expiry", "strike", "cmid"]]
    up = c.assign(strike=c["strike"] - CS_HALF_WIDTH).rename(columns={"cmid": "c_up"})
    dn = c.assign(strike=c["strike"] + CS_HALF_WIDTH).rename(columns={"cmid": "c_dn"})
    d = dn.merge(up, on=["ts", "expiry", "strike"])
    d["dig_cs"] = (d["c_dn"] - d["c_up"]) / (2 * CS_HALF_WIDTH)
    return d[["ts", "expiry", "strike", "dig_cs"]]


def _lookup_cs(df: pd.DataFrame, cs: pd.DataFrame, col: str) -> pd.Series:
    m = df[["ts", "expiry", col]].merge(cs.rename(columns={"strike": col}), on=["ts", "expiry", col],
                                         how="left")["dig_cs"].to_numpy()
    bound = df[col].to_numpy()
    return pd.Series(np.where(np.isneginf(bound), 1.0, np.where(np.isposinf(bound), 0.0, m)), index=df.index)


def compare_day(day: date, every: int = 1, contracts: pd.DataFrame | None = None,
                candles: pd.DataFrame | None = None, underlying: str = "SPX"):
    """Fit SVI for the expiries Kalshi trades on `day` and price every live contract each minute.

    Returns (params, compare) frames.
    """
    contracts = kalshi_contracts() if contracts is None else contracts
    candles = storage.read("kalshi_candles") if candles is None else candles
    chain_all = surface.load_chain(day, underlying)
    kexp = sorted(set(contracts["expiry"]) & set(chain_all["expiry"]))
    kexp = [e for e in kexp if e >= pd.Timestamp(day)]
    if not kexp:
        return pd.DataFrame(), pd.DataFrame()
    # only expiries whose Kalshi contracts were already listed during this session
    open_ = candles[candles["ticker"].isin(contracts["ticker"])].groupby("ticker")["end_ts"].min()
    live = contracts.assign(first_quote=contracts["ticker"].map(open_))
    day_end = pd.Timestamp(day).tz_localize(config.ET) + pd.Timedelta(hours=16)
    live = live[(live["first_quote"] <= day_end) & live["expiry"].isin(kexp)]
    kexp = sorted(live["expiry"].unique())
    if not kexp:
        return pd.DataFrame(), pd.DataFrame()

    params = surface.fit_day(day, every=every, expiries=kexp, underlying=underlying)
    if params.empty:
        return params, pd.DataFrame()

    grid = params[["ts", "expiry"]].merge(live[["ticker", "expiry"]], on="expiry")
    cmp_ = kalshi_quotes_at(grid, candles)
    cmp_ = cmp_.merge(live.drop(columns=["first_quote"]), on=["ticker", "expiry"])
    cmp_ = cmp_.merge(params[["ts", "expiry", "dte", "T", "F", "D", "s0", "ok", *svi.PARAMS]],
                      on=["ts", "expiry"])
    cmp_ = cmp_[cmp_["k_quote_ts"].notna()]  # contract not yet listed at ts

    p = tuple(cmp_[c].to_numpy() for c in svi.PARAMS)
    F = cmp_["F"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):  # lo = -inf for "less" contracts
        k_lo, k_hi = np.log(cmp_["lo"].to_numpy() / F), np.log(cmp_["hi"].to_numpy() / F)
    k_lo = np.where(np.isneginf(cmp_["lo"].to_numpy()), -np.inf, k_lo)
    cmp_["p_svi"] = svi.digital(p, k_lo) - svi.digital(p, k_hi)

    # model-free cross-check from raw quotes at the same minutes
    chain = chain_all[chain_all["expiry"].isin(kexp) & chain_all["ts"].isin(params["ts"].unique())]
    fwd = params[["ts", "expiry", "F", "D"]]
    cs = _callspread_digital(chain, fwd)
    cmp_["p_cs"] = _lookup_cs(cmp_, cs, "lo") - _lookup_cs(cmp_, cs, "hi")

    # Kalshi quote state: a zero bid means no bid; an ask of 1.00 (or missing) means no ask
    kb, ka = cmp_["k_bid"], cmp_["k_ask"]
    cmp_["two_sided"] = (kb > 0) & (ka < 1) & (ka > kb)
    cmp_["k_mid"] = np.where(cmp_["two_sided"], (kb + ka) / 2, np.nan)
    cmp_["k_spread"] = np.where(cmp_["two_sided"], ka - kb, np.nan)

    # standardised moneyness of the contract's reference strike, in ATM total-stdev units
    ref = np.where(cmp_["strike_type"] == "between", (cmp_["lo"] + cmp_["hi"]) / 2,
                   np.where(np.isfinite(cmp_["lo"]), cmp_["lo"], cmp_["hi"]))
    cmp_["z"] = np.log(ref / F) / cmp_["s0"]
    cmp_["minutes_to_close"] = (cmp_["close_time"] - cmp_["ts"]).dt.total_seconds() / 60
    cmp_["day"] = pd.Timestamp(day)
    cols = ["day", "ts", "expiry", "dte", "minutes_to_close", "ticker", "series", "strike_type",
            "lo", "hi", "F", "s0", "z", "k_bid", "k_ask", "k_mid", "k_spread", "two_sided",
            "k_quote_ts", "k_volume", "k_oi", "p_svi", "p_cs", "ok", "outcome", "expiration_value"]
    return params, cmp_[cols].sort_values(["ts", "ticker"], ignore_index=True)
