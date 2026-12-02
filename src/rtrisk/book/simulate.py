"""A daily Kalshi binary book, its hedges, Greeks and P&L attribution, minute by minute.

Strategy (the position generator; the risk machinery does not depend on it): every minute,
for each same-day (0DTE) Kalshi S&P contract with a tight two-sided quote, compare the Kalshi
price with the SVI fair value. Take the Kalshi quote when the gap exceeds the taker fee plus a
threshold: buy YES at the ask if fair > ask + fee + thr, sell YES at the bid if fair < bid - fee - thr.
Clip size, per-contract limit and a per-contract cooldown keep it from leaning on one stale quote.
Everything expires at the 4pm close, so each day starts and ends flat.

Book variants evaluated on the same Kalshi trades:
  unhedged    Kalshi positions only
  delta       + MES futures re-hedged every minute to the book's $ delta
  cs          + static SPX call-spread replication bought/sold at entry (crossing option spreads)
  cs_delta    + both (MES hedges the call-spread book's residual delta)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

from .. import config, storage
from ..pricing import compare, surface, svi
from . import valuation as V

TAKER = 0.07
MES_HALF_SPREAD_PTS = 0.125  # half of the 0.25-point tick


@dataclass
class Config:
    clip: int = 100               # contracts per order
    max_pos: int = 1000           # |contracts| per Kalshi market
    threshold: float = 0.01       # edge required beyond the fee ($ per contract)
    cooldown_min: int = 5         # minutes between trades in the same market
    max_spread: float = 0.05      # only trade quotes at most this wide
    band: tuple = (0.02, 0.98)    # ... with mid inside this band
    min_minutes_to_close: float = 15.0
    snapshot_every: int = 15      # minutes between VaR snapshots
    latency_min: int = 0          # order reaches Kalshi this many minutes after the signal; it is an
                                  # IOC limit at the price seen, so it fills only if the quote is still there


def kalshi_fee(price, qty):
    """Kalshi taker fee for one order: round up to the cent of 0.07 * C * P * (1 - P)."""
    return math.ceil(round(TAKER * qty * price * (1 - price) * 100, 6)) / 100


# ----------------------------------------------------------------------------- inputs
@dataclass
class DayData:
    day: date
    grid: pd.DataFrame        # one row per minute: ts, F, T, s0, sigma, SVI params (forward-filled)
    contracts: pd.DataFrame   # 0DTE Kalshi contracts: ticker, lo, hi, outcome, series
    quotes: pd.DataFrame      # per (ts, ticker): k_bid, k_ask, p_svi, ok, minutes_to_close
    chain: pd.DataFrame       # per (ts, strike): cmid (call-equivalent mid), half (OTM half-spread)
    close: float              # official 4pm close (Kalshi settlement value)


def load_day(day: date) -> DayData:
    key = f"{day:%Y%m%d}"
    exp = pd.Timestamp(day)
    p = storage.read_derived("svi_params", key)
    p = p[p["expiry"] == exp].sort_values("ts").reset_index(drop=True)
    if p.empty:
        raise ValueError(f"no 0DTE fits for {day}")
    # carry the last good smile through minutes whose fit failed QC, rescaling its total variance
    cols = list(svi.PARAMS)
    good = p["ok"].to_numpy()
    p.loc[~good, cols + ["s0"]] = np.nan
    p["T_fit"] = p["T"].where(good)
    p[cols + ["s0", "T_fit"]] = p[cols + ["s0", "T_fit"]].ffill()
    p = p.dropna(subset=cols).reset_index(drop=True)
    ratio = p["T"] / p["T_fit"]
    p["a"], p["b"] = p["a"] * ratio, p["b"] * ratio
    p["s0"] = p["s0"] * np.sqrt(ratio)
    p["sigma_atm"] = p["s0"] / np.sqrt(p["T"])
    grid = p[["ts", "F", "T", "s0", "sigma_atm", "ok", *cols]]

    c = storage.read_derived("kalshi_compare", key)
    c = c[c["expiry"] == exp]
    contracts = (c.drop_duplicates("ticker")[["ticker", "series", "strike_type", "lo", "hi", "outcome",
                                              "expiration_value"]].reset_index(drop=True))
    quotes = c[["ts", "ticker", "k_bid", "k_ask", "k_mid", "k_spread", "two_sided", "p_svi", "ok",
                "minutes_to_close"]]
    close = float(contracts["expiration_value"].dropna().median())

    ch = surface.load_chain(day)
    ch = ch[ch["expiry"] == exp].merge(grid[["ts", "F"]], on="ts")
    use_call = ch["strike"] >= ch["F"]
    bid = np.where(use_call, ch["c_bid"], ch["p_bid"])
    ask = np.where(use_call, ch["c_ask"], ch["p_ask"])
    ok = (bid > 0) & (ask > bid)
    cmid = np.where(use_call, (bid + ask) / 2, (bid + ask) / 2 + ch["F"] - ch["strike"])
    chain = pd.DataFrame({"ts": ch["ts"], "strike": ch["strike"], "cmid": cmid,
                          "half": (ask - bid) / 2})[ok].reset_index(drop=True)
    return DayData(day, grid, contracts, quotes, chain, close)


# ----------------------------------------------------------------------------- strategy
def generate_trades(d: DayData, cfg: Config) -> pd.DataFrame:
    q = d.quotes
    q = q[q["two_sided"] & q["ok"] & (q["k_spread"] <= cfg.max_spread + 1e-9)
          & q["k_mid"].between(*cfg.band) & (q["minutes_to_close"] >= cfg.min_minutes_to_close)
          & q["p_svi"].notna()].copy()
    fee_rate_b = TAKER * q["k_ask"] * (1 - q["k_ask"])
    fee_rate_s = TAKER * q["k_bid"] * (1 - q["k_bid"])
    q["edge_buy"] = q["p_svi"] - q["k_ask"] - fee_rate_b - cfg.threshold
    q["edge_sell"] = q["k_bid"] - q["p_svi"] - fee_rate_s - cfg.threshold
    cand = q[(q["edge_buy"] > 0) | (q["edge_sell"] > 0)].sort_values(["ts", "ticker"])

    later = None
    if cfg.latency_min:
        later = d.quotes.set_index(["ticker", "ts"])[["k_bid", "k_ask", "p_svi"]]
    lag = pd.Timedelta(minutes=cfg.latency_min)
    pos: dict[str, int] = {}
    last: dict[str, pd.Timestamp] = {}
    cool = pd.Timedelta(minutes=cfg.cooldown_min)
    rows = []
    for r in cand.itertuples(index=False):
        t0 = last.get(r.ticker)
        if t0 is not None and r.ts - t0 < cool:
            continue
        cur = pos.get(r.ticker, 0)
        buy = r.edge_buy > 0
        if buy:
            qty, price = min(cfg.clip, cfg.max_pos - cur), r.k_ask
        else:
            qty, price = -min(cfg.clip, cfg.max_pos + cur), r.k_bid
        if qty == 0:
            continue
        ts_fill, fair = r.ts, r.p_svi
        if later is not None:  # the quote we saw may be gone when the order arrives
            ts_fill = r.ts + lag
            try:
                b, a, fair = later.loc[(r.ticker, ts_fill)]
            except KeyError:
                continue
            ok = (0 < a <= price) if buy else (1 > b >= price > 0)
            if not ok or not np.isfinite(fair):
                continue
            price = a if buy else b
        fee = kalshi_fee(price, abs(qty))
        pos[r.ticker] = cur + qty
        last[r.ticker] = r.ts
        rows.append({"ts": ts_fill, "ticker": r.ticker, "qty": qty, "price": price, "fee": fee,
                     "fair": fair, "edge": qty * (fair - price) - fee})
    return pd.DataFrame(rows, columns=["ts", "ticker", "qty", "price", "fee", "fair", "edge"])


def hedge_legs(trades: pd.DataFrame, d: DayData) -> pd.DataFrame:
    """Call-spread legs replicating each Kalshi trade: Up(K) ~ [C(K-5) - C(K+5)] / 10.

    One SPX spread ($100 x up to 10 points) ~ 1,000 Kalshi contracts, so a long q YES on
    [lo, hi) is hedged by selling q/1000 spreads at lo and buying q/1000 at hi. Fractional spread
    counts are kept (XSP, 1/10 the size, would make them nearly exact).
    """
    if trades.empty:
        return pd.DataFrame(columns=["ts", "strike", "units", "mid", "cost"])
    t = trades.merge(d.contracts[["ticker", "lo", "hi"]], on="ticker")
    legs = pd.concat([
        t.loc[np.isfinite(t["lo"]), ["ts", "lo", "qty"]].rename(columns={"lo": "strike"})
         .assign(units=lambda x: -x["qty"] / 1000.0),
        t.loc[np.isfinite(t["hi"]), ["ts", "hi", "qty"]].rename(columns={"hi": "strike"})
         .assign(units=lambda x: x["qty"] / 1000.0),
    ])[["ts", "strike", "units"]]
    h = V.CS_HALF_WIDTH
    ch = d.chain
    lo_leg = ch.assign(strike=ch["strike"] + h).rename(columns={"cmid": "m1", "half": "h1"})
    hi_leg = ch.assign(strike=ch["strike"] - h).rename(columns={"cmid": "m2", "half": "h2"})
    legs = legs.merge(lo_leg, on=["ts", "strike"], how="left").merge(hi_leg, on=["ts", "strike"], how="left")
    legs["mid"] = V.SPX_MULT * (legs["m1"] - legs["m2"])                # $ per spread
    legs["cost"] = V.SPX_MULT * (legs["h1"] + legs["h2"]) * legs["units"].abs()  # crossing both legs
    missing = legs["mid"].isna()
    if missing.any():  # strike not quoted that minute: price at the model, charge the median cost
        g = d.grid.set_index("ts")
        gg = g.loc[legs.loc[missing, "ts"]]
        legs.loc[missing, "mid"] = V.spread_value(legs.loc[missing, "strike"].to_numpy(), gg["F"].to_numpy(),
                                                  gg["T"].to_numpy(), V.params_of(gg))
        med = (legs["cost"] / legs["units"].abs()).median()
        legs.loc[missing, "cost"] = (med if np.isfinite(med) else 10.0) * legs.loc[missing, "units"].abs()
    return legs[["ts", "strike", "units", "mid", "cost"]]


# ----------------------------------------------------------------------------- book over the day
def _positions(events: pd.DataFrame, key: str, qty: str, grid_ts: pd.Series) -> pd.DataFrame:
    """Cumulative position per instrument at each minute (held from the trade minute onward)."""
    if events.empty:
        return pd.DataFrame(columns=["ts", key, "pos"])
    w = events.pivot_table(index="ts", columns=key, values=qty, aggfunc="sum")
    w = w.reindex(grid_ts).fillna(0.0).cumsum()
    long = w.stack().rename("pos").reset_index()
    long.columns = ["ts", key, "pos"]
    return long[long["pos"].abs() > 1e-12]


def _with_next(pos: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Attach the smile at t and at the next minute (NaN at the last minute = settlement)."""
    g = grid.reset_index(drop=True)
    nxt = g.shift(-1).add_suffix("_n")
    nxt["ts"] = g["ts"]
    return pos.merge(g, on="ts").merge(nxt, on="ts")


def _greek_frame(df: pd.DataFrame, value_fn) -> pd.DataFrame:
    p = V.params_of(df)
    g = V.greeks(value_fn, df["F"].to_numpy(), df["T"].to_numpy(), p, df["s0"].to_numpy())
    last = df["ts_n"].isna().to_numpy()
    pn = tuple(np.where(last, a, df[f"{c}_n"].to_numpy()) for a, c in zip(p, svi.PARAMS))
    Fn = np.where(last, df["F"], df["F_n"])
    Tn = np.where(last, df["T"], df["T_n"])
    v_next = value_fn(F=Fn, T=Tn, p=pn)
    return df.assign(**{k: v for k, v in g.items()}, v_next=v_next, last=last)


@dataclass
class DayResult:
    day: date
    trades: pd.DataFrame
    legs: pd.DataFrame
    minutes: pd.DataFrame      # book-level per minute
    attribution: pd.DataFrame  # per minute: actual inventory P&L and its Greek decomposition
    kalshi_pos: pd.DataFrame   # per (ts, ticker) positions with lo/hi
    spread_pos: pd.DataFrame   # per (ts, strike) spread units
    summary: dict
    data: DayData


def simulate_day(d: DayData, cfg: Config = Config()) -> DayResult:
    grid = d.grid
    trades = generate_trades(d, cfg)
    legs = hedge_legs(trades, d)
    kpos = _positions(trades, "ticker", "qty", grid["ts"])
    spos = _positions(legs, "strike", "units", grid["ts"])
    kpos = kpos.merge(d.contracts[["ticker", "lo", "hi", "outcome"]], on="ticker")

    m = grid[["ts", "F", "T", "s0", "sigma_atm"]].copy()
    for name in ("value", "delta", "gamma", "vega", "theta"):
        m[f"k_{name}"] = 0.0
        m[f"s_{name}"] = 0.0
    attr = pd.DataFrame()

    if not kpos.empty:
        kk = _with_next(kpos, grid)
        lo, hi = kk["lo"].to_numpy(), kk["hi"].to_numpy()
        kk = _greek_frame(kk, lambda **kw: V.kalshi_value(lo, hi, **kw))
        kk.loc[kk["last"], "v_next"] = kk.loc[kk["last"], "outcome"]
        agg = (kk.assign(**{f"k_{n}": kk["pos"] * kk[n] for n in ("value", "delta", "gamma", "vega", "theta")},
                         inv_pnl=kk["pos"] * (kk["v_next"] - kk["value"]))
               .groupby("ts")[[f"k_{n}" for n in ("value", "delta", "gamma", "vega", "theta")] + ["inv_pnl"]].sum())
        m = m.drop(columns=[c for c in agg.columns if c in m]).merge(agg, on="ts", how="left").fillna(0.0)
        kpos = kk
    else:
        m["inv_pnl"] = 0.0

    if not spos.empty:
        ss = _with_next(spos, grid)
        K = ss["strike"].to_numpy()
        ss = _greek_frame(ss, lambda **kw: V.spread_value(K, **kw))
        ss.loc[ss["last"], "v_next"] = V.spread_payoff(ss.loc[ss["last"], "strike"], d.close)
        agg = (ss.assign(**{f"s_{n}": ss["pos"] * ss[n] for n in ("value", "delta", "gamma", "vega", "theta")},
                         spread_inv_pnl=ss["pos"] * (ss["v_next"] - ss["value"]))
               .groupby("ts")[[f"s_{n}" for n in ("value", "delta", "gamma", "vega", "theta")] + ["spread_inv_pnl"]].sum())
        m = m.drop(columns=[c for c in agg.columns if c in m]).merge(agg, on="ts", how="left").fillna(0.0)
        spos = ss
    else:
        m["spread_inv_pnl"] = 0.0

    # ---- P&L attribution of the Kalshi inventory (minute t -> t+1), Taylor on the Greeks
    m["F_next"] = m["F"].shift(-1)
    m["sigma_next"] = m["sigma_atm"].shift(-1)
    m["dmin"] = (m["ts"].shift(-1) - m["ts"]).dt.total_seconds() / 60
    dF = m["F_next"] - m["F"]
    attr = pd.DataFrame({
        "ts": m["ts"], "actual": m["inv_pnl"],
        "delta": m["k_delta"] * dF,
        "gamma": 0.5 * m["k_gamma"] * dF ** 2,
        "vega": m["k_vega"] * 100 * (m["sigma_next"] - m["sigma_atm"]),
        "theta": m["k_theta"] * m["dmin"],
    })
    attr["unexplained"] = attr["actual"] - attr[["delta", "gamma", "vega", "theta"]].sum(axis=1)
    attr["expiry_step"] = m["F_next"].isna()
    attr.loc[attr["expiry_step"], ["delta", "gamma", "vega", "theta", "unexplained"]] = np.nan

    # ---- MES delta hedges: n_t = -round(delta_t / $5), P&L on the forward, last step to the close
    F_path = np.append(m["F"].to_numpy(), d.close)
    dF_all = np.diff(F_path)
    for name, delta in (("delta", m["k_delta"]), ("cs_delta", m["k_delta"] + m["s_delta"])):
        n = -np.round(delta.to_numpy() / V.MES_MULT)
        trade = np.abs(np.diff(np.concatenate([[0.0], n, [0.0]])))   # build, rebalance, flatten
        m[f"mes_{name}"] = n
        m[f"mes_{name}_pnl"] = n * V.MES_MULT * dF_all
        m[f"mes_{name}_cost"] = trade[:-1] * MES_HALF_SPREAD_PTS * V.MES_MULT
        m.loc[m.index[-1], f"mes_{name}_cost"] += trade[-1] * MES_HALF_SPREAD_PTS * V.MES_MULT

    # ---- realised P&L per variant (all positions settle at the close)
    t = trades
    k_final = t.groupby("ticker")["qty"].sum() if len(t) else pd.Series(dtype=float)  # can net to zero
    kal = (-(t["qty"] * t["price"]).sum() - t["fee"].sum()
           + (k_final * d.contracts.set_index("ticker")["outcome"].reindex(k_final.index)).sum())
    cs = 0.0
    if not legs.empty:
        cs = float((legs["units"] * (V.spread_payoff(legs["strike"], d.close) - legs["mid"])).sum()
                   - legs["cost"].sum())
    mes = {k: float(m[f"mes_{k}_pnl"].sum() - m[f"mes_{k}_cost"].sum()) for k in ("delta", "cs_delta")}
    pnl = {"unhedged": float(kal), "delta": float(kal) + mes["delta"], "cs": float(kal) + cs,
           "cs_delta": float(kal) + cs + mes["cs_delta"]}

    a = attr[~attr["expiry_step"]]
    summary = {
        "day": pd.Timestamp(d.day), "close": d.close, "trades": len(t),
        "contracts": float(t["qty"].abs().sum()) if len(t) else 0.0,
        "buys": int((t["qty"] > 0).sum()) if len(t) else 0, "sells": int((t["qty"] < 0).sum()) if len(t) else 0,
        "fees": float(t["fee"].sum()) if len(t) else 0.0,
        "entry_edge": float(t["edge"].sum()) if len(t) else 0.0,
        "hedge_cost_cs": float(legs["cost"].sum()) if len(legs) else 0.0,
        "hedge_cost_mes": float(m["mes_delta_cost"].sum()),
        "max_gross": float(kpos.groupby("ts")["pos"].apply(lambda s: s.abs().sum()).max()) if not kpos.empty else 0.0,
        "max_abs_delta": float(m["k_delta"].abs().max()),
        **{f"pnl_{k}": v for k, v in pnl.items()},
        "attr_actual": float(a["actual"].sum()), "attr_delta": float(a["delta"].sum()),
        "attr_gamma": float(a["gamma"].sum()), "attr_vega": float(a["vega"].sum()),
        "attr_theta": float(a["theta"].sum()), "attr_unexplained": float(a["unexplained"].sum()),
        "attr_expiry": float(attr.loc[attr["expiry_step"], "actual"].sum()),
        **{f"cfg_{k}": v for k, v in asdict(cfg).items() if not isinstance(v, tuple)},
    }
    return DayResult(d.day, trades, legs, m, attr, kpos, spos, summary, d)
