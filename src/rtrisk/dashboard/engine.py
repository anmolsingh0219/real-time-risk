"""Risk at a tick, for the dashboard.

`tick()` evaluates the whole risk state of the book at one minute with the same code the batch
runs use (valuation, Greeks, VaR, stress, pin profile), so a replayed day behaves exactly like a
live one: at each minute it only sees the smile, quotes, trades and scenario history available then.

`live_kalshi()` pulls today's Kalshi S&P ladder from the public API and fits the forward and
volatility that Kalshi's own prices imply (no option data needed, so it works live).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.stats import norm

from .. import config, storage
from ..book import simulate as S
from ..book import valuation as V
from ..book import var as VR
from ..pricing import svi

LABELS = {"unhedged": "Unhedged", "delta": "Delta-hedged (MES)", "cs": "Call-spread hedged",
          "cs_delta": "Call-spread + MES"}
DEFAULT_LIMITS = {"VaR99 15m $": 1000.0, "|$ delta| per pt": 100.0, "gross contracts": 10000.0}


# ----------------------------------------------------------------------------- replay
@dataclass
class Replay:
    day: date
    res: S.DayResult
    pnl: pd.DataFrame       # per minute: mark-to-model P&L of each variant
    var_hist: pd.DataFrame  # 15-minute VaR snapshots from the batch run (for the history chart)
    lib: pd.DataFrame       # 15-minute scenario library (the tick only uses earlier days)


def available_days() -> list[date]:
    d = storage.read_derived("book_daily")
    return sorted(pd.to_datetime(d["day"]).dt.date) if not d.empty else []


def pnl_paths(res: S.DayResult) -> pd.DataFrame:
    """Mark-to-model P&L through the day: cash from trades + current model value (+ hedges)."""
    m = res.minutes
    ts = m["ts"]

    def cum(events: pd.DataFrame, flow: pd.Series) -> np.ndarray:
        if events.empty:
            return np.zeros(len(ts))
        return flow.groupby(events["ts"]).sum().reindex(ts).fillna(0).cumsum().to_numpy()

    t, legs = res.trades, res.legs
    cash_k = cum(t, -(t["qty"] * t["price"]) - t["fee"]) if len(t) else np.zeros(len(ts))
    cash_s = cum(legs, -(legs["units"] * legs["mid"]) - legs["cost"]) if len(legs) else np.zeros(len(ts))
    pk = cash_k + m["k_value"].to_numpy()
    ps = cash_s + m["s_value"].to_numpy()
    mes = {}
    for v in ("delta", "cs_delta"):
        realised = m[f"mes_{v}_pnl"].shift(1).fillna(0).cumsum()  # n_s * $5 * (F_s+1 - F_s), known at s+1
        mes[v] = (realised - m[f"mes_{v}_cost"].cumsum()).to_numpy()
    return pd.DataFrame({"ts": ts, "unhedged": pk, "delta": pk + mes["delta"], "cs": pk + ps,
                         "cs_delta": pk + ps + mes["cs_delta"]})


def load_replay(day: date, lib: pd.DataFrame | None = None) -> Replay:
    res = S.simulate_day(S.load_day(day))
    var_hist = storage.read_derived("book_var", f"{day:%Y%m%d}")
    return Replay(day, res, pnl_paths(res), var_hist,
                  lib if lib is not None else VR.scenario_library(15))


def _status(used: float, limit: float) -> tuple[str, float]:
    u = abs(used) / limit if limit else 0.0
    return ("BREACH" if u > 1 else "WARN" if u > 0.8 else "OK"), u


def tick(rp: Replay, ts: pd.Timestamp, variant: str = "unhedged", limits: dict | None = None) -> dict:
    """Full risk state of the book at minute ts for one hedge variant."""
    t0 = time.perf_counter()
    limits = limits or DEFAULT_LIMITS
    res, d = rp.res, rp.res.data
    use_cs, _ = VR.VARIANTS[variant]
    st = VR._state(res, ts)
    row = res.minutes.set_index("ts").loc[ts]
    gk = {g: float(row[f"k_{g}"]) + (float(row[f"s_{g}"]) if use_cs else 0.0)
          for g in ("delta", "gamma", "vega", "theta")}
    gk["delta"] += st["mes"][variant] * V.MES_MULT

    # 15-minute VaR / ES by full revaluation, scenarios from earlier days only
    h = 15
    hy = h / V.YEAR_MIN
    rng = np.random.default_rng(int(ts.value // 60_000_000_000) % (2 ** 32))
    risk = {}
    for method in ("FHS", "HS"):
        sc = VR.scenarios(rp.lib, pd.Timestamp(rp.day), st["sigma"], h, method, rng)
        if sc is None:
            risk[method] = (np.nan, np.nan)
            continue
        r, vr = sc
        dF = st["F"] * (np.exp(r) - 1)
        kp, sp = VR.component_pnl(st, dF, st["sigma"] * (vr - 1), hy)
        risk[method] = VR.var_es(VR.variant_pnl(st, kp, sp, dF)[variant])
    sd = st["F"] * st["sigma"] * np.sqrt(hy)
    risk["DN"] = (norm.ppf(VR.ALPHA_VAR) * abs(gk["delta"]) * sd,
                  norm.pdf(norm.ppf(VR.ALPHA_ES)) / (1 - VR.ALPHA_ES) * abs(gk["delta"]) * sd)
    ST = VR.to_close_distribution(st, rng=rng)
    S_prof = np.linspace(st["F"] * (1 - 5 * st["sigma"] * np.sqrt(st["T"])) - 5,
                         st["F"] * (1 + 5 * st["sigma"] * np.sqrt(st["T"])) + 5, 1201)
    prof = VR.expiry_profile(res, ts, np.concatenate([S_prof, ST]))
    tc = prof.iloc[len(S_prof):][variant].to_numpy()
    risk["to_close"] = VR.var_es(tc)
    stress = VR.stress_grid(res, ts, variant=variant)

    # Kalshi ladder vs the smile at this minute, with our positions
    q = d.quotes[d.quotes["ts"] == ts].merge(d.contracts[["ticker", "series", "strike_type", "lo", "hi"]],
                                             on="ticker")
    pos = res.kalshi_pos[res.kalshi_pos["ts"] == ts] if not res.kalshi_pos.empty else res.kalshi_pos
    q = q.merge(pos[["ticker", "pos"]] if len(pos) else pd.DataFrame(columns=["ticker", "pos"]),
                on="ticker", how="left").fillna({"pos": 0.0})
    Kc = np.linspace(st["F"] * (1 - 4 * st["sigma"] * np.sqrt(st["T"])),
                     st["F"] * (1 + 4 * st["sigma"] * np.sqrt(st["T"])), 300)
    curve = pd.DataFrame({"K": Kc, "p": V.up_prob(Kc, st["F"], st["T"], st["p"])})

    positions = pd.DataFrame()
    if len(pos):
        positions = pos.assign(**{f"$ {g}": pos["pos"] * pos[g] for g in ("value", "delta", "gamma", "vega", "theta")})
        positions = positions[["ticker", "lo", "hi", "pos", "value", "$ value", "$ delta", "$ gamma", "$ vega", "$ theta"]]
    trades = res.trades[res.trades["ts"] <= ts].sort_values("ts", ascending=False)

    pnl_row = rp.pnl.set_index("ts").loc[ts]
    gross = float(np.abs(st["k_q"]).sum())
    lim = {
        "VaR99 15m $": _status(risk["FHS"][0] if np.isfinite(risk["FHS"][0]) else risk["HS"][0], limits["VaR99 15m $"]),
        "|$ delta| per pt": _status(gk["delta"], limits["|$ delta| per pt"]),
        "gross contracts": _status(gross, limits["gross contracts"]),
    }
    return {
        "ts": ts, "F": st["F"], "sigma": st["sigma"], "T_min": st["T"] * V.YEAR_MIN,
        "smile_ok": bool(d.grid.set_index("ts").loc[ts, "ok"]),
        "pnl": float(pnl_row[variant]), "pnl_all": pnl_row.to_dict(), "gross": gross, **gk,
        "risk": risk, "limits": lim, "stress": stress, "profile": prof.iloc[:len(S_prof)],
        "ladder": q, "curve": curve, "positions": positions, "trades": trades,
        "ms": 1000 * (time.perf_counter() - t0),
    }


# ----------------------------------------------------------------------------- live Kalshi
def _fit_implied(K, mid, half):
    """Forward and total stdev implied by Kalshi 'above K' mids: P = N(d2), weighted by spread."""
    i = int(np.argmin(np.abs(mid - 0.5)))
    x0 = np.array([K[i], 0.004])

    def resid(x):
        F, s = x
        return (ndtr((np.log(F / K) - 0.5 * s * s) / s) - mid) / np.maximum(half, 0.005)

    r = least_squares(resid, x0, bounds=([K.min() * 0.9, 1e-4], [K.max() * 1.1, 0.2]))
    return float(r.x[0]), float(r.x[1]), float(np.sqrt(np.mean(r.fun ** 2)))


def live_kalshi(now: datetime | None = None) -> dict:
    """Today's (or the next) 4pm S&P ladder from Kalshi, with its implied forward and vol."""
    from ..collectors import kalshi

    now = now or datetime.now(timezone.utc)
    c = kalshi.client()
    frames = []
    for series in ("KXINXU", "KXINX"):
        ms = kalshi.fetch_markets(c, series, status="open",
                                  max_close_ts=int((now + timedelta(days=4)).timestamp()))
        frames.append(kalshi.markets_frame(ms, series, now))
    df = pd.concat(frames, ignore_index=True)
    for c in ("floor_strike", "cap_strike", "yes_bid", "yes_ask", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    if df.empty:
        return {"error": "no open S&P contracts returned by Kalshi"}
    et = df["close_time"].dt.tz_convert(config.ET)
    df = df[(et.dt.hour == 16) & (et.dt.minute == 0) & (df["close_time"] > now)]
    if df.empty:
        return {"error": "no open 4pm S&P contracts"}
    close = df["close_time"].min()
    df = df[df["close_time"] == close].copy()
    df["mid"] = (df["yes_bid"] + df["yes_ask"]) / 2
    df["two_sided"] = (df["yes_bid"] > 0) & (df["yes_ask"] < 1) & (df["yes_ask"] > df["yes_bid"])
    above = df[(df["series"] == "KXINXU") & (df["strike_type"] == "greater_or_equal")].sort_values("floor_strike")
    ranges = df[(df["series"] == "KXINX") & (df["strike_type"] == "between")].copy()
    ranges["cap"] = np.round(ranges["cap_strike"], 2)
    ranges = ranges.sort_values("floor_strike")

    out = {"fetched": now, "close": close, "above": above, "ranges": ranges,
           "volume": float(df["volume"].fillna(0).sum()), "minutes_to_close": (close - now).total_seconds() / 60}
    fit = above[above["two_sided"] & above["mid"].between(0.03, 0.97)]
    if len(fit) >= 4:
        F, s, rmse = _fit_implied(fit["floor_strike"].to_numpy(), fit["mid"].to_numpy(),
                                  ((fit["yes_ask"] - fit["yes_bid"]) / 2).to_numpy())
        T = max(out["minutes_to_close"], 1) / V.YEAR_MIN
        Kc = np.linspace(F * (1 - 5 * s), F * (1 + 5 * s), 300)
        out.update({"F": F, "s": s, "vol_ann": s / np.sqrt(T), "fit_rmse_spreads": rmse,
                    "curve": pd.DataFrame({"K": Kc, "p": ndtr((np.log(F / Kc) - 0.5 * s * s) / s)}),
                    "move_1sd_pts": F * s})
    return out


def collector_status() -> dict:
    files = sorted((config.DATA_DIR / "raw" / "kalshi_markets").glob("date=*/*.parquet"))
    if not files:
        return {"last": None, "files_today": 0}
    last = files[-1]
    ts = pd.to_datetime(last.stem.split("_")[-1], format="%Y%m%dT%H%M%SZ", utc=True)
    today = datetime.now(config.ET).strftime("%Y-%m-%d")
    return {"last": ts, "files_today": sum(1 for f in files if f.parent.name == f"date={today}")}
