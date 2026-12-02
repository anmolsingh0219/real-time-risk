"""VaR / ES of the binary book by full revaluation, its backtest, and stress tests.

Every `snapshot_every` minutes the book is frozen (Kalshi positions, call-spread units, MES
contracts) and revalued over a horizon h under joint scenarios for the forward and the ATM vol:
  HS     historical (h-minute log return, ATM-vol ratio) pairs from *earlier* days only
  FHS    the same returns rescaled by today's implied vol / the implied vol when they happened
         (the 0DTE ATM vol is the filter, in place of a GARCH estimate)
  MC     Gaussian returns at today's implied vol + lognormal vol shock, correlation fitted to history
  DN     delta-normal: 2.326 * |$delta| * F * sigma * sqrt(h); linear, blind to the digitals' gamma
Digitals are revalued exactly (no Taylor), including through expiry when h reaches the close.
VaR is the 99% loss quantile, ES the 97.5% expected shortfall (the FRTB pair).

The backtest compares each VaR with the hypothetical P&L of the frozen book over the next h
minutes (positions revalued on the refitted smile, or at settlement), and runs Kupiec's
proportion-of-failures test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .. import config, storage
from ..pricing import svi
from . import valuation as V
from .simulate import Config, DayResult

ALPHA_VAR, ALPHA_ES = 0.99, 0.975
N_SCEN = 4000
VARIANTS = {"unhedged": (False, None), "delta": (False, "mes_delta"),
            "cs": (True, None), "cs_delta": (True, "mes_cs_delta")}


# ----------------------------------------------------------------------------- scenario library
def scenario_library(h: int) -> pd.DataFrame:
    """All h-minute windows of the 0DTE forward and ATM vol, per day (QC-passing fits only)."""
    p = storage.read_derived("svi_params")
    p = p[(p["dte"] == 0) & p["ok"]].sort_values(["day", "ts"])
    p["sigma"] = p["s0"] / np.sqrt(p["T"])
    out = []
    for day, g in p.groupby("day"):
        s = g.set_index("ts")[["F", "sigma"]]
        fut = s.reindex(s.index + pd.Timedelta(minutes=h))
        fut.index = s.index
        et = s.index.tz_convert(config.ET)
        w = pd.DataFrame({"day": day, "r": np.log(fut["F"] / s["F"]),
                          "vr": fut["sigma"] / s["sigma"], "sigma0": s["sigma"],
                          "mod": et.hour * 60 + et.minute}).dropna()
        out.append(w.reset_index())
    return pd.concat(out, ignore_index=True)


SEASON_BUCKET = 30  # minutes per bucket of the intraday volatility profile


def intraday_profile(past: pd.DataFrame) -> pd.Series:
    """Relative 15-minute volatility by half hour of the day, from standardised past returns."""
    z2 = (past["r"] / past["sigma0"]) ** 2
    return np.sqrt(z2.groupby(past["mod"] // SEASON_BUCKET).mean() / z2.mean())


def scenarios(lib: pd.DataFrame, day: pd.Timestamp, sigma_now: float, h: int, method: str,
              rng: np.random.Generator, mod: int | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Scenario (log return, ATM-vol ratio) pairs from earlier days.

    FHS_TOD is seasonally adjusted FHS: each past return is rescaled by today's implied vol and by
    the ratio of the intraday volatility profile now vs when it happened. The open is far more
    volatile per minute than lunch; pooled FHS understated morning risk and overstated midday
    risk in the backtest.
    """
    past = lib[lib["day"] < day]
    if past["day"].nunique() < 3:
        return None
    if method == "FHS_TOD" and mod is not None:
        prof = intraday_profile(past)
        f_then = (past["mod"] // SEASON_BUCKET).map(prof).fillna(1.0).to_numpy()
        f_now = float(prof.get(mod // SEASON_BUCKET, 1.0))
        idx = rng.choice(len(past), size=min(N_SCEN, len(past)), replace=False)
        x = past.iloc[idx]
        r = x["r"].to_numpy() * sigma_now / x["sigma0"].to_numpy() * f_now / f_then[idx]
        return r, x["vr"].to_numpy()
    if method in ("HS", "FHS"):
        idx = rng.choice(len(past), size=min(N_SCEN, len(past)), replace=False)
        x = past.iloc[idx]
        r = x["r"].to_numpy()
        if method == "FHS":
            r = r * sigma_now / x["sigma0"].to_numpy()
        return r, x["vr"].to_numpy()
    # MC: Gaussian at today's implied vol, vol shock with the historical spread and correlation
    hy = h / V.YEAR_MIN
    z = past["r"] / (past["sigma0"] * np.sqrt(hy))
    lv = np.log(past["vr"])
    rho = float(np.corrcoef(z, lv)[0, 1])
    z1 = rng.standard_normal(N_SCEN)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(N_SCEN)
    return sigma_now * np.sqrt(hy) * z1, np.exp(lv.std() * z2)


# ----------------------------------------------------------------------------- revaluation
def _state(res: DayResult, ts) -> dict:
    g = res.minutes.set_index("ts").loc[ts]
    grid = res.data.grid.set_index("ts").loc[ts]
    k = res.kalshi_pos[res.kalshi_pos["ts"] == ts] if not res.kalshi_pos.empty else res.kalshi_pos
    s = res.spread_pos[res.spread_pos["ts"] == ts] if not res.spread_pos.empty else res.spread_pos
    return {"F": float(grid["F"]), "T": float(grid["T"]), "sigma": float(grid["sigma_atm"]),
            "p": tuple(float(grid[c]) for c in svi.PARAMS),
            "k_lo": k["lo"].to_numpy() if len(k) else np.zeros(0),
            "k_hi": k["hi"].to_numpy() if len(k) else np.zeros(0),
            "k_q": k["pos"].to_numpy() if len(k) else np.zeros(0),
            "s_K": s["strike"].to_numpy() if len(s) else np.zeros(0),
            "s_u": s["pos"].to_numpy() if len(s) else np.zeros(0),
            "mes": {v: float(g[c]) if c else 0.0 for v, (_, c) in VARIANTS.items()},
            "k_delta": float(g["k_delta"]), "s_delta": float(g["s_delta"])}


def component_pnl(st: dict, dF, dvol, dt) -> tuple[np.ndarray, np.ndarray]:
    """P&L of the Kalshi leg and the call-spread leg under scenario arrays (dF, dvol)."""
    dF, dvol = np.atleast_1d(dF)[:, None], np.atleast_1d(dvol)[:, None]
    F, T, p = st["F"], st["T"], st["p"]
    kp = np.zeros(dF.shape[0])
    sp = np.zeros(dF.shape[0])
    if len(st["k_q"]):
        lo, hi = st["k_lo"][None, :], st["k_hi"][None, :]
        v0 = V.kalshi_value(lo, hi, F, T, p)
        v1 = V.kalshi_value(lo, hi, F, T, p, dF=dF, dvol=dvol, dt=dt)
        kp = ((v1 - v0) * st["k_q"][None, :]).sum(axis=1)
    if len(st["s_u"]):
        K = st["s_K"][None, :]
        v0 = V.spread_value(K, F, T, p)
        v1 = V.spread_value(K, F, T, p, dF=dF, dvol=dvol, dt=dt)
        sp = ((v1 - v0) * st["s_u"][None, :]).sum(axis=1)
    return kp, sp


def variant_pnl(st: dict, kp, sp, dF) -> dict[str, np.ndarray]:
    return {v: kp + (sp if use_cs else 0.0) + st["mes"][v] * V.MES_MULT * np.asarray(dF)
            for v, (use_cs, _) in VARIANTS.items()}


def var_es(pnl: np.ndarray) -> tuple[float, float]:
    loss = -np.asarray(pnl)
    var = float(np.quantile(loss, ALPHA_VAR))
    tail = loss[loss >= np.quantile(loss, ALPHA_ES)]
    return var, float(tail.mean())


def var975(pnl: np.ndarray) -> float:
    return float(np.quantile(-np.asarray(pnl), ALPHA_ES))


def realised(res: DayResult, ts, st: dict, h: int) -> dict[str, float]:
    """Hypothetical P&L of the frozen book over (ts, ts + h]: refitted smile or settlement."""
    grid = res.data.grid.set_index("ts")
    t1 = ts + pd.Timedelta(minutes=h)
    if t1 <= grid.index[-1]:
        g1 = grid.loc[grid.index[grid.index <= t1][-1]]
        F1, T1, p1 = float(g1["F"]), float(g1["T"]), tuple(float(g1[c]) for c in svi.PARAMS)
        kp = (V.kalshi_value(st["k_lo"], st["k_hi"], F1, T1, p1)
              - V.kalshi_value(st["k_lo"], st["k_hi"], st["F"], st["T"], st["p"])) @ st["k_q"] if len(st["k_q"]) else 0.0
        sp = (V.spread_value(st["s_K"], F1, T1, p1)
              - V.spread_value(st["s_K"], st["F"], st["T"], st["p"])) @ st["s_u"] if len(st["s_u"]) else 0.0
    else:  # horizon reaches the close: settle
        F1 = res.data.close
        pay = ((st["k_lo"] <= F1) & (F1 < st["k_hi"])).astype(float)
        kp = (pay - V.kalshi_value(st["k_lo"], st["k_hi"], st["F"], st["T"], st["p"])) @ st["k_q"] if len(st["k_q"]) else 0.0
        sp = (V.spread_payoff(st["s_K"], F1) - V.spread_value(st["s_K"], st["F"], st["T"], st["p"])) @ st["s_u"] if len(st["s_u"]) else 0.0
    out = variant_pnl(st, np.atleast_1d(kp), np.atleast_1d(sp), np.array([F1 - st["F"]]))
    return {k: float(np.ravel(v)[0]) for k, v in out.items()}


def to_close_distribution(st: dict, n: int = N_SCEN, rng=None) -> np.ndarray:
    """Samples of S_T from the SVI risk-neutral distribution (inverse CDF of 1 - Up(K))."""
    rng = rng or np.random.default_rng(0)
    s0 = np.sqrt(max(svi.w(st["p"], 0.0), 1e-12))
    K = st["F"] * np.exp(np.linspace(-10 * s0, 10 * s0, 4001))
    cdf = 1 - V.up_prob(K, st["F"], st["T"], st["p"])
    cdf = np.clip(np.maximum.accumulate(cdf), 0, 1)
    return np.interp(rng.uniform(cdf[0], cdf[-1], n), cdf, K)


def snapshot_var(res: DayResult, lib: pd.DataFrame, cfg: Config = Config(), seed: int = 7) -> pd.DataFrame:
    h = cfg.snapshot_every
    hy = h / V.YEAR_MIN
    rng = np.random.default_rng(seed)
    m = res.minutes
    et = m["ts"].dt.tz_convert(config.ET)
    snaps = m.loc[(et.dt.minute % h == 0) & (et.dt.hour * 60 + et.dt.minute >= 9 * 60 + 45)
                  & (et.dt.hour * 60 + et.dt.minute <= 15 * 60 + 45), "ts"]
    day = pd.Timestamp(res.day)
    rows = []
    for ts in snaps:
        st = _state(res, ts)
        if not len(st["k_q"]):
            continue
        base = {"day": day, "ts": ts, "F": st["F"], "sigma": st["sigma"],
                "gross": float(np.abs(st["k_q"]).sum()), "k_delta": st["k_delta"]}
        real = realised(res, ts, st, h)
        for v, x in real.items():
            rows.append({**base, "variant": v, "method": "realised", "pnl": x})
        et_now = ts.tz_convert(config.ET)
        for method in ("HS", "FHS", "FHS_TOD", "MC"):
            sc = scenarios(lib, day, st["sigma"], h, method, rng, mod=et_now.hour * 60 + et_now.minute)
            if sc is None:
                continue
            r, vr = sc
            dF = st["F"] * (np.exp(r) - 1)
            kp, sp = component_pnl(st, dF, st["sigma"] * (vr - 1), hy)
            for v, pnl in variant_pnl(st, kp, sp, dF).items():
                var, es = var_es(pnl)
                rows.append({**base, "variant": v, "method": method, "VaR": var, "ES": es,
                             "VaR975": var975(pnl)})
        sd = st["F"] * st["sigma"] * np.sqrt(hy)
        for v, (use_cs, col) in VARIANTS.items():
            delta = st["k_delta"] + (st["s_delta"] if use_cs else 0.0) + st["mes"][v] * V.MES_MULT
            rows.append({**base, "variant": v, "method": "DN", "VaR": norm.ppf(ALPHA_VAR) * abs(delta) * sd,
                         "ES": norm.pdf(norm.ppf(ALPHA_ES)) / (1 - ALPHA_ES) * abs(delta) * sd,
                         "VaR975": norm.ppf(ALPHA_ES) * abs(delta) * sd})
        # to-close risk under the options-implied (risk-neutral) distribution
        ST = to_close_distribution(st, rng=rng)
        pay = ((st["k_lo"][None, :] <= ST[:, None]) & (ST[:, None] < st["k_hi"][None, :])).astype(float)
        kp = (pay - V.kalshi_value(st["k_lo"], st["k_hi"], st["F"], st["T"], st["p"])[None, :]) @ st["k_q"]
        sp = np.zeros_like(kp)
        if len(st["s_u"]):
            sp = (V.spread_payoff(st["s_K"][None, :], ST[:, None])
                  - V.spread_value(st["s_K"], st["F"], st["T"], st["p"])[None, :]) @ st["s_u"]
        for v, pnl in variant_pnl(st, kp, sp, ST - st["F"]).items():
            var, es = var_es(pnl)
            rows.append({**base, "variant": v, "method": "to_close_Q", "VaR": var, "ES": es})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- backtest
def kupiec(n: int, x: int, p: float = 1 - ALPHA_VAR) -> float:
    """p-value of Kupiec's proportion-of-failures LR test (H0: exception rate = p)."""
    if n == 0:
        return np.nan
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - phat) + (x * np.log(phat) if x else 0.0) if phat < 1 else 0.0
    return float(chi2.sf(-2 * (ll0 - ll1), 1))


def backtest(snap: pd.DataFrame) -> pd.DataFrame:
    real = snap[snap["method"] == "realised"][["ts", "variant", "pnl"]]
    est = (snap[snap["method"].isin(["HS", "FHS", "FHS_TOD", "MC", "DN"])].drop(columns=["pnl"], errors="ignore")
           .merge(real, on=["ts", "variant"]))
    rows = []
    for (v, mth), g in est.groupby(["variant", "method"]):
        exc = g["pnl"] < -g["VaR"]
        tail = g.loc[exc, "pnl"]
        rows.append({"variant": v, "method": mth, "snapshots": len(g), "days": g["ts"].dt.date.nunique(),
                     "mean VaR": g["VaR"].mean(), "mean ES": g["ES"].mean(),
                     "exceptions": int(exc.sum()), "expected": len(g) * (1 - ALPHA_VAR),
                     "rate %": 100 * exc.mean(), "Kupiec p": kupiec(len(g), int(exc.sum())),
                     "avg loss on exceptions": -tail.mean() if len(tail) else np.nan})
    return pd.DataFrame(rows).set_index(["variant", "method"])


# ----------------------------------------------------------------------------- stress
def stress_grid(res: DayResult, ts, moves=(-0.03, -0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.03),
                vol_shocks=(-0.5, -0.25, 0.0, 0.5, 1.0), variant: str = "unhedged") -> pd.DataFrame:
    """Instantaneous P&L for index moves x relative ATM-vol shocks (rows: vol shock)."""
    st = _state(res, ts)
    mv, vs = np.meshgrid(moves, vol_shocks)
    dF = st["F"] * mv.ravel()
    kp, sp = component_pnl(st, dF, st["sigma"] * vs.ravel(), 0.0)
    pnl = variant_pnl(st, kp, sp, dF)[variant].reshape(mv.shape)
    return pd.DataFrame(pnl, index=[f"vol {100 * v:+.0f}%" for v in vol_shocks],
                        columns=[f"{100 * m:+.1f}%" for m in moves])


def expiry_profile(res: DayResult, ts, S: np.ndarray) -> pd.DataFrame:
    """P&L at the close as a function of the closing level for the book frozen at ts."""
    st = _state(res, ts)
    pay = ((st["k_lo"][None, :] <= S[:, None]) & (S[:, None] < st["k_hi"][None, :])).astype(float)
    kp = (pay - V.kalshi_value(st["k_lo"], st["k_hi"], st["F"], st["T"], st["p"])[None, :]) @ st["k_q"]
    sp = np.zeros_like(kp)
    if len(st["s_u"]):
        sp = (V.spread_payoff(st["s_K"][None, :], S[:, None])
              - V.spread_value(st["s_K"], st["F"], st["T"], st["p"])[None, :]) @ st["s_u"]
    out = variant_pnl(st, kp, sp, S - st["F"])
    return pd.DataFrame({"S": S, **out})
