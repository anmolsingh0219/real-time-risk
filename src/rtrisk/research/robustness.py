"""Robustness of the findings: out-of-sample, day-clustered inference, latency, fills, sensitivity, VaR.

Development sample: Oct 2 - Nov 30, 2026. Every modelling choice (SVI fit window and QC, trading
threshold, clip, limits, VaR set-up) was made on it. Out-of-sample: Jan 2 - Oct 1, 2026, added
afterwards and evaluated with nothing changed.

Contracts on one day all settle on the same close, so rows are not independent: every test here
resamples or aggregates by *day*.
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .. import config, storage
from ..book import simulate as S
from ..book import var as VR
from ..pricing.report import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, OUT, SURFACE, _md, _style

log = logging.getLogger(__name__)
DEV_START = pd.Timestamp("2026-10-02")
B = 10_000
RNG = np.random.default_rng(11)


def sample_of(day) -> str:
    return "dev (Oct-Nov)" if pd.Timestamp(day) >= DEV_START else "out-of-sample (Jan-Sep)"


def boot_mean(x, b: int = B) -> tuple[float, float, float, float]:
    """Mean, 95% bootstrap CI over days, and the bootstrap p-value of mean <= 0 (two-sided)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan
    m = RNG.choice(x, size=(b, len(x)), replace=True).mean(axis=1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float(p)


# ----------------------------------------------------------------------------- pricing agreement
COLS = ["day", "ts", "series", "dte", "z", "k_bid", "k_ask", "k_mid", "k_spread", "two_sided", "p_svi",
        "p_cs", "ok", "minutes_to_close", "outcome"]


def compare_rows() -> pd.DataFrame:
    """Usable minute rows (two-sided, spread <= 5c, QC-passing fit), read day by day to save memory."""
    out = []
    for f in sorted((config.DATA_DIR / "derived" / "kalshi_compare").glob("kalshi_compare_*.parquet")):
        d = pd.read_parquet(f, columns=COLS)
        d = d[d["two_sided"] & (d["k_spread"] <= 0.05 + 1e-9) & d["ok"] & d["p_svi"].notna()
              & (d["minutes_to_close"] >= 1)]
        out.append(d.drop(columns=["two_sided", "ok"]).astype({"z": "float32", "p_cs": "float32"}))
    q = pd.concat(out, ignore_index=True)
    q["err"] = q["p_svi"] - q["k_mid"]
    q["sample"] = q["day"].map(sample_of)
    q["month"] = pd.to_datetime(q["day"]).dt.to_period("M").astype(str)
    return q


def agreement_by(q: pd.DataFrame, by: str) -> pd.DataFrame:
    a = q[q["k_mid"].between(0.05, 0.95)]
    inside = (a["p_svi"] >= a["k_bid"] - 1e-9) & (a["p_svi"] <= a["k_ask"] + 1e-9)
    g = a.assign(inside=inside, abs_err=a["err"].abs()).groupby(by)
    return pd.DataFrame({"days": g["day"].nunique(), "obs": g.size(), "MAE (c)": 100 * g["abs_err"].mean(),
                         "bias (c)": 100 * g["err"].mean(), "inside bid-ask %": 100 * g["inside"].mean(),
                         "Kalshi spread (c)": 100 * g["k_spread"].mean()})


def tail_bias(q: pd.DataFrame) -> pd.DataFrame:
    """Kalshi minus options in the tails (|z| >= 2): per-day mean, bootstrapped over days."""
    t = q[(q["z"].abs() >= 2) & q["k_mid"].between(0.05, 0.95)]
    rows = {}
    for name, sub in [("all days", t), *t.groupby("sample")]:
        per_day = (-sub["err"]).groupby(sub["day"]).mean() * 100
        m, lo, hi, p = boot_mean(per_day)
        below = (sub["p_svi"] < sub["k_bid"] - 1e-9).mean() * 100
        rows[name] = {"days": len(per_day), "Kalshi - options (c)": m, "95% CI low": lo, "95% CI high": hi,
                      "p-value": p, "options below Kalshi bid %": below}
    return pd.DataFrame(rows).T


def calibration(q: pd.DataFrame) -> pd.DataFrame:
    """Brier score difference (Kalshi - options) on half-hourly snapshots, day-clustered."""
    s = q[q["outcome"].notna() & q["k_mid"].between(0.02, 0.98)]
    s = s[s["ts"].dt.tz_convert(config.ET).dt.minute.isin([0, 30])]
    s = s.assign(bk=(s["k_mid"] - s["outcome"]) ** 2, bs=(s["p_svi"] - s["outcome"]) ** 2)
    rows = {}
    for name, sub in [("all days", s), *s.groupby("sample")]:
        d = sub.groupby("day")[["bk", "bs"]].mean()
        m, lo, hi, p = boot_mean(d["bk"] - d["bs"])
        rows[name] = {"days": len(d), "snapshots": len(sub), "Brier Kalshi": sub["bk"].mean(),
                      "Brier options": sub["bs"].mean(), "diff x1e4 (Kalshi - options)": 1e4 * m,
                      "95% CI low": 1e4 * lo, "95% CI high": 1e4 * hi, "p-value": p}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- book P&L
def book_pnl(d: pd.DataFrame, by: str = "sample") -> pd.DataFrame:
    d = d.assign(sample=d["day"].map(sample_of), month=pd.to_datetime(d["day"]).dt.to_period("M").astype(str))
    rows = []
    for key, g in [("all days", d), *d.groupby(by)]:
        for v in ("unhedged", "delta", "cs"):
            m, lo, hi, p = boot_mean(g[f"pnl_{v}"])
            x = g[f"pnl_{v}"]
            rows.append({by: key, "hedge": v, "days": len(g), "mean $/day": m, "95% CI low": lo, "95% CI high": hi,
                         "p-value": p, "Sharpe (ann.)": x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan,
                         "worst day $": x.min(), "edge c/contract": 100 * g["entry_edge"].sum() / max(g["contracts"].sum(), 1)})
    return pd.DataFrame(rows).set_index([by, "hedge"])


def regimes(d: pd.DataFrame) -> pd.DataFrame:
    """Daily P&L by tercile of the morning 0DTE ATM vol (10:00 ET)."""
    p = storage.read_derived("svi_params")
    p = p[(p["dte"] == 0) & p["ok"]]
    hm = p["ts"].dt.tz_convert(config.ET).dt.strftime("%H:%M")
    v10 = (p.loc[hm == "10:00"].assign(vol=lambda x: x["s0"] / np.sqrt(x["T"]))
           .groupby("day")["vol"].first())
    d = d.merge(v10.rename("vol10"), left_on="day", right_index=True, how="inner")
    d["regime"] = pd.qcut(d["vol10"], 3, labels=["low vol", "mid vol", "high vol"])
    rows = []
    for r, g in d.groupby("regime", observed=True):
        for v in ("unhedged", "delta"):
            m, lo, hi, pv = boot_mean(g[f"pnl_{v}"])
            rows.append({"regime": r, "hedge": v, "days": len(g), "ATM vol at 10:00": g["vol10"].mean(),
                         "mean $/day": m, "95% CI low": lo, "95% CI high": hi, "p-value": pv})
    return pd.DataFrame(rows).set_index(["regime", "hedge"])


# ----------------------------------------------------------------------------- sensitivity / latency
def _grid_day(day, cfgs: dict) -> list[dict]:
    d = S.load_day(day)
    out = []
    for name, cfg in cfgs.items():
        s = S.simulate_day(d, cfg).summary
        out.append({"config": name, **{k: s[k] for k in ("day", "trades", "contracts", "entry_edge", "fees",
                                                          "pnl_unhedged", "pnl_delta", "pnl_cs")}})
    return out


def grid(days, cfgs: dict, workers: int = 6) -> pd.DataFrame:
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_grid_day, d, cfgs) for d in days]
        for f in as_completed(futs):
            try:
                rows.extend(f.result())
            except Exception as e:
                log.warning("grid day failed: %s", e)
    return pd.DataFrame(rows)


def summarise_grid(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, x in g.groupby("config", sort=False):
        mu, lo, hi, p = boot_mean(x["pnl_delta"])
        rows.append({"config": name, "days": len(x), "trades/day": x["trades"].mean(),
                     "edge c/contract": 100 * x["entry_edge"].sum() / max(x["contracts"].sum(), 1),
                     "unhedged $/day": x["pnl_unhedged"].mean(), "delta-hedged $/day": mu,
                     "delta 95% CI": f"[{lo:,.0f}, {hi:,.0f}]", "delta p-value": p, "_lo": lo, "_hi": hi})
    return pd.DataFrame(rows).set_index("config")


# ----------------------------------------------------------------------------- VaR backtests
def christoffersen(hits_by_day: list[np.ndarray]) -> float:
    """p-value of the independence test: are breaches clustered within the day?"""
    n = np.zeros((2, 2))
    for h in hits_by_day:
        h = h.astype(int)
        for a, b in zip(h[:-1], h[1:]):
            n[a, b] += 1
    n00, n01, n10, n11 = n[0, 0], n[0, 1], n[1, 0], n[1, 1]
    if n01 + n11 == 0:
        return np.nan
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / n.sum()

    def ll(k, q):
        return k * np.log(q) if k > 0 and q > 0 else 0.0
    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    return float(chi2.sf(-2 * (l0 - l1), 1))


def var_backtests(var: pd.DataFrame) -> pd.DataFrame:
    real = var[var["method"] == "realised"][["ts", "variant", "pnl"]]
    est = var[var["method"].isin(["HS", "FHS", "FHS_TOD", "MC", "DN"])].drop(columns=["pnl"], errors="ignore")
    est = est.merge(real, on=["ts", "variant"]).sort_values("ts")
    rows = []
    for (v, m), g in est.groupby(["variant", "method"]):
        hit = (g["pnl"] < -g["VaR"]).to_numpy()
        days = g["ts"].dt.tz_convert(config.ET).dt.date
        hits_by_day = [hit[(days == d).to_numpy()] for d in days.unique()]
        loss = -g["pnl"].to_numpy()
        z2 = np.nan
        if "VaR975" in g and g["VaR975"].notna().all():
            # Acerbi-Szekely Z2 (> 0: ES too small), on snapshots with a meaningful loss tail
            ok = (g["ES"].to_numpy() > 1.0) & (g["VaR975"].to_numpy() > 0)
            i975 = loss[ok] > g["VaR975"].to_numpy()[ok]
            z2 = float(np.mean(loss[ok] * i975 / (0.025 * g["ES"].to_numpy()[ok])) - 1) if ok.any() else np.nan
        rows.append({"variant": v, "method": m, "snapshots": len(g), "breaches": int(hit.sum()),
                     "rate %": 100 * hit.mean(), "Kupiec p": VR.kupiec(len(g), int(hit.sum())),
                     "Christoffersen p": christoffersen(hits_by_day), "AS Z2 (ES)": z2})
    return pd.DataFrame(rows).set_index(["variant", "method"])


def depth_stats() -> pd.DataFrame:
    """Displayed top-of-book size on same-day 4pm KXINXU contracts (live snapshots, Nov 30 onward)."""
    m = storage.read("kalshi_markets")
    m = m[m["series"] == "KXINXU"]
    et = m["close_time"].dt.tz_convert(config.ET)
    snap = m["snapshot_ts"].dt.tz_convert(config.ET)
    mod = snap.dt.hour * 60 + snap.dt.minute
    m = m[(et.dt.hour == 16) & (snap.dt.date == et.dt.date) & mod.between(9 * 60 + 35, 15 * 60 + 45)]
    mid = (m["yes_bid"] + m["yes_ask"]) / 2
    m = m[(m["yes_bid"] > 0) & (m["yes_ask"] < 1) & (m["yes_ask"] - m["yes_bid"] <= 0.05) & mid.between(0.05, 0.95)]
    return pd.DataFrame({
        "snapshots": [m["snapshot_ts"].nunique()], "days": [m["snapshot_ts"].dt.tz_convert(config.ET).dt.date.nunique()],
        "median ask size": [m["yes_ask_size"].median()], "25th pct ask size": [m["yes_ask_size"].quantile(0.25)],
        "median bid size": [m["yes_bid_size"].median()], "25th pct bid size": [m["yes_bid_size"].quantile(0.25)],
        "quotes with >= 100 on the side we'd take %": [50 * ((m["yes_ask_size"] >= 100).mean() + (m["yes_bid_size"] >= 100).mean())],
    }).T.rename(columns={0: "value"})


# ----------------------------------------------------------------------------- figures
def fig_monthly(d: pd.DataFrame, q: pd.DataFrame, plt):
    d = d.assign(month=pd.to_datetime(d["day"]).dt.to_period("M"))
    months = sorted(d["month"].unique())
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True)
    x = np.arange(len(months))
    for i, (v, color, lab) in enumerate((("unhedged", BLUE, "Unhedged"), ("delta", ORANGE, "Delta-hedged (MES)"))):
        stats = [boot_mean(d.loc[d["month"] == mo, f"pnl_{v}"], 2000) for mo in months]
        mu = np.array([s[0] for s in stats])
        lo = np.array([s[1] for s in stats])
        hi = np.array([s[2] for s in stats])
        off = (i - 0.5) * 0.25
        a1.vlines(x + off, lo, hi, color=color, lw=2, alpha=0.5)
        a1.plot(x + off, mu, "o", color=color, ms=5, label=lab)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.axvspan(len(months) - 2.5, len(months) - 0.5, color=GRID, alpha=0.6, lw=0)
    a1.text(len(months) - 1.5, a1.get_ylim()[1], "development\nsample", ha="center", va="top", fontsize=8, color=INK2)
    a1.set_ylabel("mean P&L per day ($), 95% CI")
    a1.legend(loc="lower left")
    a1.set_title("Out of sample: the same rules, months the model never saw")
    qq = q[q["k_mid"].between(0.05, 0.95)].assign(month=lambda z: pd.to_datetime(z["day"]).dt.to_period("M"))
    inside = ((qq["p_svi"] >= qq["k_bid"] - 1e-9) & (qq["p_svi"] <= qq["k_ask"] + 1e-9)).groupby(qq["month"]).mean()
    tails = qq[qq["z"].abs() >= 2]
    tb = (-tails["err"]).groupby(tails["month"]).mean() * 100
    ins = [100 * inside.get(mo, np.nan) for mo in months]
    a2.bar(x, ins, width=0.55, color=AQUA)
    for xi, mo, yi in zip(x, months, ins):
        a2.text(xi, yi - 3, f"{yi:.0f}%", ha="center", va="top", fontsize=8, color=SURFACE)
        v = tb.get(mo, np.nan)
        if np.isfinite(v):
            a2.text(xi, yi + 2, f"{v:+.1f}c", ha="center", va="bottom", fontsize=8, color=INK2)
    a2.set_ylim(0, 105)
    a2.set_ylabel("options price inside\nKalshi bid-ask (%)")
    a2.set_xticks(x, [m.strftime("%b") for m in months])
    a2.set_title("Agreement holds every month; above each bar: Kalshi's tail premium (|z| >= 2)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_latency(lat: pd.DataFrame, plt):
    x = lat["latency"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    a1.plot(x, lat["edge c/contract"], "o-", color=BLUE)
    for xi, yi, n in zip(x, lat["edge c/contract"], lat["trades/day"]):
        a1.text(xi, yi + 0.04, f"{n:.0f}/day", fontsize=7.5, color=INK2, ha="center", va="bottom")
    a1.set_ylim(0, lat["edge c/contract"].max() * 1.25)
    a1.set_title("Edge per contract at entry", fontsize=10)
    a1.set_ylabel("cents")
    mu = lat["delta-hedged $/day"].to_numpy()
    a2.vlines(x, lat["_lo"], lat["_hi"], color=ORANGE, lw=2, alpha=0.5)
    a2.plot(x, mu, "o-", color=ORANGE)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_title("Delta-hedged P&L per day, 95% CI", fontsize=10)
    a2.set_ylabel("$")
    for a in (a1, a2):
        a.set_xticks(x)
        a.set_xlabel("minutes from signal to order arrival")
    fig.suptitle("Slower execution keeps less of the edge (IOC at the price seen)", x=0.02, ha="left",
                 fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- main
def main(run_grids: bool = True, fills_days: int = 40, workers: int = 6) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = storage.read_derived("book_daily").sort_values("day")
    days = sorted(pd.to_datetime(d["day"]).dt.date)
    q = compare_rows()
    var = storage.read_derived("book_var")
    parts = ["# Robustness\n",
             f"Development sample: Oct 2 - Nov 30, 2026 ({(pd.to_datetime(d['day']) >= DEV_START).sum()} days). "
             f"Out-of-sample: Jan 2 - Oct 1, 2026 ({(pd.to_datetime(d['day']) < DEV_START).sum()} days), "
             "evaluated with every rule frozen. CIs and p-values bootstrap whole days (10,000 draws).\n",
             "## Options vs Kalshi agreement\n", _md(agreement_by(q, "sample")), "",
             "## Kalshi's tail premium (|z| >= 2)\n", _md(tail_bias(q), 3), "",
             "## Calibration vs settlement (Brier, day-clustered)\n", _md(calibration(q), 4), "",
             "## Book P&L by sample\n", _md(book_pnl(d)), "",
             "## Book P&L by month\n", _md(book_pnl(d, "month")), "",
             "## Volatility regimes (tercile of 10:00 ATM vol)\n", _md(regimes(d)), "",
             "## VaR backtests (15-minute, 99%): Kupiec, Christoffersen independence, Acerbi-Szekely Z2\n",
             _md(var_backtests(var), 3), ""]
    lat = None
    if run_grids:
        base = S.Config()
        lat_cfgs = {f"latency {L} min": replace(base, latency_min=L) for L in (0, 1, 2, 5)}
        thr_cfgs = {f"threshold {t * 100:.1f}c": replace(base, threshold=t) for t in (0.0, 0.005, 0.01, 0.02, 0.03)}
        thr_cfgs.update({"cooldown 1 min": replace(base, cooldown_min=1), "cooldown 15 min": replace(base, cooldown_min=15),
                         "max spread 3c": replace(base, max_spread=0.03)})
        gl = grid(days, lat_cfgs, workers)
        gt = grid(days, thr_cfgs, workers)
        lat = summarise_grid(gl)
        lat["latency"] = [int(i.split()[1]) for i in lat.index]
        parts += ["## Execution latency (IOC limit at the price seen, filled only if still there)\n",
                  _md(lat.drop(columns=["latency", "_lo", "_hi"])), "",
                  "## Parameter sensitivity (all days, zero latency)\n",
                  _md(summarise_grid(gt).drop(columns=["_lo", "_hi"])), ""]
    if fills_days:
        from . import fills
        rng = np.random.default_rng(3)
        pick = sorted(rng.choice(np.array(days, dtype=object), size=min(fills_days, len(days)), replace=False))
        prints = fills.fetch_for_book(list(pick))
        bt = storage.read_derived("book_trades")
        bt = bt[pd.to_datetime(bt["day"]).dt.date.isin(pick)]
        fc = fills.fill_check(bt, prints).merge(
            storage.read_derived("kalshi_compare")[["ticker", "outcome"]].drop_duplicates("ticker"), on="ticker")
        pnl_full = fc["qty"] * (fc["outcome"] - fc["price"]) - fc["fee"]
        per_c = 100 * (fc["edge"] * fc["fill_frac"]).sum() / (fc["qty"].abs() * fc["fill_frac"]).sum()
        parts += [f"## Fill check against Kalshi trade prints ({len(pick)} random days, {len(fc):,} simulated orders)\n",
                  _md(pd.DataFrame({
                      "orders with any same-side print at our price within 1 min %": [100 * (fc["observed"] > 0).mean()],
                      "orders fully covered by printed volume %": [100 * (fc["fill_frac"] >= 1).mean()],
                      "median printed volume / our size": [float((fc["observed"] / fc["qty"].abs()).median())],
                      "contracts filled if capped at printed volume %": [100 * (fc["qty"].abs() * fc["fill_frac"]).sum() / fc["qty"].abs().sum()],
                      "edge c/contract, capped fills": [per_c],
                      "unhedged P&L, full fills $": [pnl_full.sum()],
                      "unhedged P&L, capped fills $": [(pnl_full * fc["fill_frac"]).sum()],
                  }).T.rename(columns={0: "value"}), 3), ""]
    parts += ["## Displayed depth on Kalshi (live snapshots; the historical depth is not public)\n",
              _md(depth_stats(), 1), "",
              "Fill realism is bracketed: printed volume is a floor (a displayed quote can be taken even if "
              "nobody else did), displayed depth a ceiling (queue and cancellations ignored).\n"]
    (OUT / "robustness.md").write_text("\n".join(parts))
    plt = _style()
    figs = {"fig_rob_monthly.png": fig_monthly(d, q, plt)}
    if lat is not None:
        figs["fig_rob_latency.png"] = fig_latency(lat, plt)
    for name, fig in figs.items():
        fig.savefig(OUT / name, bbox_inches="tight")
        plt.close(fig)
    print((OUT / "robustness.md").read_text())
