"""Tables and figures for the binary book: P&L by hedge variant, attribution, VaR backtest,
stress tests and pin risk. Writes data/derived/report/book_summary.md and fig_book_*.png."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .. import config, storage
from ..pricing.report import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, OUT, SURFACE, _md, _style
from ..pricing import surface
from . import simulate as S
from . import valuation as V
from . import var as VR

YELLOW = "#eda100"
VARIANT_LABEL = {"unhedged": "Unhedged", "delta": "Delta-hedged (MES)", "cs": "Call-spread hedged",
                 "cs_delta": "Call-spread + MES"}
VARIANT_COLOR = {"unhedged": BLUE, "delta": ORANGE, "cs": AQUA, "cs_delta": YELLOW}
RED, NEUTRAL = "#c43c3b", "#f0efec"
DIV_BLUE = "#1c5cab"


def load():
    d = storage.read_derived("book_daily").sort_values("day")
    if d.empty:
        raise SystemExit("no book outputs yet: run `rtrisk book` first")
    return (d, storage.read_derived("book_trades"), storage.read_derived("book_attribution"),
            storage.read_derived("book_var"))


# ----------------------------------------------------------------------------- tables
def pnl_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for v, lab in VARIANT_LABEL.items():
        x = d[f"pnl_{v}"]
        rows[lab] = {"days": len(x), "total $": x.sum(), "mean $/day": x.mean(), "std $/day": x.std(),
                     "t-stat": x.mean() / x.std() * np.sqrt(len(x)),
                     "Sharpe (ann.)": x.mean() / x.std() * np.sqrt(252),
                     "worst day $": x.min(), "best day $": x.max(), "positive days %": 100 * (x > 0).mean()}
    return pd.DataFrame(rows).T


def activity_table(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "trades": [d["trades"].sum()], "contracts": [d["contracts"].sum()],
        "buys / sells": [f"{int(d['buys'].sum())} / {int(d['sells'].sum())}"],
        "Kalshi fees $": [d["fees"].sum()], "fees per contract (c)": [100 * d["fees"].sum() / d["contracts"].sum()],
        "entry edge $ (fair - price - fee)": [d["entry_edge"].sum()],
        "call-spread hedge cost $": [d["hedge_cost_cs"].sum()], "MES hedge cost $": [d["hedge_cost_mes"].sum()],
        "avg max gross contracts": [d["max_gross"].mean()], "avg max |$delta| per pt": [d["max_abs_delta"].mean()],
    }).T.rename(columns={0: f"{len(d)}-day total"})


def attribution_table(d: pd.DataFrame, attr: pd.DataFrame) -> pd.DataFrame:
    a = attr[~attr["expiry_step"]]
    r2 = 1 - a["unexplained"].var() / a["actual"].var()
    parts = {
        "entry edge (fair - price - fees)": d["entry_edge"].sum(),
        "delta": d["attr_delta"].sum(), "gamma": d["attr_gamma"].sum(), "vega": d["attr_vega"].sum(),
        "theta": d["attr_theta"].sum(), "unexplained (skew, higher order, refit noise)": d["attr_unexplained"].sum(),
        "expiry step (last minute -> settlement)": d["attr_expiry"].sum(),
    }
    t = pd.DataFrame({"$": parts})
    t.loc["= total (unhedged P&L)"] = t["$"].sum()
    t.loc["check: realised unhedged P&L"] = d["pnl_unhedged"].sum()
    t.loc["1-min Greek explain R^2"] = r2
    return t


def risk_table(var: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for v, lab in VARIANT_LABEL.items():
        x = var[(var["variant"] == v)]
        rows[lab] = {"mean 15-min VaR99 HS $": x.loc[x["method"] == "HS", "VaR"].mean(),
                     "mean 15-min ES97.5 FHS $": x.loc[x["method"] == "FHS", "ES"].mean(),
                     "mean to-close ES97.5 (options-implied) $": x.loc[x["method"] == "to_close_Q", "ES"].mean(),
                     "std of daily P&L $": d[f"pnl_{v}"].std()}
    t = pd.DataFrame(rows).T
    base = t.loc["Unhedged"]
    for c in list(t.columns):
        t[f"{c.split(' $')[0]} vs unhedged %"] = 100 * (t[c] / base[c] - 1)
    return t[[c for c in t.columns if "vs unhedged" not in c] + [c for c in t.columns if "vs unhedged" in c][:2]]


# ----------------------------------------------------------------------------- figures
def fig_digital_greeks(day: date, plt):
    """Delta and gamma of one $1 'above K' contract vs the forward, at three times to the close."""
    dd = S.load_day(day)
    g = dd.grid.copy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    good = g[g["ok"].to_numpy()]
    mod = good["ts"].dt.tz_convert(config.ET)
    mod = mod.dt.hour * 60 + mod.dt.minute
    for when, color in ((12 * 60, BLUE), (15 * 60, ORANGE), (15 * 60 + 50, AQUA)):
        row = good.iloc[int(np.argmin(np.abs(mod.to_numpy() - when)))]  # nearest QC-passing smile
        K = round(row["F"] / 5) * 5
        x = np.linspace(-60, 60, 481)
        F = K + x
        p = tuple(row[c] for c in V.svi.PARAMS)
        gr = V.greeks(lambda **kw: V.kalshi_value(K, np.inf, **kw), F, row["T"], p, row["s0"])
        lab = f"{int((row['T'] * V.YEAR_MIN))} min to close"
        inside = np.abs(np.log(K / F)) <= (surface.CORE_STDEVS + 1) * row["s0"]  # arbitrage-checked core only
        a1.plot(x[inside], 100 * gr["delta"][inside], color=color, label=lab)
        a2.plot(x[inside], 100 * gr["gamma"][inside], color=color, label=lab)
    a1.set_title("Delta of a $1 'above K' contract")
    a1.set_ylabel("cents per index point")
    a2.set_title("Gamma")
    a2.set_ylabel("cents per point²")
    for a in (a1, a2):
        a.axvline(0, color=INK2, lw=0.8, ls="--")
        a.set_xlabel("forward minus strike (points)")
    a2.axhline(0, color=INK2, lw=0.8)
    a1.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig_day(day: date, plt):
    key = f"{day:%Y%m%d}"
    m = storage.read_derived("book_minutes", key)
    v = storage.read_derived("book_var", key)
    t = m["ts"].dt.tz_convert(config.ET).dt.tz_localize(None)
    fig, axes = plt.subplots(4, 1, figsize=(7.4, 7.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.3]})
    a0, a1, a2, a3 = axes
    a0.plot(t, m["F"], color=INK2, lw=1.2)
    a0.set_ylabel("SPX forward")
    a0.set_title(f"The book through {day:%b %d}: exposure, Greeks and 15-minute VaR")
    a1.plot(t, m["k_delta"], color=BLUE, label="Unhedged")
    a1.plot(t, m["k_delta"] + m["s_delta"], color=AQUA, label="Call-spread hedged")
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylabel("$ delta per point")
    a1.legend(loc="upper left", ncols=2)
    a2.plot(t, m["k_gamma"], color=BLUE)
    a2.plot(t, m["k_gamma"] + m["s_gamma"], color=AQUA)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_ylabel("$ gamma per pt²")
    u = v[v["variant"] == "unhedged"]
    tt = lambda s: s.dt.tz_convert(config.ET).dt.tz_localize(None)  # noqa: E731
    for mth, color, ls in (("FHS", BLUE, "-"), ("HS", MUTED, "-"), ("DN", ORANGE, "--")):
        x = u[u["method"] == mth].sort_values("ts")
        a3.plot(tt(x["ts"]), -x["VaR"], color=color, ls=ls, lw=1.4, drawstyle="steps-post",
                label={"FHS": "-VaR99 filtered HS", "HS": "-VaR99 historical", "DN": "-VaR99 delta-normal"}[mth])
    r = u[u["method"] == "realised"].sort_values("ts")
    a3.plot(tt(r["ts"]), r["pnl"], "o", ms=4, color=INK, label="realised next-15-min P&L")
    a3.axhline(0, color=INK2, lw=0.8)
    a3.set_ylabel("$ (unhedged book)")
    a3.legend(loc="lower left", ncols=2, fontsize=7.5)
    import matplotlib.dates as mdates
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a3.set_xlabel(f"{day:%b %d, %Y} (ET)")
    fig.tight_layout()
    return fig


def fig_cum_pnl(d: pd.DataFrame, plt):
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = pd.to_datetime(d["day"])
    ends = {}
    for v, lab in VARIANT_LABEL.items():
        c = d[f"pnl_{v}"].cumsum()
        ax.plot(x, c, color=VARIANT_COLOR[v], lw=1.8, label=lab)
        ends[v] = c.iloc[-1]
    gap = 0.045 * (max(ends.values()) - min(min(ends.values()), 0))  # keep end labels apart
    placed = []
    for v, val in sorted(ends.items(), key=lambda kv: kv[1]):
        y = val if not placed or val - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        ax.text(x.iloc[-1], y, f"  {'-' if val < 0 else ''}${abs(val):,.0f}", color=INK2, va="center", fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("cumulative P&L ($)")
    ax.set_title("Cumulative P&L of the same Kalshi trades under four hedging choices")
    ax.legend(loc="upper left", ncols=2)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    return fig


def fig_attribution(t: pd.DataFrame, plt):
    items = [i for i in t.index if not i.startswith(("=", "check", "1-min"))]
    vals = t.loc[items, "$"].to_numpy()
    labels = ["entry edge", "delta", "gamma", "vega", "theta", "unexplained", "expiry step"]
    start = np.concatenate([[0], np.cumsum(vals)[:-1]])
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    colors = [BLUE if v >= 0 else RED for v in vals]
    ax.bar(range(len(vals)), vals, bottom=start, color=colors, width=0.6)
    total = vals.sum()
    ax.bar(len(vals), total, color=INK2, width=0.6)
    for i, (s0, v) in enumerate(zip(start, vals)):
        top = v >= 0
        ax.text(i, s0 + v if top else s0 + v, f"{v:+,.0f}", ha="center", va="bottom" if top else "top",
                fontsize=8, color=INK2)
    ax.text(len(vals), max(total, 0), f"{total:+,.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ends = np.concatenate([start, start + vals, [0.0, total]])
    pad = 0.12 * (ends.max() - ends.min())
    ax.set_ylim(ends.min() - pad, ends.max() + pad)
    ax.set_xticks(range(len(vals) + 1), labels + ["total"])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("$ over the sample")
    ax.set_title("Where the unhedged book's P&L came from (Greek attribution, minute by minute)")
    fig.tight_layout()
    return fig


def fig_backtest(var: pd.DataFrame, plt):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=False)
    for ax, v in zip(axes, ("unhedged", "delta")):
        x = var[var["variant"] == v]
        real = x[x["method"] == "realised"][["ts", "pnl"]]
        for mth, color, mk in (("FHS", BLUE, "o"), ("DN", ORANGE, "s")):
            e = x[x["method"] == mth][["ts", "VaR"]].merge(real, on="ts")
            exc = e["pnl"] < -e["VaR"]
            ax.scatter(e["VaR"], e["pnl"], s=6, color=color, alpha=0.35, lw=0,
                       label=f"{'filtered HS' if mth == 'FHS' else 'delta-normal'}: {exc.sum()} breaches "
                             f"({100 * exc.mean():.1f}%)")
        lim = x.loc[x["method"].isin(["FHS", "DN"]), "VaR"].quantile(0.995)
        xx = np.linspace(0, lim, 10)
        ax.plot(xx, -xx, color=INK2, lw=0.9)
        ax.set_xlim(0, lim)
        ax.set_xlabel("predicted 15-min VaR99 ($)")
        ax.set_title(VARIANT_LABEL[v])
        ax.legend(loc="lower left", fontsize=7.5, markerscale=2.5)
    axes[0].set_ylabel("realised 15-min P&L ($); below the line = breach")
    fig.suptitle("VaR backtest: full revaluation vs delta-normal (expected breach rate 1%)",
                 x=0.02, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


def fig_stress(day: date, plt):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    res = S.simulate_day(S.load_day(day))
    hm = res.minutes["ts"].dt.tz_convert(config.ET).dt.strftime("%H:%M")
    ts = res.minutes.loc[hm == "14:00", "ts"].iloc[0]
    grids = {v: VR.stress_grid(res, ts, variant=v) for v in ("unhedged", "delta", "cs")}
    lim = max(abs(g.to_numpy()).max() for g in grids.values())
    cmap = LinearSegmentedColormap.from_list("div", [RED, NEUTRAL, DIV_BLUE])
    norm_ = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, (v, g) in zip(axes, grids.items()):
        ax.imshow(g.to_numpy(), cmap=cmap, norm=norm_, aspect="auto")
        ax.set_xticks(range(g.shape[1]), g.columns, rotation=45, fontsize=7.5)
        ax.set_yticks(range(g.shape[0]), g.index, fontsize=7.5)
        ax.grid(False)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                val = g.iat[i, j]
                ax.text(j, i, f"{val / 1000:.1f}k" if abs(val) >= 1000 else f"{val:.0f}", ha="center",
                        va="center", fontsize=6.5, color=INK if abs(val) < 0.6 * lim else SURFACE)
        ax.set_title(VARIANT_LABEL[v], fontsize=10)
        ax.set_xlabel("instant index move")
    fig.suptitle(f"Stress test, book at {day:%b %d} 14:00 ET: P&L ($) for index moves x ATM-vol shocks",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


def fig_pin(day: date, plt):
    res = S.simulate_day(S.load_day(day))
    ts = res.kalshi_pos["ts"].max()
    st = VR._state(res, ts)
    S_ = np.linspace(st["F"] - 60, st["F"] + 60, 2401)
    prof = VR.expiry_profile(res, ts, S_)
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    for v in ("unhedged", "cs"):
        ax.plot(prof["S"], prof[v], color=VARIANT_COLOR[v], label=VARIANT_LABEL[v], lw=1.4)
    ax.axvline(res.data.close, color=INK2, lw=0.8, ls="--")
    ax.text(res.data.close, ax.get_ylim()[1], f" actual close {res.data.close:,.2f}", va="top", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("4pm closing level")
    ax.set_ylabel("P&L at settlement vs book value at 15:45 ($)")
    ax.set_title(f"Pin risk: the call-spread hedge leaves spikes within ±5 points of each strike ({day:%b %d})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- main
def main(example_day: date = date(2026, 11, 24)) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, trades, attr, var = load()
    at = attribution_table(d, attr)
    bt = VR.backtest(var)
    parts = [
        "# Hedged Kalshi binary book: summary\n",
        "Strategy: take Kalshi's quote when the SVI fair value differs by more than the taker fee "
        f"+ {d['cfg_threshold'].iloc[0]:.2f} $; clip {int(d['cfg_clip'].iloc[0])}, "
        f"max {int(d['cfg_max_pos'].iloc[0])} contracts per market, {int(d['cfg_cooldown_min'].iloc[0])}-minute "
        "cooldown; same-day contracts only, so the book is flat every evening.\n",
        "## Activity\n", _md(activity_table(d)), "",
        "## Daily P&L by hedging choice\n", _md(pnl_table(d)), "",
        "## Risk by hedging choice\n", _md(risk_table(var, d)), "",
        f"## P&L attribution of the unhedged book ({len(d)} days)\n", _md(at, 3), "",
        "## VaR backtest (15-minute horizon, 99%; Kupiec proportion-of-failures test)\n", _md(bt, 3), "",
        f"## Stress test, {example_day:%b %d} 14:00 ET (P&L $, instantaneous)\n",
    ]
    res = S.simulate_day(S.load_day(example_day))
    hm = res.minutes["ts"].dt.tz_convert(config.ET).dt.strftime("%H:%M")
    ts = res.minutes.loc[hm == "14:00", "ts"].iloc[0]
    for v in ("unhedged", "delta", "cs"):
        parts += [f"### {VARIANT_LABEL[v]}\n", _md(VR.stress_grid(res, ts, variant=v), 0), ""]
    (OUT / "book_summary.md").write_text("\n".join(parts))

    plt = _style()
    figs = {
        "fig_book_digital_greeks.png": fig_digital_greeks(example_day, plt),
        "fig_book_day.png": fig_day(example_day, plt),
        "fig_book_cum_pnl.png": fig_cum_pnl(d, plt),
        "fig_book_attribution.png": fig_attribution(at, plt),
        "fig_book_var_backtest.png": fig_backtest(var, plt),
        "fig_book_stress.png": fig_stress(example_day, plt),
        "fig_book_pin.png": fig_pin(example_day, plt),
    }
    for name, fig in figs.items():
        fig.savefig(OUT / name, bbox_inches="tight")
        plt.close(fig)
    print((OUT / "book_summary.md").read_text())
    print(f"written to {OUT}")
