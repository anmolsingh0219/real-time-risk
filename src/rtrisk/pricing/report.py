"""Summary tables and figures for the option-implied vs Kalshi comparison.

Reads data/derived/{svi_params,kalshi_compare}; writes data/derived/report/ (git-ignored):
  pricing_summary.md   fit quality, agreement with Kalshi, calibration vs outcomes, fee-aware edge
  fig_*.png            smile fit, Kalshi ladder, one contract intraday, error by moneyness, reliability
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .. import config, storage
from . import black, surface, svi

OUT = config.DATA_DIR / "derived" / "report"

# reference chart palette (light mode; these figures go into a printed report)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"

TAKER = 0.07  # Kalshi taker fee multiplier: fee/contract = 0.07 * P * (1 - P) (schedule eff. 2026-07-07)


def kalshi_fee(p):
    return TAKER * p * (1 - p)


# ----------------------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    params = storage.read_derived("svi_params")
    cmp_ = storage.read_derived("kalshi_compare")
    if params.empty or cmp_.empty:
        raise SystemExit("no pricing outputs yet: run `rtrisk price` first")
    return params, cmp_


def usable(cmp_: pd.DataFrame, max_spread: float = 0.05, band=(0.05, 0.95)) -> pd.DataFrame:
    """Two-sided Kalshi quote no wider than max_spread, good SVI fit, mid inside band."""
    q = cmp_[cmp_["two_sided"] & (cmp_["k_spread"] <= max_spread + 1e-9) & cmp_["ok"]
             & cmp_["p_svi"].notna() & (cmp_["minutes_to_close"] >= 1)]
    if band is not None:
        q = q[q["k_mid"].between(*band)]
    return q.assign(err=q["p_svi"] - q["k_mid"])


def snapshots(df: pd.DataFrame, minutes=(0, 30)) -> pd.DataFrame:
    """Half-hourly samples: limits the overlap of minute-by-minute observations."""
    m = df["ts"].dt.tz_convert(config.ET).dt.minute
    return df[m.isin(minutes)]


# ----------------------------------------------------------------------------- tables
def _agree(g: pd.DataFrame) -> pd.Series:
    inside = (g["p_svi"] >= g["k_bid"] - 1e-9) & (g["p_svi"] <= g["k_ask"] + 1e-9)
    return pd.Series({
        "obs": len(g),
        "days": g["day"].nunique(),
        "MAE (c)": 100 * g["err"].abs().mean(),
        "bias (c)": 100 * g["err"].mean(),
        "inside bid-ask %": 100 * inside.mean(),
        "above ask %": 100 * (g["p_svi"] > g["k_ask"] + 1e-9).mean(),
        "below bid %": 100 * (g["p_svi"] < g["k_bid"] - 1e-9).mean(),
        "Kalshi spread (c)": 100 * g["k_spread"].mean(),
        "|SVI - call spread| (c)": 100 * (g["p_svi"] - g["p_cs"]).abs().mean(),
    })


def fit_table(params: pd.DataFrame) -> pd.DataFrame:
    """Fit quality on the core (|k| <= 3 ATM stdevs, where Kalshi strikes are)."""
    p = params.assign(bucket=np.where(params["dte"] == 0, "0DTE", "1-7 DTE"))
    return p.groupby("bucket").apply(lambda g: pd.Series({
        "fits": len(g), "days": g["day"].nunique(),
        "median core points": g["n_core"].median(),
        "median core RMSE (% ATM vol)": 100 * g["rmse_rel"].median(),
        "median RMSE (half-spreads)": g["rmse_spreads"].median(),
        "core quotes repriced inside bid-ask %": 100 * g["inside_spread"].median(),
        "butterfly arb in core %": 100 * (g["g_min"] < 0).mean(),
        "invalid digital in core %": 100 * (~g["digital_ok"]).mean() if "digital_ok" in g else np.nan,
        "fits passing QC %": 100 * g["ok"].mean(),
    }), include_groups=False)


def agreement_tables(q: pd.DataFrame) -> dict[str, pd.DataFrame]:
    zb = pd.cut(q["z"].abs(), [0, 0.5, 1, 1.5, 2, 3, np.inf], right=False,
                labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">=3"])
    hb = pd.cut(q["minutes_to_close"], [0, 30, 60, 120, 240, np.inf], right=False,
                labels=["<30m", "30-60m", "1-2h", "2-4h", ">4h"])
    db = np.where(q["dte"] == 0, "0DTE", "1-7 DTE")
    return {
        "all": q.groupby(lambda _: "all").apply(_agree),
        "expiry": q.groupby(db).apply(_agree),
        "series": q.groupby("series").apply(_agree, include_groups=False),
        "|z| (ATM stdevs from forward)": q.groupby(zb, observed=True).apply(_agree, include_groups=False),
        "time to close": q.groupby(hb, observed=True).apply(_agree, include_groups=False),
    }


def calibration_table(s: pd.DataFrame) -> pd.DataFrame:
    s = s[s["outcome"].notna()]
    rows = {}
    for name, sub in {"all snapshots": s,
                      "SVI and Kalshi disagree by >= 2c": s[(s["p_svi"] - s["k_mid"]).abs() >= 0.02]}.items():
        y = sub["outcome"].to_numpy()
        r = {"obs": len(sub), "days": sub["day"].nunique(), "base rate": y.mean()}
        for src, col in (("Kalshi mid", "k_mid"), ("SVI", "p_svi")):
            p = sub[col].clip(1e-4, 1 - 1e-4).to_numpy()
            r[f"Brier {src}"] = np.mean((p - y) ** 2)
            r[f"log loss {src}"] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        rows[name] = r
    return pd.DataFrame(rows).T


def edge_table(s: pd.DataFrame, thresholds=(0.0, 0.01, 0.02)) -> pd.DataFrame:
    """Cross Kalshi's spread when SVI says the quote is wrong by more than fee + threshold.

    Buy YES at the ask if p_svi > ask + fee(ask) + t; sell YES at the bid if p_svi < bid - fee(bid) - t.
    P&L per contract held to settlement. Observations share the same daily close, so they are
    far from independent: read the mean, not the count.
    """
    s = s[s["outcome"].notna()]
    rows = {}
    for t in thresholds:
        buy = s[s["p_svi"] > s["k_ask"] + kalshi_fee(s["k_ask"]) + t]
        sell = s[s["p_svi"] < s["k_bid"] - kalshi_fee(s["k_bid"]) - t]
        pnl = pd.concat([buy["outcome"] - buy["k_ask"] - kalshi_fee(buy["k_ask"]),
                         sell["k_bid"] - sell["outcome"] - kalshi_fee(sell["k_bid"])])
        days = pd.concat([buy["day"], sell["day"]])
        daily = pnl.groupby(days.to_numpy()).sum()
        rows[f"edge > fee + {100 * t:.0f}c"] = {
            "signals": len(pnl), "buys": len(buy), "sells": len(sell), "days": days.nunique(),
            "mean P&L/contract (c)": 100 * pnl.mean() if len(pnl) else np.nan,
            "win rate %": 100 * (pnl > 0).mean() if len(pnl) else np.nan,
            "days with positive P&L %": 100 * (daily > 0).mean() if len(daily) else np.nan,
            "t-stat (daily P&L)": daily.mean() / daily.std(ddof=1) * np.sqrt(len(daily))
            if len(daily) > 2 else np.nan,
        }
    return pd.DataFrame(rows).T


def reliability(s: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    s = s[s["outcome"].notna()]
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for src, col in (("Kalshi mid", "k_mid"), ("SVI", "p_svi")):
        b = pd.cut(s[col], edges, include_lowest=True)
        g = s.groupby(b, observed=True).agg(pred=(col, "mean"), freq=("outcome", "mean"), n=("outcome", "size"))
        out.append(g.assign(source=src).reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8.5, "font.size": 9, "lines.linewidth": 1.6, "figure.dpi": 150, "savefig.dpi": 220, "axes.axisbelow": True,
    })
    return plt


def _et(ts) -> str:
    return pd.Timestamp(ts).tz_convert(config.ET).strftime("%H:%M ET")


def fig_smile(day: date, ts: pd.Timestamp, params: pd.DataFrame, plt):
    chain = surface.load_chain(day)
    row = params[(params["ts"] == ts) & (params["dte"] == 0)].iloc[0]
    chain = chain[(chain["ts"] == ts) & (chain["expiry"] == row["expiry"])]
    pts = surface.smile_points(chain, surface.forwards(chain, row["rate"]))
    F, T = row["F"], row["T"]
    K = pts["strike"].to_numpy()
    sb = black.implied_stdev(pts["bid"], F, K, pts["is_call"])
    sa = black.implied_stdev(pts["ask"], F, K, pts["is_call"])
    p = tuple(row[c] for c in svi.PARAMS)
    kk = np.linspace(pts["k"].min(), pts["k"].max(), 400)
    ann = 100 / np.sqrt(T)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    lo_err = np.where(np.isfinite(sb), pts["s"] - sb, 0.0)  # no bid-IV when the bid is below intrinsic
    hi_err = np.where(np.isfinite(sa), sa - pts["s"], 0.0)
    ax.errorbar(K, ann * pts["s"], yerr=[ann * lo_err, ann * hi_err], fmt="o", ms=3,
                color=MUTED, ecolor=GRID, elinewidth=1.2, label="Market: OTM mid (bar = bid to ask)")
    ax.plot(F * np.exp(kk), ann * np.sqrt(svi.w(p, kk)), color=BLUE, label="SVI fit")
    ax.axvline(F, color=INK2, lw=0.8, ls="--")
    ax.text(F, ax.get_ylim()[1], f" forward {F:,.1f}", color=INK2, va="top", fontsize=8)
    ax.set_ylim(0, min(ax.get_ylim()[1], 3 * ann * row["s0"]))
    ax.set_xlabel("strike")
    ax.set_ylabel("implied vol, annualised (%)")
    ax.set_title(f"0DTE SPXW smile, {day:%b %d} {_et(ts)}: SVI vs market "
                 f"(core RMSE {100 * row['rmse_rel']:.1f}% of ATM vol)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def fig_ladder(day: date, ts: pd.Timestamp, cmp_: pd.DataFrame, params: pd.DataFrame, plt):
    c = cmp_[(cmp_["ts"] == ts) & (cmp_["series"] == "KXINXU") & (cmp_["dte"] == 0)]
    c = c[c["two_sided"]].sort_values("lo")
    row = params[(params["ts"] == ts) & (params["dte"] == 0)].iloc[0]
    p = tuple(row[col] for col in svi.PARAMS)
    K = np.linspace(c["lo"].min() - 10, c["lo"].max() + 10, 400)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(K, svi.digital(p, np.log(K / row["F"])), color=BLUE, label="SPX options: SVI digital", zorder=2)
    ax.plot(c["lo"], c["p_cs"], "o", ms=3.5, mfc=SURFACE, mec=AQUA, mew=1.2,
            label="SPX options: model-free call spread", zorder=3)
    ax.errorbar(c["lo"], (c["k_bid"] + c["k_ask"]) / 2, yerr=(c["k_ask"] - c["k_bid"]) / 2, fmt="none",
                ecolor=ORANGE, elinewidth=1.6, capsize=3.5, capthick=1.6, label="Kalshi YES bid to ask",
                zorder=4)
    close = c["expiration_value"].iloc[0]
    ax.axvline(close, color=INK2, lw=0.8, ls="--")
    ax.text(close, 0.98, f" 4pm close {close:,.2f}", color=INK2, va="top", fontsize=8)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("strike K (contract pays $1 if the S&P 500 closes at or above K)")
    ax.set_ylabel("price = probability")
    ax.set_title(f"Kalshi KXINXU ladder vs option-implied digitals, {day:%b %d} {_et(ts)}")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def fig_intraday(day: date, ticker: str, cmp_: pd.DataFrame, plt):
    c = cmp_[(cmp_["ticker"] == ticker) & (cmp_["day"] == pd.Timestamp(day))].sort_values("ts")
    t = c["ts"].dt.tz_convert(config.ET).dt.tz_localize(None)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 2]})
    a1.plot(t, c["F"], color=INK2, lw=1.2)
    a1.axhline(c["lo"].iloc[0], color=ORANGE, lw=0.8, ls="--")
    a1.text(t.iloc[0], c["lo"].iloc[0], f"strike {c['lo'].iloc[0]:,.0f}", color=INK2, va="bottom", fontsize=8)
    a1.set_ylabel("SPX forward")
    a1.set_title(f"{ticker}: Kalshi quote vs option-implied price through the day")
    two = c["two_sided"]
    a2.fill_between(t, c["k_bid"].where(two), c["k_ask"].where(two), color=ORANGE, alpha=0.45, lw=0,
                    step="post", label="Kalshi YES bid to ask")
    a2.plot(t, c["p_svi"], color=BLUE, lw=1.4, label="SPX options: SVI digital")
    a2.set_ylim(0, 1)
    a2.set_ylabel("price = probability")
    a2.legend(loc="upper left")
    import matplotlib.dates as mdates
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a2.set_xlabel(f"{day:%b %d, %Y} (ET); settled {'YES' if c['outcome'].iloc[0] == 1 else 'NO'} "
                  f"at {c['expiration_value'].iloc[0]:,.2f}")
    fig.tight_layout()
    return fig


def fig_error_by_z(q: pd.DataFrame, plt):
    zb = pd.cut(q["z"], [-np.inf, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, np.inf])
    g = q.groupby(zb, observed=True)["err"]
    stats = pd.DataFrame({"q25": g.quantile(0.25), "med": g.median(), "q75": g.quantile(0.75),
                          "q05": g.quantile(0.05), "q95": g.quantile(0.95)}) * 100
    sp = q.groupby(zb, observed=True)["k_spread"].mean() * 50  # half spread, cents
    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.fill_between(x, -sp, sp, color=ORANGE, alpha=0.15, lw=0, label="Kalshi half-spread (avg)")
    ax.vlines(x, stats["q05"], stats["q95"], color=GRID, lw=2)
    ax.vlines(x, stats["q25"], stats["q75"], color=BLUE, lw=6, alpha=0.45, label="25-75% range")
    ax.plot(x, stats["med"], "o", color=BLUE, ms=5, label="median")
    ax.axhline(0, color=INK2, lw=0.8)
    labels = [f"{iv.left:g} to {iv.right:g}".replace("-inf to ", "< ").replace(" to inf", "+")
              for iv in stats.index]
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_xlabel("moneyness z = ln(K/F) / ATM total stdev  (negative = in the money for 'above' contracts)")
    ax.set_ylabel("SVI minus Kalshi mid (cents)")
    ax.set_title("Option-implied minus Kalshi price by moneyness, all days (5-95% whiskers)")
    ax.legend(loc="upper right", ncols=3)
    fig.tight_layout()
    return fig


def fig_reliability(rel: pd.DataFrame, plt):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for src, color, mk in (("Kalshi mid", ORANGE, "s"), ("SVI", BLUE, "o")):
        r = rel[rel["source"] == src]
        ax.plot(r["pred"], r["freq"], marker=mk, ms=5, color=color, label=src)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability (bin average)")
    ax.set_ylabel("realised frequency")
    ax.set_title("Calibration vs settlement")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- main
def _md(df: pd.DataFrame, digits: int = 2) -> str:
    return df.round(digits).to_markdown()


def main(example_day: date = date(2026, 11, 24)) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    params, cmp_ = load()
    q = usable(cmp_)
    s = snapshots(usable(cmp_, band=(0.02, 0.98)))
    parts = [
        "# Option-implied vs Kalshi: summary\n",
        f"{params['day'].nunique()} trading days, {len(params):,} SVI fits, "
        f"{len(cmp_):,} contract-minutes ({cmp_['ticker'].nunique():,} Kalshi contracts).\n",
        "Agreement tables use minute data where Kalshi is two-sided with spread <= 5c and mid in "
        "[0.05, 0.95]. Calibration and edge use half-hourly snapshots with mid in [0.02, 0.98]. "
        "All contracts on a day settle on the same close, so observations are strongly correlated: "
        "the effective sample is closer to the number of days than to the row count.\n",
        "## SVI fit quality\n", _md(fit_table(params)), "",
    ]
    for name, t in agreement_tables(q).items():
        parts += [f"## Agreement with Kalshi by {name}\n", _md(t), ""]
    parts += ["## Calibration vs realised outcome (lower is better)\n", _md(calibration_table(s), 4), "",
              "## Fee-aware edge preview: cross Kalshi's spread when SVI disagrees\n",
              f"Taker fee {TAKER} x P x (1-P) per contract (Kalshi fee schedule, July 2026).\n",
              _md(edge_table(s)), ""]
    (OUT / "pricing_summary.md").write_text("\n".join(parts))

    plt = _style()
    day = pd.Timestamp(example_day)
    p_day = params[params["day"] == day]
    ts = p_day.loc[(p_day["dte"] == 0) & (p_day["ts"].dt.tz_convert(config.ET).dt.strftime("%H:%M") == "14:00"),
                   "ts"].iloc[0]
    c_day = cmp_[cmp_["day"] == day]
    atm = c_day[(c_day["ts"] == ts) & (c_day["series"] == "KXINXU")]
    ticker = atm.loc[(atm["k_mid"] - 0.5).abs().idxmin(), "ticker"]
    figs = {
        "fig_smile.png": fig_smile(example_day, ts, params, plt),
        "fig_ladder.png": fig_ladder(example_day, ts, cmp_, params, plt),
        "fig_intraday.png": fig_intraday(example_day, ticker, cmp_, plt),
        "fig_error_by_z.png": fig_error_by_z(q, plt),
        "fig_reliability.png": fig_reliability(reliability(s), plt),
    }
    for name, fig in figs.items():
        fig.savefig(OUT / name, bbox_inches="tight")
        plt.close(fig)
    print((OUT / "pricing_summary.md").read_text())
    print(f"figures and summary written to {OUT}")
