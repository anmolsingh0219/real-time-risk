"""Kalshi FOMC markets vs fed funds futures: same question, two markets.

Expected rate move at a meeting (bp):
  Kalshi   sum_i p_i * move_i over the five outcome contracts (mids normalised to sum to 1;
           "> 25bp" counted as 50bp)
  Futures  CME-FedWatch arithmetic. ZQ settles to 100 - average EFFR over the month. If the decision
           takes effect after day d of an N-day month, the month average is (d/N) r_pre + (1 - d/N) r_post.
           Every 2026 meeting sits next to a month with no meeting, whose contract pins r_pre or r_post
           directly, so E[move] = r_post - r_pre needs no assumption about the EFFR-target spread.

Tests: level agreement by days-to-meeting; accuracy vs the realised decision; lead-lag of 5-minute
changes; the reaction to 8:30 ET data releases; and how well ZQ hedges a Kalshi position, before
and through the announcement.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from .. import config, storage
from ..pricing.report import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, OUT, SURFACE, _md, _style
from .data import MEETINGS_2026, OUTCOME_BP, Meeting

ZQ_DV01 = 41.67          # $ per bp per contract ($4,167 per 100bp)
FFILL_LIMIT = 240        # minutes a futures price may be carried forward


def _grid(mt: Meeting, days: int = 90) -> pd.DatetimeIndex:
    end = pd.Timestamp(mt.decision).tz_localize(config.ET) + pd.Timedelta(hours=13, minutes=59)
    return pd.date_range(end - pd.Timedelta(days=days), end, freq="1min").tz_convert("UTC")


def kalshi_expected(k: pd.DataFrame, mt: Meeting) -> pd.DataFrame:
    g = _grid(mt)
    x = k[k["meeting"] == mt.code].copy()
    x["mid"] = (x["yes_bid_close"] + x["yes_ask_close"]) / 2
    mids = (x.pivot_table(index="end_ts", columns="outcome", values="mid", aggfunc="last")
            .reindex(g.union(x["end_ts"].unique())).sort_index().ffill().reindex(g))
    mids = mids.reindex(columns=list(OUTCOME_BP)).fillna(0.0)
    mids[mids.index > x["end_ts"].max() + pd.Timedelta(hours=1)] = np.nan  # no data yet (open meeting)
    tot = mids.sum(axis=1)
    p = mids.div(tot.where(tot > 0), axis=0)
    moves = pd.Series(OUTCOME_BP)
    return pd.DataFrame({"k_exp": p.mul(moves, axis=1).sum(axis=1, min_count=1),
                         "k_hike": p[["H25", "H26"]].sum(axis=1), "k_cut": p[["C25", "C26"]].sum(axis=1),
                         "k_hold": p["H0"], "k_overround": tot}, index=g)


def futures_expected(z: pd.DataFrame, mt: Meeting) -> pd.DataFrame:
    g = _grid(mt)
    z = z.assign(ts=z["ts_event"] + pd.Timedelta(minutes=1))  # bar close time
    px = (z[z["symbol"].isin([mt.month_contract, mt.anchor_contract])]
          .pivot_table(index="ts", columns="symbol", values="close", aggfunc="last"))
    px = px.reindex(g.union(px.index)).sort_index()
    last = px.apply(lambda s: s.last_valid_index())
    R_m = 100 - px[mt.month_contract].ffill(limit=FFILL_LIMIT).reindex(g)
    # an expired anchor month's last price is its realised average rate: carry it to the meeting
    a = px[mt.anchor_contract]
    month_end = (pd.Timestamp(mt.decision).replace(day=1) - pd.Timedelta(days=1)) if mt.anchor == "prev" else None
    expired = month_end is not None and last[mt.anchor_contract] is not None and \
        last[mt.anchor_contract] < pd.Timestamp(mt.decision).tz_localize("UTC")
    a = a.ffill() if expired else a.ffill(limit=FFILL_LIMIT)
    a = a.where(a.index <= last.max() + pd.Timedelta(hours=1))
    R_a = 100 - a.reindex(g)
    d, N = mt.decision.day, calendar.monthrange(mt.decision.year, mt.decision.month)[1]
    w = d / N
    if mt.anchor == "next":
        r_post = R_a
        r_pre = (R_m - (1 - w) * r_post) / w
    else:
        r_pre = R_a
        r_post = (R_m - w * r_pre) / (1 - w)
    return pd.DataFrame({"f_exp": 100 * (r_post - r_pre), "f_pre": r_pre, "f_post": r_post}, index=g)


def realised_moves(markets: pd.DataFrame) -> pd.Series:
    m = markets[markets["result"] == "yes"]
    return m.set_index("meeting")["ticker"].str.split("-").str[-1].map(OUTCOME_BP)


def build(k: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    out = []
    for mt in MEETINGS_2026:
        df = kalshi_expected(k, mt).join(futures_expected(z, mt))
        dec = pd.Timestamp(mt.decision).tz_localize(config.ET) + pd.Timedelta(hours=14)
        df["days_to"] = (dec - df.index).total_seconds() / 86400
        df["meeting"] = mt.code
        out.append(df)
    d = pd.concat(out)
    d.index.name = "ts"
    return d.reset_index()


# ----------------------------------------------------------------------------- tests
def agreement(d: pd.DataFrame) -> pd.DataFrame:
    x = d.dropna(subset=["k_exp", "f_exp"])
    x = x.assign(diff=x["k_exp"] - x["f_exp"],
                 bucket=pd.cut(x["days_to"], [0, 1, 7, 30, 90], labels=["< 1 day", "1-7 days", "7-30 days", "30-90 days"]))
    g = x.groupby("bucket", observed=True)
    return pd.DataFrame({"minutes": g.size(), "mean |Kalshi - futures| (bp)": g["diff"].apply(lambda s: s.abs().mean()),
                         "mean Kalshi - futures (bp)": g["diff"].mean(),
                         "corr of levels": g.apply(lambda s: s["k_exp"].corr(s["f_exp"]), include_groups=False)})


def accuracy(d: pd.DataFrame, realised: pd.Series) -> pd.DataFrame:
    rows = []
    for code, x in d.groupby("meeting"):
        if code not in realised.index:
            continue
        row = {"meeting": code, "decision (bp)": realised[code]}
        for lab, days in (("1 month", 30), ("1 week", 7), ("1 day", 1), ("1 hour", 1 / 24)):
            s = x[x["days_to"] >= days].dropna(subset=["k_exp", "f_exp"]).tail(1)
            if len(s):
                row[f"Kalshi {lab}"] = float(s["k_exp"].iloc[0])
                row[f"futures {lab}"] = float(s["f_exp"].iloc[0])
        rows.append(row)
    t = pd.DataFrame(rows).set_index("meeting")
    for lab in ("1 month", "1 week", "1 day"):
        t.loc["MAE vs decision", f"Kalshi {lab}"] = (t[f"Kalshi {lab}"] - t["decision (bp)"]).abs().mean()
        t.loc["MAE vs decision", f"futures {lab}"] = (t[f"futures {lab}"] - t["decision (bp)"]).abs().mean()
    return t


def _changes(d: pd.DataFrame, step: str = "5min", active=(8 * 60, 17 * 60)) -> pd.DataFrame:
    """Changes of both expectations over `step`, US daytime, both markets live, last 60 days."""
    out = []
    for code, x in d[d["days_to"].between(0.1, 60)].groupby("meeting"):
        s = x.set_index("ts")[["k_exp", "f_exp"]].resample(step).last()
        ch = s.diff().dropna()
        et = ch.index.tz_convert(config.ET)
        mod = et.hour * 60 + et.minute
        ch = ch[(et.weekday < 5) & (mod >= active[0]) & (mod <= active[1])]
        out.append(ch.assign(meeting=code))
    return pd.concat(out)


def lead_lag(d: pd.DataFrame, lags: int = 6) -> pd.DataFrame:
    """corr(dKalshi_t, dFutures_{t-k}); a peak at k > 0 means futures move first."""
    ch = _changes(d)
    rows = []
    for k in range(-lags, lags + 1):
        cs = []
        for _, x in ch.groupby("meeting"):
            cs.append(pd.concat([x["k_exp"], x["f_exp"].shift(k)], axis=1).dropna())
        c = pd.concat(cs)
        rows.append({"lag (5-min steps)": k, "corr": c["k_exp"].corr(c["f_exp"]), "n": len(c)})
    return pd.DataFrame(rows).set_index("lag (5-min steps)")


def release_response(d: pd.DataFrame, n_events: int = 20) -> pd.DataFrame:
    """Share of the 60-minute move each market has made t minutes after 8:30 ET, on the biggest
    8:30 futures moves (CPI, payrolls, ...)."""
    curves = []
    for code, x in d[d["days_to"].between(0.5, 60)].groupby("meeting"):
        s = x.set_index("ts")[["k_exp", "f_exp"]]
        et = s.index.tz_convert(config.ET)
        for day in pd.unique(et.date):
            t0 = pd.Timestamp(day).tz_localize(config.ET) + pd.Timedelta(hours=8, minutes=29)
            w = s.loc[t0.tz_convert("UTC"): (t0 + pd.Timedelta(minutes=61)).tz_convert("UTC")]
            if len(w) < 60 or w.isna().any().any():
                continue
            mv = w.iloc[-1] - w.iloc[0]
            curves.append({"meeting": code, "day": day, "f_move": abs(mv["f_exp"]),
                           "k": ((w["k_exp"] - w["k_exp"].iloc[0]) / mv["k_exp"]).to_numpy() if abs(mv["k_exp"]) > 0.5 else None,
                           "f": ((w["f_exp"] - w["f_exp"].iloc[0]) / mv["f_exp"]).to_numpy() if abs(mv["f_exp"]) > 0.5 else None})
    ev = sorted([c for c in curves if c["k"] is not None and c["f"] is not None], key=lambda c: -c["f_move"])[:n_events]
    if not ev:
        return pd.DataFrame()
    t = np.arange(len(ev[0]["k"])) - 1
    k = np.median(np.vstack([np.clip(e["k"], -1, 2) for e in ev]), axis=0)
    f = np.median(np.vstack([np.clip(e["f"], -1, 2) for e in ev]), axis=0)
    return pd.DataFrame({"minutes after 8:30": t, "Kalshi share of move": k, "futures share of move": f,
                         "events": len(ev)}).set_index("minutes after 8:30")


def hedge(d: pd.DataFrame, realised: pd.Series, code: str = "26SEP", contracts: int = 10_000) -> dict:
    """Long `contracts` Kalshi 'hike' (H25 + H26 basket) hedged with ZQ on the post-meeting rate.

    Before the meeting: beta of daily Kalshi P(hike) changes on futures E[move] changes.
    Through the announcement: the binary pays 0 or 1, the futures move linearly.
    """
    x = d[(d["meeting"] == code) & d["days_to"].between(0.1, 60)].set_index("ts")
    dd = x[["k_hike", "f_exp"]].resample("1D").last().dropna()
    ch = dd.diff().dropna()
    beta = np.polyfit(ch["f_exp"], ch["k_hike"], 1)[0]          # P(hike) per bp
    r2 = ch["k_hike"].corr(ch["f_exp"]) ** 2
    n_zq = contracts * beta / ZQ_DV01                            # $/bp of the position / $/bp per ZQ
    pre = x.dropna(subset=["k_hike", "f_exp"]).iloc[-1]
    rows = []
    for name, move in (("hold", 0.0), ("hike 25bp", 25.0), ("hike 50bp", 50.0)):
        k_pnl = contracts * (float(move > 0) - pre["k_hike"])
        f_pnl = -n_zq * ZQ_DV01 * (move - pre["f_exp"])  # long ZQ (price = 100 - rate) loses as rates rise
        rows.append({"outcome": name, "Kalshi P&L $": k_pnl, "ZQ hedge P&L $": f_pnl, "hedged P&L $": k_pnl + f_pnl})
    resid = ch["k_hike"] - beta * ch["f_exp"]
    return {"beta": beta, "r2": r2, "n_zq": n_zq, "pre_p_hike": pre["k_hike"], "pre_f_exp": pre["f_exp"],
            "daily_std_unhedged $": contracts * ch["k_hike"].std(), "daily_std_hedged $": contracts * resid.std(),
            "scenarios": pd.DataFrame(rows).set_index("outcome"), "realised": realised.get(code)}


# ----------------------------------------------------------------------------- figures
def fig_paths(d: pd.DataFrame, realised: pd.Series, plt):
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.0), sharey=True)
    for ax, mt in zip(axes.ravel(), MEETINGS_2026):
        x = d[(d["meeting"] == mt.code) & (d["days_to"] <= 60)].set_index("ts")[["k_exp", "f_exp", "days_to"]]
        x = x.resample("1h").last().dropna(subset=["days_to"])
        ax.plot(-x["days_to"], x["f_exp"], color=ORANGE, lw=1.3, label="fed funds futures")
        ax.plot(-x["days_to"], x["k_exp"], color=BLUE, lw=1.3, label="Kalshi")
        if mt.code in realised.index:
            ax.axhline(realised[mt.code], color=INK2, lw=0.9, ls="--")
            ax.text(-59, realised[mt.code], f" decision {realised[mt.code]:+.0f}", fontsize=7.5, color=INK2, va="bottom")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_title(f"{mt.decision:%b %d}", fontsize=10)
        ax.set_xlim(-60, 0)
    for ax in axes[1]:
        ax.set_xlabel("days before decision")
    for ax in axes[:, 0]:
        ax.set_ylabel("expected move (bp)")
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Expected rate move at each 2026 FOMC meeting: Kalshi vs fed funds futures",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


def fig_discovery(ll: pd.DataFrame, rr: pd.DataFrame, plt):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    lags = ll.index.to_numpy() * 5
    a1.bar(lags, ll["corr"], width=4, color=[ORANGE if v > 0 else BLUE if v < 0 else MUTED for v in ll.index])
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_xlabel("lag k (minutes); k > 0: futures move first")
    a1.set_ylabel("corr(ΔKalshi_t, Δfutures_t−k)")
    a1.set_title("Lead-lag of 5-minute changes", fontsize=10)
    if not rr.empty:
        a2.plot(rr.index, rr["futures share of move"], color=ORANGE, label="fed funds futures")
        a2.plot(rr.index, rr["Kalshi share of move"], color=BLUE, label="Kalshi")
        a2.axhline(1, color=GRID, lw=0.8)
        a2.axvline(0, color=INK2, lw=0.8, ls="--")
        a2.set_xlim(-1, 30)
        a2.set_xlabel("minutes after 8:30 ET release")
        a2.set_ylabel("share of the 60-min move (median)")
        a2.set_title(f"Reaction to data releases ({int(rr['events'].iloc[0])} biggest)", fontsize=10)
        a2.legend(loc="lower right")
    fig.tight_layout()
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k = storage.read("fed_kalshi_candles")
    z = storage.read("zq_ohlcv_1m")
    markets = storage.read("fed_kalshi_markets").drop_duplicates("ticker", keep="last")
    realised = realised_moves(markets)
    d = build(k, z)
    storage.write_derived(d, "fed_expected", "2026")
    ag, acc, ll, rr = agreement(d), accuracy(d, realised), lead_lag(d), release_response(d)
    hg = hedge(d, realised)
    parts = [
        "# Kalshi FOMC markets vs fed funds futures (2026 meetings)\n",
        "Expected move at each meeting in bp. Kalshi: probability-weighted outcomes (> 25bp counted as 50). "
        "Futures: CME FedWatch arithmetic on the meeting-month and adjacent no-meeting-month ZQ contracts.\n",
        "## Level agreement by time to the decision\n", _md(ag, 2), "",
        "## Accuracy vs the decision (bp)\n", _md(acc, 1), "",
        "## Lead-lag of 5-minute changes (US daytime, last 60 days before each meeting)\n", _md(ll, 3), "",
        "## Reaction to 8:30 ET releases (median share of the 60-minute move)\n",
        _md(rr.loc[[0, 1, 2, 5, 10, 20, 30]] if not rr.empty else rr, 2), "",
        f"## Hedging a Kalshi 'hike' position with ZQ ({hg['realised']:+.0f}bp decision, Sep 16)\n",
        f"Long 10,000 Kalshi hike contracts (H25 + H26). Daily beta of P(hike) on the futures-implied move: "
        f"{hg['beta']:.4f} per bp (R² {hg['r2']:.2f}), i.e. {hg['n_zq']:.1f} ZQ contracts. "
        f"Daily P&L std before the meeting: ${hg['daily_std_unhedged $']:,.0f} unhedged, "
        f"${hg['daily_std_hedged $']:,.0f} hedged. Just before the decision Kalshi priced P(hike) = "
        f"{hg['pre_p_hike']:.2f} and futures an expected {hg['pre_f_exp']:+.1f}bp.\n",
        "Through the announcement the binary jumps to 0 or 1 while the futures move linearly:\n",
        _md(hg["scenarios"], 0), "",
    ]
    (OUT / "fed_summary.md").write_text("\n".join(parts))
    plt = _style()
    for name, fig in {"fig_fed_paths.png": fig_paths(d, realised, plt),
                      "fig_fed_discovery.png": fig_discovery(ll, rr, plt)}.items():
        fig.savefig(OUT / name, bbox_inches="tight")
        plt.close(fig)
    print((OUT / "fed_summary.md").read_text())
