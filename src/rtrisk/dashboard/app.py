"""Real-time risk dashboard for the Kalshi binary book.  Run: `uv run rtrisk dashboard`.

Replay: steps through a historical day minute by minute; every tick recomputes the book's risk
        (Greeks, VaR/ES by full revaluation, stress grid, pin profile, limits) from what was
        known at that minute only.
Live:   today's Kalshi S&P ladder from the public API, refreshed every 30 s, with the forward and
        volatility implied by Kalshi's own prices.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from rtrisk import config
from rtrisk.book import var as VR
from rtrisk.dashboard import engine as E

st.set_page_config(page_title="Binary Book Risk", page_icon="📈", layout="wide")

try:
    DARK = st.context.theme.type == "dark"
except Exception:  # older Streamlit / no theme info
    DARK = False
PAL = ({"blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70", "yellow": "#c98500", "ink": "#f0efec",
        "ink2": "#c3c2b7", "muted": "#8a8984", "grid": "#383835", "neutral": "#383835", "red": "#e66767"}
       if DARK else
       {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "ink": "#0b0b0b",
        "ink2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e1", "neutral": "#f0efec", "red": "#d03b3b"})
VCOL = {"unhedged": PAL["blue"], "delta": PAL["orange"], "cs": PAL["aqua"], "cs_delta": PAL["yellow"]}
STATUS = {"OK": ("green", "✅"), "WARN": ("orange", "⚠️"), "BREACH": ("red", "⛔")}


def et_naive(ts):
    return pd.to_datetime(ts).dt.tz_convert(config.ET).dt.tz_localize(None) if isinstance(ts, pd.Series) \
        else pd.Timestamp(ts).tz_convert(config.ET).tz_localize(None)


def usd(x, signed=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    s = f"{abs(x):,.0f}"
    return (("+" if x >= 0 else "−") if signed else ("−" if x < 0 else "")) + "$" + s


def style(fig, h=320, title=None, **kw):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=36 if title else 8, b=8),
                      title=dict(text=title, x=0, xanchor="left", font=dict(size=14)) if title else None,
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None),
                      hoverlabel=dict(namelength=-1), **kw)
    fig.update_xaxes(gridcolor=PAL["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=PAL["grid"], zeroline=False)
    return fig


@st.cache_resource(show_spinner="Building the scenario library…")
def scenario_lib():
    return VR.scenario_library(15)


@st.cache_resource(max_entries=6, show_spinner="Loading the day and replaying its trades…")
def replay(day: date) -> E.Replay:
    return E.load_replay(day, scenario_lib())


# ============================================================================ replay
def replay_page():
    days = E.available_days()
    if not days:
        st.error("No book outputs found. Run `uv run rtrisk price` and `uv run rtrisk book` first.")
        return
    sb = st.sidebar
    default = days.index(date(2026, 11, 24)) if date(2026, 11, 24) in days else len(days) - 1
    day = sb.selectbox("Day", days, index=default, format_func=lambda d: d.strftime("%a %b %d, %Y"))
    variant = sb.selectbox("Hedge", list(E.LABELS), format_func=E.LABELS.get)
    with sb.expander("Risk limits"):
        limits = {k: st.number_input(k, value=v, step=v / 10, min_value=0.0)
                  for k, v in {**E.DEFAULT_LIMITS, "gross contracts": 15000.0}.items()}
    sb.markdown("**Playback**")
    step = sb.select_slider("Minutes per tick", [1, 2, 5, 15], value=1)
    every = sb.select_slider("Seconds between ticks", [0.5, 1.0, 2.0, 3.0], value=1.0)
    c1, c2 = sb.columns(2)
    if c1.button("▶ Play", use_container_width=True):
        st.session_state.playing = True
    if c2.button("⏸ Pause", use_container_width=True):
        st.session_state.playing = False
    playing = st.session_state.get("playing", False)

    rp = replay(day)
    times = list(rp.res.minutes["ts"])
    labels = [t.tz_convert(config.ET).strftime("%H:%M") for t in times]
    if st.session_state.get("t_day") != day or st.session_state.get("t_label") not in labels:
        st.session_state.t_day = day
        st.session_state.t_label = "14:00" if "14:00" in labels else labels[len(labels) // 2]

    @st.fragment(run_every=every if playing else None)
    def board():
        if st.session_state.get("playing"):
            i = labels.index(st.session_state.t_label)
            if i >= len(labels) - 1:
                st.session_state.playing = False
                st.rerun(scope="app")
            st.session_state.t_label = labels[min(i + step, len(labels) - 1)]
        st.select_slider("Time (ET)", options=labels, key="t_label", label_visibility="collapsed")
        i = labels.index(st.session_state.t_label)
        ts = times[i]
        out = E.tick(rp, ts, variant, limits)
        render(rp, out, variant, i, times)

    st.title("Kalshi S&P binary book: real-time risk")
    st.caption(f"Replay of {day:%A %b %d, %Y} · hedge: {E.LABELS[variant]} · "
               "each tick recomputes risk from information available at that minute only")
    board()


def render(rp: E.Replay, out: dict, variant: str, i: int, times: list):
    ts = out["ts"]
    prev = times[max(i - 1, 0)]
    pnl_prev = float(rp.pnl.set_index("ts").loc[prev, variant])
    F_prev = float(rp.res.minutes.set_index("ts").loc[prev, "F"])
    st.markdown(f"#### {ts.tz_convert(config.ET):%H:%M} ET · {out['T_min']:.0f} min to the close")
    st.caption(f"Risk engine tick: {out['ms']:.0f} ms · smile "
               f"{'fitted this minute' if out['smile_ok'] else 'carried forward (fit failed QC)'} · "
               f"{len(out['trades'])} trades so far")

    k = st.columns(5)
    k[0].metric("P&L (mark-to-model)", usd(out["pnl"], True), usd(out["pnl"] - pnl_prev, True))
    k[1].metric("SPX forward", f"{out['F']:,.2f}", f"{out['F'] - F_prev:+.2f}")
    k[2].metric("ATM vol, 0DTE", f"{100 * out['sigma']:.1f}%")
    k[3].metric("VaR99, 15 min (FHS)", usd(out["risk"]["FHS"][0]),
                help="Filtered historical simulation, full revaluation, scenarios from earlier days only. "
                     f"Historical: {usd(out['risk']['HS'][0])}, delta-normal: {usd(out['risk']['DN'][0])}")
    k[4].metric("ES97.5 to the close", usd(out["risk"]["to_close"][1]),
                help="Expected shortfall to 4pm under the options-implied distribution")
    k = st.columns(5)
    k[0].metric("$ delta / pt", f"{out['delta']:+,.1f}")
    k[1].metric("$ gamma / pt²", f"{out['gamma']:+,.3f}")
    k[2].metric("Vega / vol pt", f"{out['vega']:+,.1f}")
    k[3].metric("Theta / min", f"{out['theta']:+,.2f}")
    k[4].metric("Gross contracts", f"{out['gross']:,.0f}")

    lc = st.columns(3)
    for col, (name, (status, used)) in zip(lc, out["limits"].items()):
        color, icon = STATUS[status]
        col.markdown(f"{icon} :{color}[**{status}**] · {name}: {100 * used:.0f}% of limit")
        col.progress(min(used, 1.0))

    a, b = st.columns([3, 2])
    with a:
        t1, t2 = st.tabs(["Kalshi ladder vs options", "Range market vs options density"])
        with t1:
            st.plotly_chart(ladder_fig(out), use_container_width=True)
        with t2:
            st.plotly_chart(range_fig(out), use_container_width=True)
    with b:
        st.plotly_chart(stress_fig(out, variant), use_container_width=True)

    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(pnl_fig(rp, ts, variant), use_container_width=True)
    with b:
        st.plotly_chart(greeks_fig(rp, ts, variant), use_container_width=True)

    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(var_fig(rp, out, variant), use_container_width=True)
    with b:
        st.plotly_chart(profile_fig(out, variant), use_container_width=True)

    t1, t2, t3 = st.tabs(["Positions", "Blotter", "How this works"])
    with t1:
        if out["positions"].empty:
            st.info("Flat: no positions yet.")
        else:
            pt = out["positions"].copy()
            for c in ("lo", "hi"):
                pt[c] = pt[c].map(lambda v: "−∞" if v == -np.inf else "∞" if v == np.inf else f"{v:,.0f}")
            st.dataframe(pt.round(3), hide_index=True, use_container_width=True)
    with t2:
        tr = out["trades"].assign(time=lambda x: et_naive(x["ts"]).dt.strftime("%H:%M"))
        st.dataframe(tr[["time", "ticker", "qty", "price", "fair", "fee", "edge"]].round(4),
                     hide_index=True, use_container_width=True)
    with t3:
        st.markdown(NOTES)


def ladder_fig(out):
    q = out["ladder"]
    q = q[(q["series"] == "KXINXU") & q["two_sided"]].sort_values("lo")
    fig = go.Figure()
    fig.add_scatter(x=out["curve"]["K"], y=out["curve"]["p"], mode="lines", name="SPX options (SVI digital)",
                    line=dict(color=PAL["blue"], width=2), hovertemplate="K %{x:,.0f}: %{y:.3f}<extra></extra>")
    fig.add_scatter(x=q["lo"], y=(q["k_bid"] + q["k_ask"]) / 2, mode="markers", name="Kalshi bid to ask",
                    marker=dict(color=PAL["orange"], size=2),
                    error_y=dict(type="data", array=(q["k_ask"] - q["k_bid"]) / 2, color=PAL["orange"],
                                 thickness=2, width=4),
                    customdata=np.c_[q["k_bid"], q["k_ask"], q["p_svi"], q["pos"]],
                    hovertemplate="above %{x:,.0f}<br>bid %{customdata[0]:.2f} / ask %{customdata[1]:.2f}"
                                  "<br>options %{customdata[2]:.3f}<br>position %{customdata[3]:+,.0f}<extra></extra>")
    held = q[q["pos"] != 0]
    if len(held):
        fig.add_scatter(x=held["lo"], y=held["p_svi"], mode="markers", name="our position (▲ long, ▼ short)",
                        marker=dict(symbol=np.where(held["pos"] > 0, "triangle-up", "triangle-down"),
                                    size=8 + 10 * np.sqrt(np.abs(held["pos"]) / 1000), color=PAL["ink"],
                                    line=dict(width=1, color=PAL["neutral"])),
                        hoverinfo="skip")
    fig.add_vline(x=out["F"], line=dict(color=PAL["ink2"], dash="dash", width=1))
    fig.update_yaxes(range=[-0.02, 1.02], title="price = probability")
    fig.update_xaxes(title="strike K (pays $1 if the close ≥ K)")
    return style(fig, 340)


def range_fig(out):
    q = out["ladder"]
    q = q[(q["series"] == "KXINX") & (q["strike_type"] == "between")].sort_values("lo")
    q = q[(q["p_svi"] > 0.002) | (q["k_ask"] < 0.99) & (q["k_bid"] > 0)]
    mid = (q["lo"] + q["hi"]) / 2
    fig = go.Figure()
    fig.add_bar(x=mid, y=(q["k_bid"] + q["k_ask"]) / 2, name="Kalshi mid", marker_color=PAL["orange"],
                width=(q["hi"] - q["lo"]) * 0.85,
                customdata=np.c_[q["lo"], q["hi"], q["k_bid"], q["k_ask"], q["pos"]],
                hovertemplate="[%{customdata[0]:,.0f}, %{customdata[1]:,.0f})<br>bid %{customdata[2]:.2f} / "
                              "ask %{customdata[3]:.2f}<br>position %{customdata[4]:+,.0f}<extra></extra>")
    fig.add_scatter(x=mid, y=q["p_svi"], mode="markers+lines", name="SPX options", line=dict(color=PAL["blue"]),
                    marker=dict(size=8), hovertemplate="options %{y:.3f}<extra></extra>")
    fig.add_vline(x=out["F"], line=dict(color=PAL["ink2"], dash="dash", width=1))
    fig.update_xaxes(title="25-point range for the 4pm close")
    fig.update_yaxes(title="probability")
    return style(fig, 340)


def stress_fig(out, variant):
    g = out["stress"]
    z = g.to_numpy()
    lim = max(np.abs(z).max(), 1.0)
    fig = go.Figure(go.Heatmap(
        z=z, x=list(g.columns), y=list(g.index), zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, PAL["red"]], [0.5, PAL["neutral"]], [1, PAL["blue"]]],
        text=[[f"{v / 1000:.1f}k" if abs(v) >= 1000 else f"{v:.0f}" for v in r] for r in z],
        texttemplate="%{text}", textfont=dict(size=11), showscale=False, xgap=2, ygap=2,
        hovertemplate="index %{x}, %{y}: $%{z:,.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(type="category", showgrid=False, title="instant index move")
    return style(fig, 340, title=f"Stress: instant P&L ($), {E.LABELS[variant]}")


def pnl_fig(rp, ts, variant):
    p = rp.pnl[rp.pnl["ts"] <= ts]
    x = et_naive(p["ts"])
    fig = go.Figure()
    for v, lab in E.LABELS.items():
        fig.add_scatter(x=x, y=p[v], mode="lines", name=lab,
                        line=dict(color=VCOL[v], width=2.6 if v == variant else 1.2),
                        opacity=1 if v == variant else 0.55,
                        hovertemplate=f"{lab}: $%{{y:,.0f}}<extra></extra>")
    fig.add_hline(y=0, line=dict(color=PAL["ink2"], width=1))
    fig.update_yaxes(title="P&L so far ($)")
    fig.update_xaxes(range=[et_naive(rp.pnl["ts"].iloc[0]), et_naive(rp.pnl["ts"].iloc[-1])], tickformat="%H:%M")
    return style(fig, 320, title="P&L of the same trades under each hedge", hovermode="x unified")


def greeks_fig(rp, ts, variant):
    m = rp.res.minutes[rp.res.minutes["ts"] <= ts]
    use_cs, mes = VR.VARIANTS[variant]
    x = et_naive(m["ts"])
    delta = m["k_delta"] + (m["s_delta"] if use_cs else 0) + (m[mes] * 5 if mes else 0)
    gamma = m["k_gamma"] + (m["s_gamma"] if use_cs else 0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("$ delta per point", "$ gamma per point²"))
    fig.add_scatter(x=x, y=delta, mode="lines", line=dict(color=VCOL[variant], width=1.8), row=1, col=1,
                    name="delta", hovertemplate="$%{y:,.1f}/pt<extra></extra>", showlegend=False)
    fig.add_scatter(x=x, y=gamma, mode="lines", line=dict(color=VCOL[variant], width=1.8), row=2, col=1,
                    name="gamma", hovertemplate="$%{y:,.3f}/pt²<extra></extra>", showlegend=False)
    for r in (1, 2):
        fig.add_hline(y=0, line=dict(color=PAL["ink2"], width=1), row=r, col=1)
    fig.update_xaxes(range=[et_naive(rp.pnl["ts"].iloc[0]), et_naive(rp.pnl["ts"].iloc[-1])], tickformat="%H:%M")
    fig.update_annotations(font_size=12, x=0, xanchor="left")
    return style(fig, 320)


def var_fig(rp, out, variant):
    v = rp.var_hist
    fig = go.Figure()
    if not v.empty:
        v = v[(v["variant"] == variant) & (v["ts"] <= out["ts"])]
        names = {"FHS": "−VaR99 filtered HS", "HS": "−VaR99 historical", "DN": "−VaR99 delta-normal"}
        for mth, color, dash in (("FHS", PAL["blue"], "solid"), ("HS", PAL["muted"], "solid"),
                                 ("DN", PAL["orange"], "dash")):
            x = v[v["method"] == mth].sort_values("ts")
            fig.add_scatter(x=et_naive(x["ts"]), y=-x["VaR"], mode="lines", line_shape="hv", name=names[mth],
                            line=dict(color=color, dash=dash, width=1.8),
                            hovertemplate=f"{names[mth]}: $%{{y:,.0f}}<extra></extra>")
        r = v[(v["method"] == "realised") & (v["ts"] + pd.Timedelta(minutes=15) <= out["ts"])].sort_values("ts")
        if len(r):
            fig.add_scatter(x=et_naive(r["ts"]), y=r["pnl"], mode="markers", name="realised next 15 min",
                            marker=dict(color=PAL["ink"], size=8),
                            hovertemplate="realised: $%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=[et_naive(out["ts"])], y=[-out["risk"]["FHS"][0]], mode="markers", name="now (live tick)",
                    marker=dict(color=PAL["blue"], size=11, symbol="diamond"),
                    hovertemplate="live FHS VaR: $%{y:,.0f}<extra></extra>")
    fig.add_hline(y=0, line=dict(color=PAL["ink2"], width=1))
    fig.update_xaxes(range=[et_naive(rp.pnl["ts"].iloc[0]), et_naive(rp.pnl["ts"].iloc[-1])], tickformat="%H:%M")
    fig.update_yaxes(title="$ (15-minute horizon)")
    return style(fig, 320, title="VaR every 15 minutes vs what happened next", hovermode="x unified")


def profile_fig(out, variant):
    p = out["profile"]
    fig = go.Figure()
    fig.add_scatter(x=p["S"], y=p[variant], mode="lines", line=dict(color=VCOL[variant], width=1.8),
                    name=E.LABELS[variant], hovertemplate="close %{x:,.1f}: $%{y:,.0f}<extra></extra>")
    sd = out["F"] * out["sigma"] * np.sqrt(out["T_min"] / (365 * 24 * 60))
    fig.add_vrect(x0=out["F"] - sd, x1=out["F"] + sd, fillcolor=PAL["grid"], opacity=0.5, line_width=0)
    fig.add_vline(x=out["F"], line=dict(color=PAL["ink2"], dash="dash", width=1))
    fig.add_hline(y=0, line=dict(color=PAL["ink2"], width=1))
    fig.update_xaxes(title="4pm closing level (shaded: ±1 sd)")
    fig.update_yaxes(title="P&L at settlement ($)")
    return style(fig, 320, title="If we held to the close: payoff by closing level")


NOTES = """
* **Prices.** Every minute the 0DTE SPXW smile is fitted (SVI). A Kalshi "above K" contract is worth
  P(S ≥ K) = N(d₂) − φ(d₂)·s′(k), the skew-corrected digital; a range is the difference of two.
* **Trades.** The book takes Kalshi's quote when the options price differs by more than the taker fee
  (7% × P × (1−P)) + 1¢; 100-contract clips, ≤ 1,000 per market, 5-minute cooldown.
* **Hedges.** MES futures rebalanced every minute to the book's $ delta, and/or SPX call spreads
  C(K−5) − C(K+5) ≈ 1,000 × P(S ≥ K) bought or sold at the option bid/ask when each Kalshi trade happens.
* **Risk.** Greeks by bump-and-reprice. VaR99 / ES97.5 over 15 minutes by full revaluation under
  historical (HS) and implied-vol-filtered historical (FHS) scenarios from *earlier days only*;
  delta-normal for comparison. ES to the close uses the options-implied distribution.
* **Limits** turn ⚠️ at 80% and ⛔ above 100% of the values set in the sidebar.
"""


# ============================================================================ live
@st.cache_data(ttl=20, show_spinner=False)
def fetch_live():
    return E.live_kalshi()


def live_page():
    st.title("Live: Kalshi S&P 500 ladder")
    st.caption("Kalshi public API, refreshed every 30 s. SPX option quotes are not available live "
               "here (Databento historical, T+1), so the fair-value overlay is what Kalshi's own "
               "prices imply: a lognormal fitted to the 'above K' mids.")

    @st.fragment(run_every=30)
    def live():
        try:
            L = fetch_live()
        except Exception as e:  # network / API hiccup: keep the page alive
            st.warning(f"Kalshi request failed: {e}")
            return
        if "error" in L:
            st.info(L["error"])
            return
        close_et = L["close"].tz_convert(config.ET)
        st.markdown(f"#### Event closing {close_et:%a %b %d, %H:%M} ET · "
                    f"{L['minutes_to_close']:,.0f} min to go")
        k = st.columns(5)
        if "F" in L:
            k[0].metric("Implied close (median)", f"{L['F']:,.1f}", help="Forward implied by Kalshi's 'above K' ladder")
            k[1].metric("Implied 1-sd move to close", f"±{L['move_1sd_pts']:,.1f} pts")
            k[2].metric("Implied vol (annualised)", f"{100 * L['vol_ann']:.1f}%")
            k[3].metric("Fit error (half-spreads)", f"{L['fit_rmse_spreads']:.1f}",
                        help="RMS distance of the lognormal from the Kalshi mids, in units of each half bid-ask spread")
        k[4].metric("Contracts traded (event)", f"{L['volume']:,.0f}")

        a, b = st.columns([3, 2])
        with a:
            q = L["above"]
            q = q[q["two_sided"]]
            fig = go.Figure()
            if "curve" in L:
                fig.add_scatter(x=L["curve"]["K"], y=L["curve"]["p"], mode="lines", name="Kalshi-implied lognormal",
                                line=dict(color=PAL["blue"], width=2), hovertemplate="K %{x:,.0f}: %{y:.3f}<extra></extra>")
            fig.add_scatter(x=q["floor_strike"], y=q["mid"], mode="markers", name="Kalshi bid to ask",
                            marker=dict(color=PAL["orange"], size=2),
                            error_y=dict(type="data", array=(q["yes_ask"] - q["yes_bid"]) / 2,
                                         color=PAL["orange"], thickness=2, width=4),
                            customdata=np.c_[q["yes_bid"], q["yes_ask"], q["volume"].fillna(0)],
                            hovertemplate="above %{x:,.0f}<br>bid %{customdata[0]:.2f} / ask %{customdata[1]:.2f}"
                                          "<br>volume %{customdata[2]:,.0f}<extra></extra>")
            if "F" in L:
                fig.add_vline(x=L["F"], line=dict(color=PAL["ink2"], dash="dash", width=1))
                fig.update_xaxes(range=[L["F"] - 6 * L["move_1sd_pts"], L["F"] + 6 * L["move_1sd_pts"]])
            fig.update_yaxes(range=[-0.02, 1.02], title="price = probability")
            fig.update_xaxes(title="strike K")
            st.plotly_chart(style(fig, 360, title="KXINXU: P(close ≥ K)"), use_container_width=True)
        with b:
            r = L["ranges"].copy()
            for c in ("floor_strike", "cap", "yes_bid", "yes_ask", "mid"):
                r[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
            r = r[(r["yes_bid"] > 0) | (r["yes_ask"] < 0.99)]
            fig = go.Figure()
            fig.add_bar(x=(r["floor_strike"] + r["cap"]) / 2, y=r["mid"], name="Kalshi mid",
                        marker_color=PAL["orange"], width=(r["cap"] - r["floor_strike"]) * 0.85,
                        customdata=np.c_[r["floor_strike"], r["cap"], r["yes_bid"], r["yes_ask"]],
                        hovertemplate="[%{customdata[0]:,.0f}, %{customdata[1]:,.0f})<br>bid %{customdata[2]:.2f}"
                                      " / ask %{customdata[3]:.2f}<extra></extra>")
            if "F" in L:
                half = max(8 * L["move_1sd_pts"], 60)
                fig.update_xaxes(range=[L["F"] - half, L["F"] + half])
                fig.add_vline(x=L["F"], line=dict(color=PAL["ink2"], dash="dash", width=1))
            fig.update_xaxes(title="25-point range")
            fig.update_yaxes(title="probability")
            st.plotly_chart(style(fig, 360, title="KXINX: range market"), use_container_width=True)
        cs = E.collector_status()
        last = cs["last"].tz_convert(config.ET).strftime("%H:%M:%S ET") if cs["last"] is not None else "never"
        st.caption(f"Fetched {L['fetched'].astimezone(config.ET):%H:%M:%S} ET · collector: last snapshot {last}, "
                   f"{cs['files_today']} files today")

    live()


# ============================================================================ main
mode = st.sidebar.radio("Mode", ["Replay a day", "Live Kalshi"], key="mode")
if mode == "Replay a day":
    replay_page()
else:
    live_page()
