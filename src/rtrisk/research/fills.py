"""Were the book's Kalshi fills realistic? Check them against Kalshi's public trade prints.

For each simulated taker order (buy YES at the ask p, or sell YES at the bid p) we look at what
*other* takers actually executed in the same direction at a price at least as good for them
within +/- 1 minute:
    our buy  at p  <->  prints with taker_side = yes and yes_price <= p   (someone lifted that ask)
    our sell at p  <->  prints with taker_side = no  and yes_price >= p   (someone hit that bid)
That volume is evidence the liquidity existed. A conservative fill assumes we could have taken at
most that much: fill fraction = min(1, observed / our size).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .. import storage
from ..collectors import kalshi

log = logging.getLogger(__name__)
CUTOFF = pd.Timestamp("2026-10-02", tz="UTC")  # Kalshi's historical cutoff for trades (historical/cutoff)
WINDOW = pd.Timedelta(minutes=1)


def fetch_trades(c, ticker: str, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    path = "historical/trades" if t1 < CUTOFF else "markets/trades"
    out, cursor = [], None
    while True:
        d = c.get(path, ticker=ticker, min_ts=int(t0.timestamp()), max_ts=int(t1.timestamp()),
                  limit=1000, cursor=cursor)
        tr = d.get("trades", [])
        out.extend(tr)
        cursor = d.get("cursor")
        if not cursor or not tr:
            break
    if not out:
        return pd.DataFrame(columns=["ticker", "ts", "taker_side", "yes_price", "count"])
    df = pd.DataFrame(out)
    return pd.DataFrame({"ticker": df["ticker"], "ts": pd.to_datetime(df["created_time"], utc=True),
                         "taker_side": df["taker_side"], "yes_price": df["yes_price_dollars"].astype(float),
                         "count": df["count_fp"].astype(float)})


def fetch_for_book(days: list) -> pd.DataFrame:
    """Prints around every simulated trade on the given days (cached in data/derived/kalshi_trades)."""
    c = kalshi.client()
    book = storage.read_derived("book_trades")
    book = book[pd.to_datetime(book["day"]).dt.date.isin(days)]
    frames = []
    for (day, tk), g in book.groupby([pd.to_datetime(book["day"]).dt.date, "ticker"]):
        key = f"{day:%Y%m%d}_{tk}"
        cached = storage.read_derived("kalshi_trades", key)
        if not cached.empty:
            frames.append(cached)
            continue
        try:
            tr = fetch_trades(c, tk, g["ts"].min() - WINDOW, g["ts"].max() + WINDOW)
        except Exception as e:
            log.warning("trades %s failed: %s", tk, e)
            continue
        tr = tr.assign(day=pd.Timestamp(day))
        storage.write_derived(tr if len(tr) else tr.assign(day=pd.Timestamp(day)), "kalshi_trades", key)
        frames.append(tr)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fill_check(book: pd.DataFrame, prints: pd.DataFrame) -> pd.DataFrame:
    """Per simulated trade: liquidity other takers found at our price within +/- 1 minute."""
    rows = []
    pr = {k: g for k, g in prints.groupby("ticker")}
    for r in book.itertuples(index=False):
        g = pr.get(r.ticker)
        obs = 0.0
        if g is not None:
            w = g[(g["ts"] > r.ts - WINDOW) & (g["ts"] <= r.ts + WINDOW)]
            if r.qty > 0:
                obs = w.loc[(w["taker_side"] == "yes") & (w["yes_price"] <= r.price + 1e-9), "count"].sum()
            else:
                obs = w.loc[(w["taker_side"] == "no") & (w["yes_price"] >= r.price - 1e-9), "count"].sum()
        rows.append(obs)
    out = book.copy()
    out["observed"] = rows
    out["fill_frac"] = np.minimum(1.0, out["observed"] / out["qty"].abs())
    return out
