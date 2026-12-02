"""Kalshi public market data (no API key needed).

Datasets written:
  kalshi_markets   - every open contract in the configured series, top of book (one row per contract per snapshot)
  kalshi_books     - full order book ladders for near-the-money index contracts closing soon
  kalshi_settled   - settled contracts with outcome + settlement value (backfill)
  kalshi_candles   - 1-minute candles (bid/ask/last OHLC, volume, OI) for settled contracts (backfill)
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from .. import config, storage
from ..http import Client

log = logging.getLogger(__name__)

MAX_CANDLES = 5000  # API limit per request


def client() -> Client:
    return Client(config.KALSHI_BASE, min_interval=config.KALSHI_MIN_INTERVAL)


def _f(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def fetch_markets(c: Client, series: str, status: str = "open",
                  min_close_ts: int | None = None, max_close_ts: int | None = None) -> list[dict]:
    out, cursor = [], None
    while True:
        d = c.get("markets", series_ticker=series, status=status, limit=1000, cursor=cursor,
                  min_close_ts=min_close_ts, max_close_ts=max_close_ts)
        out.extend(d.get("markets", []))
        cursor = d.get("cursor")
        if not cursor:
            return out


def markets_frame(markets: list[dict], series: str, snapshot_ts: datetime) -> pd.DataFrame:
    rows = [{
        "snapshot_ts": snapshot_ts,
        "series": series,
        "event_ticker": m.get("event_ticker"),
        "ticker": m.get("ticker"),
        "market_type": m.get("market_type"),
        "strike_type": m.get("strike_type"),
        "floor_strike": _f(m.get("floor_strike")),
        "cap_strike": _f(m.get("cap_strike")),
        "title": m.get("title"),
        "status": m.get("status"),
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "updated_time": m.get("updated_time"),
        "yes_bid": _f(m.get("yes_bid_dollars")),
        "yes_ask": _f(m.get("yes_ask_dollars")),
        "yes_bid_size": _f(m.get("yes_bid_size_fp")),
        "yes_ask_size": _f(m.get("yes_ask_size_fp")),
        "no_bid": _f(m.get("no_bid_dollars")),
        "no_ask": _f(m.get("no_ask_dollars")),
        "last_price": _f(m.get("last_price_dollars")),
        "volume": _f(m.get("volume_fp")),
        "volume_24h": _f(m.get("volume_24h_fp")),
        "open_interest": _f(m.get("open_interest_fp")),
        "result": m.get("result") or None,
        "expiration_value": _f(m.get("expiration_value")),
    } for m in markets]
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ("open_time", "close_time", "updated_time"):
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def fetch_book(c: Client, ticker: str) -> list[dict]:
    """Kalshi books are bids only: YES bids and NO bids (a NO bid at p = YES ask at 1-p)."""
    d = c.get(f"markets/{ticker}/orderbook")
    book = d.get("orderbook_fp") or {}
    rows = []
    for side in ("yes", "no"):
        for level in book.get(f"{side}_dollars") or []:
            rows.append({"ticker": ticker, "side": side,
                         "price": _f(level[0]), "size": _f(level[1])})
    return rows


def _book_candidates(df: pd.DataFrame, now: datetime) -> list[str]:
    if df.empty:
        return []
    lo, hi = config.BOOK_MID_RANGE
    mid = (df["yes_bid"] + df["yes_ask"]) / 2
    sel = df[df["series"].isin(config.INDEX_SERIES)
             & (df["close_time"] <= now + timedelta(hours=config.BOOK_HORIZON_HOURS))
             & (df["yes_bid"] > 0) & (df["yes_ask"] < 1)
             & mid.between(lo, hi)].copy()
    sel["dist"] = (mid[sel.index] - 0.5).abs()
    # 4pm-close contracts first (they match PM-settled SPXW/NDXP options), then the hourly ones
    sel["not_4pm"] = sel["close_time"].dt.tz_convert(config.ET).dt.hour != 16
    order = sel.sort_values(["not_4pm", "close_time", "dist"])
    return order["ticker"].head(config.BOOK_MAX_MARKETS).tolist()


def snapshot(with_books: bool = True) -> dict:
    """One snapshot of all configured series (+ near-the-money books). Returns row counts."""
    c = client()
    ts = datetime.now(timezone.utc)
    frames = []
    for s in config.KALSHI_SERIES:
        try:
            frames.append(markets_frame(fetch_markets(c, s), s, ts))
        except Exception as e:  # keep going if one series fails
            log.warning("kalshi markets %s failed: %s", s, e)
    markets = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    storage.write(markets, "kalshi_markets", ts)

    n_books = 0
    if with_books:
        rows = []
        for t in _book_candidates(markets, ts):
            try:
                rows.extend(fetch_book(c, t))
            except Exception as e:
                log.warning("kalshi book %s failed: %s", t, e)
        books = pd.DataFrame(rows)
        if not books.empty:
            books.insert(0, "snapshot_ts", ts)
            n_books = books["ticker"].nunique()
        storage.write(books, "kalshi_books", ts)
    return {"kalshi_markets": len(markets), "kalshi_books": n_books}


# --- Backfill ---------------------------------------------------------------

def _candles_frame(ticker: str, candles: list[dict]) -> pd.DataFrame:
    rows = []
    for k in candles:
        row = {"ticker": ticker, "end_ts": k.get("end_period_ts"),
               "volume": _f(k.get("volume_fp")), "open_interest": _f(k.get("open_interest_fp"))}
        for grp in ("yes_bid", "yes_ask", "price"):
            for key, val in (k.get(grp) or {}).items():
                row[f"{grp}_{key.removesuffix('_dollars')}"] = _f(val)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["end_ts"] = pd.to_datetime(df["end_ts"], unit="s", utc=True)
    return df


def fetch_candles(c: Client, series: str, ticker: str, start: datetime, end: datetime,
                  minutes: int = 1, historical: bool = False) -> pd.DataFrame:
    frames, step = [], timedelta(minutes=minutes * (MAX_CANDLES - 1))
    path = (f"historical/markets/{ticker}/candlesticks" if historical
            else f"series/{series}/markets/{ticker}/candlesticks")
    t0 = start
    while t0 < end:
        t1 = min(t0 + step, end)
        d = c.get(path, start_ts=int(t0.timestamp()), end_ts=int(t1.timestamp()), period_interval=minutes)
        frames.append(_candles_frame(ticker, d.get("candlesticks", [])))
        t0 = t1
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "end_ts"]) if frames else pd.DataFrame()


def backfill(days: int = 21, series: list[str] | None = None, close_hour_et: int | None = 16,
             min_volume: float = 1, with_candles: bool = True) -> dict:
    """Settled index contracts over the last `days` (+ 1-min candles for traded ones).

    close_hour_et=16 keeps only contracts settling on the 4pm close (matched to PM-settled options);
    pass None to keep every hourly event.
    """
    c = client()
    run_ts = datetime.now(timezone.utc)
    min_close = int((run_ts - timedelta(days=days)).timestamp())
    counts = {}
    for s in series or config.INDEX_SERIES:
        df = markets_frame(fetch_markets(c, s, status="settled", min_close_ts=min_close), s, run_ts)
        if df.empty:
            counts[s] = (0, 0)
            continue
        if close_hour_et is not None:
            df = df[df["close_time"].dt.tz_convert(config.ET).dt.hour == close_hour_et]
        storage.write(df, "kalshi_settled", run_ts, tag=s)
        traded = df[df["volume"].fillna(0) >= min_volume]
        n_candles = 0
        if with_candles:
            frames = []
            for i, r in enumerate(traded.itertuples(index=False), 1):
                start = r.open_time if pd.notna(r.open_time) else r.close_time - timedelta(days=1)
                try:
                    frames.append(fetch_candles(c, s, r.ticker, start.to_pydatetime(), r.close_time.to_pydatetime()))
                except Exception as e:
                    log.warning("candles %s failed: %s", r.ticker, e)
                if i % 100 == 0:
                    log.info("%s candles: %d/%d markets", s, i, len(traded))
            frames = [f for f in frames if not f.empty]
            if frames:
                candles = pd.concat(frames, ignore_index=True)
                candles.insert(0, "series", s)
                storage.write(candles, "kalshi_candles", run_ts, tag=s)
                n_candles = len(candles)
        counts[s] = (len(df), n_candles)
        log.info("backfill %s: %d settled contracts, %d traded, %d candles", s, len(df), len(traded), n_candles)
    return counts


# ----------------------------------------------------------------------------- historical archive
# Kalshi moves markets settled before its "historical cutoff" (GET historical/cutoff) out of the
# live endpoints into historical/markets, historical/markets/{ticker}/candlesticks and
# historical/trades. The 4pm S&P events are fetched day by day by event ticker.

def event_code(day) -> str:
    return day.strftime("%y%b%d").upper()  # 2026-09-15 -> 26SEP15


def fetch_historical_event(c: Client, event_ticker: str) -> list[dict]:
    out, cursor = [], None
    while True:
        d = c.get("historical/markets", event_ticker=event_ticker, limit=1000, cursor=cursor)
        ms = d.get("markets", [])
        out.extend(ms)
        cursor = d.get("cursor")
        if not cursor or not ms:
            return out


def backfill_historical(start, end, series=("KXINX", "KXINXU"), settled: bool = True,
                        candles: bool = True, min_volume: float = 1, batch_days: int = 20) -> dict:
    """4pm S&P contracts settled before the historical cutoff, written in batches of days."""
    c = client()
    run_ts = datetime.now(timezone.utc)
    days = list(pd.bdate_range(start, end))
    counts = {}
    for s in series:
        n_mk = n_cd = 0
        for b in range(0, len(days), batch_days):
            chunk = days[b:b + batch_days]
            sdfs, cdfs = [], []
            for day in chunk:
                try:
                    ms = fetch_historical_event(c, f"{s}-{event_code(day)}H1600")
                except Exception as e:
                    log.warning("%s %s: %s", s, day.date(), e)
                    continue
                if not ms:
                    continue
                df = markets_frame(ms, s, run_ts)
                df = df[df["close_time"].dt.tz_convert(config.ET).dt.hour == 16]
                sdfs.append(df)
                if candles:
                    for r in df[df["volume"].fillna(0) >= min_volume].itertuples(index=False):
                        st = r.open_time if pd.notna(r.open_time) else r.close_time - timedelta(days=1)
                        try:
                            cdfs.append(fetch_candles(c, s, r.ticker, st.to_pydatetime(),
                                                      r.close_time.to_pydatetime(), historical=True))
                        except Exception as e:
                            log.warning("candles %s failed: %s", r.ticker, e)
            tag = f"{s}_hist_{chunk[0]:%Y%m%d}"
            if settled and sdfs:
                sd = pd.concat(sdfs, ignore_index=True)
                storage.write(sd, "kalshi_settled", run_ts, tag=tag)
                n_mk += len(sd)
            cdfs = [x for x in cdfs if not x.empty]
            if candles and cdfs:
                cd = pd.concat(cdfs, ignore_index=True)
                cd.insert(0, "series", s)
                storage.write(cd, "kalshi_candles", run_ts, tag=tag)
                n_cd += len(cd)
            log.info("%s historical %s..%s: %d contracts, %d candles so far", s, chunk[0].date(),
                     chunk[-1].date(), n_mk, n_cd)
        counts[s] = (n_mk, n_cd)
    return counts
