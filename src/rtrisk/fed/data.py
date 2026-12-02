"""Data for the Fed case study: Kalshi FOMC-decision markets and 30-day fed funds futures (ZQ).

Kalshi KXFEDDECISION-<YY><MON> has five contracts per meeting: C26 (cut > 25bp), C25, H0 (no
change), H25 (hike 25bp), H26 (hike > 25bp). One-minute candles are taken for the 90 days before
each decision (historical archive for meetings settled before Kalshi's cutoff, live API otherwise).

ZQ settles to 100 - the month's average effective fed funds rate; one-minute OHLCV bars come from
Databento GLBX.MDP3, cost-checked and capped like the option pulls.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .. import config, storage
from ..collectors import databento_opra as dbo
from ..collectors import kalshi

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Meeting:
    code: str          # Kalshi event suffix, e.g. 26SEP
    decision: date     # second day of the meeting (statement at 2pm ET)
    month_contract: str
    anchor: str        # "next": the following month has no meeting -> its average = post rate
    anchor_contract: str  # "prev": the previous month has no meeting -> its average = pre rate


MEETINGS_2026 = [
    Meeting("26JAN", date(2026, 1, 28), "ZQF6", "next", "ZQG6"),
    Meeting("26MAR", date(2026, 3, 18), "ZQH6", "prev", "ZQG6"),
    Meeting("26APR", date(2026, 4, 29), "ZQJ6", "next", "ZQK6"),
    Meeting("26JUN", date(2026, 6, 17), "ZQM6", "prev", "ZQK6"),
    Meeting("26JUL", date(2026, 7, 29), "ZQN6", "next", "ZQQ6"),
    Meeting("26SEP", date(2026, 9, 16), "ZQU6", "prev", "ZQQ6"),
    Meeting("26OCT", date(2026, 10, 28), "ZQV6", "next", "ZQX6"),
    Meeting("26DEC", date(2026, 12, 9), "ZQZ6", "prev", "ZQX6"),
]
OUTCOME_BP = {"C26": -50.0, "C25": -25.0, "H0": 0.0, "H25": 25.0, "H26": 50.0}
ZQ_SYMBOLS = [f"ZQ{m}6" for m in "FGHJKMNQUVXZ"] + ["ZQF7"]
LOOKBACK_DAYS = 90


def fetch_kalshi(meetings=MEETINGS_2026) -> pd.DataFrame:
    c = kalshi.client()
    run_ts = datetime.now(timezone.utc)
    frames, markets = [], []
    for mt in meetings:
        ev = f"KXFEDDECISION-{mt.code}"
        hist = True
        ms = kalshi.fetch_historical_event(c, ev)
        if not ms:
            hist = False
            ms = c.get("markets", event_ticker=ev, limit=100).get("markets", [])
        mf = kalshi.markets_frame(ms, "KXFEDDECISION", run_ts).assign(meeting=mt.code)
        markets.append(mf)
        for r in mf.itertuples(index=False):
            end = min(r.close_time.to_pydatetime(), run_ts)
            start = max(r.open_time.to_pydatetime(), end - timedelta(days=LOOKBACK_DAYS))
            try:
                cd = kalshi.fetch_candles(c, "KXFEDDECISION", r.ticker, start, end, historical=hist)
            except Exception as e:
                log.warning("candles %s failed: %s", r.ticker, e)
                continue
            if not cd.empty:
                frames.append(cd.assign(meeting=mt.code, outcome=r.ticker.split("-")[-1]))
        log.info("%s: %d markets", ev, len(mf))
    storage.write(pd.concat(markets, ignore_index=True), "fed_kalshi_markets", run_ts, tag="2026")
    candles = pd.concat(frames, ignore_index=True)
    storage.write(candles, "fed_kalshi_candles", run_ts, tag="2026")
    return candles


def fetch_zq(start: str = "2025-10-01", end: str | None = None, max_cost: float = 2.5) -> pd.DataFrame:
    c = dbo.client()
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp(dbo.dataset_range(c)["end"]).floor("D")
    kw = dict(dataset="GLBX.MDP3", symbols=ZQ_SYMBOLS, stype_in="raw_symbol", schema="ohlcv-1m",
              start=pd.Timestamp(start, tz="UTC"), end=end_ts)
    cost = float(c.metadata.get_cost(**kw))
    if cost > max_cost:
        raise dbo.CostCapExceeded(f"ZQ bars would cost ${cost:.2f} (cap ${max_cost:.2f})")
    log.info("downloading ZQ 1-min bars, est. $%.3f", cost)
    df = dbo._retry(c.timeseries.get_range, **kw).to_df().reset_index()
    storage.write(df, "zq_ohlcv_1m", datetime.now(timezone.utc), tag="2026")
    return df
