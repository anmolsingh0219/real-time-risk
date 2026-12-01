"""Run the book simulation + VaR snapshots for every priced day (parallel).

Writes (git-ignored) data/derived/book_{daily,trades,minutes,attribution,var}/..._<YYYYMMDD>.parquet
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import date

import pandas as pd

from .. import storage
from ..pricing.run import option_days
from . import simulate as S
from . import var as VR

log = logging.getLogger(__name__)
_LIB = None
_CFG = S.Config()


def _init(cfg: S.Config):
    global _LIB, _CFG
    _CFG = cfg
    _LIB = VR.scenario_library(cfg.snapshot_every)


def _one(day: date) -> dict:
    res = S.simulate_day(S.load_day(day), _CFG)
    key = f"{day:%Y%m%d}"
    storage.write_derived(pd.DataFrame([res.summary]), "book_daily", key)
    if not res.trades.empty:
        storage.write_derived(res.trades.assign(day=pd.Timestamp(day)), "book_trades", key)
    storage.write_derived(res.minutes.assign(day=pd.Timestamp(day)), "book_minutes", key)
    storage.write_derived(res.attribution.assign(day=pd.Timestamp(day)), "book_attribution", key)
    snap = VR.snapshot_var(res, _LIB, _CFG)
    if not snap.empty:
        storage.write_derived(snap, "book_var", key)
    return res.summary


def run_book(days: list[date] | None = None, workers: int = 6, cfg: S.Config = S.Config()) -> pd.DataFrame:
    days = days or option_days()
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
        futs = {ex.submit(_one, d): d for d in days}
        for f in as_completed(futs):
            try:
                s = f.result()
                log.info("%s: %d trades, P&L unhedged %.0f / cs %.0f", s["day"].date(), s["trades"],
                         s["pnl_unhedged"], s["pnl_cs"])
                out.append(s)
            except Exception:
                log.exception("%s failed", futs[f])
    return pd.DataFrame(out).sort_values("day")
