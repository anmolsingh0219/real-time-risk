"""Batch runner: SVI fits + Kalshi comparison for many days, in parallel processes.

Writes (recomputable, git-ignored):
  data/derived/svi_params/svi_params_<YYYYMMDD>.parquet        one row per (minute, expiry) fit
  data/derived/kalshi_compare/kalshi_compare_<YYYYMMDD>.parquet one row per (minute, contract)
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date

import pandas as pd

from .. import config, storage
from . import compare

log = logging.getLogger(__name__)
_CONTRACTS = _CANDLES = None


def option_days(underlying: str = "SPX") -> list[date]:
    files = (config.DATA_DIR / "raw" / "option_quotes").glob(f"date=*/option_quotes_{underlying}_*.parquet")
    days = {re.search(rf"{underlying}_(\d{{8}})_", f.name).group(1) for f in files}
    return sorted(pd.Timestamp(d).date() for d in days)


def _init():
    global _CONTRACTS, _CANDLES
    _CONTRACTS = compare.kalshi_contracts()
    c = storage.read("kalshi_candles")
    _CANDLES = c[c["series"].isin(compare.SERIES)]


def _one(day: date, every: int) -> tuple[str, int, int]:
    params, cmp_ = compare.compare_day(day, every=every, contracts=_CONTRACTS, candles=_CANDLES)
    key = f"{day:%Y%m%d}"
    if not params.empty:
        storage.write_derived(params, "svi_params", key)
    if not cmp_.empty:
        storage.write_derived(cmp_, "kalshi_compare", key)
    return str(day), len(params), len(cmp_)


def price_days(days: list[date], every: int = 1, workers: int = 4) -> list[tuple[str, int, int]]:
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        futs = {ex.submit(_one, d, every): d for d in days}
        for f in as_completed(futs):
            try:
                r = f.result()
                log.info("%s: %d fits, %d contract-minutes", *r)
                out.append(r)
            except Exception:
                log.exception("%s failed", futs[f])
    return sorted(out)
