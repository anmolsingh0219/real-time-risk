"""Historical SPXW / NDXP option quotes from Databento (OPRA.PILLAR).

Every download is priced first with Databento's free metadata endpoints and refused if the
estimate exceeds a cap (config.DATABENTO_MAX_COST_USD, override with max_cost=...).

Datasets written:
  option_defs    - contract definitions for the day (raw_symbol, call/put, strike, expiration)
  option_quotes  - 1-minute consolidated best bid/offer (cbbo-1m) for selected contracts
"""
from __future__ import annotations

import logging
import os
from datetime import date, datetime, time, timezone

import pandas as pd

from .. import config, storage

log = logging.getLogger(__name__)

MAX_SYMBOLS_PER_REQUEST = 2000


class CostCapExceeded(RuntimeError):
    pass


def _retry(fn, *args, attempts: int = 5, **kwargs):
    """Retry transient Databento server errors (5xx / gateway timeouts) with backoff."""
    import time as _time

    import requests
    from databento.common.error import BentoServerError

    transient = (BentoServerError, requests.exceptions.Timeout, requests.exceptions.ConnectionError)
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except transient as e:
            if i == attempts - 1:
                raise
            wait = 10 * 2 ** i
            log.warning("databento server error (%s); retry %d/%d in %ss", e, i + 1, attempts - 1, wait)
            _time.sleep(wait)


def client():
    import databento as db

    config.load_env()
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DATABENTO_API_KEY is empty: paste your key into .env")
    return db.Historical(key)


def session_window(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """09:30-16:15 ET in UTC (the cash session plus the 4pm settlement print)."""
    start = datetime.combine(day, time(9, 30), config.ET)
    end = datetime.combine(day, time(16, 15), config.ET)
    return pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")


def estimate(c, schema: str, symbols, stype_in: str, start, end) -> dict:
    """Free: cost (USD), billable bytes and record count for a request."""
    kw = dict(dataset=config.DATABENTO_DATASET, symbols=symbols, stype_in=stype_in,
              schema=schema, start=start, end=end)
    return {
        "schema": schema,
        "cost_usd": float(_retry(c.metadata.get_cost, **kw)),
        "mb": _retry(c.metadata.get_billable_size, **kw) / 1e6,
        "records": int(_retry(c.metadata.get_record_count, **kw)),
    }


def guarded_get(c, max_cost: float, **kw) -> tuple[pd.DataFrame, dict]:
    est = estimate(c, kw["schema"], kw["symbols"], kw["stype_in"], kw["start"], kw["end"])
    if est["cost_usd"] > max_cost:
        raise CostCapExceeded(f"{kw['schema']} would cost ${est['cost_usd']:.2f} "
                              f"(cap ${max_cost:.2f}); nothing downloaded")
    log.info("downloading %s: %s records, %.1f MB, est. $%.4f",
             kw["schema"], f"{est['records']:,}", est["mb"], est["cost_usd"])
    store = _retry(c.timeseries.get_range, dataset=config.DATABENTO_DATASET, **kw)
    return store.to_df(), est


def index_close(day: date, underlying: str = "SPX") -> float | None:
    """Official 4pm close from Kalshi settlement values (kalshi_settled backfill)."""
    s = storage.read("kalshi_settled")
    if s.empty:
        return None
    series = ("KXINX", "KXINXU") if underlying == "SPX" else ("KXNASDAQ100", "KXNASDAQ100U")
    s = s[s["series"].isin(series)]
    s = s[s["close_time"].dt.tz_convert(config.ET).dt.date == day]
    vals = s["expiration_value"].dropna()
    return float(vals.median()) if not vals.empty else None


def select_contracts(defs: pd.DataFrame, day: date, spot: float,
                     max_dte: int = config.DATABENTO_MAX_DTE,
                     band: float = config.DATABENTO_STRIKE_BAND) -> pd.DataFrame:
    d = defs.drop_duplicates("raw_symbol", keep="last").copy()
    # OPRA definitions store expiry as 00:00 UTC on the expiry date (matches the OSI symbol's
    # YYMMDD). Do NOT convert to ET first: that shifts every expiry back one day.
    d["expiration_date"] = pd.to_datetime(d["expiration"], utc=True).dt.date
    d["dte"] = (pd.to_datetime(d["expiration_date"]) - pd.Timestamp(day)).dt.days
    keep = d["dte"].between(0, max_dte) & d["strike_price"].between(spot * (1 - band), spot * (1 + band))
    return d.loc[keep, ["raw_symbol", "instrument_id", "instrument_class", "strike_price",
                        "expiration", "expiration_date", "dte", "underlying"]]


def pull_day(day: date, underlying: str = "SPX", max_cost: float = config.DATABENTO_MAX_COST_USD,
             estimate_only: bool = False, max_dte: int = config.DATABENTO_MAX_DTE) -> dict:
    """Definitions + 1-min quotes for one trading day, near-the-money, <= max_dte. Cost-capped."""
    c = client()
    parent = config.DATABENTO_PARENTS[underlying]
    spot = index_close(day, underlying)
    if spot is None:
        raise RuntimeError(f"no {underlying} close for {day} in kalshi_settled (run backfill-kalshi)")
    day_start, day_end = pd.Timestamp(day, tz="UTC"), pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)

    out = {"day": str(day), "underlying": underlying, "spot": spot}
    tag = f"{underlying}_{day:%Y%m%d}"
    ts = datetime.now(timezone.utc)
    cached = sorted((config.DATA_DIR / "raw" / "option_defs").glob(f"date=*/option_defs_{tag}_*.parquet"))
    if cached:  # already paid for: reuse
        defs = pd.read_parquet(cached[-1])
        out["definitions"] = {"schema": "definition", "cost_usd": 0.0, "mb": 0.0,
                              "records": len(defs), "cached": True}
    else:
        def_kw = dict(symbols=parent, stype_in="parent", schema="definition", start=day_start, end=day_end)
        out["definitions"] = estimate(c, **def_kw)
        if estimate_only:
            return out
        defs, _ = guarded_get(c, max_cost, **def_kw)
        defs = defs.reset_index()
        storage.write(defs, "option_defs", ts, tag=tag)
    if estimate_only:
        return out

    sel = select_contracts(defs, day, spot, max_dte=max_dte)
    out["contracts"] = len(sel)
    out["expiries"] = sorted(str(x) for x in sel["expiration_date"].unique())
    symbols = sel["raw_symbol"].tolist()
    chunks = [symbols[i:i + MAX_SYMBOLS_PER_REQUEST] for i in range(0, len(symbols), MAX_SYMBOLS_PER_REQUEST)]
    s0, s1 = session_window(day)
    base = dict(stype_in="raw_symbol", schema=config.DATABENTO_QUOTE_SCHEMA, start=s0, end=s1)
    ests = [estimate(c, symbols=ch, **base) for ch in chunks]
    out["quotes"] = {"schema": base["schema"], "requests": len(chunks),
                     "cost_usd": sum(e["cost_usd"] for e in ests),
                     "mb": sum(e["mb"] for e in ests), "records": sum(e["records"] for e in ests)}
    remaining = max_cost - out["definitions"]["cost_usd"]
    if out["quotes"]["cost_usd"] > remaining:
        raise CostCapExceeded(f"quotes would cost ${out['quotes']['cost_usd']:.2f} "
                              f"(remaining cap ${remaining:.2f}); definitions saved, quotes not downloaded")
    frames = [_retry(c.timeseries.get_range, dataset=config.DATABENTO_DATASET, symbols=ch, **base).to_df()
              for ch in chunks]
    quotes = pd.concat(frames).reset_index()
    storage.write(quotes, "option_quotes", ts, tag=tag)
    out["quote_rows"] = len(quotes)
    return out


def _already_pulled(tag: str) -> bool:
    return any((config.DATA_DIR / "raw" / "option_quotes").glob(f"date=*/option_quotes_{tag}_*.parquet"))


def backfill(start: date, end: date, underlying: str = "SPX", per_day_cap: float = 0.5,
             total_cap: float = 7.0, max_dte: int = config.DATABENTO_MAX_DTE) -> dict:
    """Pull each trading day in [start, end]; stop before total estimated spend exceeds total_cap."""
    avail_end = pd.Timestamp(dataset_range()["end"])
    days = [d.date() for d in pd.bdate_range(start, end)]
    spent, done, skipped = 0.0, [], []
    for day in days:
        tag = f"{underlying}_{day:%Y%m%d}"
        if _already_pulled(tag):
            skipped.append((str(day), "already downloaded"))
            continue
        if session_window(day)[1] > avail_end:
            skipped.append((str(day), "not yet available"))
            continue
        if index_close(day, underlying) is None:
            skipped.append((str(day), "no index close (holiday/half day)"))
            continue
        try:
            r = pull_day(day, underlying, max_cost=min(per_day_cap, total_cap - spent), max_dte=max_dte)
        except CostCapExceeded as e:
            log.warning("%s stopped: %s", day, e)
            skipped.append((str(day), f"cost cap: {e}"))
            break
        except Exception as e:  # e.g. repeated server errors: skip the day, rerun later picks it up
            log.warning("%s failed, skipping: %s", day, e)
            skipped.append((str(day), f"error: {e}"))
            continue
        cost = r["definitions"]["cost_usd"] + r["quotes"]["cost_usd"]
        spent += cost
        done.append((str(day), r["contracts"], r["quote_rows"], round(cost, 4)))
        log.info("%s done: %d contracts, %d quote rows, $%.4f (running total $%.2f)",
                 day, r["contracts"], r["quote_rows"], cost, spent)
    return {"spent_usd": spent, "done": done, "skipped": skipped}


def dataset_range(c=None) -> dict:
    c = c or client()
    return c.metadata.get_dataset_range(config.DATABENTO_DATASET)
