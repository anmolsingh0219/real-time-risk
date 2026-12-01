"""SPX / NDX option chains + index quotes from Tradier (token required).

The free developer sandbox gives 15-minute-delayed data, with ORATS Greeks and IVs.
Datasets written:
  option_chains  - every contract within OPTION_MAX_DTE days: bid/ask/size, OI, volume, Greeks, bid/mid/ask IV
  index_quotes   - SPX, NDX, XSP, SPY, QQQ, VIX quotes at snapshot time
"""
from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .. import config, storage
from ..http import Client

log = logging.getLogger(__name__)


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def client() -> Client | None:
    config.load_env()
    token = os.environ.get("TRADIER_TOKEN", "").strip()
    if not token:
        return None
    env = os.environ.get("TRADIER_ENV", "sandbox").strip() or "sandbox"
    return Client(config.TRADIER_BASE[env], headers={"Authorization": f"Bearer {token}"},
                  min_interval=config.TRADIER_MIN_INTERVAL)


def quotes(c: Client, symbols: list[str]) -> pd.DataFrame:
    d = c.get("markets/quotes", symbols=",".join(symbols))
    df = pd.DataFrame(_as_list((d.get("quotes") or {}).get("quote")))
    keep = [k for k in ("symbol", "description", "type", "last", "bid", "ask", "bidsize", "asksize",
                        "open", "high", "low", "prevclose", "change", "volume", "trade_date",
                        "bid_date", "ask_date") if k in df.columns]
    return df[keep]


def expirations(c: Client, symbol: str, max_dte: int) -> list[str]:
    d = c.get("markets/options/expirations", symbol=symbol, includeAllRoots="true")
    dates = _as_list((d.get("expirations") or {}).get("date"))
    horizon = date.today() + timedelta(days=max_dte)
    return [x for x in dates if date.fromisoformat(x) <= horizon]


def chain(c: Client, symbol: str, expiration: str) -> pd.DataFrame:
    d = c.get("markets/options/chains", symbol=symbol, expiration=expiration, greeks="true")
    opts = _as_list((d.get("options") or {}).get("option"))
    rows = []
    for o in opts:
        g = o.get("greeks") or {}
        rows.append({
            "underlying": o.get("underlying") or symbol,
            "root_symbol": o.get("root_symbol"),
            "symbol": o.get("symbol"),
            "option_type": o.get("option_type"),
            "expiration_date": o.get("expiration_date"),
            "expiration_type": o.get("expiration_type"),
            "strike": o.get("strike"),
            "bid": o.get("bid"), "ask": o.get("ask"),
            "bidsize": o.get("bidsize"), "asksize": o.get("asksize"),
            "last": o.get("last"), "volume": o.get("volume"), "open_interest": o.get("open_interest"),
            "bid_date": o.get("bid_date"), "ask_date": o.get("ask_date"), "trade_date": o.get("trade_date"),
            "delta": g.get("delta"), "gamma": g.get("gamma"), "theta": g.get("theta"),
            "vega": g.get("vega"), "rho": g.get("rho"),
            "bid_iv": g.get("bid_iv"), "mid_iv": g.get("mid_iv"), "ask_iv": g.get("ask_iv"),
            "smv_vol": g.get("smv_vol"), "greeks_updated_at": g.get("updated_at"),
        })
    df = pd.DataFrame(rows)
    for col in ("bid_date", "ask_date", "trade_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], unit="ms", utc=True, errors="coerce")
    return df


def snapshot() -> dict:
    c = client()
    if c is None:
        log.warning("TRADIER_TOKEN not set: skipping options (see .env.example)")
        return {"option_chains": 0, "index_quotes": 0}
    ts = datetime.now(timezone.utc)
    q = pd.DataFrame()
    try:
        q = quotes(c, config.QUOTE_SYMBOLS)
        q.insert(0, "snapshot_ts", ts)
        storage.write(q, "index_quotes", ts)
    except Exception as e:
        log.warning("tradier quotes failed: %s", e)
    frames = []
    for u in config.OPTION_UNDERLYINGS:
        try:
            exps = expirations(c, u, config.OPTION_MAX_DTE)
        except Exception as e:
            log.warning("tradier expirations %s failed: %s", u, e)
            continue
        for exp in exps:
            try:
                frames.append(chain(c, u, exp))
            except Exception as e:
                log.warning("tradier chain %s %s failed: %s", u, exp, e)
    frames = [f for f in frames if not f.empty]
    chains = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not chains.empty:
        chains.insert(0, "snapshot_ts", ts)
    storage.write(chains, "option_chains", ts)
    return {"option_chains": len(chains), "index_quotes": len(q)}
