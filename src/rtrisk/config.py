"""Static configuration: paths, series, symbols, market hours."""
from __future__ import annotations

import os
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("RTRISK_DATA_DIR", ROOT / "data"))
ET = ZoneInfo("America/New_York")

# --- Kalshi -----------------------------------------------------------------
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
# S&P 500 / Nasdaq-100: range (B) and above/below (T) contracts, incl. hourly events
INDEX_SERIES = ["KXINX", "KXINXU", "KXNASDAQ100", "KXNASDAQ100U"]
# Fed decision markets (extended scope: compare with fed funds futures)
FED_SERIES = ["KXFED", "KXFEDDECISION"]
KALSHI_SERIES = INDEX_SERIES + FED_SERIES
KALSHI_MIN_INTERVAL = 0.12  # seconds between requests (~8 req/s, under public limits)

# Order books: only near-the-money index contracts closing soon (keeps snapshots fast)
BOOK_HORIZON_HOURS = 30
BOOK_MID_RANGE = (0.03, 0.97)
BOOK_MAX_MARKETS = 150

# --- Options (Tradier) ------------------------------------------------------
TRADIER_BASE = {
    "sandbox": "https://sandbox.tradier.com/v1",
    "live": "https://api.tradier.com/v1",
}
TRADIER_MIN_INTERVAL = 0.6  # ~100 req/min, under Tradier market-data limits
OPTION_UNDERLYINGS = ["SPX", "NDX"]  # roots incl. SPXW / NDXP PM-settled dailies
OPTION_MAX_DTE = 7  # calendar days; Kalshi index contracts are daily/weekly
QUOTE_SYMBOLS = ["SPX", "NDX", "XSP", "SPY", "QQQ", "VIX"]

# --- Options (Databento, OPRA) ----------------------------------------------
DATABENTO_DATASET = "OPRA.PILLAR"
# PM-settled dailies/weeklies: settle on the 4pm close, same as Kalshi's 4pm contracts
DATABENTO_PARENTS = {"SPX": "SPXW.OPT", "NDX": "NDXP.OPT"}
DATABENTO_QUOTE_SCHEMA = "cbbo-1m"   # consolidated best bid/offer, sampled every minute
DATABENTO_MAX_DTE = 7                # calendar days to expiry kept
DATABENTO_STRIKE_BAND = 0.06         # keep strikes within ±6% of the index close
DATABENTO_MAX_COST_USD = 1.00        # hard cap per download; raise explicitly with --max-cost

# --- Collection window (ET) -------------------------------------------------
MARKET_OPEN = time(9, 25)
MARKET_CLOSE = time(16, 20)


def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Non-empty env vars win; re-read on every
    snapshot so a token added to .env while `rtrisk loop` is running is picked up."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not os.environ.get(key):
            os.environ[key] = value
