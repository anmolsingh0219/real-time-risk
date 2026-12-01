# Prediction Markets as Digital Options

A class project for NYU FRE-GY 7801 (Real-time Risk Management of a Trading Book).

A Kalshi contract that pays $1 if the S&P 500 closes above *K* at 4pm is a **cash-or-nothing digital call** on SPX, and a range contract is a **digital call spread**. This repo:

1. Collects Kalshi index binaries and SPX/NDX option chains side by side.
2. Prices the binaries off the options volatility surface (digital = −∂C/∂K).
3. Hedges and risk-manages a binary market-making book in real time (Greeks, VaR/ES, stress tests).

## Status
- [x] Data collection: Kalshi (snapshots, order books, settled history + 1-min candles)
- [x] Historical SPXW 1-min quotes from Databento OPRA: 39 trading days (Oct 2 – Nov 25, 2026) matched to Kalshi
- [ ] Vol-surface fit (SVI) and option-implied digital/range prices
- [ ] Mispricing analysis vs Kalshi quotes (net of fees)
- [ ] Hedged binary book: Greeks, P&L explain, VaR/ES, stress tests
- [ ] Live dashboard

## Data sources

| Source | What | Key | Delay |
|---|---|---|---|
| Kalshi public API | `KXINX`/`KXINXU` (S&P 500), `KXNASDAQ100`/`KXNASDAQ100U`, `KXFED`/`KXFEDDECISION`: quotes, books, settled results, candles | none | real-time |
| Databento (OPRA.PILLAR) | SPXW (and NDXP) definitions + 1-min consolidated BBO, near-the-money, ≤7 DTE. Every request is cost-checked and capped | API key (`DATABENTO_API_KEY`), usage-billed (~$0.14 per day) | historical, T+1 |
| Tradier API (optional) | SPX/NDX chains with ORATS Greeks; index quotes | brokerage account (US citizens/PRs) | 15 min (sandbox) |

Collected data is written to `data/`, which is **git-ignored**. Raw market data is not redistributed through this repo.

## Setup

```bash
uv sync                      # Python env + deps
cp .env.example .env         # then paste your Tradier sandbox token into .env
```

## Commands

```bash
uv run rtrisk snapshot              # one snapshot now (Kalshi + options)
uv run rtrisk loop                  # every 5 min, weekdays 09:25–16:20 ET; Kalshi-only every 30 min otherwise
uv run rtrisk loop --interval 120   # faster
uv run rtrisk backfill-kalshi --days 21   # settled 4pm contracts + 1-min candles
uv run rtrisk status                # files / MB per dataset per day

# Databento (needs DATABENTO_API_KEY in .env). Free cost estimate first, downloads capped:
uv run rtrisk databento-test --day 2026-11-25 --estimate-only
uv run rtrisk databento-backfill --start 2026-10-02 --end 2026-11-30 --total-cap 7
```

Without a Tradier token, the options part is skipped with a warning and Kalshi still collects.

## Datasets (`data/raw/<dataset>/date=<ET date>/*.parquet`)

| Dataset | Grain | Main columns |
|---|---|---|
| `kalshi_markets` | contract × snapshot | `ticker`, `event_ticker`, `strike_type` (greater/less/between), `floor_strike`, `cap_strike`, `close_time`, `yes_bid/ask` (+ sizes), `last_price`, `volume`, `open_interest` |
| `kalshi_books` | price level × snapshot | `ticker`, `side` (yes/no bids), `price`, `size`. YES ask = 1 − best NO bid |
| `kalshi_settled` | settled contract | as `kalshi_markets` + `result`, `expiration_value` (settlement index level) |
| `kalshi_candles` | contract × minute | `end_ts`, `yes_bid_*`/`yes_ask_*` OHLC, `price_*`, `volume`, `open_interest` |
| `option_defs` | contract (Databento) | `instrument_id`, `raw_symbol` (OSI), `instrument_class` (C/P), `strike_price`, `expiration` (00:00 UTC on expiry date) |
| `option_quotes` | contract × minute (Databento) | `ts_recv`, `instrument_id`, `bid_px_00`, `ask_px_00`, `bid_sz_00`, `ask_sz_00` |
| `option_chains` | option × snapshot (Tradier) | `root_symbol`, `option_type`, `strike`, `expiration_date`, `bid/ask` (+ sizes), `open_interest`, `delta…rho`, `bid_iv/mid_iv/ask_iv`, `smv_vol` |
| `index_quotes` | symbol × snapshot | `symbol` (SPX, NDX, XSP, SPY, QQQ, VIX), `last`, `bid`, `ask` |

All timestamps are UTC. Kalshi prices are in dollars per $1 contract.

## Layout

```
src/rtrisk/
  config.py              series, symbols, limits, market hours
  http.py                throttled client with retries
  storage.py             parquet read/write
  collectors/kalshi.py   snapshots, order books, settled backfill, candles
  collectors/tradier.py  option chains + index quotes
  cli.py                 rtrisk command
```
