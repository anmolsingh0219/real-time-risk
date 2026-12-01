# Prediction Markets as Digital Options

A class project for NYU FRE-GY 7801 (Real-time Risk Management of a Trading Book).

A Kalshi contract that pays $1 if the S&P 500 closes above *K* at 4pm is a **cash-or-nothing digital call** on SPX, and a range contract is a **digital call spread**. This repo:

1. Collects Kalshi index binaries and SPX/NDX option chains side by side.
2. Prices the binaries off the options volatility surface (digital = −∂C/∂K).
3. Hedges and risk-manages a binary market-making book in real time (Greeks, VaR/ES, stress tests).

## Status
- [x] Data collection: Kalshi (snapshots, order books, settled history + 1-min candles)
- [x] Historical SPXW 1-min quotes from Databento OPRA: 39 trading days (Oct 2 – Nov 25, 2026) matched to Kalshi
- [x] Vol-surface fit (SVI, every minute) and option-implied digital/range prices for every Kalshi 4pm S&P contract
- [x] Agreement and calibration vs Kalshi quotes and settlements; fee-aware edge preview
- [ ] Full mispricing / market-making study (maker vs taker, sizing)
- [ ] Hedged binary book: Greeks, P&L explain, VaR/ES, stress tests
- [ ] Live dashboard

## Pricing method (`rtrisk price`)

For every minute of every trading day and each SPXW expiry that settles on a Kalshi 4pm close:

1. **Forward and discount**: the rate *r* comes from regressing C − P on K for the longest expiry (C − P = D(F − K)). The forward is then F = median of K + (C − P)/D over the 7 strikes nearest the money.
2. **Smile points**: take out-of-the-money mids (puts below F, calls above) and invert Black-76 to the total stdev s = σ√T, so no day-count convention enters. Each point carries a bid/ask error bar in variance units.
3. **SVI**: w(k) = a + b(ρ(k − m) + √((k − m)² + σ²)), fitted in ATM-normalised coordinates with robust weighted least squares, warm-started from the previous minute.
4. **Digitals with skew**: P(S_T ≥ K) = N(d₂) − φ(d₂)·w′(k)/(2√w). A range contract is Dig(lo) − Dig(hi). A model-free call spread (C(K−5) − C(K+5))/10 is computed alongside as a check.
5. **Kalshi side**: the YES bid/ask at the same minute (an as-of join on 1-min candles), plus the settlement outcome.

`rtrisk price-report` writes `data/derived/report/pricing_summary.md` and its figures. The summary covers fit quality, agreement by moneyness and time to close, Brier/log-loss vs outcomes, and a taker-fee-aware edge preview.

## First results (39 trading days, Oct 2 – Nov 25, 2026)

- **SVI fits:** 25,913 smiles, one per minute per expiry.
  - 0DTE: median error 1.1% of ATM vol within ±3 ATM stdevs (about one bid/ask half-spread); 97% pass QC.
  - 1DTE+: 1.8% of ATM vol. Five-parameter SVI cannot follow the 1DTE smile's wiggles inside its very tight spreads.
- **Agreement with Kalshi:** over 453k contract-minutes (two-sided, spread ≤ 5¢), the option-implied price sits inside Kalshi's bid/ask **82%** of the time.
  - Mean absolute gap 0.8¢ against a 3.3¢ average Kalshi spread; mean bias 0.03¢.
  - The model-free call spread agrees with SVI to 0.5¢.
- **Where they disagree:**
  - **Tails:** beyond 2 ATM stdevs, Kalshi is 1.5–2¢ rich on both wings.
  - **Last hour:** in the final hour, the option price is outside Kalshi's quote 35–37% of the time.
- **Calibration vs settlement:** the two sources are indistinguishable (Brier 0.1117 Kalshi vs 0.1119 SVI). When they disagree by ≥ 2¢, SVI scores slightly better (log loss 0.375 vs 0.381).
- **Fee-aware edge (preview, not a backtest):** at half-hourly snapshots, crossing Kalshi's spread when SVI disagrees by more than taker fee + 1¢ earned +4.9¢ per contract (312 signals, 35 days, t ≈ 2.1 on daily P&L).
  - Most of it comes from selling longshot YES contracts priced ≤ 10¢.
  - Caveats: same-day contracts share one outcome, top-of-book size is unknown, and there is no latency or queue modelling.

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
cp .env.example .env         # then paste your Databento API key into .env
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

```bash
uv run rtrisk price --every 1 --workers 6   # SVI fits + Kalshi comparison for every day with option data
uv run rtrisk price-report                  # summary tables + figures
uv run pytest                               # pricing math tests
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
  collectors/databento_opra.py  cost-capped SPXW/NDXP definitions + 1-min quotes
  pricing/black.py       Black-76 in total-stdev form, vectorised implied vol
  pricing/svi.py         SVI smile, fit, butterfly check, skew-consistent digitals
  pricing/surface.py     chain loading, rate/forward from parity, per-minute SVI fits
  pricing/compare.py     Kalshi contract bounds, as-of quote join, option-implied prices
  pricing/run.py         parallel batch over days
  pricing/report.py      summary tables + figures
  cli.py                 rtrisk command
tests/test_pricing.py    IV round trip, digital = -dC/dK, SVI normalisation, fit recovery
```
