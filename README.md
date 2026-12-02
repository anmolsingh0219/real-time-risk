# Prediction Markets as Digital Options

A class project for NYU FRE-GY 7801 (Real-time Risk Management of a Trading Book).

A Kalshi contract that pays $1 if the S&P 500 closes above *K* at 4pm is a **cash-or-nothing digital call** on SPX, and a range contract is a **digital call spread**. This repo:

1. Collects Kalshi index binaries and SPX/NDX option chains side by side.
2. Prices the binaries off the options volatility surface (digital = −∂C/∂K).
3. Hedges and risk-manages a binary market-making book in real time (Greeks, VaR/ES, stress tests).

## Status
- [x] Data collection: Kalshi (snapshots, order books, settled history + 1-min candles)
- [x] Historical SPXW 1-min quotes from Databento OPRA: 228 trading days (Jan 2 – Nov 30, 2026) matched to Kalshi (~$22 of usage)
- [x] Robustness: out-of-sample months, day-bootstrap inference, latency, fills vs trade prints, parameter grid, VaR backtests
- [x] Vol-surface fit (SVI, every minute) and option-implied digital/range prices for every Kalshi 4pm S&P contract
- [x] Agreement and calibration vs Kalshi quotes and settlements; fee-aware edge preview
- [x] Case study: Kalshi FOMC markets vs fed funds futures (2026 meetings)
- [ ] Passive market making (Avellaneda–Stoikov), future work
- [x] Hedged binary book: Greeks, minute-by-minute P&L explain, VaR/ES (HS, FHS, MC, delta-normal) with Kupiec backtest, stress tests, pin risk
- [x] Real-time risk dashboard: replay any day minute by minute with live risk recomputation, plus a live Kalshi ladder

## Pricing method (`rtrisk price`)

For every minute of every trading day and each SPXW expiry that settles on a Kalshi 4pm close:

1. **Forward and discount**: the rate *r* comes from regressing C − P on K for the longest expiry (C − P = D(F − K)). The forward is then F = median of K + (C − P)/D over the 7 strikes nearest the money.
2. **Smile points**: take out-of-the-money mids (puts below F, calls above) and invert Black-76 to the total stdev s = σ√T, so no day-count convention enters. Each point carries a bid/ask error bar in variance units.
3. **SVI**: w(k) = a + b(ρ(k − m) + √((k − m)² + σ²)), fitted in ATM-normalised coordinates with robust weighted least squares, warm-started from the previous minute.
4. **Digitals with skew**: P(S_T ≥ K) = N(d₂) − φ(d₂)·w′(k)/(2√w). A range contract is Dig(lo) − Dig(hi). A model-free call spread (C(K−5) − C(K+5))/10 is computed alongside as a check.
5. **Kalshi side**: the YES bid/ask at the same minute (an as-of join on 1-min candles), plus the settlement outcome.

`rtrisk price-report` writes `data/derived/report/pricing_summary.md` and its figures. The summary covers fit quality, agreement by moneyness and time to close, Brier/log-loss vs outcomes, and a taker-fee-aware edge preview.

## Results: pricing (228 trading days, Jan 2 – Nov 30, 2026)

Data: 5.76M contract-minutes on 11,961 Kalshi contracts, priced off 140k one-minute SVI smiles.

- **SVI:** 0DTE median error is 1.4% of ATM vol within ±3 stdevs, about one bid/ask half-spread.
- **Agreement:** the option-implied price sits inside Kalshi's bid/ask 74% of the time.
  - That's 80% in the development months and 71% out of sample.
  - Mean absolute gap 1.0¢ against a 3.1¢ Kalshi spread; bias −0.05¢.
- **Tail premium:** beyond 2 ATM stdevs, Kalshi is richer than options by **+1.04¢, 95% CI [0.92, 1.17]** (bootstrapped by day).
  - Out of sample it is +0.98¢ [0.84, 1.11]: a favorite–longshot bias.
- **Calibration vs settlement:** no significant difference (Brier 0.0983 vs 0.0983, day-clustered p = 0.26). Kalshi and the options are equally good forecasters.

## The hedged binary book (`rtrisk book`)

The book trades the fee-aware signal minute by minute, on same-day contracts only, so it is flat every evening:
- 100-contract clips, at most 1,000 contracts per market, and a 5-minute cooldown per market.
- Exact Kalshi fee rounding.

Every position is valued off the minute's SVI smile. Greeks come from bump-and-reprice, with a forward bump of 0.1 stdev, ±0.5 vol pt, and 1 minute.

The same Kalshi trades are run under four hedging choices:
- **unhedged**
- **delta-hedged** with MES futures, rebalanced every minute (half-tick cost)
- **static call-spread replication** in SPXW: C(K−5) − C(K+5) ≈ 1,000 × Up(K), crossing the option spreads
- **call spreads + MES** together

Risk is measured every 15 minutes on the frozen book:
- **VaR99 / ES97.5 at a 15-minute horizon:** full revaluation of every digital, under historical (HS), implied-vol-filtered historical (FHS), Monte Carlo and delta-normal scenarios. HS and FHS use earlier days only. Each VaR is backtested against the next 15 minutes' P&L with Kupiec's test.
- **To-close ES** under the options-implied distribution.
- **Stress grids:** index move × ATM-vol shock.
- **Expiry payoff profiles**, which show the pin risk.

### Book results (228 days, 19,869 trades, 1.99M contracts)

| Hedge | mean $/day [95% CI] | Sharpe (ann.) | worst day | 15-min VaR99 (HS) |
|---|---|---|---|---|
| Unhedged | $113 [9, 214] | 2.3 | −$3,189 | $472 |
| Delta-hedged (MES) | **$95 [45, 145]** | **3.9** | −$1,457 | $401 |
| Call-spread hedged | $21 [−7, 50] | 1.5 | −$847 | $25 |

- **The trade is short volatility.** Fading the longshot bias means selling out-of-the-money digitals and buying in-the-money ones.
  - Attribution: entry edge +$34k, theta +$80k, gamma −$89k, vega −$12k, unexplained (skew/shape) +$19k.
  - It reconciles to realized P&L to the cent, and the Greeks explain 95.7% of 1-minute P&L.
- **Delta hedging with micro futures keeps most of the edge** and halves daily P&L volatility.
- **Static SPX call-spread replication removes ~95% of VaR but most of the edge too.** Crossing option spreads cost $23k against a $34k edge.

### Robustness (`rtrisk robustness`)

Everything was developed on Oct–Nov. Jan–Sep was then added and run with every rule frozen. Confidence intervals bootstrap whole days.

- **Out of sample (188 days):** delta-hedged +$103/day [43, 163], p < 0.001, positive in 8 of 9 months.
- **Latency:** with the order arriving 0 / 1 / 2 / 5 minutes after the signal (IOC at the price seen), delta-hedged P&L is $95 / $67 / $60 / $24 per day.
  - Significant up to 2 minutes.
  - The edge comes partly from Kalshi quotes lagging the index.
- **Parameters:** profitable and significant for every threshold from 0.5¢ to 3¢ and for cooldowns of 1–15 minutes. Not a knife-edge.
- **Fills:** brackets, not a point estimate.
  - Only 33% of simulated orders had another taker print at our price within a minute. Capping fills at printed volume keeps 12% of contracts.
  - Displayed depth (live snapshots) shows at least 100 contracts on the side we'd take in 74% of quotes.
  - Capacity is the main open question.
- **VaR (5,359 snapshots):**
  - Delta-normal breaches 7% (unhedged) and 17% (delta-hedged) against 1% expected.
  - Full revaluation brings that to 1.5% and 1.1%. HS and FHS pass Kupiec on the delta-hedged book.
  - Breaches clustered in the morning. Seasonally adjusted FHS flattens that pattern.
  - The remaining excess comes from risk the scenarios don't shock (skew and smile shape: the "unexplained" P&L).

`rtrisk book-report` writes `data/derived/report/book_summary.md` and its figures: digital Greeks near expiry, the day's risk dashboard, cumulative P&L, attribution waterfall, VaR backtest, stress grids and pin risk.

## Case study: Kalshi FOMC markets vs fed funds futures (`rtrisk fed-data`, `rtrisk fed-report`)

The same "prediction market vs derivatives" question, applied to the eight 2026 FOMC meetings (Kalshi `KXFEDDECISION`).

- **Kalshi side:** the probability-weighted expected move.
- **Futures side:** CME-FedWatch arithmetic on 30-day fed funds futures (ZQ, Databento GLBX.MDP3, 1-minute bars, ~$2). Every 2026 meeting sits next to a month with no meeting, whose contract pins the pre- or post-meeting rate.

Findings:
- **Levels agree:** within ~1bp in the final week (correlation 0.99). Kalshi runs slightly more dovish.
- **Accuracy:** a day before, both were within ~2bp of the decision on average. Both priced the Sep 16 +25bp hike at ~88%.
- **Price discovery happens in futures.**
  - 5-minute futures changes lead Kalshi; the reverse does not hold.
  - After 8:30 ET data releases, futures finish 91% of their move in 1 minute, against 35% for Kalshi, which needs ~10–20 minutes.
  - This is the same lag behind the S&P edge.
- **Event risk:** ZQ hedges ~40% of a Kalshi Fed position's daily risk before the meeting (R² 0.63). Through the announcement it can't: the binary jumps to 0/1, so the hedged book still swings −$3.1k / +$0.6k / −$5.7k (hold / +25 / +50bp) on 10,000 contracts.

## Dashboard (`rtrisk dashboard`)

A Streamlit app at http://localhost:8501 with two modes.

- **Replay a day:** pick a day and a hedge, then press Play, or drag the time slider.
  - Every tick recomputes the book's risk in ~80 ms, using only what was known at that minute:
    - P&L
    - Greeks
    - VaR99 by full revaluation (filtered HS, HS, delta-normal)
    - ES to the close
    - a stress grid
    - the payoff at the close
    - limit usage (✅ / ⚠️ / ⛔)
  - It also shows the Kalshi ladder and range market against the options-implied curve, with our positions marked, plus P&L under all four hedges, the Greeks path, VaR against the realized next-15-minute P&L, positions and the blotter.
- **Live Kalshi:** the current 4pm S&P event from Kalshi's public API, refreshed every 30 s.
  - Shows the ladder and the range market.
  - Shows the forward, 1-sd move and annualized vol implied by Kalshi's own prices (a lognormal fitted to the mids).
  - Live SPX option quotes are not available here (Databento is T+1), so the options overlay is only in replay.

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
uv run rtrisk backfill-kalshi-hist --start 2026-01-02 --end 2026-10-01   # Kalshi's historical archive (before its cutoff)
uv run rtrisk status                # files / MB per dataset per day

# Databento (needs DATABENTO_API_KEY in .env). Free cost estimate first, downloads capped:
uv run rtrisk databento-test --day 2026-11-25 --estimate-only
uv run rtrisk databento-backfill --start 2026-10-02 --end 2026-11-30 --total-cap 7
uv run rtrisk databento-backfill --start 2026-01-02 --end 2026-09-30 --total-cap 22 --max-dte 3   # out-of-sample months
```

```bash
uv run rtrisk price --every 1 --workers 6   # SVI fits + Kalshi comparison for every day with option data
uv run rtrisk price-report                  # summary tables + figures
uv run rtrisk book                          # simulate the book, hedges, Greeks, VaR snapshots (all days)
uv run rtrisk book-report                   # book tables + figures
uv run rtrisk robustness                    # out-of-sample, bootstrap, latency, fills, sensitivity, VaR tests
uv run rtrisk fed-data && uv run rtrisk fed-report   # Fed case study (~$2 of Databento)
uv run rtrisk dashboard                     # real-time risk dashboard (replay + live Kalshi)
uv run pytest                               # pricing + valuation tests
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
  book/valuation.py      digitals, call spreads, bump-and-reprice Greeks, scenario revaluation
  book/simulate.py       the trading rule, positions, MES and call-spread hedges, P&L attribution
  book/var.py            scenario library, HS/FHS/MC/delta-normal VaR & ES, Kupiec backtest, stress, pin risk
  book/run.py, report.py parallel batch; tables + figures
  dashboard/engine.py    risk at a tick (replay) + live Kalshi ladder and implied fit
  research/robustness.py out-of-sample split, day-bootstrap CIs, latency & parameter grids, VaR backtests
  research/fills.py      simulated fills vs Kalshi trade prints
  fed/data.py            Kalshi FOMC markets + fed funds futures (ZQ) collection
  fed/analysis.py        FedWatch arithmetic, agreement, lead-lag, release reaction, event-risk hedge
  dashboard/app.py       Streamlit UI
  cli.py                 rtrisk command
tests/test_pricing.py    IV round trip, digital = -dC/dK, SVI normalisation, fit recovery
tests/test_book.py       Greeks vs closed form, range = Up(lo) - Up(hi), call-spread replication, expiry
```
