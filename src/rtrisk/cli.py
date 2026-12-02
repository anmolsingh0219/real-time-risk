"""Command line: rtrisk snapshot | loop | backfill-kalshi | status | databento-* | price | price-report | book | book-report | dashboard"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

from . import config
from .collectors import kalshi, tradier

log = logging.getLogger("rtrisk")


def _setup_logging() -> None:
    (config.DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(config.DATA_DIR / "logs" / "collector.log")],
    )


def market_window_open(now: datetime | None = None) -> bool:
    now = (now or datetime.now(config.ET)).astimezone(config.ET)
    return now.weekday() < 5 and config.MARKET_OPEN <= now.time() <= config.MARKET_CLOSE


def run_snapshot(options: bool = True, books: bool = True) -> dict:
    t0 = time.monotonic()
    counts = kalshi.snapshot(with_books=books)
    if options:
        counts.update(tradier.snapshot())
    log.info("snapshot done in %.1fs: %s", time.monotonic() - t0, counts)
    return counts


def cmd_loop(args) -> None:
    log.info("loop started: every %ss during %s-%s ET, Kalshi-only every %ss off-hours (force=%s)",
             args.interval, config.MARKET_OPEN, config.MARKET_CLOSE, args.offhours_interval, args.force)
    last_off = float("-inf")
    while True:
        start = time.monotonic()
        sleep_for = 60.0  # off-hours: wake every minute so the open is caught promptly
        try:
            if args.force or market_window_open():
                run_snapshot(options=not args.no_options, books=not args.no_books)
                sleep_for = args.interval
            elif args.offhours_interval > 0 and start - last_off >= args.offhours_interval:
                last_off = start
                run_snapshot(options=False, books=not args.no_books)  # Kalshi trades overnight
        except Exception:
            log.exception("snapshot failed")
        time.sleep(max(5.0, sleep_for - (time.monotonic() - start)))


def cmd_status(_args) -> None:
    base = config.DATA_DIR / "raw"
    if not base.exists():
        print("no data yet")
        return
    for ds in sorted(p for p in base.iterdir() if p.is_dir()):
        for day in sorted(p for p in ds.iterdir() if p.is_dir()):
            files = list(day.glob("*.parquet"))
            mb = sum(f.stat().st_size for f in files) / 1e6
            print(f"{ds.name:16s} {day.name}  files={len(files):4d}  {mb:7.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser(prog="rtrisk", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="take one snapshot now")
    s.add_argument("--no-options", action="store_true")
    s.add_argument("--no-books", action="store_true")

    lp = sub.add_parser("loop", help="snapshot every --interval seconds during market hours")
    lp.add_argument("--interval", type=int, default=300)
    lp.add_argument("--offhours-interval", type=int, default=1800,
                    help="Kalshi-only snapshot interval outside market hours (0 = off)")
    lp.add_argument("--force", action="store_true", help="ignore market hours")
    lp.add_argument("--no-options", action="store_true")
    lp.add_argument("--no-books", action="store_true")

    b = sub.add_parser("backfill-kalshi", help="settled index contracts + 1-min candles")
    b.add_argument("--days", type=int, default=21)
    b.add_argument("--all-hours", action="store_true", help="keep hourly events, not just 4pm")
    b.add_argument("--min-volume", type=float, default=1)
    b.add_argument("--no-candles", action="store_true")

    sub.add_parser("status", help="files and size per dataset/day")

    dt = sub.add_parser("databento-test",
                        help="cost-capped 1-day pull of SPXW/NDXP quotes + backfill cost estimate")
    dt.add_argument("--day", required=True, help="YYYY-MM-DD trading day")
    dt.add_argument("--underlying", default="SPX", choices=sorted(config.DATABENTO_PARENTS))
    dt.add_argument("--max-cost", type=float, default=config.DATABENTO_MAX_COST_USD,
                    help="refuse to download if the estimate exceeds this (USD)")
    dt.add_argument("--estimate-only", action="store_true", help="free metadata calls only")
    dt.add_argument("--backfill-days", type=int, default=0,
                    help="also print the estimated cost of N trading days at this day's size")

    bf = sub.add_parser("databento-backfill", help="cost-capped multi-day pull of option quotes")
    bf.add_argument("--start", required=True)
    bf.add_argument("--end", required=True)
    bf.add_argument("--underlying", default="SPX", choices=sorted(config.DATABENTO_PARENTS))
    bf.add_argument("--per-day-cap", type=float, default=0.5)
    bf.add_argument("--total-cap", type=float, default=7.0, help="stop before spend exceeds this (USD)")
    bf.add_argument("--max-dte", type=int, default=config.DATABENTO_MAX_DTE, help="expiries up to this many days")

    bh = sub.add_parser("backfill-kalshi-hist", help="4pm S&P contracts from Kalshi's historical archive")
    bh.add_argument("--start", required=True)
    bh.add_argument("--end", required=True)
    bh.add_argument("--series", nargs="+", default=["KXINX", "KXINXU"])
    bh.add_argument("--no-candles", action="store_true")
    bh.add_argument("--no-settled", action="store_true")

    pr = sub.add_parser("price", help="fit SVI smiles and price Kalshi contracts off SPX options")
    pr.add_argument("--day", help="one YYYY-MM-DD day (default: every day with option quotes)")
    pr.add_argument("--every", type=int, default=1, help="minutes between fits")
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--skip-existing", action="store_true", help="only days without pricing outputs")

    rp = sub.add_parser("price-report", help="summary tables + figures from the price outputs")
    rp.add_argument("--day", default="2026-11-24", help="example day for the single-day figures")

    bk = sub.add_parser("book", help="simulate the hedged Kalshi binary book + VaR snapshots")
    bk.add_argument("--day", help="one YYYY-MM-DD day (default: every priced day)")
    bk.add_argument("--workers", type=int, default=6)
    bk.add_argument("--threshold", type=float, default=0.01, help="edge beyond fees to trade ($)")
    bk.add_argument("--clip", type=int, default=100)
    bk.add_argument("--max-pos", type=int, default=1000)

    br = sub.add_parser("book-report", help="tables + figures for the book")
    br.add_argument("--day", default="2026-11-24", help="example day for the single-day figures")

    rb = sub.add_parser("robustness", help="out-of-sample, bootstrap, latency, fills, sensitivity, VaR tests")
    rb.add_argument("--no-grids", action="store_true")
    rb.add_argument("--fills-days", type=int, default=40)
    rb.add_argument("--workers", type=int, default=6)

    fd = sub.add_parser("fed-data", help="Kalshi FOMC markets (1-min) + fed funds futures (Databento, capped)")
    fd.add_argument("--max-cost", type=float, default=2.5)
    sub.add_parser("fed-report", help="Kalshi vs fed funds futures: agreement, lead-lag, releases, hedging")

    ds = sub.add_parser("dashboard", help="real-time risk dashboard (Streamlit): replay a day or watch Kalshi live")
    ds.add_argument("--port", type=int, default=8501)

    args = p.parse_args()
    if args.cmd == "dashboard":  # hand over to Streamlit (no logging setup needed)
        import subprocess
        import sys
        from pathlib import Path
        app = Path(__file__).parent / "dashboard" / "app.py"
        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                                          "--server.port", str(args.port), "--browser.gatherUsageStats", "false"]))
    _setup_logging()
    if args.cmd == "snapshot":
        run_snapshot(options=not args.no_options, books=not args.no_books)
    elif args.cmd == "loop":
        cmd_loop(args)
    elif args.cmd == "backfill-kalshi":
        kalshi.backfill(days=args.days, close_hour_et=None if args.all_hours else 16,
                        min_volume=args.min_volume, with_candles=not args.no_candles)
    elif args.cmd == "backfill-kalshi-hist":
        print(kalshi.backfill_historical(args.start, args.end, series=args.series,
                                         settled=not args.no_settled, candles=not args.no_candles))
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "databento-test":
        cmd_databento_test(args)
    elif args.cmd == "price":
        from datetime import date
        from .pricing import run
        days = [date.fromisoformat(args.day)] if args.day else run.option_days()
        if args.skip_existing:
            done = config.DATA_DIR / "derived" / "kalshi_compare"
            days = [d for d in days if not (done / f"kalshi_compare_{d:%Y%m%d}.parquet").exists()]
            print(f"{len(days)} days to price")
        res = run.price_days(days, every=args.every, workers=args.workers)
        print(f"priced {len(res)} days: {sum(r[1] for r in res):,} fits, "
              f"{sum(r[2] for r in res):,} contract-minutes")
    elif args.cmd == "price-report":
        from datetime import date
        from .pricing import report
        report.main(example_day=date.fromisoformat(args.day))
    elif args.cmd == "book":
        from datetime import date
        from .book import run as book_run, simulate
        cfg = simulate.Config(threshold=args.threshold, clip=args.clip, max_pos=args.max_pos)
        days = [date.fromisoformat(args.day)] if args.day else None
        d = book_run.run_book(days, workers=args.workers, cfg=cfg)
        cols = ["pnl_unhedged", "pnl_delta", "pnl_cs", "pnl_cs_delta"]
        print(f"{len(d)} days, {int(d['trades'].sum()):,} trades")
        print(d[cols].describe().round(1).to_string())
    elif args.cmd == "book-report":
        from datetime import date
        from .book import report as book_report
        book_report.main(example_day=date.fromisoformat(args.day))
    elif args.cmd == "robustness":
        from .research import robustness
        robustness.main(run_grids=not args.no_grids, fills_days=args.fills_days, workers=args.workers)
    elif args.cmd == "fed-data":
        from .fed import data as fed_data
        z = fed_data.fetch_zq(max_cost=args.max_cost)
        k = fed_data.fetch_kalshi()
        print(f"ZQ bars: {len(z):,}; Kalshi candles: {len(k):,}")
    elif args.cmd == "fed-report":
        from .fed import analysis as fed_analysis
        fed_analysis.main()
    elif args.cmd == "databento-backfill":
        from datetime import date
        from .collectors import databento_opra as dbo
        r = dbo.backfill(date.fromisoformat(args.start), date.fromisoformat(args.end), args.underlying,
                         per_day_cap=args.per_day_cap, total_cap=args.total_cap, max_dte=args.max_dte)
        print(f"downloaded {len(r['done'])} days, est. spend ${r['spent_usd']:.2f}")
        for d, why in r["skipped"]:
            print(f"  skipped {d}: {why}")


def cmd_databento_test(args) -> None:
    from datetime import date
    from .collectors import databento_opra as dbo

    rng = dbo.dataset_range()
    print(f"OPRA.PILLAR available: {rng.get('start')} -> {rng.get('end')}")
    day = date.fromisoformat(args.day)
    try:
        r = dbo.pull_day(day, args.underlying, max_cost=args.max_cost, estimate_only=args.estimate_only)
    except dbo.CostCapExceeded as e:
        print(f"STOPPED (cost cap): {e}")
        return
    print(f"{r['underlying']} {r['day']}  close={r['spot']:.2f}")
    for k in ("definitions", "quotes"):
        if k in r:
            e = r[k]
            print(f"  {k:12s} {e['records']:>12,} records {e['mb']:9.1f} MB   est. ${e['cost_usd']:.4f}")
    if "contracts" in r:
        print(f"  contracts kept: {r['contracts']:,} across expiries {r['expiries']}")
        print(f"  quote rows downloaded: {r['quote_rows']:,}")
        day_cost = r["definitions"]["cost_usd"] + r["quotes"]["cost_usd"]
        print(f"  total est. cost for this day: ${day_cost:.4f}")
        if args.backfill_days:
            print(f"  -> {args.backfill_days} trading days at this size: ~${day_cost * args.backfill_days:.2f}")


if __name__ == "__main__":
    main()
