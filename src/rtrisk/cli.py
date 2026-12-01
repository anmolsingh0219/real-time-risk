"""Command line: rtrisk snapshot | loop | backfill-kalshi | status"""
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

    args = p.parse_args()
    _setup_logging()
    if args.cmd == "snapshot":
        run_snapshot(options=not args.no_options, books=not args.no_books)
    elif args.cmd == "loop":
        cmd_loop(args)
    elif args.cmd == "backfill-kalshi":
        kalshi.backfill(days=args.days, close_hour_et=None if args.all_hours else 16,
                        min_volume=args.min_volume, with_candles=not args.no_candles)
    elif args.cmd == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
