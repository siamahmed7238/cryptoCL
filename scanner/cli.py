"""Command-line interface: `python -m scanner [options]`."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, alerts
from .config import ConfigError, load_config
from .data import ScannerError
from .engine import run_scan
from .report import append_github_summary, render_console, render_failure, render_markdown, write_reports

log = logging.getLogger("scanner")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scanner",
        description="Multi-timeframe crypto market scanner (breakouts, volume spikes, squeezes, RSI/MACD/EMA).",
    )
    p.add_argument("-c", "--config", help="YAML config file (default: ./config.yaml when it exists)")
    p.add_argument("--demo", action="store_true", help="use offline synthetic data (no exchange needed)")
    p.add_argument("--exchanges", help="exchange ids in priority order, e.g. okx,kucoin")
    p.add_argument("--quote", help="quote currency (default USDT)")
    p.add_argument("--timeframes", help="e.g. 15m,1h,4h")
    p.add_argument("--top", type=int, help="scan the N most liquid coins")
    p.add_argument("--min-volume", type=float, help="minimum 24h quote volume to be scanned")
    p.add_argument("--min-score", type=float, help="minimum score to be listed")
    p.add_argument("--max-results", type=int, help="maximum number of setups listed")
    p.add_argument("--direction", choices=["both", "bull", "bear"], help="which setups to list")
    p.add_argument("--symbols", help="scan only these pairs, e.g. BTC/USDT,ETH/USDT")
    p.add_argument("--watchlist", help="always scan these pairs, whatever their volume")
    p.add_argument("--output-dir", help="where latest.md / latest.csv / latest.json go")
    p.add_argument("--limit", type=int, default=15, help="rows to print in the terminal (default 15)")
    p.add_argument("--no-files", action="store_true", help="do not write report files")
    p.add_argument("--no-telegram", action="store_true", help="never send Telegram alerts")
    p.add_argument("--dry-run-alerts", action="store_true", help="print the Telegram message instead of sending it")
    p.add_argument("--telegram-test", action="store_true", help="send a test message and exit")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def build_overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    if args.demo:
        o["source"] = "demo"
    if args.exchanges:
        o["exchanges"] = args.exchanges
    if args.quote:
        o["quote"] = args.quote
    if args.timeframes:
        o["timeframes"] = args.timeframes
    if args.top is not None:
        o["top_n"] = args.top
    if args.min_volume is not None:
        o["min_quote_volume"] = args.min_volume
    if args.min_score is not None:
        o["min_score"] = args.min_score
    if args.max_results is not None:
        o["max_results"] = args.max_results
    if args.direction:
        o["directions"] = ["bull", "bear"] if args.direction == "both" else [args.direction]
    if args.symbols:
        o["only_symbols"] = args.symbols
    if args.watchlist:
        o["watchlist"] = args.watchlist
    if args.output_dir:
        o["output"] = {"dir": args.output_dir}
    return o


def resolve_config_path(arg: str | None) -> str | None:
    if arg:
        return arg  # explicit: load_config reports an error if it is missing
    default = Path("config.yaml")
    return str(default) if default.exists() else None


def configure_logging(args: argparse.Namespace) -> None:
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    # HTTP libraries log full request URLs at DEBUG, and Telegram's URL contains the bot token.
    # Keep them quiet even with -v so the token can never end up in a log.
    for name in ("urllib3", "requests"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args)

    if args.telegram_test:
        creds = alerts.credentials()
        if creds is None:
            print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID first.", file=sys.stderr)
            return 2
        ok = alerts.send_test(creds)
        print("Telegram test message sent." if ok else "Telegram test failed (see log above).")
        return 0 if ok else 1

    try:
        cfg = load_config(resolve_config_path(args.config), build_overrides(args))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    try:
        output = run_scan(cfg)
    except ScannerError as exc:
        print(f"Scan failed: {exc}", file=sys.stderr)
        append_github_summary(render_failure(str(exc)))  # the reason shows on the run's Summary page
        return 1

    print(render_console(output, limit=args.limit))

    if not args.no_files:
        markdown = render_markdown(output, cfg)
        paths = write_reports(output, cfg, markdown=markdown)
        log.info("reports written: %s", ", ".join(str(p) for p in paths.values()))
        if append_github_summary(markdown):
            log.info("report added to the GitHub job summary")

    if not args.no_telegram:
        alerts.notify(output, cfg, dry_run=args.dry_run_alerts)
    return 0
