"""Report writers: console table, Markdown, CSV, JSON and the GitHub job summary."""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import fmt
from .engine import Result, ScanOutput
from .indicators import timeframe_seconds

DISCLAIMER = (
    "Educational tool, not financial advice. Signals are built from past price and volume patterns "
    "and can be wrong. Reference stops and targets are ATR-based illustrations, not recommendations. "
    "Do your own research and never risk money you cannot afford to lose."
)

DIRECTION_LABEL = {"bull": "🟢 BULL", "bear": "🔴 BEAR"}
TREND_LABEL = {"up": "uptrend", "down": "downtrend", "mixed": "mixed"}

CSV_FIELDS = [
    "rank", "symbol", "direction", "rating", "score", "price", "change_24h_pct",
    "quote_volume_24h", "aligned_timeframes", "stop", "targets", "risk_pct", "signals",
    "generated_at",
]


# ----------------------------------------------------------------------------- helpers


def local_time(iso_utc: str, tz_name: str) -> str:
    """'2026-12-08T07:30:00+00:00' -> '2026-12-08 13:30 (Asia/Dhaka)'."""
    try:
        stamp = datetime.fromisoformat(iso_utc)
    except ValueError:
        return iso_utc
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    label = tz_name
    try:
        zone = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone, label = timezone.utc, "UTC"
    return f"{stamp.astimezone(zone):%Y-%m-%d %H:%M} ({label})"


def is_demo(output: ScanOutput) -> bool:
    """True when the data is synthetic (demo mode) rather than read from a real exchange."""
    return "demo" in output.source.lower()


def source_label(output: ScanOutput) -> str:
    """'okx (live exchange data)', or the demo name: makes it obvious whether prices are real."""
    return output.source if is_demo(output) else f"{output.source} (live exchange data)"


def signal_summary(result: Result, limit: int = 4) -> str:
    """'breakout (1h/4h), volume_spike (4h)': distinct signals in the result's direction."""
    seen: dict[str, list[str]] = {}
    for sig in result.signals:  # already sorted by weight, heaviest first
        if sig["direction"] == result.direction:
            seen.setdefault(sig["name"], []).append(sig["tf"])
    items = [f"{name} ({'/'.join(sorted(tfs, key=timeframe_seconds))})" for name, tfs in seen.items()]
    text = ", ".join(items[:limit])
    return text + (f" +{len(items) - limit}" if len(items) > limit else "")


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _mover(entry: dict) -> str:
    return f"{entry['symbol'].split('/')[0]} {fmt.pct(entry['change_24h'])}"


# ----------------------------------------------------------------------------- markdown


def _detail_block(rank: int, r: Result, output: ScanOutput, cfg: dict) -> list[str]:
    out = [f"### {rank}. {r.symbol} · {DIRECTION_LABEL[r.direction]} · score {r.score:.1f} ({r.rating})", ""]
    out.append(
        f"- **Price:** {fmt.price(r.price)} ({fmt.pct(r.change_24h)} 24h) · "
        f"**24h volume:** {fmt.usd(r.quote_volume)} {output.quote}"
    )
    for tf, a in r.timeframes.items():
        out.append(
            f"- **{tf}:** RSI {fmt.num(a.rsi, 0)} · ADX {fmt.num(a.adx, 0)} · "
            f"{TREND_LABEL.get(a.trend, a.trend)} · volume x{fmt.num(a.vol_ratio, 1)} · "
            f"ATR {fmt.num(a.atr_pct, 2)}%"
        )
    out.append("- **Signals:**")
    for sig in r.signals:
        if sig["direction"] == r.direction:
            out.append(f"  - `{sig['tf']}` **{sig['name']}**: {sig['detail']}")
    against = [s for s in r.signals if s["direction"] != r.direction]
    if against:
        out.append("- **Against:** " + "; ".join(f"{s['tf']} {s['name']}" for s in against))
    note = f"bull {r.bull:.1f} vs bear {r.bear:.1f} · timeframes agreeing {r.aligned}/{r.tf_count}"
    if r.bonus:
        note += f" · confluence +{r.bonus:.1f}"
    if r.factor != 1.0:
        note += f" · counter-trend x{r.factor:g}"
    out.append(f"- **Score:** {note}")
    if r.stop:
        targets = ", ".join(fmt.price(t) for t in r.targets)
        out.append(
            f"- **Reference levels** (ATR x{cfg['risk']['atr_stop_mult']:g}): stop {fmt.price(r.stop)} "
            f"({fmt.num(r.risk_pct, 1)}% away)" + (f" · targets {targets}" if targets else "")
        )
    out.append("")
    return out


def render_markdown(output: ScanOutput, cfg: dict) -> str:
    tz = cfg["output"]["display_timezone"]
    ov = output.overview
    lines: list[str] = []
    add = lines.append

    add(f"# Crypto Scanner · {local_time(output.generated_at, tz)}")
    add("")
    if is_demo(output):
        add("> ⚠️ **Demo mode**: synthetic data, not real market prices.")
        add("")
    source = f"**Source:** {source_label(output)}"
    if ov.get("data_as_of") and not is_demo(output):
        source += f" · **Data as of:** {local_time(ov['data_as_of'], tz)} (newest closed {output.primary_timeframe} candle)"
    add(
        f"{source} · **Timeframes:** {', '.join(output.timeframes)} · "
        f"**Coins scanned:** {output.scanned}/{output.universe_size} · **Run time:** {output.duration_s:.0f}s"
    )
    if output.failed:
        add("")
        add(f"_{output.failed} coin(s) skipped: no usable candle data (none returned, too short, or too old)._")
    if output.pegged:
        add("")
        add(f"_{output.pegged} coin(s) left out: the price stayed flat (stablecoin or pegged token)._")
    add("")

    add("## Market overview")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    breadth = ov.get("breadth_above_ema50_pct")
    if breadth is not None:
        add(f"| Mood | **{ov['mood']}**: {breadth:.0f}% of coins above EMA50 ({output.primary_timeframe}) |")
    btc = ov.get("btc")
    if btc:
        add(
            f"| BTC | {fmt.price(btc['price'])} · {fmt.pct(btc['change_24h'])} 24h · "
            f"{TREND_LABEL.get(btc['trend'], btc['trend'])} · RSI {fmt.num(btc['rsi'], 0)} |"
        )
    add(f"| Setups found | {output.setups_bull} bullish · {output.setups_bear} bearish |")
    if ov.get("top_gainers"):
        add("| Top gainers (24h) | " + ", ".join(_mover(m) for m in ov["top_gainers"]) + " |")
    if ov.get("top_losers"):
        add("| Top losers (24h) | " + ", ".join(_mover(m) for m in ov["top_losers"]) + " |")
    add("")

    add("## Top setups")
    add("")
    if not output.results:
        add("No coin reached the minimum score this run. A quiet market is information too.")
        add("")
    else:
        add("| # | Coin | Direction | Score | Rating | Price | 24h | Volume | TFs | Signals |")
        add("|--:|---|---|--:|---|--:|--:|--:|:-:|---|")
        for i, r in enumerate(output.results, 1):
            add(
                f"| {i} | **{r.symbol}** | {DIRECTION_LABEL[r.direction]} | {r.score:.1f} | {r.rating} | "
                f"{fmt.price(r.price)} | {fmt.pct(r.change_24h)} | {fmt.usd(r.quote_volume)} | "
                f"{r.aligned}/{r.tf_count} | {_cell(signal_summary(r))} |"
            )
        add("")
        detail_count = int(cfg["output"]["detail_count"])
        if detail_count > 0:
            add("## Setup details")
            add("")
            for i, r in enumerate(output.results[:detail_count], 1):
                lines.extend(_detail_block(i, r, output, cfg))

    rating = cfg["rating"]
    add("## How to read this")
    add("")
    add(
        f"- **Score** = signal weights averaged over the timeframes ({', '.join(output.timeframes)}), plus a "
        f"confluence bonus when timeframes agree, reduced when the setup fights the higher-timeframe trend."
    )
    add(
        f"- **Rating:** WATCH >= {cfg['min_score']:g}, MODERATE >= {rating['moderate']:g}, "
        f"STRONG >= {rating['strong']:g}. A coin needs at least one fresh trigger (breakout, volume "
        f"spike, squeeze release, RSI reversal, MACD or EMA cross); trend and ADX only add confirmation."
    )
    add("- **TFs** = how many scanned timeframes agree with the direction. All signals use closed candles only.")
    add("")
    add(f"> {DISCLAIMER}")
    add("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- files


def _plain(value) -> str:
    """Shortest exact decimal text, never scientific (2.2e-05 -> 0.000022); '' for None / NaN."""
    if value is None or not math.isfinite(float(value)):
        return ""
    text = format(Decimal(repr(float(value))), "f")  # repr() = shortest text that round-trips
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def write_csv(output: ScanOutput, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for rank, r in enumerate(output.results, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "symbol": r.symbol,
                    "direction": r.direction,
                    "rating": r.rating,
                    "score": r.score,
                    "price": _plain(r.price),
                    "change_24h_pct": "" if r.change_24h is None else round(r.change_24h, 2),
                    "quote_volume_24h": round(r.quote_volume),
                    "aligned_timeframes": f"{r.aligned}/{r.tf_count}",
                    "stop": _plain(r.stop),
                    "targets": ";".join(_plain(t) for t in r.targets),
                    "risk_pct": "" if r.risk_pct is None else round(r.risk_pct, 2),
                    "signals": "; ".join(f"{s['tf']}:{s['name']}" for s in r.signals if s["direction"] == r.direction),
                    "generated_at": output.generated_at,
                }
            )


def write_reports(output: ScanOutput, cfg: dict, directory=None, markdown: str | None = None) -> dict[str, Path]:
    """Write latest.md / latest.csv / latest.json and return their paths."""
    folder = Path(directory or cfg["output"]["dir"])
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": folder / "latest.md",
        "csv": folder / "latest.csv",
        "json": folder / "latest.json",
    }
    paths["markdown"].write_text(markdown if markdown is not None else render_markdown(output, cfg), encoding="utf-8")
    write_csv(output, paths["csv"])
    with paths["json"].open("w", encoding="utf-8") as handle:
        json.dump(output.to_dict(), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return paths


def append_github_summary(markdown: str) -> bool:
    """Append the report to the GitHub Actions job summary page (no-op outside Actions)."""
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if not target:
        return False
    try:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")
    except OSError:
        return False
    return True


def render_failure(message: str) -> str:
    """Job-summary text for a failed scan, so the reason is visible without opening the log."""
    safe = message.replace("```", "'''")
    return "\n".join(
        [
            "# ❌ Crypto Scanner could not get market data",
            "",
            "```",
            safe,
            "```",
            "",
            "**Most likely cause:** the exchange refuses requests from GitHub's servers. Many exchanges "
            "block data-centre addresses. The scanner already tries every exchange listed under "
            "`exchanges:` in `config.yaml`, in order; the lines above say why each one failed.",
            "",
            "**What to do:**",
            "- Re-run once: a short outage or rate limit often clears by itself.",
            "- Put the exchanges that work for you first, or add more (any ccxt id), for example "
            "`exchanges: [kucoin, gate, bitget, kraken]`.",
            "- Tick `demo` when running the workflow to check the rest of the setup.",
            "- No API key is needed or used for market data, so adding one will not fix this.",
            "",
        ]
    )


# ----------------------------------------------------------------------------- console


def render_console(output: ScanOutput, limit: int = 15) -> str:
    """Plain-ASCII table for the terminal / Actions log."""
    ov = output.overview
    lines = [
        f"Crypto Scanner | {source_label(output)} | {', '.join(output.timeframes)} | "
        f"scanned {output.scanned}/{output.universe_size} | {output.duration_s:.0f}s"
    ]
    parts = []
    if ov.get("data_as_of") and not is_demo(output):
        parts.append(f"data as of {local_time(ov['data_as_of'], 'UTC')}")
    if ov.get("breadth_above_ema50_pct") is not None:
        parts.append(f"market {ov['mood']} ({ov['breadth_above_ema50_pct']:.0f}% above EMA50)")
    if ov.get("btc"):
        parts.append(f"BTC {fmt.price(ov['btc']['price'])} {fmt.pct(ov['btc']['change_24h'])}")
    parts.append(f"setups {output.setups_bull} bull / {output.setups_bear} bear")
    lines.append(" | ".join(parts))
    lines.append("")
    if not output.results:
        lines.append("No setups above the minimum score.")
        return "\n".join(lines)

    lines.append(
        f"{'#':>2}  {'Symbol':<14}{'Dir':<5}{'Score':>6}  {'Rating':<9}{'Price':>13}{'24h':>9}"
        f"{'Volume':>9}  {'TF':<4}Signals"
    )
    for i, r in enumerate(output.results[:limit], 1):
        lines.append(
            f"{i:>2}  {r.symbol:<14}{r.direction.upper():<5}{r.score:>6.1f}  {r.rating:<9}"
            f"{fmt.price(r.price):>13}{fmt.pct(r.change_24h):>9}{fmt.usd(r.quote_volume):>9}  "
            f"{r.aligned}/{r.tf_count:<2} {signal_summary(r, 3)}"
        )
    hidden = len(output.results) - limit
    if hidden > 0:
        lines.append(f"... and {hidden} more (see the full report: latest.md / latest.csv)")
    return "\n".join(lines)
