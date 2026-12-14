"""Telegram alerts with de-duplication, so an hourly scan does not repeat itself.

Credentials come only from the environment (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID), never from
the config file, so they cannot be committed by accident.
"""
from __future__ import annotations

import html
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from . import fmt
from .engine import Result, ScanOutput
from .report import is_demo, local_time, signal_summary

log = logging.getLogger("scanner.alerts")

API_URL = "https://api.telegram.org/bot{token}/{method}"
MAX_LEN = 4000  # Telegram's hard limit is 4096 characters per message
FOOTER = "\n\n<i>Not financial advice. Stops and targets are ATR-based illustrations.</i>"


# ----------------------------------------------------------------------------- settings


def credentials() -> tuple[str, str] | None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return (token, chat_id) if token and chat_id else None


def is_enabled(cfg: dict) -> bool:
    mode = cfg["telegram"]["enabled"]
    if mode == "auto":
        return credentials() is not None
    return bool(mode)


# ----------------------------------------------------------------------------- state


def load_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_ts(value) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def prune_state(state: dict, now: datetime, cooldown_hours: float) -> dict:
    """Drop entries too old to matter, so the state file never grows without bound."""
    keep = timedelta(hours=max(48.0, cooldown_hours * 4))
    fresh = {}
    for key, entry in state.items():
        stamp = _parse_ts(entry.get("ts")) if isinstance(entry, dict) else None
        if stamp is not None and now - stamp <= keep:
            fresh[key] = entry
    return fresh


def select_alerts(results: list[Result], cfg: dict, state: dict, now: datetime) -> list[Result]:
    """Strongest setups first, skipping ones alerted recently unless they got clearly stronger."""
    tg = cfg["telegram"]
    cooldown = timedelta(hours=float(tg["cooldown_hours"]))
    rearm = float(tg["rearm_delta"])
    picked: list[Result] = []
    for r in results:
        if r.score < float(tg["min_score"]):
            continue
        prev = state.get(f"{r.symbol}:{r.direction}")
        if isinstance(prev, dict):
            stamp = _parse_ts(prev.get("ts"))
            if stamp and now - stamp < cooldown and r.score < float(prev.get("score", 0.0)) + rearm:
                continue
        picked.append(r)
        if len(picked) >= int(tg["max_alerts"]):
            break
    return picked


def mark_sent(state: dict, sent: list[Result], now: datetime) -> None:
    for r in sent:
        state[f"{r.symbol}:{r.direction}"] = {"ts": now.isoformat(timespec="seconds"), "score": r.score}


# ----------------------------------------------------------------------------- messages


def _entry(r: Result) -> str:
    esc = html.escape
    icon = "🟢" if r.direction == "bull" else "🔴"
    lines = [
        f"{icon} <b>{esc(r.symbol)}</b> · {r.direction.upper()} · {r.score:.1f} {r.rating}",
        f"Price {fmt.price(r.price)} ({fmt.pct(r.change_24h)} 24h) · Vol {fmt.usd(r.quote_volume)}",
        esc(signal_summary(r, limit=3)),
    ]
    if r.stop:
        targets = " · ".join(f"T{i} {fmt.price(t)}" for i, t in enumerate(r.targets, 1))
        lines.append(f"Stop {fmt.price(r.stop)}" + (f" · {targets}" if targets else ""))
    return "\n".join(lines)


def build_chunks(output: ScanOutput, selected: list[Result], cfg: dict) -> list[tuple[str, list[Result]]]:
    """Split the alert into messages under Telegram's size limit: [(text, results_in_it), ...]."""
    ov = output.overview
    head = f"<b>🔎 Crypto Scanner</b> · {local_time(output.generated_at, cfg['output']['display_timezone'])}"
    bits = []
    if ov.get("breadth_above_ema50_pct") is not None:
        bits.append(f"Market {ov['mood']}")
    if ov.get("btc"):
        bits.append(f"BTC {fmt.price(ov['btc']['price'])} ({fmt.pct(ov['btc']['change_24h'])})")
    bits.append(f"{output.setups_bull} bull / {output.setups_bear} bear setups")
    header = head + "\n" + " · ".join(bits)
    if is_demo(output):
        header += "\n⚠️ DEMO DATA"
    else:
        header += f"\nLive data: {html.escape(output.source)}"

    chunks: list[tuple[str, list[Result]]] = []
    text, members = header, []
    for r in selected:
        block = "\n\n" + _entry(r)
        if members and len(text) + len(block) + len(FOOTER) > MAX_LEN:
            chunks.append((text + FOOTER, members))
            text, members = header, []
        text += block
        members.append(r)
    chunks.append((text + FOOTER, members))
    return chunks


# ----------------------------------------------------------------------------- sending


def send_message(text: str, creds: tuple[str, str], timeout: float = 15.0) -> bool:
    """Send one message. Never logs the exception text: it contains the bot token in the URL."""
    token, chat_id = creds
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    for attempt in (1, 2):
        try:
            resp = requests.post(API_URL.format(token=token, method="sendMessage"), json=payload, timeout=timeout)
        except requests.RequestException as exc:
            log.error("Telegram request failed (%s)", type(exc).__name__)
            return False
        if resp.status_code == 200:
            return True
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code == 429 and attempt == 1:  # rate limited: wait as told, retry once
            wait = (body.get("parameters") or {}).get("retry_after", 2)
            time.sleep(min(float(wait), 15.0))
            continue
        log.error("Telegram rejected the message (HTTP %s): %s", resp.status_code, str(body.get("description", ""))[:200])
        return False
    return False


def send_test(creds: tuple[str, str]) -> bool:
    return send_message("✅ <b>Crypto Scanner</b> is connected. Alerts will arrive in this chat.", creds)


def notify(output: ScanOutput, cfg: dict, now: datetime | None = None, dry_run: bool = False) -> dict:
    """Send the alerts that are due. Returns {'enabled', 'selected', 'sent'}."""
    now = now or datetime.now(timezone.utc)
    summary = {"enabled": False, "selected": 0, "sent": 0}
    creds = credentials()

    if dry_run:
        summary["enabled"] = True
    elif not is_enabled(cfg):
        log.info("Telegram alerts off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to enable)")
        return summary
    elif creds is None:
        log.warning("telegram.enabled is true but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set")
        return summary
    else:
        summary["enabled"] = True

    state_path = Path(cfg["telegram"]["state_file"])
    state = prune_state(load_state(state_path), now, float(cfg["telegram"]["cooldown_hours"]))
    selected = select_alerts(output.results, cfg, state, now)
    summary["selected"] = len(selected)
    if not selected:
        log.info("no new Telegram alerts to send")
        if not dry_run:
            save_state(state_path, state)  # persists the pruning
        return summary

    for text, members in build_chunks(output, selected, cfg):
        if dry_run:
            print("--- Telegram message (dry run) ---")
            print(text)
            continue
        if not send_message(text, creds):
            break  # keep the state of what failed so the next run retries it
        mark_sent(state, members, now)
        summary["sent"] += len(members)
    if not dry_run:
        save_state(state_path, state)
        log.info("Telegram: sent %d of %d alert(s)", summary["sent"], summary["selected"])
    return summary
