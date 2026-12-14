import csv
import json

import pytest

from scanner import report
from scanner.config import load_config
from scanner.engine import run_scan
from tests.helpers import NOW, make_output, make_result


@pytest.fixture(scope="module")
def demo_output():
    return run_scan(load_config(None, {"source": "demo"}), now=NOW)


# ----------------------------------------------------------------------------- helpers


def test_local_time_converts_zones():
    iso = "2026-12-08T07:30:00+00:00"
    assert report.local_time(iso, "Asia/Dhaka") == "2026-12-08 13:30 (Asia/Dhaka)"
    assert report.local_time(iso, "UTC") == "2026-12-08 07:30 (UTC)"
    assert report.local_time(iso, "Mars/Phobos") == "2026-12-08 07:30 (UTC)"  # unknown zone: UTC
    assert report.local_time("2026-12-08T07:30:00", "Asia/Dhaka") == "2026-12-08 13:30 (Asia/Dhaka)"  # naive = UTC
    assert report.local_time("garbage", "Asia/Dhaka") == "garbage"


def test_signal_summary_orders_timeframes_and_truncates():
    r = make_result()
    r.signals = [
        {"tf": "4h", "name": "breakout", "direction": "bull", "weight": 4, "detail": ""},
        {"tf": "1h", "name": "breakout", "direction": "bull", "weight": 3, "detail": ""},
        {"tf": "1h", "name": "volume_spike", "direction": "bull", "weight": 2, "detail": ""},
        {"tf": "1h", "name": "trend", "direction": "bull", "weight": 1, "detail": ""},
        {"tf": "4h", "name": "adx", "direction": "bull", "weight": 1, "detail": ""},
        {"tf": "1h", "name": "macd_cross", "direction": "bull", "weight": 1, "detail": ""},
        {"tf": "1h", "name": "rsi_extreme", "direction": "bear", "weight": 1, "detail": ""},  # other side
    ]
    assert report.signal_summary(r, 4) == "breakout (1h/4h), volume_spike (1h), trend (1h), adx (4h) +1"
    assert "rsi_extreme" not in report.signal_summary(r, 10)


def test_plain_number_formatting_has_no_exponent():
    assert report._plain(0.000022) == "0.000022"
    assert report._plain(95143.67) == "95143.67"
    assert report._plain(3.0) == "3" and report._plain(100.5) == "100.5" and report._plain(1e22) == "10000000000000000000000"
    assert report._plain(None) == "" and report._plain(float("nan")) == "" and report._plain(float("inf")) == ""
    assert report._plain(0.1 + 0.2) == "0.30000000000000004"  # exact, but never a made-up digit


# ----------------------------------------------------------------------------- markdown


def test_markdown_structure_and_numbers(cfg):
    md = report.render_markdown(make_output([make_result(), make_result("BBB/USDT", "bear", 4.8)]), cfg)
    assert md.startswith("# Crypto Scanner · 2026-12-08 13:30 (Asia/Dhaka)")
    for heading in ("## Market overview", "## Top setups", "## Setup details", "## How to read this"):
        assert heading in md
    assert "| 1 | **AAA/USDT** | 🟢 BULL | 6.0 | STRONG |" in md
    assert "| 2 | **BBB/USDT** | 🔴 BEAR | 4.8 |" in md
    assert "**neutral**: 55% of coins above EMA50 (1h)" in md
    assert "Reference levels" in md and report.DISCLAIMER in md and "Demo mode" not in md


def test_markdown_demo_banner_and_empty_run(cfg):
    demo = report.render_markdown(make_output([], source="demo (synthetic data)"), cfg)
    assert "Demo mode" in demo and "No coin reached the minimum score" in demo
    assert "## Setup details" not in demo


def test_markdown_escapes_table_pipes(cfg):
    r = make_result()
    r.signals[0]["name"] = "a|b"
    assert "| a/b (1h)" in report.render_markdown(make_output([r]), cfg)


# ----------------------------------------------------------------------------- files


def test_write_reports_creates_all_three_files(tmp_path, cfg):
    result = make_result(price=0.000022)
    result.stop, result.targets = 0.00002, [0.000025, 0.00003]
    paths = report.write_reports(make_output([result]), cfg, directory=tmp_path / "nested")
    assert {k: p.name for k, p in paths.items()} == {
        "markdown": "latest.md", "csv": "latest.csv", "json": "latest.json",
    }
    with paths["csv"].open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == report.CSV_FIELDS and len(rows) == 1
    row = rows[0]
    assert row["symbol"] == "AAA/USDT" and row["rank"] == "1" and row["aligned_timeframes"] == "2/2"
    assert row["price"] == "0.000022" and row["stop"] == "0.00002" and row["targets"] == "0.000025;0.00003"
    assert row["signals"] == "1h:breakout"
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["results"][0]["symbol"] == "AAA/USDT" and data["overview"]["mood"] == "neutral"


def test_reports_from_a_real_scan_are_consistent(tmp_path, demo_output, cfg):
    paths = report.write_reports(demo_output, cfg, directory=tmp_path)
    with paths["csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(rows) == len(data["results"]) == len(demo_output.results)
    assert [r["symbol"] for r in rows] == [r["symbol"] for r in data["results"]]
    md = paths["markdown"].read_text(encoding="utf-8")
    assert all(r.symbol in md for r in demo_output.results[: cfg["output"]["detail_count"]])
    assert not any("e-" in r["price"] for r in rows)


def test_github_summary_is_appended_only_inside_actions(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert report.append_github_summary("hello") is False
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    assert report.append_github_summary("one") and report.append_github_summary("two")
    assert target.read_text(encoding="utf-8") == "one\ntwo\n"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "no" / "such" / "dir" / "f.md"))
    assert report.append_github_summary("x") is False  # unwritable: ignored, never crashes


# ----------------------------------------------------------------------------- console


def test_console_table_and_truncation():
    results = [make_result(f"C{i}/USDT", score=9.0 - i * 0.1) for i in range(5)]
    text = report.render_console(make_output(results), limit=3)
    assert "Crypto Scanner | okx (live exchange data) | 1h, 4h | scanned 98/100" in text
    assert "market neutral (55% above EMA50) | BTC 90,000.00 +1.2% | setups 5 bull / 0 bear" in text
    assert "C0/USDT" in text and "C2/USDT" in text and "C3/USDT" not in text
    assert "... and 2 more" in text
    assert text.isascii()  # safe for any terminal


def test_console_when_nothing_qualifies():
    assert "No setups above the minimum score." in report.render_console(make_output([]))
