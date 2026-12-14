import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scanner import alerts, cli


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Run every test from an empty folder, with no Telegram or GitHub variables set."""
    monkeypatch.chdir(tmp_path)
    for var in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(var, raising=False)


def run(*args):
    return cli.main(list(args))


def test_demo_run_writes_reports_and_prints_a_table(tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert run("--demo", "--no-telegram", "--output-dir", str(out_dir)) == 0
    assert {p.name for p in out_dir.iterdir()} == {"latest.md", "latest.csv", "latest.json"}
    shown = capsys.readouterr().out
    assert "Crypto Scanner" in shown and "Symbol" in shown
    data = json.loads((out_dir / "latest.json").read_text(encoding="utf-8"))
    assert data["source"].startswith("demo") and data["results"]


def test_no_files_flag_writes_nothing(tmp_path):
    assert run("--demo", "--no-telegram", "--no-files") == 0
    assert not (tmp_path / "reports").exists()


def test_filters_reach_the_scan(tmp_path, capsys):
    assert run("--demo", "--no-telegram", "--no-files", "--symbols", "BTC/USDT,ETH/USDT") == 0
    assert "scanned 2/2" in capsys.readouterr().out
    out_dir = tmp_path / "bull"
    assert run("--demo", "--no-telegram", "--direction", "bull", "--output-dir", str(out_dir)) == 0
    results = json.loads((out_dir / "latest.json").read_text(encoding="utf-8"))["results"]
    assert results and {r["direction"] for r in results} == {"bull"}


def test_config_yaml_in_the_working_folder_is_picked_up(tmp_path, capsys):
    (tmp_path / "config.yaml").write_text("min_score: 99\n", encoding="utf-8")
    assert run("--demo", "--no-telegram", "--no-files") == 0
    assert "No setups above the minimum score." in capsys.readouterr().out
    assert run("--demo", "--no-telegram", "--no-files", "--min-score", "3") == 0  # flags beat the file
    assert "BULL" in capsys.readouterr().out


def test_bad_settings_exit_with_code_2(capsys):
    assert run("--demo", "--timeframes", "7x") == 2
    assert "Config error" in capsys.readouterr().err
    assert run("--demo", "--config", "missing.yaml") == 2
    assert "not found" in capsys.readouterr().err


def test_unreachable_exchange_exits_with_code_1(capsys):
    assert run("--exchanges", "nosuchexchange", "--no-telegram", "--no-files") == 1
    err = capsys.readouterr().err
    assert "Scan failed" in err and "nosuchexchange" in err


def test_telegram_test_needs_credentials(capsys):
    assert run("--telegram-test") == 2
    assert "TELEGRAM_BOT_TOKEN" in capsys.readouterr().err


def test_github_job_summary_receives_the_report(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert run("--demo", "--no-telegram", "--output-dir", str(tmp_path / "out")) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("# Crypto Scanner") and "## Top setups" in text


def test_dry_run_alerts_print_the_message(tmp_path, capsys):
    assert run("--demo", "--dry-run-alerts", "--no-files") == 0
    out = capsys.readouterr().out
    assert "Telegram message (dry run)" in out and "DEMO DATA" in out
    assert not (tmp_path / "state").exists()  # a dry run leaves no state behind


def test_verbose_logging_never_prints_the_bot_token(monkeypatch, caplog):
    """Regression: urllib3 logs 'POST /bot<TOKEN>/sendMessage' at DEBUG, so -v used to leak it."""
    token = "123456:SECRET-TOKEN-VALUE"

    class FakeTelegram(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), FakeTelegram)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(alerts, "API_URL", f"http://127.0.0.1:{server.server_port}/bot{{token}}/{{method}}")
    try:
        cli.configure_logging(cli.build_parser().parse_args(["-v"]))
        with caplog.at_level(logging.DEBUG):
            assert alerts.send_message("hi", (token, "42")) is True
    finally:
        server.shutdown()
        for name in ("urllib3", "requests"):
            logging.getLogger(name).setLevel(logging.NOTSET)
    assert token not in caplog.text


def test_version_flag():
    with pytest.raises(SystemExit) as stop:
        run("--version")
    assert stop.value.code == 0


def test_every_flag_maps_to_a_setting():
    parse = cli.build_parser().parse_args
    args = parse([
        "--demo", "--exchanges", "okx,kucoin", "--quote", "usdc", "--timeframes", "15m,1h", "--top", "50",
        "--min-volume", "1000000", "--min-score", "4", "--max-results", "10", "--direction", "bull",
        "--symbols", "BTC/USDT", "--watchlist", "PEPE/USDT", "--output-dir", "out",
    ])
    assert cli.build_overrides(args) == {
        "source": "demo", "exchanges": "okx,kucoin", "quote": "usdc", "timeframes": "15m,1h", "top_n": 50,
        "min_quote_volume": 1000000.0, "min_score": 4.0, "max_results": 10, "directions": ["bull"],
        "only_symbols": "BTC/USDT", "watchlist": "PEPE/USDT", "output": {"dir": "out"},
    }
    assert cli.build_overrides(parse([])) == {}
    assert cli.build_overrides(parse(["--direction", "both"]))["directions"] == ["bull", "bear"]
