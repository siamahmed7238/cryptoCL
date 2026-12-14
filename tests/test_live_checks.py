"""What makes the live path trustworthy: the candle check, the stale-data guard, honest labelling.

Everything here runs offline against fake exchanges and fake candle feeds.
"""
from datetime import datetime, timedelta

import ccxt
import pandas as pd
import pytest

from scanner import alerts, cli, data, report
from scanner.config import ConfigError, load_config
from scanner.data import ScannerError, Ticker
from scanner.engine import run_scan
from tests.helpers import NOW, FakeSource, make_df, make_output, make_result
from tests.test_data import FakeExchange, exchange_cfg
from tests.test_engine import spike_source

# ----------------------------------------------------------------------------- is_stale


def test_candle_age_counts_candle_lengths_since_the_newest_closed_candle_finished():
    df = make_df([1.0] * 10, start="2026-12-07 21:00")  # newest candle opens 06:00 and closes 07:00
    assert data.candle_age_bars(df, "1h", NOW) == pytest.approx(0.5)  # it is 07:30
    assert not data.is_stale(df, "1h", NOW + timedelta(hours=2), 3)  # 2.5 candles ago
    assert data.is_stale(df, "1h", NOW + timedelta(hours=3), 3)  # 3.5 candles ago
    assert not data.is_stale(df, "1h", datetime(2026, 12, 8, 7, 30), 3)  # a naive time counts as UTC


def test_no_candles_at_all_count_as_stale():
    assert data.candle_age_bars(None, "1h", NOW) is None
    assert data.is_stale(None, "1h", NOW, 3) and data.is_stale(pd.DataFrame(), "1h", NOW, 3)


# ----------------------------------------------------------------------------- the candle check in connect()


def stale_rows(hours_old=10):
    return FakeExchange.fresh_rows(NOW - timedelta(hours=hours_old))


def build(monkeypatch, **fakes):
    """Register fake ccxt exchanges by id; return a source over them with the clock fixed at NOW."""
    for name, fake in fakes.items():
        fake.now = NOW
        monkeypatch.setattr(ccxt, name, lambda params, fake=fake: fake)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)  # no real waiting in tests
    return data.ExchangeSource(exchange_cfg(",".join(fakes)), now=NOW)


def test_connect_fetches_one_candle_series_to_check_the_exchange(monkeypatch):
    okx = FakeExchange()
    source = build(monkeypatch, okx=okx)
    source.connect()
    assert source.name == "okx" and okx.ohlcv_calls == 1  # one probe, nothing more


def test_an_exchange_whose_candle_endpoint_is_blocked_is_skipped(monkeypatch):
    blocked = FakeExchange()
    blocked.script = [ccxt.ExchangeNotAvailable("403 Forbidden")] * 3  # markets list fine, candles do not
    source = build(monkeypatch, okx=blocked, kucoin=FakeExchange())
    source.connect()
    assert source.name == "kucoin"


def test_an_exchange_serving_old_candles_is_skipped(monkeypatch):
    frozen = FakeExchange()
    frozen.script = [stale_rows()]
    source = build(monkeypatch, okx=frozen, kucoin=FakeExchange())
    source.connect()
    assert source.name == "kucoin"


def test_the_error_says_why_each_exchange_was_rejected(monkeypatch):
    blocked, frozen = FakeExchange(), FakeExchange()
    blocked.script = [ccxt.ExchangeNotAvailable("403 Forbidden")] * 3
    frozen.script = [stale_rows()]
    source = build(monkeypatch, okx=blocked, kucoin=frozen)
    with pytest.raises(ScannerError) as err:
        source.connect()
    text = str(err.value)
    assert "No exchange reachable" in text
    assert "okx -> ScannerError: candle check failed" in text and "403 Forbidden" in text
    assert "kucoin -> ScannerError: candle check" in text and "is stale" in text


def test_the_candle_check_retries_a_transient_error(monkeypatch):
    flaky = FakeExchange()
    flaky.script = [ccxt.NetworkError("blip")]
    source = build(monkeypatch, okx=flaky)
    source.connect()
    assert source.name == "okx" and flaky.ohlcv_calls == 2


def test_no_credentials_are_passed_and_requests_carry_an_honest_user_agent(monkeypatch):
    seen = {}

    def build_exchange(params):
        seen.update(params)
        fake = FakeExchange()
        fake.now = NOW
        return fake

    monkeypatch.setattr(ccxt, "okx", build_exchange)
    data.ExchangeSource(exchange_cfg("okx"), now=NOW).connect()
    assert seen["userAgent"] == data.USER_AGENT and data.USER_AGENT.startswith("crypto-scanner/")
    assert not {"apiKey", "secret", "password", "uid", "privateKey", "login"} & set(seen)


def test_ccxt_really_sends_that_user_agent():
    headers = ccxt.okx({"userAgent": data.USER_AGENT}).prepare_request_headers({})
    assert headers["User-Agent"] == data.USER_AGENT


# ----------------------------------------------------------------------------- stale data in the engine


@pytest.fixture
def one_tf():
    return load_config(None, {"source": "demo", "timeframes": "1h", "min_score": 1.0})


def aged(source, symbols, hours):
    """The same feed, but the listed symbols' candles are `hours` old (a frozen feed)."""

    def candles(symbol, timeframe, limit):
        df = source.candle_fn(symbol, timeframe, limit)
        if symbol in symbols:
            df = df.copy()
            df.index = df.index - pd.Timedelta(hours=hours)
        return df

    return FakeSource(source.tickers, candles)


def test_a_coin_with_frozen_candles_is_skipped_not_reported_as_fresh(one_tf):
    good = spike_source(-2)
    tickers = good.tickers + [Ticker("OLD/USDT", "OLD", 130.0, 30.0, 9e7)]
    out = run_scan(one_tf, source=aged(FakeSource(tickers, good.candle_fn), {"OLD/USDT"}, hours=10), now=NOW)
    assert out.failed == 1 and [r.symbol for r in out.results] == ["AAA/USDT"]


def test_a_scan_where_every_coin_is_stale_fails_clearly(one_tf):
    source = aged(spike_source(-2), {"AAA/USDT", "BTC/USDT"}, hours=10)
    with pytest.raises(ScannerError, match="candle data"):
        run_scan(one_tf, source=source, now=NOW)


def test_stale_btc_candles_only_disable_the_btc_features(one_tf):
    out = run_scan(one_tf, source=aged(spike_source(-2), {"BTC/USDT"}, hours=10), now=NOW)
    assert out.overview["btc"] is None and len(out.results) == 1


def test_a_short_gap_is_tolerated(one_tf):
    out = run_scan(one_tf, source=aged(spike_source(-2), {"AAA/USDT"}, hours=2), now=NOW)
    assert out.scanned == 1 and out.failed == 0  # 2 hours old is within max_stale_bars (3 candles)


def test_the_stale_limit_is_configurable(one_tf):
    strict = load_config(None, {"source": "demo", "timeframes": "1h", "min_score": 1.0, "max_stale_bars": 1})
    with pytest.raises(ScannerError, match="candle data"):
        run_scan(strict, source=aged(spike_source(-2), {"AAA/USDT", "BTC/USDT"}, hours=3), now=NOW)


def test_the_overview_states_how_fresh_the_data_is(one_tf):
    out = run_scan(one_tf, source=spike_source(-2), now=NOW)
    assert out.overview["data_as_of"] == "2026-12-08T07:00:00+00:00"  # the 06:00 candle closed at 07:00


def test_max_stale_bars_must_be_positive():
    with pytest.raises(ConfigError, match="max_stale_bars"):
        load_config(None, {"max_stale_bars": 0})
    assert load_config(None, {"max_stale_bars": 5})["max_stale_bars"] == 5


# ----------------------------------------------------------------------------- honest labelling


def test_live_reports_say_live_and_when_the_data_is_from(cfg):
    out = make_output([make_result()], source="okx")
    out.overview["data_as_of"] = "2026-12-08T07:00:00+00:00"
    md = report.render_markdown(out, cfg)
    assert "**Source:** okx (live exchange data)" in md and "Demo mode" not in md
    assert "**Data as of:** 2026-12-08 13:00 (Asia/Dhaka)" in md
    text = report.render_console(out)
    assert "Crypto Scanner | okx (live exchange data) |" in text
    assert "data as of 2026-12-08 07:00 (UTC)" in text and text.isascii()


def test_demo_reports_never_claim_to_be_live(cfg):
    out = make_output([make_result()], source="demo (synthetic data)")
    out.overview["data_as_of"] = "2026-12-08T07:00:00+00:00"
    md = report.render_markdown(out, cfg)
    assert "Demo mode" in md and "live exchange data" not in md and "Data as of" not in md
    text = report.render_console(out)
    assert "live exchange data" not in text and "data as of" not in text


def test_telegram_alerts_name_their_source(cfg):
    r = make_result()
    (live, _), = alerts.build_chunks(make_output([r], source="okx"), [r], cfg)
    assert "Live data: okx" in live and "DEMO" not in live
    (demo, _), = alerts.build_chunks(make_output([r], source="demo (synthetic data)"), [r], cfg)
    assert "DEMO DATA" in demo and "Live data" not in demo


# ----------------------------------------------------------------------------- failures explain themselves


def test_the_failure_summary_cannot_break_out_of_its_code_block():
    text = report.render_failure("okx -> NetworkError: ``` oops")
    assert text.startswith("# ❌") and text.count("```") == 2 and "No API key is needed" in text


def test_a_failed_scan_explains_itself_on_the_github_summary_page(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def blocked(cfg):
        raise ScannerError("No exchange reachable. okx -> boom")

    monkeypatch.setattr(cli, "run_scan", blocked)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cli.main(["--no-telegram"]) == 1
    assert "Scan failed: No exchange reachable" in capsys.readouterr().err
    text = summary.read_text(encoding="utf-8")
    assert "No exchange reachable. okx -> boom" in text and "No API key is needed" in text

    monkeypatch.delenv("GITHUB_STEP_SUMMARY")  # outside GitHub Actions the same failure must still exit cleanly
    assert cli.main(["--no-telegram"]) == 1
