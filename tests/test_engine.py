import json
from datetime import datetime, timezone

import numpy as np
import pytest

from scanner.config import load_config
from scanner.data import ScannerError, Ticker
from scanner.engine import (
    build_overview,
    build_result,
    rating_for,
    risk_levels,
    run_scan,
    score_symbol,
)
from tests.helpers import NOW, FakeSource, analysis, ending_at, make_df

# ----------------------------------------------------------------------------- scoring


def test_state_only_signals_never_qualify(cfg):
    only_state = {"1h": analysis("1h", bull=[("trend", 1.0), ("adx", 0.5), ("rel_strength", 1.0)])}
    assert score_symbol(only_state, cfg) is None


def test_score_arithmetic_with_confluence(cfg):
    analyses = {
        "1h": analysis("1h", bull=[("breakout", 2.0), ("trend", 1.0)]),  # 3.0
        "4h": analysis("4h", bull=[("breakout", 2.0)]),  # 2.0
    }
    s = score_symbol(analyses, cfg)
    # timeframe weights 1.0 / 1.5:  (3.0*1.0 + 2.0*1.5) / 2.5 = 2.4, plus 1.0 for both agreeing
    assert s.direction == "bull" and s.bull == pytest.approx(2.4) and s.bear == 0
    assert s.aligned == 2 and s.bonus == pytest.approx(1.0) and s.factor == 1.0
    assert s.score == pytest.approx(3.4)


def test_counter_trend_penalty_applies_against_the_top_timeframe(cfg):
    base = {"1h": analysis("1h", bull=[("breakout", 2.0), ("trend", 1.0)])}
    against = score_symbol({**base, "4h": analysis("4h", bull=[("breakout", 2.0)], trend="down")}, cfg)
    assert against.factor == cfg["counter_trend_factor"]
    assert against.score == pytest.approx(round(3.4 * cfg["counter_trend_factor"], 2))
    with_trend = score_symbol({**base, "4h": analysis("4h", bull=[("breakout", 2.0)], trend="up")}, cfg)
    assert with_trend.factor == 1.0 and with_trend.score == pytest.approx(3.4)


def test_bearish_setup_in_an_uptrend_is_penalised(cfg):
    analyses = {
        "1h": analysis("1h", bear=[("breakout", 2.0)]),
        "4h": analysis("4h", bear=[("ema_cross", 1.0)], trend="up"),
    }
    s = score_symbol(analyses, cfg)
    assert s.direction == "bear" and s.factor == cfg["counter_trend_factor"]


def test_single_timeframe_has_no_confluence_or_penalty(cfg):
    s = score_symbol({"1h": analysis("1h", bull=[("breakout", 2.0), ("macd_cross", 1.0)], trend="down")}, cfg)
    assert s.bonus == 0 and s.factor == 1.0 and s.score == pytest.approx(3.0)


def test_opposing_signals_net_out(cfg):
    tie = {"1h": analysis("1h", bull=[("breakout", 2.0)], bear=[("macd_cross", 1.0), ("ema_cross", 1.0)])}
    assert score_symbol(tie, cfg) is None
    lean = {"1h": analysis("1h", bull=[("breakout", 3.0)], bear=[("ema_cross", 1.0)])}
    assert score_symbol(lean, cfg).score == pytest.approx(2.0)


def test_rating_thresholds(cfg):
    assert rating_for(6.5, cfg) == "STRONG" and rating_for(6.49, cfg) == "MODERATE"
    assert rating_for(4.5, cfg) == "MODERATE" and rating_for(4.49, cfg) == "WATCH"


def test_risk_levels_long_and_short(cfg):
    stop, targets, risk = risk_levels(100.0, 2.0, "bull", cfg["risk"])  # distance = 2.0 * 1.5
    assert stop == pytest.approx(97.0) and targets == pytest.approx([104.5, 109.0])
    assert risk == pytest.approx(3.0)
    stop, targets, _ = risk_levels(100.0, 2.0, "bear", cfg["risk"])
    assert stop == pytest.approx(103.0) and targets == pytest.approx([95.5, 91.0])


def test_risk_levels_edge_cases(cfg):
    assert risk_levels(100.0, None, "bull", cfg["risk"]) == (None, [], None)
    assert risk_levels(1.0, 1.0, "bull", cfg["risk"]) == (None, [], None)  # stop would be below zero
    stop, targets, _ = risk_levels(10.0, 2.0, "bear", {"atr_stop_mult": 1.5, "rr_targets": [1.5, 3.0, 5.0]})
    assert stop == pytest.approx(13.0) and targets == pytest.approx([5.5, 1.0])  # negative target dropped


def test_build_result_uses_the_primary_timeframe_atr(cfg):
    ticker = Ticker("AAA/USDT", "AAA", 50.0, 3.0, 8e6)
    analyses = {
        "1h": analysis("1h", bull=[("breakout", 3.0)], atr=2.0, close=50.0),
        "4h": analysis("4h", bull=[("macd_cross", 1.0)], atr=9.0, close=50.0),
    }
    r = build_result(ticker, analyses, 3.0, cfg)
    assert r.direction == "bull" and r.stop == pytest.approx(50.0 - 2.0 * 1.5)
    assert r.signals[0]["tf"] == "1h" and r.signals[0]["weight"] == pytest.approx(3.0)
    assert r.signals[1]["weight"] == pytest.approx(1.5)  # 1.0 x the 4h weight of 1.5
    assert build_result(ticker, {"1h": analysis("1h")}, 0.0, cfg) is None


def test_overview_mood_follows_breadth(cfg):
    t = Ticker("A/USDT", "A", 1.0, 1.0, 1e7)
    up = build_overview([(t, {"1h": analysis("1h", above=True, trend="up")}, 5.0)] * 5, {}, cfg)
    assert up["mood"] == "risk-on" and up["breadth_above_ema50_pct"] == 100.0
    down = build_overview([(t, {"1h": analysis("1h", above=False, trend="down")}, -5.0)] * 5, {}, cfg)
    assert down["mood"] == "risk-off" and down["breadth_above_ema50_pct"] == 0.0
    mixed = [(t, {"1h": analysis("1h", above=i % 2 == 0)}, 0.0) for i in range(10)]
    assert build_overview(mixed, {}, cfg)["mood"] == "neutral"


# ----------------------------------------------------------------------------- full scan on demo data


def test_demo_scan_is_deterministic(cfg):
    a, b = run_scan(cfg, now=NOW), run_scan(cfg, now=NOW)
    assert [(r.symbol, r.direction, r.score) for r in a.results] == [(r.symbol, r.direction, r.score) for r in b.results]


def test_results_are_sorted_filtered_and_json_safe(cfg):
    out = run_scan(cfg, now=NOW)
    scores = [r.score for r in out.results]
    assert out.results and scores == sorted(scores, reverse=True)
    assert min(scores) >= cfg["min_score"] and len(out.results) <= cfg["max_results"]
    assert out.scanned + out.failed == out.universe_size
    assert out.overview["btc"] is not None and out.overview["mood"] in {"risk-on", "neutral", "risk-off"}
    json.dumps(out.to_dict(), allow_nan=False)  # no NaN / inf may leak into the JSON report


def test_direction_filter_and_result_cap():
    bull = run_scan(load_config(None, {"source": "demo", "directions": ["bull"]}), now=NOW)
    assert bull.results and {r.direction for r in bull.results} == {"bull"} and bull.setups_bear == 0
    capped = run_scan(load_config(None, {"source": "demo", "max_results": 3}), now=NOW)
    assert len(capped.results) == 3 and capped.setups_bull + capped.setups_bear > 3


def test_only_symbols_limits_the_universe():
    out = run_scan(load_config(None, {"source": "demo", "only_symbols": "ETH/USDT,SOL/USDT"}), now=NOW)
    assert out.universe_size == 2 and {r.symbol for r in out.results} <= {"ETH/USDT", "SOL/USDT"}


# ----------------------------------------------------------------------------- engine behaviour with a fake source


def spike_source(spike_at):
    """Flat market with one huge candle. spike_at=-1 is the forming candle, -2 the last closed one."""
    n = 160
    closes, volumes = np.full(n, 100.0), np.full(n, 1000.0)
    closes[spike_at], volumes[spike_at] = 130.0, 50_000.0
    if spike_at == -2:
        closes[-1] = 130.0  # the forming candle that follows the spike

    def candles(symbol, timeframe, limit):
        return ending_at(make_df(closes, volumes=volumes), timeframe, NOW)

    return FakeSource([Ticker("AAA/USDT", "AAA", 130.0, 30.0, 9e7)], candles)


@pytest.fixture
def one_tf():
    return load_config(None, {"source": "demo", "timeframes": "1h", "min_score": 1.0})


def test_the_forming_candle_is_never_analysed(one_tf):
    out = run_scan(one_tf, source=spike_source(-1), now=NOW)
    assert out.scanned == 1 and out.results == []  # the spike exists only in the unclosed candle


def test_a_spike_in_the_last_closed_candle_is_detected(one_tf):
    out = run_scan(one_tf, source=spike_source(-2), now=NOW)
    assert [r.direction for r in out.results] == ["bull"]
    assert {"breakout", "volume_spike"} <= {s["name"] for s in out.results[0].signals}


def test_empty_universe_is_a_clear_error(one_tf):
    with pytest.raises(ScannerError, match="No coins matched"):
        run_scan(one_tf, source=FakeSource([], lambda *a: None), now=NOW)


def test_no_candle_data_at_all_is_a_clear_error(one_tf):
    source = FakeSource([Ticker("AAA/USDT", "AAA", 1.0, 0.0, 9e7)], lambda *a: None)
    with pytest.raises(ScannerError, match="candle data"):
        run_scan(one_tf, source=source, now=NOW)


def test_one_failing_coin_does_not_stop_the_scan(one_tf):
    good = spike_source(-2)

    def candles(symbol, timeframe, limit):
        if symbol == "BAD/USDT":
            raise RuntimeError("exchange hiccup")
        return good.candle_fn(symbol, timeframe, limit)

    tickers = [Ticker("AAA/USDT", "AAA", 130.0, 30.0, 9e7), Ticker("BAD/USDT", "BAD", 1.0, 0.0, 9e7)]
    out = run_scan(one_tf, source=FakeSource(tickers, candles), now=NOW)
    assert out.failed == 1 and out.scanned == 1 and [r.symbol for r in out.results] == ["AAA/USDT"]


def test_missing_btc_data_only_disables_btc_features(one_tf):
    good = spike_source(-2)

    def candles(symbol, timeframe, limit):
        if symbol == "BTC/USDT":
            raise RuntimeError("no BTC")
        return good.candle_fn(symbol, timeframe, limit)

    out = run_scan(one_tf, source=FakeSource(good.tickers, candles), now=NOW)
    assert out.overview["btc"] is None and len(out.results) == 1


def test_naive_now_is_treated_as_utc(one_tf):
    naive = datetime(2026, 12, 8, 7, 30)
    out = run_scan(one_tf, source=spike_source(-2), now=naive)
    assert out.generated_at.startswith("2026-12-08T07:30:00") and len(out.results) == 1
    assert datetime.fromisoformat(out.generated_at).tzinfo == timezone.utc
