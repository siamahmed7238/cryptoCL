import numpy as np
import pandas as pd
import pytest

from scanner import indicators as ind
from scanner.signals import analyze_timeframe, bars_since_cross, squeeze_release
from tests.helpers import make_df, random_walk, realistic_candles


def names(a, direction=None):
    return [s.name for s in a.signals if direction in (None, s.direction)]


def breakout_frame(sign=1, vol_mult=6.0, n=160, jump=0.05):
    closes = 100 + 0.3 * np.sin(np.arange(n) / 4.0)  # gentle range
    closes[-1] = 100 * (1 + jump * sign)  # then a decisive close outside it
    volumes = np.full(n, 1000.0)
    volumes[-1] = 1000.0 * vol_mult
    return make_df(closes, volumes=volumes)


# ----------------------------------------------------------------------------- bars_since_cross


def test_bars_since_cross_counts_bars_back():
    assert bars_since_cross(pd.Series([1, 1, 1, 1, 1, 3.0]), 2.0, 2, "up") == 0
    assert bars_since_cross(pd.Series([1, 1, 1, 1, 3, 3.0]), 2.0, 2, "up") == 1
    assert bars_since_cross(pd.Series([1, 1, 1, 3, 3, 3.0]), 2.0, 2, "up") == 2
    assert bars_since_cross(pd.Series([1, 1, 3, 3, 3, 3.0]), 2.0, 2, "up") is None  # too old


def test_bars_since_cross_down_and_two_series():
    assert bars_since_cross(pd.Series([3, 3, 3, 3, 3, 1.0]), 2.0, 2, "down") == 0
    a = pd.Series([1.0, 1.0, 1.0, 3.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0])
    assert bars_since_cross(a, b, 2, "up") == 0
    assert bars_since_cross(a, b, 2, "down") is None


def test_bars_since_cross_ignores_nan():
    assert bars_since_cross(pd.Series([np.nan, np.nan, np.nan, 5.0]), 2.0, 2, "up") is None


# ----------------------------------------------------------------------------- core rules


def test_quiet_flat_market_gives_no_signals(cfg):
    flat = np.full(200, 100.0)
    a = analyze_timeframe(make_df(flat, highs=flat, lows=flat), "1h", cfg)
    assert a is not None and a.signals == [] and a.net == 0


def test_bullish_breakout_with_volume(cfg):
    a = analyze_timeframe(breakout_frame(+1), "1h", cfg)
    assert {"breakout", "volume_spike"} <= set(names(a, "bull"))
    w = cfg["weights"]
    brk = next(s for s in a.signals if s.name == "breakout")
    assert brk.weight == pytest.approx(w["breakout"] + w["breakout_volume_bonus"])
    spike = next(s for s in a.signals if s.name == "volume_spike")
    assert spike.weight == pytest.approx(w["volume_spike"] * 1.5)  # ratio 6 / threshold 3, capped at 1.5
    assert a.bull > a.bear and a.net == pytest.approx(a.bull - a.bear)


def test_bearish_breakdown_mirrors_it(cfg):
    a = analyze_timeframe(breakout_frame(-1), "1h", cfg)
    assert {"breakout", "volume_spike"} <= set(names(a, "bear"))
    assert "breakout" not in names(a, "bull") and a.net < 0


def test_breakout_without_volume_gets_no_bonus(cfg):
    a = analyze_timeframe(breakout_frame(+1, vol_mult=1.0), "1h", cfg)
    brk = next(s for s in a.signals if s.name == "breakout")
    assert brk.weight == pytest.approx(cfg["weights"]["breakout"])
    assert "volume_spike" not in names(a)


def test_volume_spike_needs_a_real_price_move(cfg):
    a = analyze_timeframe(breakout_frame(+1, vol_mult=10.0, jump=0.001), "1h", cfg)
    assert "volume_spike" not in names(a)


def test_trend_signal_and_flags(cfg):
    up = analyze_timeframe(make_df(100 * 1.002 ** np.arange(300)), "1h", cfg)
    assert up.trend == "up" and up.above_ema50 is True and "trend" in names(up, "bull")
    down = analyze_timeframe(make_df(100 * 0.998 ** np.arange(300)), "1h", cfg)
    assert down.trend == "down" and down.above_ema50 is False and "trend" in names(down, "bear")


def test_adx_signal_in_a_clean_trend(cfg):
    a = analyze_timeframe(make_df(np.linspace(100, 200, 250)), "1h", cfg)
    assert "adx" in names(a, "bull") and a.adx >= cfg["signals"]["adx_threshold"]


def test_squeeze_release_upward_and_downward(cfg):
    rng = np.random.default_rng(2)
    loud = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 130)))
    quiet = np.full(69, loud[-1]) + rng.normal(0, 0.02, 69)  # very tight range
    for sign, direction in ((+1, "bull"), (-1, "bear")):
        closes = np.r_[loud, quiet, quiet[-1] * (1 + 0.03 * sign)]
        a = analyze_timeframe(make_df(closes), "1h", cfg)
        assert "squeeze_breakout" in names(a, direction)


def test_poke_inside_a_squeeze_is_not_a_release(cfg):
    rng = np.random.default_rng(2)
    loud = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 130)))
    quiet = np.full(69, loud[-1]) + rng.normal(0, 0.02, 69)
    closes = np.r_[loud, quiet, quiet[-1] + 0.1]  # outside the tight band, but volatility stays low
    a = analyze_timeframe(make_df(closes), "1h", cfg)
    assert "squeeze_breakout" not in names(a)


def test_squeeze_needs_a_sustained_run(cfg):
    rng = np.random.default_rng(2)
    loud = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 170)))
    short_quiet = np.full(6, loud[-1]) + rng.normal(0, 0.02, 6)  # shorter than squeeze_min_bars
    a = analyze_timeframe(make_df(np.r_[loud, short_quiet, short_quiet[-1] * 1.03]), "1h", cfg)
    assert "squeeze_breakout" not in names(a)


def test_squeeze_signal_is_selective_on_noise(cfg):
    """Base-rate guard: on plain random walks the release must stay a fairly rare event."""
    rates = []
    for seed in range(4):
        frame = ind.compute_indicators(realistic_candles(np.full(3000, 0.01), seed), cfg["indicators"])
        rates.append((squeeze_release(frame, cfg["signals"]).iloc[200:] != 0).mean())
    assert 0.003 < np.mean(rates) < 0.035


# ----------------------------------------------------------------------------- crosses and lookback


def test_rsi_reversal_detected_then_expires(cfg):
    closes = np.r_[np.full(40, 100.0), 100 - 0.5 * np.arange(1, 91), 55 + 4.0 * np.arange(1, 11)]
    df = make_df(closes)
    r = ind.rsi(df["close"], 14)
    k = next(i for i in range(1, len(r)) if r.iloc[i - 1] <= 30 < r.iloc[i])
    for extra in (0, 1, 2):  # still fresh inside the 2-bar lookback
        a = analyze_timeframe(df.iloc[: k + 1 + extra], "1h", cfg)
        hit = [s for s in a.signals if s.name == "rsi_reversal"]
        assert hit and hit[0].direction == "bull"
    expired = analyze_timeframe(df.iloc[: k + 4], "1h", cfg)
    assert "rsi_reversal" not in names(expired)


def test_ema_cross_detail_tracks_bar_age(cfg):
    df = random_walk(400, seed=11)
    d = (ind.ema(df["close"], 9) - ind.ema(df["close"], 21)).to_numpy()
    k = next(i for i in range(150, len(d)) if d[i - 1] <= 0 < d[i])
    fresh = analyze_timeframe(df.iloc[: k + 1], "1h", cfg)
    assert any(s.name == "ema_cross" and s.direction == "bull" and s.detail == "EMA9 crossed above EMA21"
               for s in fresh.signals)
    older = analyze_timeframe(df.iloc[: k + 2], "1h", cfg)
    assert any(s.name == "ema_cross" and s.direction == "bull" and s.detail.endswith(", 1 bar ago")
               for s in older.signals)


def test_macd_cross_is_detected(cfg):
    df = random_walk(400, seed=12)
    line, sig, _ = ind.macd(df["close"])
    d = (line - sig).to_numpy()
    k = next(i for i in range(150, len(d)) if d[i - 1] <= 0 < d[i])
    a = analyze_timeframe(df.iloc[: k + 1], "1h", cfg)
    assert any(s.name == "macd_cross" and s.direction == "bull" for s in a.signals)


# ----------------------------------------------------------------------------- relative strength


def test_relative_strength_vs_btc(cfg):
    n = 200
    coin = make_df(np.r_[np.full(n - 25, 100.0), np.linspace(100, 112, 25)])
    btc_flat = make_df(np.full(n, 100.0))["close"]
    a = analyze_timeframe(coin, "1h", cfg, btc_close=btc_flat)
    assert "rel_strength" in names(a, "bull")

    laggard = make_df(np.full(n, 100.0))
    btc_up = make_df(np.r_[np.full(n - 25, 100.0), np.linspace(100, 112, 25)])["close"]
    assert "rel_strength" in names(analyze_timeframe(laggard, "1h", cfg, btc_close=btc_up), "bear")


def test_relative_strength_skipped_for_btc_itself_and_without_btc(cfg):
    n = 200
    coin = make_df(np.r_[np.full(n - 25, 100.0), np.linspace(100, 112, 25)])
    flat = make_df(np.full(n, 100.0))["close"]
    assert "rel_strength" not in names(analyze_timeframe(coin, "1h", cfg, btc_close=flat, is_btc=True))
    assert "rel_strength" not in names(analyze_timeframe(coin, "1h", cfg, btc_close=None))


# ----------------------------------------------------------------------------- robustness


def test_too_little_data_returns_none(cfg):
    assert analyze_timeframe(make_df(np.full(50, 100.0)), "1h", cfg) is None
    assert analyze_timeframe(None, "1h", cfg) is None


def test_zero_volume_does_not_crash(cfg):
    df = make_df(100 + np.sin(np.arange(200) / 5.0), volumes=np.zeros(200))
    a = analyze_timeframe(df, "1h", cfg)
    assert a is not None and "volume_spike" not in names(a) and a.vol_ratio is None


def test_candle_time_is_the_last_bar(cfg):
    df = random_walk(250, seed=6)
    a = analyze_timeframe(df, "1h", cfg)
    assert a.candle_time == df.index[-1].isoformat()
    assert a.close == pytest.approx(df["close"].iloc[-1])
