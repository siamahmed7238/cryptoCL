import numpy as np
import pandas as pd
import pytest

from scanner import indicators as ind
from scanner.config import DEFAULTS
from tests.helpers import random_walk


def test_timeframe_seconds():
    assert ind.timeframe_seconds("15m") == 900
    assert ind.timeframe_seconds("4h") == 14400
    assert ind.timeframe_seconds("1d") == 86400
    assert ind.timeframe_seconds("1w") == 604800


@pytest.mark.parametrize("bad", ["", "h", "1x", "0h", "-1h", "1.5h", "abc"])
def test_timeframe_seconds_rejects_garbage(bad):
    with pytest.raises(ValueError):
        ind.timeframe_seconds(bad)


def test_rsi_extremes():
    assert ind.rsi(pd.Series(np.arange(1.0, 60.0))).iloc[-1] == 100.0
    assert ind.rsi(pd.Series(np.arange(60.0, 1.0, -1.0))).iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert ind.rsi(pd.Series(np.full(60, 10.0))).iloc[-1] == 50.0


def test_rsi_stays_in_range():
    values = ind.rsi(random_walk(500, seed=9)["close"]).dropna()
    assert values.min() >= 0.0 and values.max() <= 100.0


def test_rsi_matches_wilders_recursion():
    close = random_walk(400, seed=3)["close"]
    period = 14
    delta = close.diff().to_numpy()
    gains, losses = np.where(delta > 0, delta, 0.0), np.where(delta < 0, -delta, 0.0)
    avg_g, avg_l = gains[1 : period + 1].mean(), losses[1 : period + 1].mean()  # classic SMA seed
    for i in range(period + 1, len(close)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    expected = 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    assert ind.rsi(close, period).iloc[-1] == pytest.approx(expected, abs=1e-6)


def test_ema_matches_recursion_and_warms_up():
    s = random_walk(200)["close"]
    alpha, e = 2 / 11, s.iloc[0]
    for v in s.iloc[1:]:
        e = alpha * v + (1 - alpha) * e
    out = ind.ema(s, 10)
    assert out.iloc[-1] == pytest.approx(e)
    assert out.iloc[:9].isna().all() and not np.isnan(out.iloc[9])


def test_macd_definition():
    s = random_walk(200, seed=4)["close"]
    line, sig, hist = ind.macd(s)
    assert np.allclose((ind.ema(s, 12) - ind.ema(s, 26)).dropna(), line.dropna())
    assert np.allclose((line - sig).dropna(), hist.dropna())


def test_bollinger_known_values():
    s = pd.Series(np.arange(1.0, 21.0))
    mid, upper, lower, bw = ind.bollinger(s, 20, 2.0)
    sd = np.arange(1.0, 21.0).std()  # population std, as used by the indicator
    assert mid.iloc[-1] == pytest.approx(10.5)
    assert upper.iloc[-1] == pytest.approx(10.5 + 2 * sd)
    assert lower.iloc[-1] == pytest.approx(10.5 - 2 * sd)
    assert bw.iloc[-1] == pytest.approx(4 * sd / 10.5)


def test_bollinger_flat_series_has_zero_bandwidth():
    assert ind.bollinger(pd.Series(np.full(50, 7.0)))[3].iloc[-1] == 0.0


def test_atr_of_constant_range():
    close = pd.Series(np.full(60, 100.0))
    assert ind.atr(close + 1, close - 1, close, 14).iloc[-1] == pytest.approx(2.0)


def test_adx_high_in_trend_low_in_chop():
    n = 200
    trend = pd.Series(np.linspace(100, 200, n))
    adx_t, plus_di, minus_di = ind.adx(trend + 0.5, trend - 0.5, trend, 14)
    assert adx_t.iloc[-1] > 40 and plus_di.iloc[-1] > minus_di.iloc[-1]

    zigzag = pd.Series(100 + np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
    adx_z, _, _ = ind.adx(zigzag + 0.5, zigzag - 0.5, zigzag, 14)
    assert adx_z.iloc[-1] < 15


def test_volume_ratio_uses_only_previous_bars():
    r = ind.volume_ratio(pd.Series([10.0] * 25 + [100.0]), 20)
    assert r.iloc[-1] == pytest.approx(10.0)  # 100 / mean(previous 20) -- current bar excluded
    assert r.iloc[:20].isna().all()


def test_donchian_excludes_current_bar():
    high = pd.Series(np.arange(1.0, 31.0))
    low = high - 0.5
    upper, lower = ind.donchian(high, low, 20)
    assert upper.iloc[-1] == high.iloc[-21:-1].max() == 29.0
    assert lower.iloc[-1] == low.iloc[-21:-1].min()


def test_compute_indicators_has_every_column():
    out = ind.compute_indicators(random_walk(300), DEFAULTS["indicators"])
    expected = {
        "open", "high", "low", "close", "volume", "rsi", "ema_fast", "ema_slow", "ema_mid", "ema_long",
        "macd", "macd_signal", "macd_hist", "bb_upper", "bb_lower", "bb_bw", "atr", "adx", "plus_di",
        "minus_di", "vol_ratio", "don_high", "don_low", "squeeze_on",
    }
    assert expected <= set(out.columns)
    assert out.iloc[-1][list(expected)].notna().all()


def test_indicators_are_causal_no_lookahead():
    """Indicators on a prefix must equal the same rows computed with the future present."""
    df = random_walk(300, seed=5)
    full = ind.compute_indicators(df, DEFAULTS["indicators"])
    for k in (150, 220, 299):
        part = ind.compute_indicators(df.iloc[:k], DEFAULTS["indicators"])
        pd.testing.assert_frame_equal(part, full.iloc[:k], check_exact=False, rtol=1e-9, atol=1e-9)
