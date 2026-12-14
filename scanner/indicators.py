"""Technical indicators implemented with pandas/numpy only (no TA-Lib needed)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_TF_RE = re.compile(r"^(\d+)([mhdw])$")
_TF_UNITS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}


def timeframe_seconds(timeframe: str) -> int:
    """'15m' -> 900, '4h' -> 14400, '1d' -> 86400."""
    match = _TF_RE.match(str(timeframe).strip())
    if not match or int(match.group(1)) <= 0:
        raise ValueError(f"unsupported timeframe {timeframe!r} (use e.g. 15m, 1h, 4h, 1d)")
    return int(match.group(1)) * _TF_UNITS[match.group(2)]


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (used by RSI, ATR, ADX)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = _wilder(delta.clip(lower=0.0), period)
    avg_loss = _wilder((-delta).clip(lower=0.0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    out = out.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Returns (macd_line, signal_line, histogram)."""
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0):
    """Returns (middle, upper, lower, bandwidth) where bandwidth = (upper-lower)/middle."""
    mid = sma(close, period)
    dev = close.rolling(period, min_periods=period).std(ddof=0)
    upper, lower = mid + num_std * dev, mid - num_std * dev
    with np.errstate(divide="ignore", invalid="ignore"):
        bandwidth = (upper - lower) / mid
    return mid, upper, lower, bandwidth


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return _wilder(true_range(high, low, close), period)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    """Returns (adx, +DI, -DI)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index
    )
    atr_ = atr(high, low, close, period).replace(0, np.nan)
    plus_di = 100.0 * _wilder(plus_dm, period) / atr_
    minus_di = 100.0 * _wilder(minus_dm, period) / atr_
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return _wilder(dx, period), plus_di, minus_di


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume divided by the average of the *previous* `period` candles."""
    baseline = volume.rolling(period, min_periods=period).mean().shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = volume / baseline
    return ratio.replace([np.inf, -np.inf], np.nan)


def donchian(high: pd.Series, low: pd.Series, period: int = 20):
    """Highest high / lowest low of the previous `period` candles (current excluded)."""
    upper = high.rolling(period, min_periods=period).max().shift(1)
    lower = low.rolling(period, min_periods=period).min().shift(1)
    return upper, lower


def compute_indicators(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Build one frame with every indicator the signal rules need."""
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)
    out["open"], out["high"], out["low"] = df["open"], high, low
    out["close"], out["volume"] = close, volume

    out["rsi"] = rsi(close, p["rsi_period"])
    out["ema_fast"] = ema(close, p["ema_fast"])
    out["ema_slow"] = ema(close, p["ema_slow"])
    out["ema_mid"] = ema(close, p["ema_mid"])
    out["ema_long"] = ema(close, p["ema_long"])

    out["macd"], out["macd_signal"], out["macd_hist"] = macd(
        close, p["macd_fast"], p["macd_slow"], p["macd_signal"]
    )
    bb_mid, out["bb_upper"], out["bb_lower"], out["bb_bw"] = bollinger(
        close, p["bb_period"], p["bb_std"]
    )
    # Keltner Channel = SMA +- kc_mult x ATR. Bollinger Bands inside it means volatility is
    # unusually low relative to the bars' true range (the classic "TTM squeeze").
    kc_atr = atr(high, low, close, p["bb_period"])
    out["squeeze_on"] = (out["bb_upper"] < bb_mid + p["kc_mult"] * kc_atr) & (
        out["bb_lower"] > bb_mid - p["kc_mult"] * kc_atr
    )
    out["atr"] = atr(high, low, close, p["atr_period"])
    out["adx"], out["plus_di"], out["minus_di"] = adx(high, low, close, p["adx_period"])
    out["vol_ratio"] = volume_ratio(volume, p["volume_period"])
    out["don_high"], out["don_low"] = donchian(high, low, p["donchian_period"])
    return out
