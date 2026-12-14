"""Shared builders for the test-suite (no network, fully deterministic)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scanner.engine import Result, ScanOutput
from scanner.indicators import timeframe_seconds
from scanner.signals import Signal, TimeframeAnalysis

NOW = datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc)


def make_df(closes, *, opens=None, highs=None, lows=None, volumes=None, start="2026-01-01", freq="1h"):
    """OHLCV frame from a close series. Open = previous close; wicks are +-0.1%."""
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.r_[closes[0], closes[:-1]] if opens is None else np.asarray(opens, dtype=float)
    highs = np.maximum(opens, closes) * 1.001 if highs is None else np.asarray(highs, dtype=float)
    lows = np.minimum(opens, closes) * 0.999 if lows is None else np.asarray(lows, dtype=float)
    volumes = np.full(n, 1000.0) if volumes is None else np.asarray(volumes, dtype=float)
    index = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes}, index=index
    )


def random_walk(n=300, seed=1, vol=0.01, start=100.0):
    rng = np.random.default_rng(seed)
    closes = start * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    return make_df(closes, volumes=1000.0 * rng.lognormal(0.0, 0.3, n))


def realistic_candles(sigma_path, seed, wick=0.6):
    """Random-walk OHLC whose intrabar ranges look like a real market (TR about 1.7x sigma)."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, len(sigma_path)) * sigma_path))
    open_ = np.r_[close[0], close[:-1]]
    up = np.abs(rng.normal(0, wick, len(close))) * sigma_path * close
    down = np.abs(rng.normal(0, wick, len(close))) * sigma_path * close
    index = pd.date_range("2026-01-01", periods=len(close), freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) + up, "low": np.minimum(open_, close) - down,
         "close": close, "volume": np.full(len(close), 1000.0)},
        index=index,
    )


def ending_at(df: pd.DataFrame, timeframe: str, now: datetime) -> pd.DataFrame:
    """Re-index so the LAST row is the still-forming candle at `now`, like an exchange returns."""
    span = timeframe_seconds(timeframe)
    boundary = int(now.timestamp() // span) * span
    n = len(df)
    out = df.copy()
    out.index = pd.to_datetime([boundary - (n - 1 - i) * span for i in range(n)], unit="s", utc=True)
    return out


def analysis(tf="1h", bull=(), bear=(), trend="mixed", atr=1.0, close=100.0, above=True):
    """Hand-made TimeframeAnalysis. `bull` / `bear` are lists of (signal_name, weight)."""
    signals = [Signal(n, "bull", w, "x") for n, w in bull] + [Signal(n, "bear", w, "x") for n, w in bear]
    b = round(sum(w for _, w in bull), 3)
    s = round(sum(w for _, w in bear), 3)
    return TimeframeAnalysis(
        timeframe=tf, candle_time="2026-01-01T00:00:00+00:00", close=close, rsi=50.0, adx=20.0,
        atr=atr, atr_pct=atr / close * 100.0, vol_ratio=1.0, trend=trend, above_ema50=above,
        bull=b, bear=s, net=round(b - s, 3), signals=signals,
    )


def make_result(symbol="AAA/USDT", direction="bull", score=6.0, price=10.0):
    return Result(
        symbol=symbol, base=symbol.split("/")[0], price=price, change_24h=2.5, quote_volume=5e6,
        direction=direction, score=score, rating="STRONG", bull=score, bear=0.0, aligned=2, tf_count=2,
        bonus=1.0, factor=1.0, stop=9.5, targets=[10.75, 11.5], risk_pct=5.0,
        signals=[{"tf": "1h", "name": "breakout", "direction": direction, "weight": 3.0,
                  "detail": "closed beyond 20-bar high (9.9)"}],
        timeframes={},
    )


def make_output(results, source="okx"):
    return ScanOutput(
        generated_at=NOW.isoformat(timespec="seconds"), source=source, quote="USDT",
        timeframes=["1h", "4h"], primary_timeframe="1h", universe_size=100, scanned=98, failed=2,
        duration_s=12.0,
        setups_bull=sum(r.direction == "bull" for r in results),
        setups_bear=sum(r.direction == "bear" for r in results),
        overview={
            "mood": "neutral", "breadth_above_ema50_pct": 55.0, "uptrend_pct": 40.0,
            "downtrend_pct": 30.0,
            "btc": {"price": 90000.0, "change_24h": 1.2, "trend": "up", "rsi": 55.0},
            "top_gainers": [{"symbol": "AAA/USDT", "change_24h": 9.1}],
            "top_losers": [{"symbol": "BBB/USDT", "change_24h": -7.2}],
        },
        results=list(results),
    )


class FakeSource:
    """Minimal data source: a fixed universe and a callback that builds candles."""

    name = "fake"

    def __init__(self, tickers, candle_fn):
        self.tickers, self.candle_fn = list(tickers), candle_fn

    def connect(self):
        return None

    def fetch_universe(self):
        return list(self.tickers)

    def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.candle_fn(symbol, timeframe, limit)
