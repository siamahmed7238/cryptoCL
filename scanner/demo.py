"""Offline demo data source: deterministic synthetic markets with planted setups.

Used for `--demo`, unit tests and for trying the GitHub workflow without any exchange access.
"""
from __future__ import annotations

import hashlib
import math
import zlib
from datetime import datetime, timezone

import numpy as np

from .data import Ticker, candles_to_df
from .indicators import timeframe_seconds

DEMO_BASES = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "TON", "TRX",
    "LTC", "BCH", "NEAR", "ATOM", "UNI", "APT", "ARB", "OP", "INJ", "SUI", "SEI", "TIA",
    "FIL", "ICP", "ETC", "XLM", "HBAR", "AAVE", "MKR", "RUNE", "STX", "IMX", "GRT", "ALGO",
    "FET", "RNDR", "PEPE", "SHIB", "WIF", "BONK", "FLOKI", "JUP", "ENA", "ONDO", "PYTH", "TAO",
]


# Made-up price levels so the demo looks plausible. These are NOT live prices.
DEMO_PRICES = {
    "BTC": 95000.0, "ETH": 3300.0, "BNB": 650.0, "SOL": 180.0, "XRP": 2.2, "DOGE": 0.35,
    "ADA": 0.95, "AVAX": 38.0, "LINK": 22.0, "DOT": 7.5, "TON": 5.5, "TRX": 0.25, "LTC": 105.0,
    "BCH": 480.0, "NEAR": 5.0, "ATOM": 6.5, "UNI": 13.0, "SUI": 3.8, "AAVE": 300.0, "PEPE": 0.00002,
    "APT": 7.0, "ARB": 0.5, "OP": 1.8, "INJ": 20.0, "SEI": 0.35, "TIA": 4.0, "FIL": 3.5, "ICP": 8.0,
    "ETC": 22.0, "XLM": 0.3, "HBAR": 0.2, "MKR": 1500.0, "RUNE": 2.5, "STX": 1.6, "IMX": 1.2,
    "GRT": 0.2, "ALGO": 0.3, "FET": 1.2, "RNDR": 4.5, "SHIB": 0.000022, "WIF": 1.5, "BONK": 0.00002,
    "FLOKI": 0.0001, "JUP": 0.6, "ENA": 0.7, "ONDO": 1.0, "PYTH": 0.3, "TAO": 330.0,
}


class DemoSource:
    """Synthetic market. The same seed + timestamp always gives the same candles."""

    name = "demo (synthetic data)"

    def __init__(self, cfg: dict, now: datetime | None = None, seed: int = 7):
        self.cfg = cfg
        self.seed = seed
        self.now = now or datetime.now(timezone.utc)

    def connect(self) -> None:
        return None

    # -- helpers ---------------------------------------------------------------------

    def _rng(self, *parts) -> np.random.Generator:
        material = ":".join(str(p) for p in (self.seed, *parts)).encode()
        return np.random.default_rng(int.from_bytes(hashlib.sha256(material).digest()[:8], "big"))

    @staticmethod
    def _kind(symbol: str) -> int:
        """0 bull breakout, 1 bear breakdown, 2 uptrend, 3 downtrend, 4-9 plain noise."""
        if symbol.upper().startswith("BTC/"):
            return 4
        return zlib.crc32(symbol.encode()) % 10

    def _base_price(self, symbol: str) -> float:
        known = DEMO_PRICES.get(symbol.split("/")[0].upper())
        if known:
            return known
        return float(10 ** self._rng("price", symbol).uniform(-2.0, 2.5))

    # -- source interface ------------------------------------------------------------

    def fetch_universe(self) -> list[Ticker]:
        quote = self.cfg["quote"].upper()
        rows: list[Ticker] = []
        for rank, base in enumerate(DEMO_BASES):
            symbol = f"{base}/{quote}"
            drift = {0: 6.0, 2: 3.0, 1: -6.0, 3: -3.0}.get(self._kind(symbol), 0.0)
            change = float(self._rng("ticker", symbol).normal(drift, 2.0))
            rows.append(
                Ticker(symbol, base, self._base_price(symbol), round(change, 2), 6e8 / (rank + 1) ** 0.9)
            )
        only = {s.upper() for s in self.cfg.get("only_symbols", [])}
        if only:
            return [r for r in rows if r.symbol in only]
        min_volume = float(self.cfg["min_quote_volume"])
        return [r for r in rows if r.quote_volume >= min_volume][: int(self.cfg["top_n"])]

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int):
        seconds = timeframe_seconds(timeframe)
        n = max(int(limit), 60)
        boundary = int(self.now.timestamp() // seconds) * seconds  # open time of the forming candle
        stamps = (boundary - np.arange(n - 1, -1, -1) * seconds) * 1000

        rng = self._rng("ohlcv", symbol, timeframe)
        kind = self._kind(symbol)
        scale = math.sqrt(seconds / 3600.0)
        vol = 0.004 * scale
        rets = rng.normal(0.0, vol, n)
        vol_mult = np.ones(n)

        # Index n-1 is the still-forming candle (the engine drops it); n-2 is the last closed one.
        if kind in (0, 1):
            sign = 1.0 if kind == 0 else -1.0
            strength = float(self._rng("strength", symbol).uniform(0.3, 1.0))  # vary the setups
            rets[: n - 4] *= 0.45  # quiet consolidation first
            rets[n - 3], rets[n - 2] = sign * 0.022 * strength, sign * 0.030 * strength
            vol_mult[n - 3], vol_mult[n - 2] = 1.0 + 2.5 * strength, 1.0 + 4.0 * strength
        elif kind in (2, 3):
            sign = 1.0 if kind == 2 else -1.0
            rets += sign * 0.0012 * scale
            vol_mult[n - 2] = 2.0

        closes = np.exp(np.cumsum(rets))
        closes *= self._base_price(symbol) / closes[-1]
        opens = np.concatenate(([closes[0] / (1.0 + rets[0])], closes[:-1]))
        wick = np.abs(rng.normal(0.0, vol * 0.35, n))
        highs = np.maximum(opens, closes) * (1.0 + wick)
        lows = np.minimum(opens, closes) * (1.0 - wick)
        volume = 1000.0 * rng.lognormal(0.0, 0.35, n) * vol_mult
        rows = np.column_stack([stamps, opens, highs, lows, closes, volume])
        return candles_to_df(rows.tolist())
