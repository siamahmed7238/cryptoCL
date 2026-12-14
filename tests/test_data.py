from datetime import datetime, timezone

import ccxt
import pandas as pd
import pytest

from scanner import data
from scanner.config import load_config
from tests.helpers import make_df

ROWS = [[1_700_000_000_000 + i * 3_600_000, 1, 2, 0.5, 1.5, 10] for i in range(5)]


def tick(last=10.0, volume=5e6, pct=1.0, **extra):
    return {"last": last, "quoteVolume": volume, "percentage": pct, **extra}


# ----------------------------------------------------------------------------- candles


def test_candles_to_df_cleans_input():
    rows = [
        [1_700_000_060_000, 2, 3, 1, 2.5, 10],
        [1_700_000_000_000, 1, 2, 0.5, 1.5, None],  # missing volume becomes 0
        [1_700_000_060_000, 9, 9, 9, 9, 9],  # duplicate timestamp: first one wins
        [1_700_000_120_000, None, 1, 1, 1, 1],  # no open price: dropped
    ]
    df = data.candles_to_df(rows)
    assert len(df) == 2
    assert df.index.is_monotonic_increasing and str(df.index.tz) == "UTC"
    assert df["volume"].iloc[0] == 0.0
    assert df["open"].iloc[1] == 2.0
    assert data.candles_to_df([]) is None and data.candles_to_df(None) is None


def test_drop_unclosed_removes_only_the_forming_candle():
    df = make_df(range(1, 11), freq="1h", start="2026-01-01")  # last candle opens 09:00, closes 10:00
    forming = pd.Timestamp("2026-01-01 09:30", tz="UTC")
    assert len(data.drop_unclosed(df, "1h", forming)) == 9
    closed = pd.Timestamp("2026-01-01 10:00", tz="UTC")
    assert len(data.drop_unclosed(df, "1h", closed)) == 10  # closes exactly now: it is complete
    assert len(data.drop_unclosed(df, "1h", datetime(2026, 1, 1, 9, 30))) == 9  # naive time = UTC
    assert data.drop_unclosed(None, "1h", closed) is None


# ----------------------------------------------------------------------------- universe


def test_is_leveraged_token_detection():
    bases = {"BTC", "BTCUP", "ETH", "ETH3L", "JUP", "UP"}
    assert data.is_leveraged("BTCUP", bases) and data.is_leveraged("ETH3L", bases)
    assert not data.is_leveraged("JUP", bases)  # the underlying "J" does not exist
    assert not data.is_leveraged("UP", bases)  # a suffix alone is not a leveraged token
    assert not data.is_leveraged("BTC", bases)


# These tests pin the volume floor, so they do not depend on the default in config.py.
FLOOR = {"source": "demo", "min_quote_volume": 2_000_000}


def universe_fixture():
    tickers = {
        "BTC/USDT": tick(60000, 9e8, 1.5),
        "ETH/USDT": tick(3000, 5e8),
        "SOL/USDT": tick(150, 1e6),  # below the 2M floor pinned by FLOOR
        "DOGE/USDT": {"last": 0.1, "baseVolume": 4e7, "percentage": None},  # volume = 4e7 * 0.1
        "BTC/USDT:USDT": tick(60000, 1e9),  # perpetual swap
        "ETH/USDC": tick(3000, 5e8),  # other quote currency
        "USDC/USDT": tick(1.0, 9e9),  # stablecoin
        "BTCUP/USDT": tick(5, 9e7),  # leveraged token
        "BAD/USDT": {"last": None, "quoteVolume": 5e7},  # no price
        "OLD/USDT": tick(1, 5e7),  # delisted
        "FUT/USDT": tick(1, 5e7),  # not a spot market
    }
    markets = {s: {"spot": True, "active": True} for s in tickers}
    markets["OLD/USDT"]["active"] = False
    markets["FUT/USDT"]["spot"] = False
    return tickers, markets


def test_select_universe_filters_and_ranks():
    tickers, markets = universe_fixture()
    rows = data.select_universe(tickers, markets, load_config(None, FLOOR))
    assert [r.symbol for r in rows] == ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]
    assert rows[0].base == "BTC" and rows[0].change_pct == 1.5
    assert rows[2].quote_volume == pytest.approx(4e6) and rows[2].change_pct is None


def test_select_universe_top_n_watchlist_and_only_symbols():
    tickers, markets = universe_fixture()
    top1 = load_config(None, {**FLOOR, "top_n": 1})
    assert [r.symbol for r in data.select_universe(tickers, markets, top1)] == ["BTC/USDT"]

    watch = load_config(None, {**FLOOR, "top_n": 1, "watchlist": "SOL/USDT"})
    assert [r.symbol for r in data.select_universe(tickers, markets, watch)] == ["BTC/USDT", "SOL/USDT"]

    only = load_config(None, {**FLOOR, "only_symbols": "sol/usdt, eth/usdt"})
    assert [r.symbol for r in data.select_universe(tickers, markets, only)] == ["ETH/USDT", "SOL/USDT"]


# ----------------------------------------------------------------------------- live exchange (faked)


class FakeExchange:
    def __init__(self, tickers=None, timeframes=("1h", "4h"), load_error=None):
        self.timeframes = {tf: tf for tf in timeframes}
        self.rateLimit = 0
        self._tickers = tickers if tickers is not None else {"BTC/USDT": tick(60000, 9e8), "ETH/USDT": tick(3000, 5e8)}
        self.markets = {s: {"spot": True, "active": True} for s in self._tickers}
        self.load_error = load_error
        self.ohlcv_calls = 0
        self.script = []  # exceptions (raised) or row lists (returned), consumed in order

    def load_markets(self):
        if self.load_error:
            raise self.load_error
        return self.markets

    def fetch_tickers(self):
        return self._tickers

    def fetch_ohlcv(self, symbol, timeframe, limit=None):
        self.ohlcv_calls += 1
        step = self.script.pop(0) if self.script else self.fresh_rows(getattr(self, "now", None))
        if isinstance(step, Exception):
            raise step
        return step

    @staticmethod
    def fresh_rows(now=None, n=5, span_ms=3_600_000):
        """Hourly candles ending with the one still forming at `now`, like a real exchange returns."""
        now = now or datetime.now(timezone.utc)
        boundary = int(now.timestamp() * 1000) // span_ms * span_ms
        return [[boundary - (n - 1 - i) * span_ms, 1, 2, 0.5, 1.5, 10] for i in range(n)]


def exchange_cfg(names, **extra):
    return load_config(None, {"exchanges": names, "fetch": {"request_delay_ms": 0, "retries": 3}, **extra})


def test_connect_falls_back_to_the_next_exchange(monkeypatch):
    monkeypatch.setattr(ccxt, "okx", lambda params: FakeExchange(load_error=ccxt.NetworkError("down")))
    monkeypatch.setattr(ccxt, "kucoin", lambda params: FakeExchange())
    source = data.ExchangeSource(exchange_cfg("okx,kucoin"))
    source.connect()
    assert source.name == "kucoin"
    assert [t.symbol for t in source.fetch_universe()] == ["BTC/USDT", "ETH/USDT"]


def test_connect_skips_an_exchange_without_the_timeframe(monkeypatch):
    monkeypatch.setattr(ccxt, "okx", lambda params: FakeExchange(timeframes=("1h",)))  # no 4h
    monkeypatch.setattr(ccxt, "kucoin", lambda params: FakeExchange())
    source = data.ExchangeSource(exchange_cfg("okx,kucoin"))
    source.connect()
    assert source.name == "kucoin"


def test_connect_error_names_every_failed_exchange(monkeypatch):
    monkeypatch.setattr(ccxt, "okx", lambda params: FakeExchange(load_error=ccxt.NetworkError("timeout")))
    monkeypatch.setattr(ccxt, "kucoin", lambda params: FakeExchange(load_error=ccxt.ExchangeNotAvailable("maintenance")))
    with pytest.raises(data.ScannerError) as err:
        data.ExchangeSource(exchange_cfg("okx,kucoin")).connect()
    text = str(err.value)
    assert "No exchange reachable" in text and "okx" in text and "kucoin" in text


def test_connect_rejects_an_unknown_exchange_id():
    with pytest.raises(data.ScannerError, match="nosuchexchange"):
        data.ExchangeSource(exchange_cfg("nosuchexchange")).connect()


@pytest.fixture
def live(monkeypatch):
    fake = FakeExchange()
    monkeypatch.setattr(ccxt, "okx", lambda params: fake)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)  # no real waiting in tests
    source = data.ExchangeSource(exchange_cfg("okx"))
    source.connect()
    fake.ohlcv_calls = 0  # connect() fetched one probe series; the tests below count their own calls
    return source, fake


def test_fetch_ohlcv_retries_transient_network_errors(live):
    source, fake = live
    fake.script = [ccxt.NetworkError("blip"), ccxt.RequestTimeout("slow")]
    df = source.fetch_ohlcv("BTC/USDT", "1h", 100)
    assert df is not None and len(df) == 5 and fake.ohlcv_calls == 3


def test_fetch_ohlcv_gives_up_after_the_retry_budget(live):
    source, fake = live
    fake.script = [ccxt.RateLimitExceeded("429")] * 5
    assert source.fetch_ohlcv("BTC/USDT", "1h", 100) is None
    assert fake.ohlcv_calls == 3  # retries = 3


def test_fetch_ohlcv_does_not_retry_a_bad_symbol(live):
    source, fake = live
    fake.script = [ccxt.BadSymbol("no such market")]
    assert source.fetch_ohlcv("NOPE/USDT", "1h", 100) is None
    assert fake.ohlcv_calls == 1


def test_make_source_picks_demo_or_exchange(cfg):
    from scanner.demo import DemoSource

    assert isinstance(data.make_source(cfg), DemoSource)
    assert isinstance(data.make_source(load_config(None)), data.ExchangeSource)
