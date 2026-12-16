"""Market-data layer: ticker universe selection, candle handling and the live exchange source."""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from . import __version__
from .indicators import timeframe_seconds

log = logging.getLogger("scanner.data")

# Sent with every request, so an exchange sees an honest, descriptive client instead of the HTTP
# library's default name (some firewalls refuse that default).
USER_AGENT = f"crypto-scanner/{__version__} (read-only market data)"


class ScannerError(RuntimeError):
    """Fatal, user-facing scanner error."""


@dataclass
class Ticker:
    symbol: str  # e.g. "SOL/USDT"
    base: str  # e.g. "SOL"
    price: float
    change_pct: float | None  # 24h change in percent
    quote_volume: float  # 24h volume in quote currency (USDT)


# ----------------------------------------------------------------------------- candles


def candles_to_df(rows) -> pd.DataFrame | None:
    """ccxt rows [[ms, o, h, l, c, v], ...] -> DataFrame indexed by UTC open time."""
    if rows is None or len(rows) == 0:
        return None
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.dropna(subset=["ts", "open", "high", "low", "close"])
    if df.empty:
        return None
    df["volume"] = df["volume"].fillna(0.0)
    df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    df = df.drop_duplicates("ts").sort_values("ts").set_index("ts")
    return df.astype(float)


def drop_unclosed(df: pd.DataFrame | None, timeframe: str, now) -> pd.DataFrame | None:
    """Exchanges include the still-forming candle; remove it so signals never repaint."""
    if df is None or df.empty:
        return df
    span = pd.Timedelta(seconds=timeframe_seconds(timeframe))
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    if df.index[-1] + span > now_ts:
        df = df.iloc[:-1]
    return df


def candle_age_bars(df: pd.DataFrame | None, timeframe: str, now) -> float | None:
    """How many candle lengths ago the newest candle in `df` finished (None when there is none)."""
    if df is None or df.empty:
        return None
    span = pd.Timedelta(seconds=timeframe_seconds(timeframe))
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    return (now_ts - (df.index[-1] + span)) / span


def is_stale(df: pd.DataFrame | None, timeframe: str, now, max_bars) -> bool:
    """True when there are no candles, or the newest closed one finished more than `max_bars` candles ago.

    A halted market, a delisted pair or a frozen feed keeps returning old candles. Analysing them
    would present old news as a fresh signal, so such data is treated as missing.
    """
    age = candle_age_bars(df, timeframe, now)
    return age is None or age > float(max_bars)


_PEG_MIN_BARS = 100
_PEG_MIN_WINDOW_S = 5 * 86400


def is_pegged(df: pd.DataFrame | None, timeframe: str, max_range_pct: float) -> bool:
    """True when the closing price stayed inside a narrow band for the whole window.

    That is a stablecoin or another pegged token: it has no direction to trade. On real data
    (OKX, 250 hourly candles) the three stablecoins moved 0.09 to 0.11% while the calmest real
    coin moved 9.5%, so the default band of 1% separates them with a wide margin. A short window
    proves nothing (a real coin can sit still for a day), so those are never flagged.
    """
    if df is None or max_range_pct <= 0 or len(df) < _PEG_MIN_BARS:
        return False
    if len(df) * timeframe_seconds(timeframe) < _PEG_MIN_WINDOW_S:
        return False
    close = df["close"]
    middle = float(close.median())
    if not middle > 0:
        return False
    return (float(close.max()) - float(close.min())) / middle * 100.0 < float(max_range_pct)


# ----------------------------------------------------------------------------- universe

_LEVERAGED_WORDS = ("UP", "DOWN", "BULL", "BEAR")
_LEVERAGED_RATIO = re.compile(r"^[A-Z0-9]+?[235][LS]$")  # BTC3L, ZEC5S, SOXL5L ...


def is_leveraged(base: str, all_bases: set[str]) -> bool:
    """True for exchange-made leveraged tokens.

    BTC3L / ZEC5S / SOXL5L (a 2, 3 or 5, then L or S) are recognised by their shape: on Gate that
    shape matched 432 listings and every one was a leveraged token. BTCUP / BTCDOWN only count
    when the underlying is listed too, so JUP stays safe.
    """
    if _LEVERAGED_RATIO.match(base):
        return True
    for suffix in _LEVERAGED_WORDS:
        if base.endswith(suffix) and len(base) > len(suffix):
            if base[: -len(suffix)] in all_bases:
                return True
    return False


# Tickers of the shares and ETFs that exchanges tokenise: the instruments OKX itself labels as
# tokenised stocks (category 3), plus a few seen on Gate. They are used only to recognise Gate's own
# <TICKER>G tokens (NVDAG, SPYG) when the exchange gives no usable label.
_STOCK_TICKERS = frozenset(
    """
    AAOI AAPL ABBV ACN ADBE ADI AEHR ALAB AMAT AMC AMD AMGN AMZN ANT APLD APP ARM ASML ASTS AVGO
    AXTI BAC BE BIDU BMNR BOT BRKB BSP BWET CAT CBRS CEG CGNX CIEN COHR COIN COST CRCL CRDO CRM CRWD
    CRWV CSCO CVNA CVX CYPH DDOG DELL DKNG DRAM EWJ EWT EWY EWZ FLEX FLNC FLY FWDI GE GEV GILD GLW
    GME GOOGL GPRO GS GTLB HIMS HOOD HPE HSBC HUT IBKR IBM INFQ INTC INTW IONQ IREN ISRG IVV IWM JNJ
    JPM KLAC KO KORU KSTR LITE LLY LRCX LUNR LYTE MARA MCD META MINIMAX MPWR MRK MRNA MRVL MSFT MSTR
    MSTU MU MUU MVLL NBIS NET NFLX NKE NOW NVDA NVDL NVO OKLO OKTA ONDS ORCL OSCR OUST PANW PDD PENG
    PEP PFE PLTR POET POPMART PURR PYPL QCOM QNT QQQ RAM RDDT RDW RIOT RIVN RKLB ROK SAMSUNG SECZ
    SHAZ SHEIN SHLD SHOP SIMO SKDD SKHY SKHYNIX SKUU SMCI SMH SNDK SNOW SNXX SOFI SONY SOXL SOXS
    SPCH SPCX SPY SQQQ STRC TEAM TEM TENCENT TER TLT TMF TQQQ TSEM TSLA TSLL TSM TTMI TTWO TWLO TWST
    TXN UNH URNM USAR USO UVXY VICR VOO VRT WDC WEN WMT XBI XIAOMI XLE XOM ZHIPU ZHONGJI
    """.split()
)
_STOCK_TOKEN_NAMES = frozenset({"SPCX", "SPCXX"})  # SpaceX tokens: they do not follow the <TICKER>G shape


def is_non_crypto_market(market: dict | None) -> bool:
    """True when the exchange's own market data says this is not a crypto coin.

    OKX gives every instrument a category (1 = crypto, 3 = tokenised shares and ETFs, 4 = commodities).
    KuCoin lists tokenised shares in its "Stocks" zone. Gate names them ("NVIDIA xStock", "Apple Ondo
    Tokenized"). A market without such a label counts as crypto.
    """
    info = (market or {}).get("info")
    if not isinstance(info, dict):
        return False
    category = info.get("instCategory")
    if category is not None and str(category).strip() not in ("", "1"):
        return True
    if str(info.get("market") or "").strip().lower() == "stocks":
        return True
    name = str(info.get("base_name") or "").lower()
    return "xstock" in name or "ondo tokenized" in name


def is_stock_token(base: str) -> bool:
    """Name check for tokenised shares that carry no label (Gate's NVDAG, SPYG, AAPLG ...)."""
    if base in _STOCK_TOKEN_NAMES:
        return True
    return len(base) > 2 and base.endswith("G") and base[:-1] in _STOCK_TICKERS


def _opt_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN check


def select_universe(raw_tickers: dict, markets: dict | None, cfg: dict) -> list[Ticker]:
    """Pick the coins to scan: spot pairs on the configured quote, ranked by 24h volume."""
    quote = cfg["quote"].upper()
    excluded = {b.upper() for b in cfg["exclude_bases"]}
    only = {s.upper() for s in cfg.get("only_symbols", [])}
    watch = {s.upper() for s in cfg.get("watchlist", [])}
    min_volume = float(cfg["min_quote_volume"])
    skip_non_crypto = bool(cfg.get("exclude_non_crypto", True))

    rows: list[Ticker] = []
    for symbol, tick in raw_tickers.items():
        if ":" in symbol or not symbol.upper().endswith("/" + quote):
            continue  # derivatives and other quote currencies
        if markets is not None:
            market = markets.get(symbol)
            if market is None or market.get("spot") is False or market.get("active") is False:
                continue
            if skip_non_crypto and is_non_crypto_market(market):
                continue  # tokenised shares, ETFs, commodities
        last = _opt_float(tick.get("last") if tick.get("last") is not None else tick.get("close"))
        volume = _opt_float(tick.get("quoteVolume"))
        if volume is None:
            base_volume = _opt_float(tick.get("baseVolume"))
            volume = base_volume * last if base_volume and last else None
        if not last or not volume or last <= 0:
            continue
        rows.append(
            Ticker(symbol, symbol.split("/")[0].upper(), last, _opt_float(tick.get("percentage")), volume)
        )

    all_bases = {r.base for r in rows}
    rows = [r for r in rows if r.base not in excluded and not is_leveraged(r.base, all_bases)]
    if skip_non_crypto:
        rows = [r for r in rows if not is_stock_token(r.base)]
    rows.sort(key=lambda r: r.quote_volume, reverse=True)

    if only:
        return [r for r in rows if r.symbol.upper() in only]

    chosen = [r for r in rows if r.quote_volume >= min_volume][: int(cfg["top_n"])]
    picked = {r.symbol for r in chosen}
    for row in rows:  # the watchlist is always scanned, whatever its volume
        if row.symbol.upper() in watch and row.symbol not in picked:
            chosen.append(row)
    return chosen


# ----------------------------------------------------------------------------- live exchange


class _Throttle:
    """Thread-safe spacing between request starts."""

    def __init__(self, interval_s: float):
        self.interval = interval_s
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)


class ExchangeSource:
    """Live data through ccxt, with automatic fallback to the next configured exchange."""

    def __init__(self, cfg: dict, now=None):
        self.cfg = cfg
        self.fetch_cfg = cfg["fetch"]
        self.names: list[str] = cfg["exchanges"]
        self.retries = max(1, int(self.fetch_cfg["retries"]))
        self.exchange = None
        self.name = "-"
        self._now = now  # injectable clock for tests; live runs use the real time
        self._ccxt = None
        self._tickers: dict = {}
        self._throttle = _Throttle(float(self.fetch_cfg["request_delay_ms"]) / 1000.0)

    def connect(self) -> None:
        import ccxt  # imported lazily so demo mode and unit tests need no exchange library

        self._ccxt = ccxt
        errors: dict[str, str] = {}
        for name in self.names:
            try:
                if not hasattr(ccxt, name):
                    raise ScannerError(f"ccxt has no exchange called '{name}'")
                # Public market data only. No API key is passed on purpose: with one, ccxt would also
                # call private endpoints (OKX, KuCoin) and a wrong or IP-restricted key would break the scan.
                exchange = getattr(ccxt, name)(
                    {
                        "enableRateLimit": False,  # we throttle ourselves (thread-safe)
                        "timeout": int(self.fetch_cfg["timeout_ms"]),
                        "userAgent": USER_AGENT,
                        "options": {"defaultType": "spot"},
                    }
                )
                log.info("connecting to %s ...", name)
                exchange.load_markets()
                supported = getattr(exchange, "timeframes", None) or {}
                missing = [tf for tf in self.cfg["timeframes"] if supported and tf not in supported]
                if missing:
                    raise ScannerError(f"timeframe(s) not supported: {', '.join(missing)}")
                tickers = exchange.fetch_tickers()
                if not tickers:
                    raise ScannerError("exchange returned no tickers")
                delay_ms = max(
                    float(self.fetch_cfg["request_delay_ms"]), float(getattr(exchange, "rateLimit", 0) or 0)
                )
                self._throttle.interval = delay_ms / 1000.0
                self._probe_candles(exchange, tickers)
            except Exception as exc:  # noqa: BLE001 - any failure means "try the next exchange"
                errors[name] = f"{type(exc).__name__}: {str(exc)[:160]}"
                log.warning("exchange %s unavailable: %s", name, errors[name])
                continue
            self.exchange, self.name, self._tickers = exchange, name, tickers
            log.info("using %s (%d tickers)", name, len(tickers))
            return
        detail = "; ".join(f"{k} -> {v}" for k, v in errors.items())
        raise ScannerError(f"No exchange reachable. {detail}")

    def _probe_candles(self, exchange, tickers: dict) -> None:
        """Fetch a few real candles before trusting an exchange.

        Markets and tickers can load while the candle endpoint is blocked, empty or frozen. Failing
        here moves on to the next exchange instead of failing the whole scan later.
        """
        universe = select_universe(tickers, exchange.markets, self.cfg)
        if not universe:
            return  # nothing to check; run_scan reports "No coins matched the filters"
        symbol, timeframe = universe[0].symbol, self.cfg["primary_timeframe"]
        df, error = self._fetch_candles(exchange, symbol, timeframe, 5)
        if df is None:
            raise ScannerError(f"candle check failed for {symbol} {timeframe}: {error or 'no candles returned'}")
        now = self._now or datetime.now(timezone.utc)
        if is_stale(drop_unclosed(df, timeframe, now), timeframe, now, self.cfg["max_stale_bars"]):
            raise ScannerError(
                f"candle check: {symbol} {timeframe} data is stale "
                f"(newest candle opened {df.index[-1]:%Y-%m-%d %H:%M} UTC)"
            )

    def fetch_universe(self) -> list[Ticker]:
        return select_universe(self._tickers, self.exchange.markets, self.cfg)

    def _fetch_candles(self, exchange, symbol: str, timeframe: str, limit: int):
        """Return (DataFrame or None, last error text). Retries network trouble and rate limits."""
        ccxt = self._ccxt
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self._throttle.wait()
            try:
                return candles_to_df(exchange.fetch_ohlcv(symbol, timeframe, limit=limit)), None
            except (ccxt.DDoSProtection, ccxt.RateLimitExceeded) as exc:
                last_error = exc
                time.sleep(1.5 * (2**attempt))
            except ccxt.NetworkError as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001 - bad symbol etc.: retrying will not help
                last_error = exc
                break
        text = None if last_error is None else f"{type(last_error).__name__}: {str(last_error)[:120]}"
        return None, text

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame | None:
        df, error = self._fetch_candles(self.exchange, symbol, timeframe, limit)
        if df is None and error:
            log.debug("giving up on %s %s: %s", symbol, timeframe, error)
        return df


def make_source(cfg: dict, now=None):
    """Return the configured data source (live exchange or offline demo)."""
    if cfg["source"] == "demo":
        from .demo import DemoSource

        return DemoSource(cfg, now=now)
    return ExchangeSource(cfg, now=now)
