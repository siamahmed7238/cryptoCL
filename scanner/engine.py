"""Scan engine: fetch candles -> analyze each timeframe -> score -> rank."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .data import ScannerError, Ticker, drop_unclosed, is_pegged, is_stale, make_source
from .indicators import timeframe_seconds
from .signals import BEAR, BULL, TimeframeAnalysis, analyze_timeframe

log = logging.getLogger("scanner.engine")

MOOD_RISK_ON = 60.0  # % of coins above EMA50 at or over which the market counts as risk-on
MOOD_RISK_OFF = 40.0  # ... and at or below which it counts as risk-off

# A coin is only a "setup" if something *happened* (an event). Trend, ADX, relative strength and
# RSI extremes describe a state: they add confirmation but can never qualify a coin on their own.
EVENT_SIGNALS = frozenset(
    {"volume_spike", "breakout", "squeeze_breakout", "rsi_reversal", "macd_cross", "ema_cross"}
)


# ----------------------------------------------------------------------------- data classes


def _clean(obj):
    """Make a structure JSON-safe: NaN / inf become None."""
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


@dataclass
class Score:
    direction: str
    score: float
    bull: float
    bear: float
    aligned: int  # timeframes that agree with `direction`
    tf_count: int
    bonus: float  # confluence bonus that was added
    factor: float  # 1.0, or the counter-trend factor that was applied


@dataclass
class Result:
    symbol: str
    base: str
    price: float
    change_24h: float | None
    quote_volume: float
    direction: str
    score: float
    rating: str
    bull: float
    bear: float
    aligned: int
    tf_count: int
    bonus: float
    factor: float
    stop: float | None
    targets: list[float]
    risk_pct: float | None
    signals: list[dict]
    timeframes: dict[str, TimeframeAnalysis]

    def to_dict(self) -> dict:
        return _clean(asdict(self))


@dataclass
class ScanOutput:
    generated_at: str
    source: str
    quote: str
    timeframes: list[str]
    primary_timeframe: str
    universe_size: int
    scanned: int
    failed: int
    duration_s: float
    setups_bull: int
    setups_bear: int
    overview: dict
    results: list[Result] = field(default_factory=list)
    pegged: int = 0  # coins left out because their price stayed flat (stablecoins, pegged tokens)

    def to_dict(self) -> dict:
        return _clean(asdict(self))


# ----------------------------------------------------------------------------- scoring


def score_symbol(analyses: dict[str, TimeframeAnalysis], cfg: dict) -> Score | None:
    """Combine per-timeframe signal weights into one directional score.

    Per-timeframe bull/bear totals are averaged with the timeframe weights, so the score
    means the same thing whether 1, 2 or 3 timeframes are configured:

        score = (|bull - bear| + confluence bonus) x counter-trend factor
    """
    if not analyses:
        return None
    weights = cfg["timeframe_weights"]
    total_weight = sum(float(weights.get(tf, 1.0)) for tf in analyses)
    if total_weight <= 0:
        return None
    bull = sum(float(weights.get(tf, 1.0)) * a.bull for tf, a in analyses.items()) / total_weight
    bear = sum(float(weights.get(tf, 1.0)) * a.bear for tf, a in analyses.items()) / total_weight
    if bull == bear:
        return None
    direction = BULL if bull > bear else BEAR
    if not any(
        s.name in EVENT_SIGNALS and s.direction == direction
        for a in analyses.values()
        for s in a.signals
    ):
        return None  # only state signals (trend / ADX / ...): nothing fresh to act on
    sign = 1.0 if direction == BULL else -1.0
    net = abs(bull - bear)

    n = len(analyses)
    aligned = sum(1 for a in analyses.values() if a.net * sign >= 1.0)
    bonus = 0.0
    if n >= 2 and aligned >= 2:
        bonus = float(cfg["confluence_bonus"]) * (aligned - 1) / (n - 1)

    factor = 1.0
    if n >= 2:  # a trade against the highest timeframe's trend is worth less
        top_trend = analyses[max(analyses, key=timeframe_seconds)].trend
        if (direction == BULL and top_trend == "down") or (direction == BEAR and top_trend == "up"):
            factor = float(cfg["counter_trend_factor"])

    return Score(
        direction=direction,
        score=round((net + bonus) * factor, 2),
        bull=round(bull, 2),
        bear=round(bear, 2),
        aligned=aligned,
        tf_count=n,
        bonus=round(bonus, 2),
        factor=factor,
    )


def rating_for(score: float, cfg: dict) -> str:
    if score >= float(cfg["rating"]["strong"]):
        return "STRONG"
    if score >= float(cfg["rating"]["moderate"]):
        return "MODERATE"
    return "WATCH"


def risk_levels(price: float, atr: float | None, direction: str, risk_cfg: dict):
    """ATR-based reference levels. Returns (stop, targets, risk_pct) or (None, [], None)."""
    if not atr or atr <= 0 or not price or price <= 0:
        return None, [], None
    dist = atr * float(risk_cfg["atr_stop_mult"])
    sign = 1.0 if direction == BULL else -1.0
    stop = price - sign * dist
    if stop <= 0:
        return None, [], None
    targets = [price + sign * dist * float(r) for r in risk_cfg["rr_targets"]]
    return stop, [t for t in targets if t > 0], dist / price * 100.0


def _flatten_signals(analyses: dict[str, TimeframeAnalysis], cfg: dict) -> list[dict]:
    weights = cfg["timeframe_weights"]
    rows = []
    for tf, analysis in analyses.items():
        tf_weight = float(weights.get(tf, 1.0))
        for sig in analysis.signals:
            rows.append(
                {
                    "tf": tf,
                    "name": sig.name,
                    "direction": sig.direction,
                    "weight": round(sig.weight * tf_weight, 3),
                    "detail": sig.detail,
                }
            )
    rows.sort(key=lambda r: r["weight"], reverse=True)
    return rows


def build_result(ticker: Ticker, analyses: dict[str, TimeframeAnalysis], change: float | None, cfg: dict):
    """Score one coin; returns a Result (any score) or None when signals cancel out."""
    sc = score_symbol(analyses, cfg)
    if sc is None:
        return None
    primary = analyses.get(cfg["primary_timeframe"]) or next(iter(analyses.values()))
    stop, targets, risk_pct = risk_levels(ticker.price, primary.atr, sc.direction, cfg["risk"])
    return Result(
        symbol=ticker.symbol,
        base=ticker.base,
        price=ticker.price,
        change_24h=change,
        quote_volume=ticker.quote_volume,
        direction=sc.direction,
        score=sc.score,
        rating=rating_for(sc.score, cfg),
        bull=sc.bull,
        bear=sc.bear,
        aligned=sc.aligned,
        tf_count=sc.tf_count,
        bonus=sc.bonus,
        factor=sc.factor,
        stop=stop,
        targets=targets,
        risk_pct=risk_pct,
        signals=_flatten_signals(analyses, cfg),
        timeframes=analyses,
    )


# ----------------------------------------------------------------------------- fetching


def _change_pct(df: pd.DataFrame | None, timeframe: str, hours: int = 24) -> float | None:
    bars = max(1, int(hours * 3600 / timeframe_seconds(timeframe)))
    if df is None or len(df) <= bars:
        return None
    then = float(df["close"].iloc[-1 - bars])
    return (float(df["close"].iloc[-1]) / then - 1.0) * 100.0 if then else None


def _fetch_btc(source, cfg: dict, now) -> dict[str, pd.DataFrame]:
    """BTC candles per timeframe: used for relative strength and the market overview."""
    out: dict[str, pd.DataFrame] = {}
    symbol = f"BTC/{cfg['quote']}"
    for tf in cfg["timeframes"]:
        try:
            df = drop_unclosed(source.fetch_ohlcv(symbol, tf, cfg["candles"]), tf, now)
        except Exception as exc:  # noqa: BLE001 - BTC data is optional
            log.warning("BTC candles unavailable for %s: %s", tf, exc)
            continue
        if is_stale(df, tf, now, cfg["max_stale_bars"]):
            log.warning("BTC candles for %s are missing or too old: skipped", tf)
            continue
        out[tf] = df
    if not out:
        log.warning("no BTC candles: relative-strength signals and the BTC overview are disabled")
    return out


class PeggedAsset(Exception):
    """A coin whose price stays flat (a stablecoin or another pegged token): there is nothing to scan."""


def _scan_symbol(source, ticker: Ticker, cfg: dict, now, btc_closes: dict):
    """Fetch + analyze every timeframe of one coin. Returns (analyses, change_24h)."""
    analyses: dict[str, TimeframeAnalysis] = {}
    frames: dict[str, pd.DataFrame | None] = {}
    primary_df = None
    for tf in cfg["timeframes"]:
        df = drop_unclosed(source.fetch_ohlcv(ticker.symbol, tf, cfg["candles"]), tf, now)
        if is_stale(df, tf, now, cfg["max_stale_bars"]):
            df = None  # halted market, delisted pair or frozen feed: old candles are not a fresh signal
        frames[tf] = df
        if tf == cfg["primary_timeframe"]:
            primary_df = df
        analysis = analyze_timeframe(
            df, tf, cfg, btc_close=btc_closes.get(tf), is_btc=(ticker.base == "BTC")
        )
        if analysis is not None:
            analyses[tf] = analysis
    longest = max(cfg["timeframes"], key=timeframe_seconds)  # the longest window shows a flat price best
    if is_pegged(frames.get(longest), longest, float(cfg["peg_range_pct"])):
        raise PeggedAsset(ticker.symbol)
    change = ticker.change_pct
    if change is None:
        change = _change_pct(primary_df, cfg["primary_timeframe"])
    return analyses, change


# ----------------------------------------------------------------------------- overview


def build_overview(scanned: list, btc_dfs: dict, cfg: dict) -> dict:
    """Market snapshot. `scanned` = [(ticker, analyses, change_24h), ...]."""
    primary = cfg["primary_timeframe"]
    above, uptrend, downtrend, counted = 0, 0, 0, 0
    movers = []
    for ticker, analyses, change in scanned:
        analysis = analyses.get(primary) or next(iter(analyses.values()))
        if analysis.above_ema50 is not None:
            counted += 1
            above += 1 if analysis.above_ema50 else 0
        uptrend += 1 if analysis.trend == "up" else 0
        downtrend += 1 if analysis.trend == "down" else 0
        if change is not None:
            movers.append({"symbol": ticker.symbol, "change_24h": round(change, 2)})

    breadth = above / counted * 100.0 if counted else None
    total = len(scanned)
    if breadth is None:
        mood = "unknown"
    elif breadth >= MOOD_RISK_ON:
        mood = "risk-on"
    elif breadth <= MOOD_RISK_OFF:
        mood = "risk-off"
    else:
        mood = "neutral"

    btc = None
    btc_df = btc_dfs.get(primary)
    if btc_df is not None:
        analysis = analyze_timeframe(btc_df, primary, cfg, is_btc=True)
        if analysis is not None:
            btc = {
                "price": analysis.close,
                "change_24h": _change_pct(btc_df, primary),
                "trend": analysis.trend,
                "rsi": analysis.rsi,
            }

    movers.sort(key=lambda m: m["change_24h"], reverse=True)
    return {
        "mood": mood,
        "breadth_above_ema50_pct": breadth,
        "uptrend_pct": uptrend / total * 100.0 if total else None,
        "downtrend_pct": downtrend / total * 100.0 if total else None,
        "btc": btc,
        "top_gainers": movers[:5],
        "top_losers": list(reversed(movers[-5:])) if movers else [],
        "data_as_of": _data_as_of(scanned, btc_dfs, cfg),
    }


def _data_as_of(scanned: list, btc_dfs: dict, cfg: dict) -> str | None:
    """Close time (ISO, UTC) of the newest closed primary-timeframe candle: shows how fresh the data is."""
    primary = cfg["primary_timeframe"]
    opened = []
    btc_df = btc_dfs.get(primary)
    if btc_df is not None and len(btc_df) > 0:
        opened.append(btc_df.index[-1])
    for _ticker, analyses, _change in scanned:
        analysis = analyses.get(primary)
        if analysis is not None:
            opened.append(pd.Timestamp(analysis.candle_time))
    if not opened:
        return None
    closed = max(opened) + pd.Timedelta(seconds=timeframe_seconds(primary))
    return closed.isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- main entry


def run_scan(cfg: dict, source=None, now: datetime | None = None) -> ScanOutput:
    """Run a full scan and return ranked results. `source` is injectable for tests."""
    started = time.monotonic()
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    if source is None:
        source = make_source(cfg, now=now)
    source.connect()
    universe = source.fetch_universe()
    if not universe:
        raise ScannerError(
            "No coins matched the filters. Check quote, min_quote_volume, only_symbols and exclude_non_crypto."
        )
    log.info("scanning %d coins on %s, timeframes %s", len(universe), source.name, cfg["timeframes"])

    btc_dfs = _fetch_btc(source, cfg, now)
    btc_closes = {tf: df["close"] for tf, df in btc_dfs.items()}

    outcomes: dict[str, tuple] = {}
    failed = pegged = 0
    with ThreadPoolExecutor(max_workers=max(1, int(cfg["fetch"]["workers"]))) as pool:
        futures = {pool.submit(_scan_symbol, source, t, cfg, now, btc_closes): t for t in universe}
        for done, future in enumerate(as_completed(futures), start=1):
            ticker = futures[future]
            analyses, change, left_out = {}, None, False
            try:
                analyses, change = future.result()
            except PeggedAsset:
                left_out = True  # on purpose, so it is not counted as a data failure
                pegged += 1
                log.debug("skipping %s: price stayed flat (stablecoin or pegged token)", ticker.symbol)
            except Exception as exc:  # noqa: BLE001 - one bad coin must not stop the scan
                log.debug("skipping %s: %s", ticker.symbol, exc)
            if analyses:
                outcomes[ticker.symbol] = (ticker, analyses, change)
            elif not left_out:
                failed += 1
            if done % 25 == 0 or done == len(universe):
                log.info("progress %d/%d", done, len(universe))

    if not outcomes:
        flat = f" {pegged} coin(s) were left out because their price stayed flat (see peg_range_pct)." if pegged else ""
        raise ScannerError(
            "Could not get candle data for any coin (the exchange may be blocking or rate-limiting "
            "this server, or serving old candles)." + flat
        )

    scanned = [outcomes[t.symbol] for t in universe if t.symbol in outcomes]  # stable order
    min_score = float(cfg["min_score"])
    allowed = set(cfg["directions"])

    results: list[Result] = []
    for ticker, analyses, change in scanned:
        result = build_result(ticker, analyses, change, cfg)
        if result and result.direction in allowed and result.score >= min_score:
            results.append(result)
    results.sort(key=lambda r: (-r.score, -r.quote_volume))

    setups_bull = sum(1 for r in results if r.direction == BULL)
    setups_bear = sum(1 for r in results if r.direction == BEAR)
    results = results[: int(cfg["max_results"])]

    return ScanOutput(
        generated_at=now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        source=source.name,
        quote=cfg["quote"],
        timeframes=list(cfg["timeframes"]),
        primary_timeframe=cfg["primary_timeframe"],
        universe_size=len(universe),
        scanned=len(scanned),
        failed=failed,
        duration_s=round(time.monotonic() - started, 1),
        setups_bull=setups_bull,
        setups_bear=setups_bear,
        overview=build_overview(scanned, btc_dfs, cfg),
        results=results,
        pegged=pegged,
    )
