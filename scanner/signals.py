"""Signal detection: turns indicator values on the last closed candle into weighted signals."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from . import fmt
from .indicators import compute_indicators

BULL = "bull"
BEAR = "bear"


@dataclass
class Signal:
    name: str
    direction: str  # "bull" | "bear"
    weight: float
    detail: str


@dataclass
class TimeframeAnalysis:
    timeframe: str
    candle_time: str  # open time of the last *closed* candle (ISO, UTC)
    close: float
    rsi: float | None
    adx: float | None
    atr: float | None
    atr_pct: float | None
    vol_ratio: float | None
    trend: str  # "up" | "down" | "mixed"
    above_ema50: bool | None
    bull: float
    bear: float
    net: float
    signals: list[Signal] = field(default_factory=list)


def _num(value) -> float | None:
    """float(value), or None for missing / NaN / inf."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _ago(bars: int) -> str:
    if bars == 0:
        return ""
    return f", {bars} bar{'s' if bars > 1 else ''} ago"


def bars_since_cross(a: pd.Series, b, lookback: int, direction: str) -> int | None:
    """How many bars ago did `a` cross `b` (0 = on the last bar)?

    `b` may be a Series or a constant. Looks back `lookback` bars; returns None if
    there was no cross in that window. direction: "up" or "down".
    """
    window = a.iloc[-(lookback + 2):]
    if isinstance(b, pd.Series):
        other = b.iloc[-(lookback + 2):]
    else:
        other = pd.Series(float(b), index=window.index)
    diff = (window - other).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        prev, cur = diff[i - 1], diff[i]
        if direction == "up" and prev <= 0 < cur:
            return len(diff) - 1 - i
        if direction == "down" and prev >= 0 > cur:
            return len(diff) - 1 - i
    return None


def _recent_true(condition: pd.Series, lookback: int) -> int | None:
    """Bars since `condition` was last True within the last `lookback + 1` bars."""
    tail = condition.iloc[-(lookback + 1):].to_numpy()
    for i in range(len(tail) - 1, -1, -1):
        if bool(tail[i]):
            return len(tail) - 1 - i
    return None


def squeeze_release(ind: pd.DataFrame, sc: dict) -> pd.Series:
    """Volatility-squeeze releases, one value per bar: +1 upward, -1 downward, 0 none.

    A squeeze is "Bollinger Bands inside the Keltner Channel". A release needs a sustained squeeze
    (`squeeze_min_bars` in a row) that ended within the last `squeeze_recent_bars` bars, the squeeze
    being off now, and the close outside the Bollinger Band. The side the close left through gives
    the direction. Vectorised so the signal's base rate can be measured over a whole history.
    """
    on = ind["squeeze_on"].astype(float)
    min_bars = int(sc["squeeze_min_bars"])
    recent = int(sc["squeeze_recent_bars"])
    sustained = (on.rolling(min_bars, min_periods=min_bars).min() >= 1.0).astype(float)
    had_run = sustained.shift(1).rolling(recent, min_periods=1).max().fillna(0.0) > 0.0
    released = had_run & (on == 0.0)
    up = released & (ind["close"] > ind["bb_upper"])
    down = released & (ind["close"] < ind["bb_lower"])
    return up.astype(int) - down.astype(int)


def analyze_timeframe(
    df: pd.DataFrame,
    timeframe: str,
    cfg: dict,
    btc_close: pd.Series | None = None,
    is_btc: bool = False,
) -> TimeframeAnalysis | None:
    """Evaluate every signal rule on the last candle of `df` (which must be closed)."""
    if df is None or len(df) < max(int(cfg["min_candles"]), 30):
        return None

    p, sc, w = cfg["indicators"], cfg["signals"], cfg["weights"]
    ind = compute_indicators(df, p)
    last = ind.iloc[-1]
    price = float(last["close"])
    look = int(sc["cross_lookback"])
    signals: list[Signal] = []

    def add(name: str, direction: str, weight: float, detail: str) -> None:
        signals.append(Signal(name, direction, round(float(weight), 3), detail))

    # 1) Volume spike: unusual volume together with a real price move.
    vol_ratio = _num(last["vol_ratio"])
    if vol_ratio is not None and vol_ratio >= sc["volume_spike_ratio"]:
        open_ = float(last["open"])
        move = (price - open_) / open_ * 100 if open_ else 0.0
        if abs(move) >= sc["volume_spike_min_move_pct"]:
            weight = w["volume_spike"] * min(1.5, vol_ratio / sc["volume_spike_ratio"])
            add(
                "volume_spike",
                BULL if move > 0 else BEAR,
                weight,
                f"volume x{vol_ratio:.1f} of average, candle {move:+.1f}%",
            )

    # 2) Donchian breakout / breakdown, with a bonus when volume confirms it.
    up_k = _recent_true(ind["close"] > ind["don_high"], look)
    dn_k = _recent_true(ind["close"] < ind["don_low"], look)
    if up_k is not None or dn_k is not None:
        if up_k is not None and (dn_k is None or up_k <= dn_k):
            direction, k, level_series, word = BULL, up_k, ind["don_high"], "high"
        else:
            direction, k, level_series, word = BEAR, dn_k, ind["don_low"], "low"
        weight = w["breakout"]
        extra = ""
        vol_at_break = _num(ind["vol_ratio"].iloc[-(k + 1)])
        if vol_at_break is not None and vol_at_break >= sc["breakout_volume_confirm"]:
            weight += w["breakout_volume_bonus"]
            extra = f", volume x{vol_at_break:.1f}"
        level = _num(level_series.iloc[-(k + 1)])
        add(
            "breakout",
            direction,
            weight,
            f"closed beyond {p['donchian_period']}-bar {word} ({fmt.price(level)}){extra}{_ago(k)}",
        )

    # 3) Volatility squeeze (Bollinger inside Keltner) released by a close outside the band.
    release = int(squeeze_release(ind, sc).iloc[-1])
    if release > 0:
        add("squeeze_breakout", BULL, w["squeeze_breakout"],
            "volatility squeeze released upward (close above the Bollinger upper band)")
    elif release < 0:
        add("squeeze_breakout", BEAR, w["squeeze_breakout"],
            "volatility squeeze released downward (close below the Bollinger lower band)")

    # 4) RSI: reversal crosses (stronger) and extreme readings (weak, counter-trend).
    rsi_now = _num(last["rsi"])
    oversold, overbought = float(sc["rsi_oversold"]), float(sc["rsi_overbought"])
    k = bars_since_cross(ind["rsi"], oversold, look, "up")
    if k is not None:
        add("rsi_reversal", BULL, w["rsi_reversal"],
            f"RSI crossed back above {oversold:.0f} (now {fmt.num(rsi_now, 0)}){_ago(k)}")
    k = bars_since_cross(ind["rsi"], overbought, look, "down")
    if k is not None:
        add("rsi_reversal", BEAR, w["rsi_reversal"],
            f"RSI crossed back below {overbought:.0f} (now {fmt.num(rsi_now, 0)}){_ago(k)}")
    if rsi_now is not None:
        if rsi_now <= oversold:
            add("rsi_extreme", BULL, w["rsi_extreme"], f"RSI oversold ({rsi_now:.0f}), counter-trend")
        elif rsi_now >= overbought:
            add("rsi_extreme", BEAR, w["rsi_extreme"], f"RSI overbought ({rsi_now:.0f}), counter-trend")

    # 5) MACD / EMA crosses.
    for direction, way in ((BULL, "up"), (BEAR, "down")):
        verb = "above" if way == "up" else "below"
        k = bars_since_cross(ind["macd"], ind["macd_signal"], look, way)
        if k is not None:
            add("macd_cross", direction, w["macd_cross"], f"MACD crossed {verb} signal line{_ago(k)}")
        k = bars_since_cross(ind["ema_fast"], ind["ema_slow"], look, way)
        if k is not None:
            add("ema_cross", direction, w["ema_cross"],
                f"EMA{p['ema_fast']} crossed {verb} EMA{p['ema_slow']}{_ago(k)}")

    # 6) Trend stack: price vs medium and long EMA.
    ema_mid, ema_long = _num(last["ema_mid"]), _num(last["ema_long"])
    trend = "mixed"
    if ema_mid is not None and ema_long is not None:
        if price > ema_mid > ema_long:
            trend = "up"
            add("trend", BULL, w["trend"], f"price > EMA{p['ema_mid']} > EMA{p['ema_long']} (uptrend)")
        elif price < ema_mid < ema_long:
            trend = "down"
            add("trend", BEAR, w["trend"], f"price < EMA{p['ema_mid']} < EMA{p['ema_long']} (downtrend)")
    elif ema_mid is not None:
        trend = "up" if price > ema_mid else "down"

    # 7) ADX trend strength, in the direction of the dominant DI.
    adx_now, plus_di, minus_di = _num(last["adx"]), _num(last["plus_di"]), _num(last["minus_di"])
    if (
        adx_now is not None
        and adx_now >= sc["adx_threshold"]
        and plus_di is not None
        and minus_di is not None
        and plus_di != minus_di
    ):
        bullish = plus_di > minus_di
        add("adx", BULL if bullish else BEAR, w["adx"],
            f"ADX {adx_now:.0f}, {'+DI' if bullish else '-DI'} dominant")

    # 8) Relative strength against BTC over the last N bars.
    if btc_close is not None and not is_btc:
        n = int(sc["rel_strength_lookback"])
        if len(df) > n:
            btc = btc_close.reindex(df.index)
            btc_now, btc_then = _num(btc.iloc[-1]), _num(btc.iloc[-1 - n])
            coin_then = _num(df["close"].iloc[-1 - n])
            if btc_now and btc_then and coin_then:
                coin_ret = (price / coin_then - 1) * 100
                btc_ret = (btc_now / btc_then - 1) * 100
                diff = coin_ret - btc_ret
                if abs(diff) >= sc["rel_strength_pct"]:
                    add("rel_strength", BULL if diff > 0 else BEAR, w["rel_strength"],
                        f"{diff:+.1f}% vs BTC over {n} bars (coin {coin_ret:+.1f}%, BTC {btc_ret:+.1f}%)")

    bull = round(sum(s.weight for s in signals if s.direction == BULL), 3)
    bear = round(sum(s.weight for s in signals if s.direction == BEAR), 3)
    atr_now = _num(last["atr"])
    stamp = df.index[-1]
    return TimeframeAnalysis(
        timeframe=timeframe,
        candle_time=stamp.isoformat() if hasattr(stamp, "isoformat") else str(stamp),
        close=price,
        rsi=rsi_now,
        adx=adx_now,
        atr=atr_now,
        atr_pct=(atr_now / price * 100) if atr_now is not None and price else None,
        vol_ratio=vol_ratio,
        trend=trend,
        above_ema50=(price > ema_mid) if ema_mid is not None else None,
        bull=bull,
        bear=bear,
        net=round(bull - bear, 3),
        signals=signals,
    )
