"""Configuration: built-in defaults, YAML overrides, CLI overrides, validation."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .indicators import timeframe_seconds


class ConfigError(ValueError):
    """Invalid or unreadable configuration."""


# Older / common spellings -> the id ccxt actually uses.
EXCHANGE_ALIASES = {"gateio": "gate", "huobi": "htx"}


DEFAULTS: dict[str, Any] = {
    "source": "exchange",  # "exchange" (live) or "demo" (offline synthetic data)
    "exchanges": ["okx", "kucoin", "gate", "bitget", "kraken"],  # tried in this order
    "quote": "USDT",
    "top_n": 120,
    "min_quote_volume": 1_000_000,
    # Never scanned: a flat or copied price carries no signal of its own.
    "exclude_bases": [
        # stablecoins and fiat
        "USDC", "FDUSD", "TUSD", "USDP", "DAI", "USDD", "PYUSD", "EUR", "AEUR", "USDE", "USD1", "XUSD",
        "BUSD", "UST", "USDT", "RLUSD", "USDG", "USDS", "GUSD", "LUSD", "FRXUSD", "EURC", "USDY", "USDB",
        "USDX", "SUSD", "USD0", "USDT0", "BFUSD", "USDF", "USDM", "USDL", "AUSD",
        # gold-backed tokens (they follow the gold price, not the crypto market)
        "XAUT", "PAXG", "XAUM",
        # wrapped or staked copies of BTC / ETH / SOL / BNB (they only repeat the coin they wrap)
        "WBTC", "CBBTC", "GTBTC", "LBTC", "WETH", "STETH", "WSTETH", "BETH", "WBETH", "WEETH", "EETH",
        "RETH", "CBETH", "METH", "JITOSOL", "MSOL", "BNSOL", "WBNB",
    ],
    # Tokenised shares / ETFs and commodity tokens are not crypto: skip them (OKX and KuCoin label them
    # exactly; other exchanges are matched by name, best effort).
    "exclude_non_crypto": True,
    # A coin whose closing price stayed inside this % band over the whole candle window is pegged
    # (a stablecoin we do not know yet) and is skipped. 0 switches the check off.
    "peg_range_pct": 1.0,
    "watchlist": [],
    "only_symbols": [],
    "timeframes": ["1h", "4h"],
    "primary_timeframe": "1h",
    "timeframe_weights": {"1h": 1.0, "4h": 1.5},
    "candles": 250,
    "min_candles": 100,
    "max_stale_bars": 3,  # skip a coin whose newest closed candle finished more than this many candles ago
    "min_score": 3.0,
    "rating": {"moderate": 4.5, "strong": 6.5},
    "directions": ["bull", "bear"],
    "confluence_bonus": 1.0,  # added when several timeframes agree on the direction
    "counter_trend_factor": 0.8,  # score multiplier when trading against the top timeframe trend
    "max_results": 30,
    "indicators": {
        "rsi_period": 14,
        "ema_fast": 9,
        "ema_slow": 21,
        "ema_mid": 50,
        "ema_long": 200,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "bb_period": 20,
        "bb_std": 2.0,
        "kc_mult": 1.5,
        "atr_period": 14,
        "adx_period": 14,
        "volume_period": 20,
        "donchian_period": 20,
    },
    "signals": {
        "cross_lookback": 2,
        "volume_spike_ratio": 3.0,
        "volume_spike_min_move_pct": 0.5,
        "breakout_volume_confirm": 1.5,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "squeeze_min_bars": 10,
        "squeeze_recent_bars": 5,
        "adx_threshold": 25,
        "rel_strength_lookback": 24,
        "rel_strength_pct": 3.0,
    },
    "weights": {
        "volume_spike": 1.5,
        "breakout": 2.0,
        "breakout_volume_bonus": 1.0,
        "squeeze_breakout": 2.0,
        "rsi_reversal": 1.5,
        "rsi_extreme": 0.5,
        "macd_cross": 1.0,
        "ema_cross": 1.0,
        "trend": 1.0,
        "adx": 0.5,
        "rel_strength": 1.0,
    },
    "risk": {"atr_stop_mult": 1.5, "rr_targets": [1.5, 3.0]},
    "fetch": {"workers": 6, "request_delay_ms": 150, "retries": 3, "timeout_ms": 20000},
    "output": {"dir": "reports", "detail_count": 8, "display_timezone": "Asia/Dhaka"},
    "telegram": {
        "enabled": "auto",  # auto = on when TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID exist
        "min_score": 4.5,
        "max_alerts": 8,
        "cooldown_hours": 6,
        "rearm_delta": 2.0,
        "state_file": "state/alerts.json",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Return `base` updated with `override` (dicts merge recursively, other values replace)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _as_list(value: Any, name: str) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise ConfigError(f"'{name}' must be a list")


def _as_bool(value: Any, name: str) -> bool:
    """YAML gives real booleans; also accept the words people type ("yes", "off")."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "yes", "on"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "no", "off"}:
        return False
    raise ConfigError(f"'{name}' must be true or false")


def _normalize(cfg: dict) -> dict:
    if cfg["source"] not in {"exchange", "demo"}:
        raise ConfigError("source must be 'exchange' or 'demo'")

    cfg["timeframes"] = [str(t) for t in _as_list(cfg["timeframes"], "timeframes")]
    if not cfg["timeframes"]:
        raise ConfigError("timeframes must contain at least one entry, e.g. [1h, 4h]")
    for tf in cfg["timeframes"]:
        try:
            timeframe_seconds(tf)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    if cfg["primary_timeframe"] not in cfg["timeframes"]:
        cfg["primary_timeframe"] = cfg["timeframes"][0]

    names = [str(e).strip().lower() for e in _as_list(cfg["exchanges"], "exchanges")]
    cfg["exchanges"] = list(dict.fromkeys(EXCHANGE_ALIASES.get(n, n) for n in names))
    if cfg["source"] == "exchange" and not cfg["exchanges"]:
        raise ConfigError("exchanges must contain at least one exchange id (e.g. okx)")

    for key in ("watchlist", "only_symbols"):
        cfg[key] = [str(s).upper() for s in _as_list(cfg[key], key)]
    cfg["exclude_bases"] = [str(s).upper() for s in _as_list(cfg["exclude_bases"], "exclude_bases")]
    cfg["quote"] = str(cfg["quote"]).upper()

    directions = [str(d).lower() for d in _as_list(cfg["directions"], "directions")]
    if not directions or not set(directions) <= {"bull", "bear"}:
        raise ConfigError("directions must be a non-empty subset of [bull, bear]")
    cfg["directions"] = directions

    if int(cfg["top_n"]) < 1:
        raise ConfigError("top_n must be >= 1")
    if float(cfg["min_score"]) <= 0:
        raise ConfigError("min_score must be > 0")
    if int(cfg["min_candles"]) < 30:
        raise ConfigError("min_candles must be >= 30")
    if int(cfg["candles"]) < int(cfg["min_candles"]):
        raise ConfigError("candles must be >= min_candles")
    if int(cfg["max_stale_bars"]) < 1:
        raise ConfigError("max_stale_bars must be >= 1")
    cfg["exclude_non_crypto"] = _as_bool(cfg["exclude_non_crypto"], "exclude_non_crypto")
    if float(cfg["peg_range_pct"]) < 0:
        raise ConfigError("peg_range_pct must be >= 0 (0 switches the check off)")
    if int(cfg["fetch"]["workers"]) < 1:
        raise ConfigError("fetch.workers must be >= 1")
    if float(cfg["confluence_bonus"]) < 0:
        raise ConfigError("confluence_bonus must be >= 0")
    if not 0 < float(cfg["counter_trend_factor"]) <= 1:
        raise ConfigError("counter_trend_factor must be between 0 (exclusive) and 1")

    mode = cfg["telegram"]["enabled"]
    if isinstance(mode, str):
        lowered = mode.strip().lower()
        if lowered == "auto":
            cfg["telegram"]["enabled"] = "auto"
        elif lowered in {"true", "on", "yes"}:
            cfg["telegram"]["enabled"] = True
        elif lowered in {"false", "off", "no"}:
            cfg["telegram"]["enabled"] = False
        else:
            raise ConfigError("telegram.enabled must be auto, true or false")
    return cfg


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Defaults < YAML file < overrides (None values in `overrides` are ignored)."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        file = Path(path)
        if not file.exists():
            raise ConfigError(f"config file not found: {file}")
        try:
            with file.open(encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"could not parse {file}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{file} must contain a mapping at the top level")
        cfg = deep_merge(cfg, data)
    if overrides:
        cfg = deep_merge(cfg, _drop_none(overrides))
    return _normalize(cfg)


def _drop_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_none(v) for k, v in obj.items() if v is not None}
    return obj
