from pathlib import Path

import pytest

from scanner.config import DEFAULTS, ConfigError, deep_merge, load_config

PROJECT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_defaults_are_valid_and_self_consistent():
    cfg = load_config(None)
    assert cfg["primary_timeframe"] in cfg["timeframes"]
    assert set(cfg["timeframe_weights"]) >= set(cfg["timeframes"])
    assert cfg["rating"]["moderate"] > cfg["min_score"] and cfg["rating"]["strong"] > cfg["rating"]["moderate"]


def test_load_config_does_not_mutate_the_defaults():
    load_config(None, {"risk": {"atr_stop_mult": 9.0}, "timeframes": "15m"})
    assert DEFAULTS["risk"]["atr_stop_mult"] == 1.5 and DEFAULTS["timeframes"] == ["1h", "4h"]


def test_yaml_merges_deeply_and_overrides_win(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("risk:\n  atr_stop_mult: 2.0\ntop_n: 50\nmin_score: 4\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["risk"] == {"atr_stop_mult": 2.0, "rr_targets": [1.5, 3.0]}  # sibling key survives
    assert cfg["top_n"] == 50
    cfg = load_config(path, {"top_n": 10, "min_score": None})  # None means "not given"
    assert cfg["top_n"] == 10 and cfg["min_score"] == 4


def test_deep_merge_replaces_non_dicts_and_copies():
    base = {"a": {"b": 1, "c": [1]}, "d": 1}
    merged = deep_merge(base, {"a": {"c": [2]}, "d": {"x": 1}})
    assert merged == {"a": {"b": 1, "c": [2]}, "d": {"x": 1}} and base["a"]["c"] == [1]


def test_comma_strings_become_clean_lists():
    cfg = load_config(None, {"timeframes": "15m, 1h", "only_symbols": "btc/usdt,eth/usdt", "watchlist": ""})
    assert cfg["timeframes"] == ["15m", "1h"]
    assert cfg["only_symbols"] == ["BTC/USDT", "ETH/USDT"] and cfg["watchlist"] == []


def test_primary_timeframe_falls_back_to_the_first_one():
    assert load_config(None, {"timeframes": "15m"})["primary_timeframe"] == "15m"
    assert load_config(None, {"timeframes": "15m,4h", "primary_timeframe": "4h"})["primary_timeframe"] == "4h"


def test_exchange_aliases_are_translated_and_deduplicated():
    cfg = load_config(None, {"exchanges": "OKX, gateio, gate, huobi"})
    assert cfg["exchanges"] == ["okx", "gate", "htx"]


@pytest.mark.parametrize(
    "bad",
    [
        {"timeframes": "7x"},
        {"timeframes": []},
        {"directions": ["sideways"]},
        {"directions": []},
        {"top_n": 0},
        {"min_score": 0},
        {"min_candles": 10},
        {"candles": 50, "min_candles": 100},
        {"source": "magic"},
        {"counter_trend_factor": 0},
        {"counter_trend_factor": 1.5},
        {"confluence_bonus": -1},
        {"fetch": {"workers": 0}},
        {"exchanges": []},
        {"telegram": {"enabled": "maybe"}},
    ],
)
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ConfigError):
        load_config(None, bad)


@pytest.mark.parametrize(
    "given, expected",
    [("auto", "auto"), ("OFF", False), ("on", True), (True, True), (False, False)],
)
def test_telegram_enabled_accepts_friendly_values(given, expected):
    assert load_config(None, {"telegram": {"enabled": given}})["telegram"]["enabled"] == expected


def test_unreadable_files_give_config_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not parse"):
        load_config(broken)
    listy = tmp_path / "list.yaml"
    listy.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(listy)
    assert load_config(_empty(tmp_path))["top_n"] == DEFAULTS["top_n"]  # an empty file is fine


def _empty(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    return path


def test_shipped_config_yaml_loads_and_only_touches_known_keys():
    cfg = load_config(PROJECT_CONFIG)
    base = load_config(None)
    assert cfg["exchanges"] == ["okx", "kucoin", "gate", "bitget", "kraken"]
    assert cfg["output"]["display_timezone"] == "Asia/Dhaka"

    def unknown(shipped, defaults, prefix=""):
        found = []
        for key, value in shipped.items():
            if key not in defaults:
                found.append(prefix + key)
            elif isinstance(value, dict) and isinstance(defaults[key], dict):
                found += unknown(value, defaults[key], f"{prefix}{key}.")
        return found

    import yaml

    shipped = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    assert unknown(shipped, DEFAULTS) == []  # a typo'd key in config.yaml would silently do nothing
    assert cfg["top_n"] == base["top_n"]
