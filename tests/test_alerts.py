import json
import logging
from datetime import timedelta
from pathlib import Path

import pytest
import requests

from scanner import alerts
from scanner.config import load_config
from tests.helpers import NOW, make_output, make_result

TOKEN = "123456:SECRET-TOKEN-VALUE"


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body or {}

    def json(self):
        return self._body


@pytest.fixture
def tg_cfg(tmp_path):
    cfg = load_config(None, {"source": "demo"})
    cfg["telegram"]["state_file"] = str(tmp_path / "alerts.json")
    return cfg


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(alerts.time, "sleep", lambda seconds: None)


@pytest.fixture
def posts(monkeypatch):
    """Records every Telegram call and answers 200, unless replies were queued in `posts.replies`."""

    class Recorder(list):
        replies: list = []

    recorder = Recorder()

    def fake_post(url, json=None, timeout=None):
        recorder.append({"url": url, "json": json})
        return recorder.replies.pop(0) if recorder.replies else FakeResponse()

    monkeypatch.setattr(alerts.requests, "post", fake_post)
    return recorder


def long_results(count=40):
    results = [make_result(f"C{i}/USDT", score=9.0) for i in range(count)]
    for r in results:
        r.signals = [
            {"tf": "1h", "name": "n" * 30 + str(j), "direction": r.direction, "weight": 1.0, "detail": ""}
            for j in range(6)
        ]
    return results


# ----------------------------------------------------------------------------- settings


def test_credentials_need_both_values(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert alerts.credentials() is None
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "  abc  ")
    assert alerts.credentials() is None
    monkeypatch.setenv("TELEGRAM_CHAT_ID", " 99 ")
    assert alerts.credentials() == ("abc", "99")


def test_enabled_modes(monkeypatch, tg_cfg):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert not alerts.is_enabled(tg_cfg)  # auto + no credentials
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    assert alerts.is_enabled(tg_cfg)  # auto + credentials
    tg_cfg["telegram"]["enabled"] = False
    assert not alerts.is_enabled(tg_cfg)  # switched off explicitly


# ----------------------------------------------------------------------------- selection and state


def test_select_alerts_applies_min_score_and_cap(tg_cfg):
    results = [make_result(f"C{i}/USDT", score=20.0 - i) for i in range(12)]
    picked = alerts.select_alerts(results, tg_cfg, {}, NOW)
    assert [r.symbol for r in picked] == [f"C{i}/USDT" for i in range(8)]  # max_alerts, order kept
    weak = [make_result("W/USDT", score=tg_cfg["telegram"]["min_score"] - 0.1)]
    assert alerts.select_alerts(weak, tg_cfg, {}, NOW) == []


def test_cooldown_suppresses_repeats_until_rearmed_or_expired(tg_cfg):
    sent = make_result(score=6.0)
    state = {}
    alerts.mark_sent(state, [sent], NOW)
    one_hour = NOW + timedelta(hours=1)
    assert alerts.select_alerts([sent], tg_cfg, state, one_hour) == []  # same setup, too soon
    stronger = make_result(score=6.0 + tg_cfg["telegram"]["rearm_delta"])
    assert alerts.select_alerts([stronger], tg_cfg, state, one_hour) == [stronger]  # clearly stronger
    assert alerts.select_alerts([sent], tg_cfg, state, NOW + timedelta(hours=7)) == [sent]  # cooldown over
    other_way = make_result(direction="bear", score=6.0)
    assert alerts.select_alerts([other_way], tg_cfg, state, one_hour) == [other_way]  # bear != bull


def test_corrupt_state_entries_do_not_block_alerts(tg_cfg):
    result = make_result(score=6.0)
    for bad in ({"AAA/USDT:bull": "garbage"}, {"AAA/USDT:bull": {"ts": "not a date"}}, {"AAA/USDT:bull": {}}):
        assert alerts.select_alerts([result], tg_cfg, bad, NOW) == [result]


def test_prune_state_drops_old_and_malformed_entries():
    state = {
        "fresh:bull": {"ts": (NOW - timedelta(hours=3)).isoformat(), "score": 5},
        "old:bull": {"ts": (NOW - timedelta(hours=60)).isoformat(), "score": 5},
        "junk:bull": "x",
        "nodate:bull": {"score": 1},
        "naive:bull": {"ts": (NOW - timedelta(hours=1)).replace(tzinfo=None).isoformat(), "score": 5},
    }
    assert set(alerts.prune_state(state, NOW, 6.0)) == {"fresh:bull", "naive:bull"}


def test_state_file_round_trip_and_bad_files(tmp_path):
    path = tmp_path / "deep" / "alerts.json"
    alerts.save_state(path, {"a:bull": {"ts": "2026-01-01T00:00:00+00:00", "score": 5.0}})
    assert alerts.load_state(path) == {"a:bull": {"ts": "2026-01-01T00:00:00+00:00", "score": 5.0}}
    path.write_text("{not json", encoding="utf-8")
    assert alerts.load_state(path) == {}
    path.write_text("[1, 2]", encoding="utf-8")
    assert alerts.load_state(path) == {}
    assert alerts.load_state(tmp_path / "missing.json") == {}


# ----------------------------------------------------------------------------- messages


def test_message_contents_and_html_escaping(tg_cfg):
    r = make_result("A<B/USDT")
    r.signals[0]["name"] = "x&y"
    (text, members), = alerts.build_chunks(make_output([r]), [r], tg_cfg)
    assert members == [r]
    assert "<b>A&lt;B/USDT</b>" in text and "x&amp;y" in text and "<b>A<B" not in text
    assert "2026-12-08 13:30 (Asia/Dhaka)" in text and "Stop 9.5000" in text and "T1 10.7500" in text
    assert "Not financial advice" in text and "DEMO" not in text


def test_demo_data_is_labelled_in_the_message(tg_cfg):
    r = make_result()
    (text, _), = alerts.build_chunks(make_output([r], source="demo (synthetic data)"), [r], tg_cfg)
    assert "DEMO DATA" in text


def test_long_alerts_are_split_under_telegrams_limit(tg_cfg):
    results = long_results()
    chunks = alerts.build_chunks(make_output(results), results, tg_cfg)
    assert len(chunks) > 1 and all(len(text) <= 4096 for text, _ in chunks)
    assert sorted(r.symbol for _, members in chunks for r in members) == sorted(r.symbol for r in results)


# ----------------------------------------------------------------------------- sending


def test_send_message_success_and_payload(creds, posts):
    assert alerts.send_message("hello", (TOKEN, "42")) is True
    call = posts[0]
    assert call["url"] == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert call["json"]["chat_id"] == "42" and call["json"]["parse_mode"] == "HTML"


def test_send_message_reports_http_errors_without_leaking_the_token(creds, posts, caplog):
    posts.replies = [FakeResponse(400, {"description": "Bad Request: chat not found"})]
    with caplog.at_level(logging.ERROR):
        assert alerts.send_message("hello", (TOKEN, "42")) is False
    assert "chat not found" in caplog.text and TOKEN not in caplog.text


def test_network_errors_never_log_the_token(creds, monkeypatch, caplog):
    def explode(url, json=None, timeout=None):
        raise requests.ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendMessage")

    monkeypatch.setattr(alerts.requests, "post", explode)
    with caplog.at_level(logging.ERROR):
        assert alerts.send_message("hello", (TOKEN, "42")) is False
    assert "ConnectionError" in caplog.text and TOKEN not in caplog.text


def test_rate_limit_is_retried_once(creds, posts):
    posts.replies = [FakeResponse(429, {"parameters": {"retry_after": 1}}), FakeResponse(200)]
    assert alerts.send_message("hello", (TOKEN, "42")) is True and len(posts) == 2
    posts.replies = [FakeResponse(429), FakeResponse(429), FakeResponse(200)]
    assert alerts.send_message("hello", (TOKEN, "42")) is False  # only one retry


# ----------------------------------------------------------------------------- notify (end to end)


def test_notify_sends_once_then_deduplicates(creds, posts, tg_cfg):
    output = make_output([make_result(score=7.0)])
    assert alerts.notify(output, tg_cfg, now=NOW) == {"enabled": True, "selected": 1, "sent": 1}
    assert len(posts) == 1
    again = alerts.notify(output, tg_cfg, now=NOW + timedelta(hours=1))
    assert again["selected"] == 0 and len(posts) == 1  # nothing new: no second message
    state = json.loads(Path(tg_cfg["telegram"]["state_file"]).read_text(encoding="utf-8"))
    assert state["AAA/USDT:bull"]["score"] == 7.0


def test_failed_send_is_retried_next_run(creds, posts, tg_cfg):
    output = make_output([make_result(score=7.0)])
    posts.replies = [FakeResponse(500, {"description": "server error"})]
    assert alerts.notify(output, tg_cfg, now=NOW)["sent"] == 0
    assert "AAA/USDT:bull" not in alerts.load_state(Path(tg_cfg["telegram"]["state_file"]))
    assert alerts.notify(output, tg_cfg, now=NOW + timedelta(minutes=30))["sent"] == 1


def test_partial_failure_records_only_what_was_delivered(creds, posts, tg_cfg):
    tg_cfg["telegram"]["max_alerts"] = 40
    results = long_results()
    output = make_output(results)
    first_chunk = alerts.build_chunks(output, results, tg_cfg)[0][1]
    posts.replies = [FakeResponse(200), FakeResponse(500, {"description": "boom"})]
    summary = alerts.notify(output, tg_cfg, now=NOW)
    assert summary["sent"] == len(first_chunk) < len(results)
    state = alerts.load_state(Path(tg_cfg["telegram"]["state_file"]))
    assert set(state) == {f"{r.symbol}:{r.direction}" for r in first_chunk}


def test_notify_does_nothing_without_credentials(monkeypatch, posts, tg_cfg):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    output = make_output([make_result(score=7.0)])
    assert alerts.notify(output, tg_cfg, now=NOW)["enabled"] is False
    tg_cfg["telegram"]["enabled"] = True  # forced on, but nothing to send with
    assert alerts.notify(output, tg_cfg, now=NOW)["enabled"] is False
    assert posts == []


def test_dry_run_prints_but_sends_and_saves_nothing(posts, tg_cfg, capsys):
    output = make_output([make_result(score=7.0)])
    summary = alerts.notify(output, tg_cfg, now=NOW, dry_run=True)
    assert summary == {"enabled": True, "selected": 1, "sent": 0} and posts == []
    assert "dry run" in capsys.readouterr().out
    assert not Path(tg_cfg["telegram"]["state_file"]).exists()
