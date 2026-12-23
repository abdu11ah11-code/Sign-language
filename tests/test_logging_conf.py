"""Tests for the structured-logging helpers."""

from __future__ import annotations

import json
import logging

import pytest

from sign_bridge import logging_conf
from sign_bridge.logging_conf import _FallbackLogger


def test_fallback_logger_emits_one_json_object(caplog: pytest.LogCaptureFixture) -> None:
    log = _FallbackLogger("sign_bridge.test")
    with caplog.at_level(logging.INFO, logger="sign_bridge.test"):
        log.info("clip_saved", frames=30, path="a/b.npy")

    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].getMessage())
    assert payload == {"event": "clip_saved", "level": "info", "frames": 30, "path": "a/b.npy"}


def test_fallback_logger_respects_level(caplog: pytest.LogCaptureFixture) -> None:
    log = _FallbackLogger("sign_bridge.test.level")
    with caplog.at_level(logging.WARNING, logger="sign_bridge.test.level"):
        log.debug("hidden")
        log.info("hidden")
        log.warning("shown")
        log.error("also_shown")

    events = [json.loads(r.getMessage())["event"] for r in caplog.records]
    assert events == ["shown", "also_shown"]


def test_fallback_logger_serializes_unknown_types(caplog: pytest.LogCaptureFixture) -> None:
    log = _FallbackLogger("sign_bridge.test.default")
    with caplog.at_level(logging.INFO, logger="sign_bridge.test.default"):
        log.info("odd", value={1, 2} - {2})

    assert json.loads(caplog.records[0].getMessage())["value"] == "{1}"


def test_get_logger_uses_fallback_without_structlog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_conf, "structlog", None)
    assert isinstance(logging_conf.get_logger("x"), _FallbackLogger)
