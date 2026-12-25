"""Tests for the Whisper speech-to-text wrapper (Whisper itself is faked)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sign_bridge.inference import stt


class _FakeWhisper:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def transcribe(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((data, kwargs))
        return {"text": self.text}


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> _FakeWhisper:
    model = _FakeWhisper("  hello there \n")
    monkeypatch.setattr(stt, "_load_model", lambda name: model)
    return model


def test_transcribe_strips_text_and_passes_language(fake_model: _FakeWhisper) -> None:
    text = stt.SpeechToText(language="ur").transcribe(np.zeros(160, dtype=np.float64))

    assert text == "hello there"
    data, kwargs = fake_model.calls[0]
    assert kwargs == {"language": "ur", "fp16": False}
    assert isinstance(data, np.ndarray)
    assert data.dtype == np.float32


def test_transcribe_passes_paths_as_strings(fake_model: _FakeWhisper, tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    stt.SpeechToText().transcribe(clip)
    assert fake_model.calls[0][0] == str(clip)


def test_transcribe_returns_empty_string_without_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Silent:
        def transcribe(self, data: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(stt, "_load_model", lambda name: _Silent())
    assert stt.SpeechToText().transcribe(np.zeros(10, dtype=np.float32)) == ""


def test_model_name_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def _load(name: str) -> _FakeWhisper:
        seen.append(name)
        return _FakeWhisper("x")

    monkeypatch.setattr(stt, "_load_model", _load)
    stt.SpeechToText(model_name="tiny").transcribe(np.zeros(4, dtype=np.float32))
    assert seen == ["tiny"]
