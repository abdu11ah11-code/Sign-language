"""Text-to-speech wrapper, with gTTS and the speech process replaced by fakes."""

from __future__ import annotations

import subprocess
import sys
import types
from typing import IO

import pytest

from sign_bridge.tts import TextToSpeech


class _FakeGTTS:
    langs: list[str] = []

    def __init__(self, text: str, lang: str) -> None:
        self.langs.append(lang)

    def write_to_fp(self, fp: IO[bytes]) -> None:
        fp.write(b"mp3")


@pytest.fixture
def fake_gtts(monkeypatch: pytest.MonkeyPatch) -> type[_FakeGTTS]:
    _FakeGTTS.langs = []
    monkeypatch.setitem(sys.modules, "gtts", types.SimpleNamespace(gTTS=_FakeGTTS))
    return _FakeGTTS


def test_empty_text_is_not_synthesized() -> None:
    tts = TextToSpeech()
    assert tts.to_mp3_bytes("   ") is None
    assert tts.speak_blocking("") is False


def test_offline_engine_returns_no_bytes(fake_gtts: type[_FakeGTTS]) -> None:
    assert TextToSpeech(engine="pyttsx3").to_mp3_bytes("hello") is None
    assert fake_gtts.langs == []


def test_gtts_returns_mp3_and_switches_to_urdu_voice(fake_gtts: type[_FakeGTTS]) -> None:
    tts = TextToSpeech(gtts_lang="en")
    assert tts.to_mp3_bytes("hello") == b"mp3"
    assert tts.to_mp3_bytes("سلام") == b"mp3"
    assert fake_gtts.langs == ["en", "ur"]


def test_gtts_errors_return_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(text: str, lang: str) -> None:
        raise ConnectionError("offline")

    monkeypatch.setitem(sys.modules, "gtts", types.SimpleNamespace(gTTS=broken))
    assert TextToSpeech().to_mp3_bytes("hello") is None


def test_speak_blocking_reports_process_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, "", "no voice installed")

    def hung(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("python", 1)

    tts = TextToSpeech(engine="pyttsx3")
    monkeypatch.setattr(subprocess, "run", failed)
    assert tts.speak_blocking("hello") is False
    monkeypatch.setattr(subprocess, "run", hung)
    assert tts.speak_blocking("hello") is False
