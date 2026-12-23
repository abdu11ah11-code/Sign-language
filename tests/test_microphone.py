"""Tests for microphone capture and WAV saving (sounddevice is faked)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sign_bridge.capture.microphone import MicrophoneError, record_audio, save_wav


def _fake_sd(recording: np.ndarray | None = None, error: Exception | None = None) -> Any:
    calls: dict[str, Any] = {}

    def rec(frames: int, samplerate: int, channels: int, dtype: str) -> np.ndarray:
        calls.update(frames=frames, samplerate=samplerate, channels=channels, dtype=dtype)
        if error is not None:
            raise error
        assert recording is not None
        return recording

    module = types.SimpleNamespace(rec=rec, wait=lambda: None, calls=calls)
    return module


def test_stereo_recording_is_averaged_to_mono(monkeypatch: pytest.MonkeyPatch) -> None:
    stereo = np.array([[0.2, 0.4], [-1.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(stereo))

    out = record_audio(1.0, channels=2)

    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.3, 0.0, 0.5], atol=1e-6)


def test_duration_is_clamped_to_half_a_second(monkeypatch: pytest.MonkeyPatch) -> None:
    sd = _fake_sd(np.zeros((8000, 1), dtype=np.float32))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    record_audio(0.1, sample_rate=16_000)

    assert sd.calls["frames"] == 8000
    assert sd.calls["dtype"] == "float32"


def test_device_errors_become_microphone_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sd = _fake_sd(error=RuntimeError("no input device"))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    with pytest.raises(MicrophoneError, match="no input device"):
        record_audio(1.0)


def test_save_wav_round_trips(tmp_path: Path) -> None:
    sf = pytest.importorskip("soundfile")
    wave = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)

    path = save_wav(wave, tmp_path / "nested" / "clip.wav", sample_rate=8000)

    data, rate = sf.read(str(path), dtype="float32")
    assert rate == 8000
    np.testing.assert_allclose(data, wave, atol=1e-4)
