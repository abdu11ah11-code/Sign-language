"""Tests for the live-frame overlay helpers."""

from __future__ import annotations

import numpy as np

from sign_bridge.ui.overlay import draw_landmarks, draw_status_bar


def _frame() -> np.ndarray:
    return np.full((120, 200, 3), 90, dtype=np.uint8)


def test_draw_landmarks_without_results_returns_an_unchanged_copy() -> None:
    frame = _frame()
    out = draw_landmarks(frame, None)
    assert out is not frame
    np.testing.assert_array_equal(out, frame)


def test_status_bar_draws_in_the_top_right_and_keeps_the_input() -> None:
    frame = _frame()
    out = draw_status_bar(frame, fps=29.7, latency_ms=41.0)

    np.testing.assert_array_equal(frame, _frame())
    assert out.shape == frame.shape
    assert not np.array_equal(out[:40, 100:], frame[:40, 100:])
    np.testing.assert_array_equal(out[60:, :], frame[60:, :])


def test_high_contrast_status_bar_uses_a_different_background() -> None:
    normal = draw_status_bar(_frame(), fps=30.0)
    contrast = draw_status_bar(_frame(), fps=30.0, high_contrast=True)
    assert not np.array_equal(normal, contrast)
