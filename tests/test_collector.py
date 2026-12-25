"""Tests for the pure helpers of the data collector (data/collector.py)."""

from __future__ import annotations

import numpy as np

from sign_bridge.data import collector


def test_banner_leaves_the_input_frame_untouched() -> None:
    frame = np.zeros((120, 200, 3), np.uint8)
    out = collector._banner(frame, "HELLO", "rep 1/5")
    assert not frame.any()
    assert out.shape == frame.shape and out is not frame


def test_banner_paints_the_top_strip_paper_and_keeps_the_rest() -> None:
    frame = np.full((120, 200, 3), 7, np.uint8)
    out = collector._banner(frame, "")
    assert (out[:64, :] == collector._PAPER).all()   # no text: a clean paper strip
    assert (out[65:, :] == 7).all()                    # below the banner is the camera image


def test_banner_draws_ink_text_and_an_optional_subtitle() -> None:
    frame = np.zeros((120, 400, 3), np.uint8)
    plain = collector._banner(frame, "HELLO")
    sub = collector._banner(frame, "HELLO", "recording in 3...")
    ink = np.all(plain[:40] == collector._INK, axis=-1)
    assert ink.any()                                    # title text in ink
    assert not np.array_equal(plain[40:64], sub[40:64])  # subtitle drawn under it
