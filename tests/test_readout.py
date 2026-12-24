"""Tests for the HTML readout fragments (ui/components/readout.py)."""

from __future__ import annotations

from sign_bridge.ui.components import readout


# ── focal / segment sign ─────────────────────────────────────────────────
def test_focal_sign_idle_text_depends_on_hands() -> None:
    assert "waiting for hands" in readout.focal_sign_html(None, False, hands_visible=False)
    assert "reading the sign" in readout.focal_sign_html("", False, hands_visible=True)


def test_focal_sign_locked_class_and_escaping() -> None:
    locked = readout.focal_sign_html("A<B", locked=True)
    assert 'class="fg-sign locked"' in locked
    assert "A&lt;B" in locked and "A<B" not in locked
    assert 'class="fg-sign"' in readout.focal_sign_html("HELLO", locked=False)


def test_segment_sign_while_signing_shows_the_live_guess_or_a_wait() -> None:
    waiting = readout.segment_sign_html(None, False, "signing", True)
    assert "watching your sign" in waiting
    live = readout.segment_sign_html(None, False, "signing", True, live="HELLO",
                                     live_confidence=0.42)
    assert "42%" in live and "Hello" in live


def test_segment_sign_unsure_beats_a_label() -> None:
    page = readout.segment_sign_html("HELLO", True, "idle", True)
    assert "not sure" in page and "Hello" not in page


def test_segment_sign_links_how_to_sign_for_asl_only() -> None:
    asl = readout.segment_sign_html("HELLO", False, "idle", True, language="asl")
    assert 'class="fg-howto"' in asl and "youtube.com" in asl
    psl = readout.segment_sign_html("HELLO", False, "idle", True, language="psl")
    assert "fg-howto" not in psl and 'class="fg-sign locked"' in psl


def test_segment_sign_idle_prompt_depends_on_hands() -> None:
    assert "ready" in readout.segment_sign_html(None, False, "idle", True)
    assert "show your hands" in readout.segment_sign_html(None, False, "idle", False)


# ── confidence and candidates ────────────────────────────────────────────
def test_confidence_gauge_clamps_to_zero_and_hundred() -> None:
    assert "width:100%" in readout.confidence_gauge_html(1.7)
    assert "width:0%" in readout.confidence_gauge_html(-0.3)
    assert "<em>64% confidence</em>" in readout.confidence_gauge_html(0.64)


def test_top_predictions_empty_is_blank() -> None:
    assert readout.top_predictions_html([], threshold=0.5) == ""


def test_top_predictions_draw_one_bar_per_candidate_with_the_threshold_tick() -> None:
    page = readout.top_predictions_html([("HELLO", 0.8), ("THANK_YOU", 0.15)],
                                        threshold=0.6, title="Best <guesses>")
    assert page.count('class="fg-cand"') == 2
    assert page.count('class="tick" style="left:60%"') == 2
    assert "width:80%" in page and "Thank You" in page
    assert "Best &lt;guesses&gt;" in page
