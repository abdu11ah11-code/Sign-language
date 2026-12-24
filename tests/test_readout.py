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


# ── word and AI sentence ─────────────────────────────────────────────────
def test_word_html_adds_the_sentence_only_when_there_is_one() -> None:
    assert "Sentence" not in readout.word_html("HEL", "")
    page = readout.word_html("HEL", "I <3 you")
    assert "HEL" in page and "I &lt;3 you" in page


def test_ai_bar_off_and_empty_states() -> None:
    assert "Off" in readout.ai_bar_html({"signs": ["hi"]}, enabled=False)
    assert "Sign a few words" in readout.ai_bar_html(None, enabled=True)


def test_ai_bar_pending_stops_before_any_sentence() -> None:
    page = readout.ai_bar_html({"signs": ["me", "go"], "pending": True,
                                "sentences": ["I go."]}, enabled=True)
    assert "ME · GO" in page and "writing" in page and "I go." not in page


def test_ai_bar_shows_the_best_reading_alternatives_and_errors() -> None:
    page = readout.ai_bar_html({"signs": ["me", "go"], "sentences": ["I go.", "I'm going."],
                                "error": "timeout <5s>"}, enabled=True)
    assert '<div class="fg-ai">🤖 I go.</div>' in page
    assert "or: “I&#x27;m going.”" in page
    assert "AI not used: timeout &lt;5s&gt;" in page


# ── transcript and status ────────────────────────────────────────────────
def test_transcript_empty_has_a_placeholder() -> None:
    assert "Nothing yet" in readout.transcript_html([])


def test_transcript_numbers_entries_and_tags_the_speaker() -> None:
    page = readout.transcript_html([("10:00", "hello"), ("10:01", "hi <you>", "speaker")])
    assert '<span class="idx">01</span><span class="who">Signer</span>' in page
    assert 'class="fg-entry speaker"><span class="idx">02</span><span class="who">Speaker' in page
    assert "hi &lt;you&gt;" in page


def test_last_signed_skips_speaker_entries() -> None:
    entries = [("1", "first"), ("2", "second", "signer"), ("3", "reply", "speaker")]
    assert readout.last_signed(entries) == "second"
    assert readout.last_signed([("1", "only", "speaker")]) is None
    assert readout.last_signed([]) is None


def test_status_line_separates_items_and_greens_the_ok_ones() -> None:
    page = readout.status_html([("camera", True), ("model", False), ("mic", True)])
    assert page.count('class="sep"') == 2
    assert page.count('<span class="on">') == 2
    assert readout.status_html([]) == '<div class="fg-status"></div>'
