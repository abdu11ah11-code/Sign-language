"""Tests for word/sentence assembly."""

from __future__ import annotations

from sign_bridge.inference.word_builder import WordBuilder


def test_fingerspelling_builds_word() -> None:
    wb = WordBuilder(cooldown_frames=0)
    for ch in "ALI":
        wb.commit_sign(ch)
    assert wb.current_word == "ALI"


def test_whole_word_flushes_spelled_word() -> None:
    wb = WordBuilder(cooldown_frames=0)
    for ch in "ALI":
        wb.commit_sign(ch)
    wb.commit_sign("HELLO")
    assert wb.current_word == ""
    assert wb.pending_sentence == "Ali Hello"


def test_end_sentence_returns_and_archives() -> None:
    wb = WordBuilder(cooldown_frames=0)
    wb.commit_sign("HELLO")
    wb.commit_sign("FRIEND")
    sentence = wb.end_sentence()
    assert sentence == "Hello Friend"
    assert wb.sentences == ["Hello Friend"]
    assert wb.transcript == "Hello Friend"


def test_delete_removes_last_character() -> None:
    wb = WordBuilder(cooldown_frames=0)
    for ch in "CAT":
        wb.commit_sign(ch)
    wb.commit_sign("DELETE")
    assert wb.current_word == "CA"


def test_cooldown_blocks_immediate_repeat() -> None:
    wb = WordBuilder(cooldown_frames=3)
    assert wb.commit_sign("A") is True
    # Same frame region: cooldown active, different sign still blocked.
    assert wb.commit_sign("B") is False
    for _ in range(3):
        wb.tick()
    assert wb.commit_sign("B") is True


def test_same_sign_not_double_counted() -> None:
    wb = WordBuilder(cooldown_frames=0)
    assert wb.commit_sign("A") is True
    assert wb.commit_sign("A") is False  # exact repeat ignored
    wb.hands_lost()                       # boundary clears the guard
    assert wb.commit_sign("A") is True


def test_empty_sentence_returns_none() -> None:
    wb = WordBuilder(cooldown_frames=0)
    assert wb.end_sentence() is None


def test_idle_classes_are_ignored() -> None:
    wb = WordBuilder(cooldown_frames=0)
    assert wb.commit_sign("nothing") is False
    assert wb.commit_sign(" BLANK ") is False
    assert wb.pending_sentence == ""


def test_delete_with_empty_word_removes_last_token() -> None:
    wb = WordBuilder(cooldown_frames=0)
    wb.commit_sign("HELLO")
    wb.commit_sign("DEL")
    assert wb.pending_sentence == ""


def test_letter_map_spells_custom_alphabet() -> None:
    wb = WordBuilder(cooldown_frames=0, letter_map={"alif": "ا", "bay": "ب"})
    wb.commit_sign("ALIF")
    wb.commit_sign("BAY")
    assert wb.current_word == "اب"


def test_allow_repeat_keeps_both_signs_despite_cooldown() -> None:
    wb = WordBuilder(cooldown_frames=10)
    assert wb.commit_sign("YES", allow_repeat=True)
    assert wb.commit_sign("YES", allow_repeat=True)
    assert wb.pending_sentence == "Yes Yes"


def test_hands_lost_allows_same_sign_again() -> None:
    wb = WordBuilder(cooldown_frames=0)
    wb.commit_sign("HELLO")
    assert wb.commit_sign("HELLO") is False
    wb.hands_lost()
    assert wb.commit_sign("HELLO") is True


def test_reset_forgets_last_sentence_tokens() -> None:
    wb = WordBuilder(cooldown_frames=0)
    wb.commit_sign("HELLO")
    wb.end_sentence()
    wb.reset()
    assert wb.last_tokens == []
    assert wb.transcript == ""
