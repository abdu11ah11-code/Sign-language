"""Tests for the ASL-LEX coding and the step-by-step text written from it."""

from __future__ import annotations

import json

import pytest

from sign_bridge.instructor import phonology as ph
from sign_bridge.instructor.phonology import Coding, Morpheme, coding, steps


def _rows() -> dict[str, dict]:
    return json.loads(ph.CODING_FILE.read_text(encoding="utf-8"))["signs"]


def test_every_coded_handshape_has_a_learner_name() -> None:
    shapes = {p["handshape"] for r in _rows().values() for p in r["parts"] if p.get("handshape")}
    assert shapes - set(ph.HANDSHAPES) == set()


def test_every_coded_place_has_words() -> None:
    places = {
        p[key]
        for r in _rows().values()
        for p in r["parts"]
        for key in ("minor", "second_minor")
        if p.get(key) not in (None, "Other", "Neutral")
    }
    assert {p for p in places if ph._place(p) is None} == set()


def test_two_handed_follows_the_sign_type() -> None:
    assert Morpheme(sign_type="OneHanded").two_handed is False
    assert Morpheme(sign_type="AsymmetricalSameHandshape").two_handed is True
    assert Morpheme().two_handed is None
    both = Coding(
        "X", "x", (Morpheme(sign_type="OneHanded"), Morpheme(sign_type="SymmetricalOrAlternating"))
    )
    assert both.two_handed and both.symmetrical
    assert not Coding("Y", "y", (Morpheme(sign_type="DominanceViolation"),)).symmetrical


def test_hand_text_names_the_active_fingers() -> None:
    four = ph._hand_text(Morpheme(handshape="5", fingers="imrp", flexion="FullyOpen", spread=True))
    assert (
        four
        == "Make the handshape 5 (open hand). Active: all four fingers, straight and spread apart."
    )
    one = ph._hand_text(Morpheme(handshape="1", fingers="i", flexion="FullyOpen", spread=True))
    assert one == "Make the handshape 1 (pointing index finger). Active: index finger, straight."
    thumb = ph._hand_text(Morpheme(handshape="a", fingers="t", flexion="Curved"))
    assert thumb is not None and "Active: thumb, curved." in thumb
    pair = ph._hand_text(Morpheme(handshape="v", fingers="im", flexion="Bent", spread=False))
    assert pair is not None and "index and middle fingers, hooked and held together." in pair


def test_hand_text_keeps_unknown_codes_and_skips_missing_parts() -> None:
    assert ph._hand_text(Morpheme()) is None
    assert ph._hand_text(Morpheme(handshape="zz")) == "Make the handshape zz."
    touch = ph._hand_text(Morpheme(handshape="o", thumb_contact=True))
    assert touch == "Make the handshape O. The thumb touches the active fingers."


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        (Morpheme(major="Neutral"), "Sign in the space in front of your chest."),
        (
            Morpheme(major="Neutral", contact=True, sign_type="SymmetricalOrAlternating"),
            "Sign in the space in front of your chest. The two hands touch.",
        ),
        (
            Morpheme(major="Head", minor="Chin", contact=True),
            "Start at the chin. The hand touches there.",
        ),
        (
            Morpheme(major="Head", minor="HeadAway", contact=False),
            "Start near the head. Do not touch.",
        ),
        (Morpheme(major="Body", minor="Other"), None),
    ],
)
def test_where_text(m: Morpheme, expected: str | None) -> None:
    assert ph._where_text(m) == expected


def test_move_text_paths_endings_and_repeats() -> None:
    assert ph._move_text(Morpheme(movement="Straight", minor="Chin", second_minor="TorsoTop")) == (
        "Move in a straight line, ending at the upper chest, once."
    )
    assert ph._move_text(Morpheme(movement="Circular", repeated=True)) == (
        "Move in a circle. Repeat the movement."
    )
    assert ph._move_text(Morpheme(movement="Curved", minor="Chin", second_minor="Chin")) == (
        "Move in an arc, once."
    )
    assert ph._move_text(Morpheme(flexion_change=True, twist=True)) == (
        "Open or close the active fingers and turn the forearm, once."
    )
    assert ph._move_text(Morpheme()) == "Hold still: this sign has no path movement."
    assert ph._move_text(Morpheme(repeated=True)) == (
        "Repeat the small movement; the hand stays in place."
    )


def test_other_hand_text() -> None:
    assert (
        ph._other_hand_text(Morpheme(sign_type="OneHanded"))
        == "One hand only. The other hand rests."
    )
    base = ph._other_hand_text(
        Morpheme(sign_type="AsymmetricalDifferentHandshape", other_handshape="open_b")
    )
    assert base == (
        "Two hands: the dominant hand moves and the other hand is the base. "
        "It makes the handshape open B (flat hand)."
    )
    odd = ph._other_hand_text(
        Morpheme(sign_type="DominanceViolation", other_handshape="DominanceConditionViolation")
    )
    assert odd == "Two hands: the dominant hand moves and the other hand is the base."
    assert ph._other_hand_text(Morpheme()) is None


def test_steps_number_the_parts_of_a_sign_with_several() -> None:
    one = steps(Coding("A", "a", (Morpheme(handshape="a", sign_type="OneHanded"),)))
    assert [s["title"] for s in one] == ["Handshape", "Two hands or one", "Movement"]
    two = steps(Coding("B", "b", (Morpheme(handshape="a"), Morpheme(handshape="l"))))
    assert [s["title"] for s in two] == [
        "Part 1: Handshape",
        "Part 1: Movement",
        "Part 2: Handshape",
        "Part 2: Movement",
    ]


def test_coding_reads_a_real_row() -> None:
    hen = coding("HEN")
    assert hen is not None and len(hen.parts) == 3
    assert any("handshape N." in s["text"] for s in steps(hen))
