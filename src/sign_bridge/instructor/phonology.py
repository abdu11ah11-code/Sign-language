"""How linguists coded each ASL sign, and the same thing in plain words.

The coding is `ASL-LEX 2.0 <https://asl-lex.org>`_ (CC BY 4.0): for every sign, trained
coders wrote down the handshape, which fingers matter, where the hand is, how it moves,
whether it touches and what the other hand does. Nothing here is guessed from the meaning
of an English word. The coding has two uses:

* the learner's step-by-step text (:func:`steps`) is written from it;
* the checks compare every animation with it (``tools/instructor/validate.py``).

``coding.json`` holds the rows for the app's signs. Cite both articles when publishing:
Caselli, Sevcikova Sehyr, Cohen-Goldberg & Emmorey (2017), *Behavior Research Methods* 49;
Sevcikova Sehyr, Caselli, Cohen-Goldberg & Emmorey (2021), *Journal of Deaf Studies and
Deaf Education* 26(2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

CODING_FILE = Path(__file__).with_name("coding.json")

#: ASL-LEX letters for the selected fingers.
FINGERS = {"t": "thumb", "i": "index", "m": "middle", "r": "ring", "p": "little"}

#: ASL-LEX handshape codes under the names ASL learners know.
HANDSHAPES = {
    "1": "1 (pointing index finger)",
    "3": "3",
    "4": "4",
    "5": "5 (open hand)",
    "8": "8",
    "a": "A (fist, thumb at the side)",
    "s": "S (fist, thumb across the front)",
    "t": "T",
    "open_b": "open B (flat hand)",
    "closed_b": "B (flat hand, thumb tucked)",
    "flat_b": "bent B",
    "b": "B (flat hand)",
    "c": "C",
    "d": "D",
    "e": "E",
    "f": "F",
    "g": "G",
    "h": "H (index and middle together)",
    "i": "I (little finger)",
    "l": "L",
    "n": "N",
    "o": "O",
    "p": "P",
    "v": "V",
    "w": "W",
    "y": "Y",
    "ily": "ILY",
    "flat_o": "flat O (fingertips to the thumb)",
    "baby_o": "baby O (index and thumb tips)",
    "curved_5": "claw 5",
    "flatspread_5": "bent 5",
    "bent_1": "X (hooked index finger)",
    "flat_1": "bent 1",
    "curved_1": "curved 1",
    "flat_h": "bent H",
    "open_h": "open H",
    "open_8": "open 8 (middle finger bent in)",
    "curved_l": "curved L",
    "curved_v": "curved V",
    "bent_v": "bent V",
    "flat_v": "flat V",
    "flat_4": "bent 4",
    "spread_open_e": "claw",
}

_FLEXION = {
    "FullyOpen": "straight",
    "Flat": "bent at the big knuckles, straight beyond them",
    "Curved": "curved",
    "Bent": "hooked",
    "FullyClosed": "closed into the palm",
    "Stacked": "stacked, each finger a little lower than the next",
}
_PLACES = {
    "HeadTop": "the top of the head",
    "Forehead": "the forehead",
    "Eye": "the eye",
    "CheekNose": "the cheek or nose",
    "UpperLip": "the upper lip",
    "Mouth": "the mouth",
    "Chin": "the chin",
    "UnderChin": "under the chin",
    "Neck": "the neck",
    "Shoulder": "the shoulder",
    "Clavicle": "the collarbone",
    "TorsoTop": "the upper chest",
    "TorsoMid": "the middle of the chest",
    "TorsoBottom": "the belly",
    "Waist": "the waist",
    "Hips": "the hips",
    "UpperArm": "the upper arm",
    "ElbowFront": "the inside of the elbow",
    "ElbowBack": "the elbow",
    "ForearmBack": "the back of the forearm",
    "ForearmFront": "the inside of the forearm",
    "ForearmUlnar": "the outer edge of the forearm",
    "WristBack": "the back of the wrist",
    "WristFront": "the inside of the wrist",
    "Palm": "the palm of the other hand",
    "PalmBack": "the back of the other hand",
    "FingerFront": "the inside of the other hand's fingers",
    "FingerBack": "the back of the other hand's fingers",
    "FingerRadial": "the thumb side of the other hand's fingers",
    "FingerUlnar": "the little-finger side of the other hand's fingers",
    "FingerTip": "the other hand's fingertips",
    "Heel": "the heel of the other hand",
}
_AWAY = {
    "HeadAway": "near the head",
    "BodyAway": "in front of the body",
    "HandAway": "near the other hand",
    "ArmAway": "near the other arm",
}
_PATHS = {
    "Straight": "in a straight line",
    "Curved": "in an arc",
    "Circular": "in a circle",
    "BackAndForth": "back and forth",
    "Z-shaped": "in a zigzag",
}
#: ASL-LEX sign types with two hands.
TWO_HANDED = frozenset(
    {
        "SymmetricalOrAlternating",
        "AsymmetricalDifferentHandshape",
        "AsymmetricalSameHandshape",
        "DominanceViolation",
        "SymmetryViolation",
    }
)


@dataclass(frozen=True)
class Morpheme:
    """One part of a sign as ASL-LEX codes it (most signs have exactly one)."""

    handshape: str | None = None
    fingers: str | None = None  # letters from FINGERS, e.g. "im"
    flexion: str | None = None
    flexion_change: bool | None = None
    spread: bool | None = None
    spread_change: bool | None = None
    thumb_open: bool | None = None
    thumb_contact: bool | None = None
    sign_type: str | None = None
    movement: str | None = None
    repeated: bool | None = None
    major: str | None = None  # Head / Body / Arm / Hand / Neutral
    minor: str | None = None
    second_minor: str | None = None
    contact: bool | None = None
    other_handshape: str | None = None
    twist: bool | None = None

    @property
    def two_handed(self) -> bool | None:
        """Whether both hands sign; None when ASL-LEX leaves the sign type open."""
        return None if not self.sign_type else self.sign_type in TWO_HANDED


@dataclass(frozen=True)
class Coding:
    """ASL-LEX's description of one sign."""

    code: str  # ASL-LEX code, e.g. "C_02_040"
    entry: str  # ASL-LEX entry, e.g. "book"
    parts: tuple[Morpheme, ...] = field(default_factory=tuple)

    @property
    def two_handed(self) -> bool:
        """Any part of the sign uses both hands."""
        return any(p.two_handed for p in self.parts)

    @property
    def symmetrical(self) -> bool:
        """Both hands do the same (mirrored, shifted or taking turns)."""
        return any(p.sign_type == "SymmetricalOrAlternating" for p in self.parts)


@lru_cache(maxsize=1)
def _table() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads(CODING_FILE.read_text(encoding="utf-8"))["signs"]
    return data


def coding(gloss: str) -> Coding | None:
    """The coding of an ASL-LEX/ASL Citizen gloss such as ``DOG1``; None when there is none."""
    row = _table().get(gloss)
    if row is None:
        return None
    return Coding(row["code"], row["entry"], tuple(Morpheme(**p) for p in row["parts"]))


def _place(name: str | None) -> str | None:
    if not name or name == "Other":
        return None
    return _PLACES.get(name) or _AWAY.get(name)


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _hand_text(m: Morpheme) -> str | None:
    if not m.handshape:
        return None
    text = f"Make the handshape {HANDSHAPES.get(m.handshape.lower(), m.handshape)}."
    picked = [FINGERS[c] for c in m.fingers or "" if c in FINGERS]
    if picked and m.flexion in _FLEXION:
        who = (
            "all four fingers"
            if len(picked) == 4
            else _join(picked)
            + (
                " finger"
                if len(picked) == 1 and picked[0] != "thumb"
                else ""
                if picked == ["thumb"]
                else " fingers"
            )
        )
        spread = (
            ""
            if m.spread is None or len(picked) < 2
            else (" and spread apart" if m.spread else " and held together")
        )
        text += f" Active: {who}, {_FLEXION[m.flexion]}{spread}."
    if m.thumb_contact:
        text += " The thumb touches the active fingers."
    return text


def _where_text(m: Morpheme) -> str | None:
    if m.major == "Neutral":
        first = "Sign in the space in front of your chest."
    else:
        place = _place(m.minor)
        if place is None:
            return None
        first = f"Start at {place}." if place in _PLACES.values() else f"Start {place}."
    if m.major == "Neutral" and m.contact and m.two_handed:
        return first + " The two hands touch."
    if m.contact and m.major in {"Head", "Body", "Arm", "Hand"}:
        first += " The hand touches there."
    elif m.contact is False and m.major != "Neutral":
        first += " Do not touch."
    return first


def _move_text(m: Morpheme) -> str | None:
    bits: list[str] = []
    if m.movement in _PATHS:
        bits.append(f"Move {_PATHS[m.movement]}")
        after = _place(m.second_minor)
        if after and m.second_minor != m.minor:
            bits[-1] += f", ending at {after}" if after in _PLACES.values() else f", ending {after}"
    if m.flexion_change:
        bits.append(
            "open or close the active fingers" if bits else "Open or close the active fingers"
        )
    if m.spread_change:
        bits.append(
            "open and close the gap between the fingers"
            if bits
            else "Open and close the gap between the fingers"
        )
    if m.twist:
        bits.append("turn the forearm" if bits else "Turn the forearm")
    if not bits:
        return (
            "Hold still: this sign has no path movement."
            if not m.repeated
            else "Repeat the small movement; the hand stays in place."
        )
    return _join(bits) + (". Repeat the movement." if m.repeated else ", once.")


def _other_hand_text(m: Morpheme) -> str | None:
    if m.sign_type == "OneHanded":
        return "One hand only. The other hand rests."
    if m.sign_type == "SymmetricalOrAlternating":
        return "Both hands make the same handshape and move alike or take turns."
    if m.sign_type in TWO_HANDED:
        shape = HANDSHAPES.get((m.other_handshape or "").lower())
        hold = f" It makes the handshape {shape}." if shape else ""
        return "Two hands: the dominant hand moves and the other hand is the base." + hold
    return None


def steps(c: Coding) -> list[dict[str, str]]:
    """The sign as steps to follow: hand, other hand, place, movement (per part of the sign)."""
    out: list[dict[str, str]] = []
    many = len(c.parts) > 1
    for n, m in enumerate(c.parts, 1):
        prefix = f"Part {n}: " if many else ""
        for kind, text in (
            ("Handshape", _hand_text(m)),
            ("Two hands or one", _other_hand_text(m)),
            ("Place", _where_text(m)),
            ("Movement", _move_text(m)),
        ):
            if text:
                out.append({"title": prefix + kind, "text": text})
    return out
