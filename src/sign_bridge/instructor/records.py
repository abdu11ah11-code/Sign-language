"""One record per sign: where it comes from, what was checked, and who approved it.

A computer can check that an animation matches its reference recording. It cannot tell
whether a sign is *good signing*. So a record's status only ever comes from evidence:

===========================  ===============================================================
Unverified                   No reference recording, no animation, or not checked yet.
Requires correction          A check failed, or a reviewer asked for a change.
Technically validated        Every check against the reference passed. Not reviewed by a person.
Linguistically verified      A named fluent signer or qualified ASL/PSL expert approved
                             exactly this animation.
===========================  ===============================================================

Two files hold this:

* ``assets/instructor/records.json`` — written by the build (``tools/instructor``). It has
  the source, the measurements and the known limits. Rebuilding replaces it.
* ``assets/instructor/reviews.json`` — people's reviews, only ever added to. Each review
  names the fingerprint of the animation it judged, so changing an animation makes its old
  approval lapse instead of carrying over to movements nobody has looked at.

``sign-review`` lists what is waiting and writes reviews down.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "assets" / "instructor"
RECORDS_FILE = "records.json"
REVIEWS_FILE = "reviews.json"


class Status(StrEnum):
    """How far a sign has been checked (see the module's table)."""

    UNVERIFIED = "unverified"
    REQUIRES_CORRECTION = "requires_correction"
    TECHNICALLY_VALIDATED = "technically_validated"
    LINGUISTICALLY_VERIFIED = "linguistically_verified"

    @property
    def label(self) -> str:
        """The status in words, as the app shows it."""
        return {
            "unverified": "Unverified",
            "requires_correction": "Requires correction",
            "technically_validated": "Technically validated",
            "linguistically_verified": "Linguistically verified",
        }[self.value]


#: Who may approve a sign as correct signing.
QUALIFICATIONS = {
    "deaf_fluent": "Deaf fluent signer",
    "fluent": "Fluent signer",
    "interpreter": "Qualified interpreter",
    "teacher": "Sign language teacher",
    "linguist": "Sign language linguist",
}


@dataclass(frozen=True)
class Check:
    """One measurement of an animation against its reference."""

    name: str
    passed: bool
    measured: str
    expected: str
    #: A failed check that only narrows what is claimed (shown as a limit, not an error).
    advisory: bool = False


@dataclass(frozen=True)
class Review:
    """A person's judgement of one animation."""

    sign: str
    language: str
    fingerprint: str
    reviewer: str
    qualification: str  # a key of QUALIFICATIONS
    approved: bool
    notes: str = ""
    date: str = ""


@dataclass(frozen=True)
class SignRecord:
    """Everything known about one sign the instructor should show."""

    sign: str
    language: str  # "asl" / "psl"
    variant: str = ""  # regional or lexical variant, e.g. "DOG1"
    region: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    animation: str = ""  # key in the motion library; empty = none
    fingerprint: str = ""  # of the animation's bytes
    dominant_hand: str = ""
    hands: int = 0
    facial: str = ""  # required facial expression, as far as sources say
    checks: tuple[Check, ...] = ()
    limitations: tuple[str, ...] = ()
    review: Review | None = None  # the latest review of exactly this animation
    lapsed_review: Review | None = None  # the latest review of an earlier version

    @property
    def status(self) -> Status:
        """The status the evidence supports; it is computed, never typed in."""
        if self.review is not None and not self.review.approved:
            return Status.REQUIRES_CORRECTION
        if not self.animation or not self.checks:
            return Status.UNVERIFIED
        if any(not c.passed and not c.advisory for c in self.checks):
            return Status.REQUIRES_CORRECTION
        if self.review is not None and self.review.qualification in QUALIFICATIONS:
            return Status.LINGUISTICALLY_VERIFIED
        return Status.TECHNICALLY_VALIDATED

    @property
    def reviewer_status(self) -> str:
        """Where the human review stands, in words."""
        if self.review is not None:
            who = QUALIFICATIONS.get(self.review.qualification, self.review.qualification)
            verb = "Approved" if self.review.approved else "Change requested"
            return f"{verb} by {self.review.reviewer} ({who}), {self.review.date[:10]}"
        if self.lapsed_review is not None:
            return "The animation changed after its last review: review again"
        return "Waiting for a fluent signer" if self.animation else "Nothing to review yet"


def _read(path: Path, key: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8")).get(key, [])
    return rows


def load_reviews(folder: Path | None = None) -> list[Review]:
    """All reviews, oldest first."""
    return [Review(**r) for r in _read((folder or FOLDER) / REVIEWS_FILE, "reviews")]


def load_records(language: str = "asl", folder: Path | None = None) -> dict[str, SignRecord]:
    """Every sign's record in one language, with its reviews attached."""
    base = folder or FOLDER
    reviews = [r for r in load_reviews(base) if r.language == language]
    out: dict[str, SignRecord] = {}
    for row in _read(base / RECORDS_FILE, "records"):
        if row["language"] != language:
            continue
        mine = [r for r in reviews if r.sign == row["sign"]]
        now = [r for r in mine if r.fingerprint == row.get("fingerprint")]
        out[row["sign"]] = SignRecord(
            **{
                **row,
                "checks": tuple(Check(**c) for c in row.get("checks", ())),
                "limitations": tuple(row.get("limitations", ())),
                "review": now[-1] if now else None,
                "lapsed_review": mine[-1] if mine and not now else None,
            }
        )
    return out


def save_records(records: list[SignRecord], folder: Path | None = None) -> Path:
    """Write the build's records (reviews live in their own file and are left alone)."""
    base = folder or FOLDER
    base.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sorted(records, key=lambda r: (r.language, r.sign)):
        row = asdict(r)
        row.pop("review")
        row.pop("lapsed_review")
        rows.append(row)
    path = base / RECORDS_FILE
    path.write_text(json.dumps({"records": rows}, indent=1), encoding="utf-8")
    return path


def add_review(
    sign: str,
    language: str,
    reviewer: str,
    qualification: str,
    approved: bool,
    notes: str = "",
    folder: Path | None = None,
) -> SignRecord:
    """Write down a person's judgement of the sign's current animation.

    Raises:
        KeyError: The sign has no record.
        ValueError: No name, an unknown qualification, no animation, an approval while a
            check still fails, or a requested change without saying what is wrong.
    """
    base = folder or FOLDER
    record = load_records(language, base)[sign]
    if not reviewer.strip():
        raise ValueError("a review needs the reviewer's name")
    if qualification not in QUALIFICATIONS:
        raise ValueError(f"qualification must be one of {', '.join(QUALIFICATIONS)}")
    if not record.animation:
        raise ValueError(f"{sign} has no animation to review")
    failed = [c.name for c in record.checks if not c.passed and not c.advisory]
    if approved and (failed or not record.checks):
        raise ValueError(f"{sign} still fails its checks: {', '.join(failed) or 'none run'}")
    if not approved and not notes.strip():
        raise ValueError("say what should change")
    review = Review(
        sign,
        language,
        record.fingerprint,
        reviewer.strip(),
        qualification,
        approved,
        notes.strip(),
        datetime.now(UTC).isoformat(timespec="seconds"),
    )
    rows = [asdict(r) for r in load_reviews(base)] + [asdict(review)]
    base.mkdir(parents=True, exist_ok=True)
    (base / REVIEWS_FILE).write_text(json.dumps({"reviews": rows}, indent=1), encoding="utf-8")
    return load_records(language, base)[sign]


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``sign-review``."""
    p = argparse.ArgumentParser(
        prog="sign-review", description="See and record the review of the 3D signs."
    )
    p.add_argument("sign", nargs="?", help="a sign, e.g. BOOK (leave out for the overview)")
    p.add_argument("--language", default="asl", choices=("asl", "psl"))
    p.add_argument("--approve", action="store_true", help="the sign is correct as shown")
    p.add_argument("--change", metavar="WHAT", help="the sign needs this change")
    p.add_argument("--reviewer", default="", help="the reviewer's name")
    p.add_argument("--qualification", default="", choices=("", *QUALIFICATIONS))
    p.add_argument("--notes", default="")
    a = p.parse_args(argv)
    records = load_records(a.language)
    if not a.sign:
        for status, n in Counter(r.status for r in records.values()).most_common():
            print(f"{n:4d}  {status.label}")
        print(f"{len(records):4d}  signs")
        return 0
    sign = a.sign.upper()
    if sign not in records:
        p.error(f"no record for {sign}")
    if a.approve and a.change:
        p.error("choose --approve or --change, not both")
    if a.approve or a.change:
        try:
            add_review(
                sign, a.language, a.reviewer, a.qualification, a.approve, a.change or a.notes
            )
        except ValueError as e:
            p.error(str(e))
        records = load_records(a.language)
    r = records[sign]
    print(f"{r.sign} ({r.language.upper()}) {r.variant}\n  {r.status.label}\n  {r.reviewer_status}")
    for c in r.checks:
        mark = "ok  " if c.passed else ("note" if c.advisory else "FAIL")
        print(f"  {mark} {c.name}: {c.measured} (expected {c.expected})")
    for text in r.limitations:
        print(f"  limit: {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
