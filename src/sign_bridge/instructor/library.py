"""The instructor's recorded movements, one file per sign.

A file (``assets/instructor/motion/<language>/<SIGN>.json``) holds one rotation per bone and
frame, the face, the phases of the sign and the steps that explain it. The files come from
``tools/instructor`` and stay on this computer: they are made from ASL Citizen recordings,
whose licence allows research use but no passing on.

A sign is offered only when its movement is there *and* its record says what is known about
it. Signs without a reference recording are listed by :meth:`InstructorLibrary.missing`, so
the app can say so instead of making a movement up.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sign_bridge.instructor.records import (
    FOLDER,
    RECORDS_FILE,
    REVIEWS_FILE,
    SignRecord,
    Status,
    load_records,
)
from sign_bridge.language.psl_lexicon import display_name

STATIC = Path(__file__).resolve().parents[1] / "ui" / "static"
#: The character's files, served from the app's static folder.
MODEL_FILES = ("instructor.glb", "instructor_hair.bin", "skeleton.json")


class InstructorLibrary:
    """The signs the 3D instructor can show in one language."""

    def __init__(self, language: str, records: dict[str, SignRecord], folder: Path) -> None:
        self.language = language
        self.records = records
        self.folder = folder
        self._signs = [
            s
            for s, r in sorted(records.items())
            if r.animation and (folder / r.animation).is_file()
        ]

    @classmethod
    def load(cls, language: str = "asl", folder: Path | None = None) -> InstructorLibrary:
        """The library of a language; empty when nothing has been built for it.

        The app asks for it several times on every click, so it is read again only after the
        records or the reviews were written.
        """
        base = folder or FOLDER
        stamp = tuple(
            (f.stat().st_mtime_ns, f.stat().st_size) if f.is_file() else None
            for f in (base / RECORDS_FILE, base / REVIEWS_FILE)
        )
        return _load(cls, language, base, stamp)

    def __len__(self) -> int:
        return len(self._signs)

    def __contains__(self, sign: object) -> bool:
        return sign in self._signs

    def signs(self) -> list[str]:
        """All signs that can be shown."""
        return list(self._signs)

    def missing(self) -> list[str]:
        """Signs of the app that have a record but no recording to show."""
        return [s for s in sorted(self.records) if s not in self._signs]

    def counts(self) -> dict[Status, int]:
        """How many signs have each status."""
        out = dict.fromkeys(Status, 0)
        for r in self.records.values():
            out[r.status] += 1
        return out

    def clip(self, sign: str) -> dict[str, Any] | None:
        """One sign's movement with its record, ready for the viewer; None when there is none."""
        if sign not in self:
            return None
        record = self.records[sign]
        data: dict[str, Any] = json.loads(
            (self.folder / record.animation).read_text(encoding="utf-8")
        )
        data["label"] = display_name(sign)
        data["about"] = about(record)
        data["record"] = summary(record)
        return data


@lru_cache(maxsize=8)
def _load(
    cls: type[InstructorLibrary], language: str, base: Path, stamp: tuple[Any, ...]
) -> InstructorLibrary:
    del stamp  # only there to notice new files
    return cls(language, load_records(language, base), base)


def about(r: SignRecord) -> str:
    """One line under the sign's name: language, variant and how many hands."""
    hands = {1: "one hand", 2: "both hands"}.get(r.hands, "")
    return ", ".join(
        x for x in (r.language.upper(), f"recording {r.variant}" if r.variant else "", hands) if x
    )


def summary(r: SignRecord) -> dict[str, Any]:
    """What the viewer shows about a sign's checks and review."""
    failed = [
        f"{c.name}: {c.measured}, expected {c.expected}."
        for c in r.checks
        if not c.passed and not c.advisory
    ]
    return {
        "status": r.status.value,
        "label": r.status.label,
        "reviewer": r.reviewer_status + ".",
        "source": r.source.get("text", ""),
        "checked": len(r.checks),
        "passed": sum(c.passed for c in r.checks),
        "limits": failed + list(r.limitations),
    }


def model_ready() -> bool:
    """Whether the character's files are installed."""
    return all((STATIC / f).is_file() for f in MODEL_FILES) and (STATIC / "instructor").is_dir()
