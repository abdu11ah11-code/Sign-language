"""The 3D instructor: honest records, the reviews, the library and the viewer page.

The movements themselves are not in the repository (their source may not be passed on), so
these tests use a small made-up sign.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sign_bridge.instructor import library as lib_module
from sign_bridge.instructor import records as records_module
from sign_bridge.instructor.library import InstructorLibrary
from sign_bridge.instructor.phonology import coding, steps
from sign_bridge.instructor.records import (
    RECORDS_FILE,
    Check,
    SignRecord,
    Status,
    add_review,
    load_records,
    save_records,
)
from sign_bridge.instructor.viewer import BUNDLE, PAGE, instructor_html

GOOD = Check("Handshape", True, "5 of 5", "5 of 5")
BAD = Check("Palm direction", False, "40° off", "at most 20°")
NOTE = Check("Second tracker", False, "2 frames", "4 frames", advisory=True)


def _record(sign: str = "BOOK", **kw: Any) -> SignRecord:
    base = SignRecord(
        sign,
        "asl",
        variant=sign,
        animation=f"motion/asl/{sign}.json",
        fingerprint="aa",
        hands=2,
        checks=(GOOD,),
        source={"text": "a recording"},
        limitations=("One signer.",),
    )
    return replace(base, **kw)


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    save_records(
        [_record(), _record("OWL", checks=(GOOD, BAD)), _record("FEET", animation="", checks=())],
        tmp_path,
    )
    (tmp_path / "motion" / "asl").mkdir(parents=True)
    q = np.zeros((3, 1, 4), "<i2")
    q[..., 3] = 32767
    for sign in ("BOOK", "OWL"):
        clip = {
            "sign": sign,
            "lang": "asl",
            "fps": 30,
            "n": 3,
            "bones": ["head"],
            "q": base64.b64encode(q.tobytes()).decode(),
            "steps": [{"title": "Handshape", "text": "Flat </script>"}],
        }
        (tmp_path / "motion" / "asl" / f"{sign}.json").write_text(
            json.dumps(clip), encoding="utf-8"
        )
    return tmp_path


# ── status ───────────────────────────────────────────────────────────────────
def test_status_follows_the_evidence() -> None:
    assert _record(animation="").status is Status.UNVERIFIED
    assert _record(checks=()).status is Status.UNVERIFIED
    assert _record(checks=(GOOD, BAD)).status is Status.REQUIRES_CORRECTION
    assert _record(checks=(GOOD, NOTE)).status is Status.TECHNICALLY_VALIDATED


def test_only_a_qualified_person_makes_a_sign_verified(folder: Path) -> None:
    assert load_records("asl", folder)["BOOK"].status is Status.TECHNICALLY_VALIDATED
    after = add_review("BOOK", "asl", "A. Signer", "deaf_fluent", True, folder=folder)
    assert after.status is Status.LINGUISTICALLY_VERIFIED
    assert "A. Signer" in after.reviewer_status


def test_a_changed_animation_loses_its_approval(folder: Path) -> None:
    add_review("BOOK", "asl", "A. Signer", "teacher", True, folder=folder)
    save_records([_record(fingerprint="bb")], folder)
    record = load_records("asl", folder)["BOOK"]
    assert record.status is Status.TECHNICALLY_VALIDATED
    assert "review again" in record.reviewer_status


def test_a_reviewer_can_send_a_sign_back(folder: Path) -> None:
    after = add_review(
        "BOOK", "asl", "A. Signer", "interpreter", False, "Open the hands wider", folder=folder
    )
    assert after.status is Status.REQUIRES_CORRECTION


@pytest.mark.parametrize(
    ("sign", "name", "kind", "ok", "notes"),
    [
        ("BOOK", " ", "teacher", True, ""),  # nobody's name
        ("BOOK", "A", "developer", True, ""),  # not a qualification
        ("BOOK", "A", "teacher", False, ""),  # does not say what to change
        ("OWL", "A", "teacher", True, ""),  # a check still fails
        ("FEET", "A", "teacher", True, ""),  # nothing to look at
    ],
)
def test_reviews_that_prove_nothing_are_refused(
    folder: Path, sign: str, name: str, kind: str, ok: bool, notes: str
) -> None:
    with pytest.raises(ValueError):
        add_review(sign, "asl", name, kind, ok, notes, folder)
    assert not (folder / "reviews.json").exists()


# ── library ──────────────────────────────────────────────────────────────────
def test_library_offers_only_signs_with_a_movement(folder: Path) -> None:
    lib = InstructorLibrary.load("asl", folder)
    assert lib.signs() == ["BOOK", "OWL"]
    assert lib.missing() == ["FEET"]
    assert lib.clip("FEET") is None and lib.clip("NOTHING") is None


def test_languages_are_kept_apart(folder: Path) -> None:
    assert len(InstructorLibrary.load("psl", folder)) == 0


def test_a_clip_carries_its_status_and_failed_checks(folder: Path) -> None:
    clip = InstructorLibrary.load("asl", folder).clip("OWL")
    assert clip is not None
    assert clip["record"]["status"] == "requires_correction"
    assert clip["record"]["reviewer"] == "Waiting for a fluent signer."
    assert any("Palm direction" in t for t in clip["record"]["limits"])
    assert clip["about"] == "ASL, recording OWL, both hands"


# ── the page ─────────────────────────────────────────────────────────────────
def test_page_is_complete_and_safe(folder: Path) -> None:
    lib = InstructorLibrary.load("asl", folder)
    clips = [c for c in (lib.clip("BOOK"), lib.clip("OWL")) if c]
    page = instructor_html(clips, speed=0.5, mirror=True)
    assert len(re.findall(r"</script", page)) == 2  # only the page's own two scripts end
    assert '"speed":0.5' in page and '"mirror":true' in page
    assert "/app/static/" in page
    assert not re.search(r'(src|href)="https?://', page)  # nothing is loaded from elsewhere
    with pytest.raises(ValueError):
        instructor_html([])


def test_viewer_bundle_is_built() -> None:
    text = BUNDLE.read_text(encoding="utf-8")
    assert "SignInstructor" in text and len(text) > 200_000


# ── linguists' descriptions ──────────────────────────────────────────────────
def test_coded_descriptions_are_read_not_invented() -> None:
    book = coding("BOOK")
    assert book is not None and book.two_handed
    assert [s["title"] for s in steps(book)][:1] == ["Handshape"]
    assert coding("NOT_A_SIGN") is None


# ── the phone page's files ───────────────────────────────────────────────────
def test_phone_server_serves_only_the_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from sign_bridge.web import server

    (tmp_path / "instructor").mkdir()
    for name in ("instructor.glb", "secret.txt", "instructor/head_colour.webp"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setattr(server, "UI_STATIC", tmp_path)
    engine = SimpleNamespace(cfg=SimpleNamespace(resolve=lambda p: tmp_path / p))
    app = server.create_app(engine, server.Share("secret-code-123456789", 8765))
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        assert c.get("/app/static/instructor.glb").status_code == 200
        assert c.get("/app/static/instructor/head_colour.webp").status_code == 200
        for name in ("secret.txt", "instructor/..%2Fsecret.txt", "..%2Fserver.py", "skeleton.json"):
            assert c.get(f"/app/static/{name}").status_code == 404


def test_installed_check_needs_every_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib_module, "STATIC", tmp_path)
    assert not lib_module.model_ready()


# ── the viewer in the app ─────────────────────────────────────────────────────
def test_the_library_is_read_again_after_a_review(folder: Path) -> None:
    before = InstructorLibrary.load("asl", folder)
    assert InstructorLibrary.load("asl", folder) is before          # not read again on every click
    save_records(list(before.records.values()), folder)
    os.utime(folder / RECORDS_FILE, ns=(1, 1))
    assert InstructorLibrary.load("asl", folder) is not before


def test_the_app_keeps_one_viewer_open_and_sends_it_the_next_sign() -> None:
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    assert "window.viewer.next({ signs })" in page and "SignInstructor.mount(" in page
    assert "next(" in BUNDLE.read_text(encoding="utf-8")


# ── the sign-review command ──────────────────────────────────────────────────
def test_sign_review_overview_counts_every_status(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(records_module, "FOLDER", folder)
    assert records_module.main([]) == 0
    out = capsys.readouterr().out
    assert "Technically validated" in out and "Requires correction" in out
    assert "Unverified" in out and "   3  signs" in out


def test_sign_review_shows_one_signs_checks(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(records_module, "FOLDER", folder)
    assert records_module.main(["owl"]) == 0  # the sign's name is not case-sensitive
    out = capsys.readouterr().out
    assert "OWL (ASL)" in out and "Requires correction" in out
    assert "ok   Handshape" in out and "FAIL Palm direction" in out
    assert "limit: One signer." in out


def test_sign_review_writes_an_approval(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(records_module, "FOLDER", folder)
    argv = ["BOOK", "--approve", "--reviewer", "A. Signer", "--qualification", "fluent"]
    assert records_module.main(argv) == 0
    assert "Linguistically verified" in capsys.readouterr().out
    assert load_records("asl", folder)["BOOK"].review is not None


@pytest.mark.parametrize(
    "argv",
    [
        ["NOTHING"],  # no record
        ["BOOK", "--approve", "--change", "wider"],  # both at once
        ["BOOK", "--approve", "--qualification", "teacher"],  # nobody's name
    ],
)
def test_sign_review_refuses_bad_requests(
    folder: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(records_module, "FOLDER", folder)
    with pytest.raises(SystemExit) as exc:
        records_module.main(argv)
    assert exc.value.code == 2
    assert not (folder / "reviews.json").exists()


# ── what the viewer is told ──────────────────────────────────────────────────
def test_library_counts_every_status_including_empty_ones(folder: Path) -> None:
    counts = InstructorLibrary.load("asl", folder).counts()
    assert set(counts) == set(Status)
    assert counts[Status.TECHNICALLY_VALIDATED] == 1
    assert counts[Status.REQUIRES_CORRECTION] == 1
    assert counts[Status.UNVERIFIED] == 1
    assert counts[Status.LINGUISTICALLY_VERIFIED] == 0


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"hands": 1}, "ASL, recording BOOK, one hand"),
        ({"variant": ""}, "ASL, both hands"),
        ({"variant": "", "hands": 0}, "ASL"),
    ],
)
def test_about_leaves_out_what_is_not_known(kw: dict[str, Any], expected: str) -> None:
    assert lib_module.about(_record(**kw)) == expected


def test_summary_lists_advisory_checks_as_passed_count_only() -> None:
    out = lib_module.summary(_record(checks=(GOOD, NOTE)))
    assert out["checked"] == 2 and out["passed"] == 1
    assert out["limits"] == ["One signer."]  # an advisory note is not a failure
    assert out["label"] == "Technically validated"


def test_every_status_has_words() -> None:
    assert [s.label for s in Status] == [
        "Unverified",
        "Requires correction",
        "Technically validated",
        "Linguistically verified",
    ]


def test_review_wording_and_status_precedence() -> None:
    from sign_bridge.instructor.records import Review

    sent_back = Review(
        "BOOK", "asl", "aa", "A. Signer", "teacher", False, "wider", "2026-12-01T10:00"
    )
    record = _record(animation="", review=sent_back)
    assert record.status is Status.REQUIRES_CORRECTION  # a rejection outranks a missing animation
    assert (
        record.reviewer_status
        == "Change requested by A. Signer (Sign language teacher), 2026-12-01"
    )
    stranger = replace(sent_back, qualification="developer", approved=True)
    assert _record(review=stranger).status is Status.TECHNICALLY_VALIDATED
    assert _record(animation="").reviewer_status == "Nothing to review yet"
    assert _record().reviewer_status == "Waiting for a fluent signer"
