"""Tests for the landing page (ui/landing.py) and the app's welcome screen."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from sign_bridge.ui import landing

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def _section(page: str, name: str) -> str:
    start = page.index(f'id="{name}"')
    return page[start:page.index("</section>", start)]


def test_web_page_is_a_whole_document_pointing_to_the_code() -> None:
    page = landing.landing_page("web")
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    assert "<title>SignBridge</title>" in page
    assert landing.REPO_URL in page and "localhost" not in page  # public page: no local app
    assert "[VIDEO]" not in page and "[UNIVERSITY]" not in page  # no unfinished placeholders
    assert '<script type="module" src="landing/page.js"></script>' in page
    assert "data-start" not in page                      # visitors cannot start the app from it
    assert "© 2026 Abdullah. All rights reserved." in page


def test_app_page_brings_its_own_script() -> None:
    """The app must look the same without internet: only the link to the code leads outside."""
    page = landing.landing_page("app")
    assert "importmap" not in page and "cdn." not in page
    assert not re.search(r"<script[^>]*\bsrc=", page)
    assert f'data-assets="{landing.ASSETS_URL}"' in page
    outside = set(re.findall(r'(?:src|href)="https?://([^/"]+)', page))
    assert outside <= {"github.com"}
    assert "fonts.googleapis.com" not in page and "fonts.gstatic.com" not in page
    # the whole script is there, and nothing in it ends the script element early
    script = page[page.index('<script type="module">\n') + 23:page.rindex("\n</script>")]
    assert "</script" not in script
    assert script.replace("<\\/script", "</script") == landing.BUNDLE.read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["web", "app"])
def test_no_template_marks_are_left(mode: landing.Mode) -> None:
    page = landing.landing_page(mode)
    for mark in ("{{assets}}", "{{script}}", "<!--web-->", "<!--/web-->", "<!--app-->",
                 "<!--/app-->"):
        assert mark not in page, mark


def test_app_page_points_to_start_signing_instead_of_itself() -> None:
    page = landing.landing_page("app")
    assert landing.REPO_URL + "#readme" not in page
    # the opening, the small button that follows the reader, the end
    assert len(re.findall(r"<button[^>]* data-start>Start signing</button>", page)) == 3
    assert ".st-key-start_signing button" in page


def test_every_file_the_page_asks_for_is_there() -> None:
    page = landing.landing_page("app")
    asked = set(re.findall(re.escape(landing.ASSETS_URL) + r"([\w.]+)", page))
    script = landing.BUNDLE.read_text(encoding="utf-8")
    for name in ("colour", "tone", "relief", "folds", "rough"):  # the skin, asked for by the script
        assert f'"{name}"' in script
        asked.add(f"{name}.webp")
    letters = json.loads((landing.ASSETS / "hand.json").read_text(encoding="utf-8"))["letters"]
    for hand in letters.values():                        # the flesh and light of each letter
        flesh, light = hand["file"], hand.get("light", hand["file"])
        asked |= {f"{flesh}.bin", f"{light}.webp"}
    assert asked == {f.name for f in landing.ASSETS.iterdir()}


@pytest.mark.parametrize("mode", ["web", "app"])
def test_typefaces_come_with_the_page_and_their_licence(mode: landing.Mode) -> None:
    page = landing.landing_page(mode)
    licence = (landing.ASSETS / "fonts.txt").read_text(encoding="utf-8")
    faces = dict(re.findall(r'@font-face \{ font-family: "?([\w ]+)"?;.*?/(\w+\.woff2)"', page))
    assert set(faces) == {"Bagel Fat One", "Figtree", "Gulzar"}
    for name, file in faces.items():
        assert (landing.ASSETS / file).read_bytes()[:4] == b"wOF2"
        assert file in licence and name in licence
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence


def test_the_hands_know_the_whole_alphabet() -> None:
    hand = json.loads((landing.ASSETS / "hand.json").read_text(encoding="utf-8"))
    assert set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") <= set(hand["letters"])
    end = max(start + count for start, count, _ in hand["parts"].values())
    assert (landing.ASSETS / "hand.bin").stat().st_size >= end


def test_numbers_on_the_page_are_the_measured_ones() -> None:
    page = landing.landing_page("web")
    for number in ("93.93", "79.58", "88.05", "91.60", "92.64", "92.79",
                   "89.9", "3.8", "90.7", "93.97", "89.8"):
        assert number in page, number
    assert "73.27" not in page                            # only ASL Citizen scores are shown


def test_drawn_scores_match_their_labels() -> None:
    """Each knitted arm is as long as the number beside it says."""
    page = landing.landing_page("web")
    arms = re.findall(r'<li style="--v: ([\d.]+)">.*?<span class="value">([\d.]+)%</span>', page)
    assert len(arms) == 6
    assert all(drawn == written for drawn, written in arms)
    # the crowd: 90 + 4 + 6 hands are the live scores, rounded, and what is left of 100
    key = re.findall(r"</i>(\d+) ", _section(page, "results"))
    assert [int(n) for n in key] == [round(89.9), round(3.8), 100 - round(89.9) - round(3.8)]


def test_page_says_that_no_fluent_signer_checked_the_signs() -> None:
    page = landing.landing_page("web")
    assert "No fluent signer has checked the signs." in _section(page, "limits")
    assert "verified" not in page.lower()


def test_unknown_mode_and_broken_template_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        landing.landing_page("print")  # type: ignore[arg-type]
    broken = tmp_path / "landing.html"
    text = landing.TEMPLATE.read_text(encoding="utf-8").replace("{{script}}", "x")
    broken.write_text(text, encoding="utf-8")
    monkeypatch.setattr(landing, "TEMPLATE", broken)
    with pytest.raises(ValueError, match="script"):
        landing.landing_page("app")


def test_docs_page_is_built_from_the_template() -> None:
    if not (DOCS / "index.html").is_file():
        pytest.skip("docs/ not in this checkout")
    again = "docs/ is out of date: run python -m sign_bridge.ui.landing docs/index.html"
    assert (DOCS / "index.html").read_text(encoding="utf-8") == landing.landing_page("web"), again
    script = (DOCS / "landing" / "page.js").read_text(encoding="utf-8")
    assert script == landing.BUNDLE.read_text(encoding="utf-8"), again
    for file in landing.ASSETS.iterdir():
        assert (DOCS / "landing" / file.name).read_bytes() == file.read_bytes(), again


def test_docs_are_written_with_everything_beside_the_page(tmp_path: Path) -> None:
    landing.main([str(tmp_path / "index.html")])
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert page == landing.landing_page("web")
    files = {f.name for f in (tmp_path / "landing").iterdir()}
    assert files == {"page.js"} | {f.name for f in landing.ASSETS.iterdir()}
    for name in re.findall(r'(?:src|href)="landing/([\w.]+)"', page):
        assert name in files, name


def test_app_opens_on_the_welcome_screen() -> None:
    source = (ROOT / "src" / "sign_bridge" / "ui" / "app.py").read_text(encoding="utf-8")
    assert 'setdefault("view", "home")' in source
    assert 'key="start_signing"' in source and '"Home page"' in source
    assert "100vh" in source                              # the welcome page fills the window
    assert 'landing_page("app")' in source


def test_streamlits_hint_for_developers_never_covers_the_welcome_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a PC with a coding agent Streamlit puts a card over the page's text and button."""
    skills = pytest.importorskip("streamlit.web.skills")
    from streamlit.web import cli

    from sign_bridge import main

    monkeypatch.setattr(skills, "should_show_skills_nudge", lambda app_dir=None: True)
    monkeypatch.setattr(sys, "argv", ["sign-bridge"])
    monkeypatch.setattr(cli, "main", lambda: 0)
    with pytest.raises(SystemExit):
        main.run_app()
    assert skills.should_show_skills_nudge() is False
    theme = (ROOT / "src" / "sign_bridge" / "ui" / "theme.py").read_text(encoding="utf-8")
    assert '[data-testid="stSkillsNudgeAnchor"] {{ display:none; }}' in theme


def test_instructor_loads_after_the_welcome_page_has_opened() -> None:
    """The page says when its hands are up; the hidden instructor waits for that word."""
    viewer = ROOT / "src" / "sign_bridge" / "instructor" / "page" / "index.html"
    assert 'dataset.welcome === "open"' in viewer.read_text(encoding="utf-8")
    assert "dataset.welcome" in landing.BUNDLE.read_text(encoding="utf-8")


def test_page_section_links_scroll_instead_of_reloading_the_app() -> None:
    """Inside the app the page sits in a frame whose address is the app's own, so a bare
    "#results" link would load the whole app into the frame; the page scrolls instead."""
    page = landing.landing_page("app")
    links = set(re.findall(r'href="#([a-z]+)"', page))
    assert {"method", "results", "limits"} <= links
    for section in links:
        assert f'id="{section}"' in page, section
    assert """querySelectorAll('a[href^="#"]')""" in page and "preventDefault" in page
    assert "scrollIntoView" in page


def test_results_name_every_score() -> None:
    page = landing.landing_page("web")
    for name in ("Accuracy", "F1 score", "Precision", "Recall", "Live accuracy",
                 "Live errors", "PSL accuracy", "PSL F1 score"):
        assert f"<b>{name}</b>" in page, name
