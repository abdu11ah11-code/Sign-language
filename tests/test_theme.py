"""Tests for the Field Guide CSS and masthead (ui/theme.py)."""

from __future__ import annotations

import pytest

from sign_bridge.ui import theme


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect what the theme hands to ``st.markdown`` instead of rendering it."""
    out: list[str] = []

    def fake_markdown(body: str, unsafe_allow_html: bool = False) -> None:
        assert unsafe_allow_html                       # raw CSS/HTML, not Markdown
        out.append(body)

    monkeypatch.setattr(theme.st, "markdown", fake_markdown)
    return out


def test_light_theme_uses_the_paper_palette_and_hairline_rules(written: list[str]) -> None:
    theme.inject_theme()
    css = written[0]
    assert "--paper:#F7F5F0" in css and "--ink:#181611" in css
    assert "--rule:1px" in css and "--base:18px" in css


def test_high_contrast_swaps_the_palette_and_thickens_rules(written: list[str]) -> None:
    theme.inject_theme(high_contrast=True, base_font_px=22)
    css = written[0]
    assert "--paper:#FFFFFF" in css and "--ink:#000000" in css
    assert "--rule:2px" in css and "--base:22px" in css
    assert "#F7F5F0" not in css


def test_css_is_a_single_style_block_with_reduced_motion(written: list[str]) -> None:
    theme.inject_theme()
    css = written[0].strip()
    assert css.startswith("<style>") and css.endswith("</style>")
    assert "prefers-reduced-motion" in css


def test_masthead_names_the_language_in_capitals(written: list[str]) -> None:
    theme.masthead("psl")
    assert "<b>PSL</b>" in written[0] and 'class="fg-masthead"' in written[0]
