"""The 3D instructor in the app: the Learn tab, and the small viewer other tabs show.

The Learn tab puts one sign on a big stage with its explanation, its source and its checks.
A fluent signer can write down their judgement of a sign right below it; only that turns a
sign from "Technically validated" into "Linguistically verified"
(:mod:`sign_bridge.instructor.records`).
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from sign_bridge.instructor.library import InstructorLibrary, model_ready
from sign_bridge.instructor.records import QUALIFICATIONS, Status, add_review
from sign_bridge.instructor.viewer import PAGE

_LANGUAGE = {"asl": "American Sign Language (ASL)", "psl": "Pakistan Sign Language (PSL)"}


def library(language: str) -> InstructorLibrary:
    """The instructor's signs in a language; empty when the character or the signs are missing."""
    if not model_ready():
        return InstructorLibrary(language, {}, InstructorLibrary.load(language).folder)
    return InstructorLibrary.load(language)


_viewer = components.declare_component("signbridge_instructor", path=str(PAGE))


def show(
    clips: Sequence[dict[str, Any]],
    height: int,
    *,
    key: str,
    panel: bool = True,
    padding: int = 0,
) -> None:
    """The viewer with ``clips``. Under the same ``key`` it stays open and only the sign changes."""
    _viewer(signs=list(clips), options={"panel": panel}, height=height, padding=padding, key=key)


def warm_up() -> None:
    """Load the character while the person is still on the home page. Nothing is shown."""
    if model_ready():
        _viewer(warm=True, height=0, key="instructor_warm")


def render() -> None:
    """The Learn tab."""
    from sign_bridge.language.psl_lexicon import display_name

    language = st.session_state["language"]
    lib = library(language)
    if not len(lib):
        st.info(
            f"The 3D instructor has no {_LANGUAGE.get(language, language)} signs yet. A sign is "
            "only shown when a recording of a signer stands behind it, and this language has "
            "none installed."
        )
        return
    left, right = st.columns([1.2, 1])
    counts = lib.counts()
    wanted = right.selectbox(
        "Show signs that are",
        ["All", *(s for s in Status if counts[s] and s != Status.UNVERIFIED)],
        key=f"learn_status_{language}",
        format_func=lambda s: getattr(s, "label", s),
    )
    choices = [s for s in lib.signs() if wanted == "All" or lib.records[s].status == wanted]
    sign = left.selectbox(
        f"Sign to learn ({len(choices)})",
        choices,
        index=choices.index("HELLO") if "HELLO" in choices else 0,
        key=f"learn_sign_{language}",
        format_func=display_name,
    )
    clip = lib.clip(str(sign))
    if clip is None:
        return
    show([clip], height=690, padding=2, key=f"learn_viewer_{language}")
    _about(lib, str(sign))


def _about(lib: InstructorLibrary, sign: str) -> None:
    """Checks, review form and what the library does not have."""
    from sign_bridge.language.psl_lexicon import display_name

    record = lib.records[sign]
    with st.expander(f"How {display_name(sign)} was checked: {record.status.label.lower()}"):
        rows = "".join(
            f"<tr><td>{html.escape(c.name)}</td><td>{html.escape(c.measured)}</td><td>{html.escape(c.expected)}</td>"
            f"<td>{'Passed' if c.passed else 'Noted' if c.advisory else 'Failed'}</td></tr>"
            for c in record.checks
        )
        st.markdown(
            "<table><thead><tr><th>Check</th><th>Measured</th><th>Expected</th><th>Result</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>",
            unsafe_allow_html=True,
        )
        st.caption(
            "These checks compare the animation with its reference recording and with the "
            "linguists' description of the sign. They cannot tell whether it is good signing."
        )
        st.markdown(f"**Face:** {html.escape(record.facial)}")
        st.markdown(f"**Review:** {html.escape(record.reviewer_status)}")
    with st.expander("Review this sign (for fluent signers)"):
        _review(lib.language, sign)
    counts, missing = lib.counts(), lib.missing()
    with st.expander(f"All {len(lib.records)} signs of the app"):
        st.markdown("  \n".join(f"{n} {s.label.lower()}" for s, n in counts.items() if n))
        if missing:
            st.markdown(
                "No reference recording, so not shown: "
                + ", ".join(display_name(s) for s in missing)
                + "."
            )


def _review(language: str, sign: str) -> None:
    with st.form(f"review_{language}_{sign}", clear_on_submit=True):
        st.caption(
            "Please watch the sign at normal speed and from the side first. Your name is kept "
            "with the review on this computer."
        )
        name = st.text_input("Your name")
        kind = st.selectbox(
            "You are a", list(QUALIFICATIONS), format_func=lambda k: QUALIFICATIONS[k]
        )
        verdict = st.radio("The sign as shown", ["Is correct", "Needs a change"], horizontal=True)
        notes = st.text_area("What should change, or anything a learner should know")
        if st.form_submit_button("Save review"):
            try:
                record = add_review(sign, language, name, kind, verdict == "Is correct", notes)
            except ValueError as e:
                st.error(f"Not saved: {e}.")
            else:
                st.success(f"Saved. This sign is now marked: {record.status.label}.")
