"""The learning viewer as one HTML page.

``viewer.min.js`` (built from ``tools/instructor/viewer``) and the signs' movements are written
into the page itself, because Streamlit serves ``.js`` files as plain text. The character's own
files come from the app's static folder.
"""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

BUNDLE = Path(__file__).with_name("viewer.min.js")
STATIC_URL = "/app/static/"


@lru_cache(maxsize=1)
def _script() -> str:
    # "</script" inside a string would end the page's script element.
    return BUNDLE.read_text(encoding="utf-8").replace("</script", "<\\/script")


def _data(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def instructor_html(
    clips: Sequence[dict[str, Any]],
    *,
    base: str = STATIC_URL,
    panel: bool = True,
    mirror: bool = False,
    speed: float = 1.0,
    view: str = "front",
    play: bool = True,
    padding: int = 0,
) -> str:
    """The page that shows ``clips`` one after another (from :meth:`InstructorLibrary.clip`).

    Args:
        clips: One sign, or a sentence as a row of signs.
        base: Where the character's files are served.
        panel: With one sign: show its steps, source and checks beside the picture.
        mirror: Start in mirror practice (labelled in the picture).
        speed: 0.25, 0.5, 0.75 or 1.
        view: Starting camera: front, side, eyes, hands or face.
        play: Start playing; otherwise the sign waits at its first position.
        padding: Space around the viewer in pixels.
    """
    if not clips:
        raise ValueError("no sign to show")
    options = {"panel": panel, "mirror": mirror, "speed": speed, "view": view, "play": play}
    title = html.escape(" ".join(str(c.get("label", c["sign"])) for c in clips))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title>"
        f"<style>html,body{{margin:0;height:100%;background:#F7F5F0}}#v{{height:100%;box-sizing:border-box;padding:{padding}px}}</style>"
        f'</head><body><div id="v"></div><script>{_script()}</script><script>'
        f'window.viewer=SignInstructor.mount(document.getElementById("v"),{{base:{_data(base)},'
        f"options:{_data(options)},signs:{_data(list(clips))}}});"
        "</script></body></html>"
    )
