"""The SignBridge landing page, in two forms built from one template (``landing.html``).

* ``"app"``: the welcome screen inside the app. The script that draws the 3D hands is written
  into the page, the hands themselves come from the app's static folder, and the **Start
  signing** buttons press the app's own (hidden) Start signing button.
* ``"web"``: the public page (``docs/index.html``, served by GitHub Pages) with the same script
  and hands beside it in ``docs/landing/``. Visitors cannot run the app from it (the app reads
  a local webcam), so its buttons lead to the code on GitHub.

The script ``landing.min.js`` and the files in ``static/landing`` are made by ``tools/landing``.

Run ``python -m sign_bridge.ui.landing docs/index.html`` to rebuild the public page after
editing the template.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Literal

TEMPLATE = Path(__file__).with_name("landing.html")
BUNDLE = Path(__file__).with_name("landing.min.js")
ASSETS = Path(__file__).with_name("static") / "landing"
ASSETS_URL = "/app/static/landing/"
REPO_URL = "https://github.com/abdu11ah11-code/Sign-language"

Mode = Literal["web", "app"]

# What stands between <!--app--> and <!--/app--> is for the app only, <!--web--> for the website.
_ONLY = re.compile(r"[ \t]*<!--(web|app)-->\n?(.*?)<!--/\1-->\n?", re.S)

def landing_page(mode: Mode = "web") -> str:
    """The landing page as one complete HTML document.

    Raises:
        ValueError: An unknown mode, or a template that no longer has the parts the two forms
            replace (so a template edit cannot silently break the page inside the app).
    """
    if mode not in ("web", "app"):
        raise ValueError(f"unknown landing page mode: {mode!r}")
    page = TEMPLATE.read_text(encoding="utf-8")
    for part in ("{{assets}}", "{{script}}", "<!--web-->", "<!--app-->", "data-start"):
        if part not in page:
            raise ValueError(f"landing.html no longer contains {part!r}")
    page = _ONLY.sub(lambda m: m[2] if m[1] == mode else "", page)
    if mode == "web":
        page = page.replace("{{assets}}", "landing/")
        return page.replace("{{script}}", '<script type="module" src="landing/page.js"></script>')
    page = page.replace("{{assets}}", ASSETS_URL)
    # "</script" inside a string would end the page's script element
    script = BUNDLE.read_text(encoding="utf-8").replace("</script", "<\\/script")
    return page.replace("{{script}}", f'<script type="module">\n{script}\n</script>')


def main(argv: list[str] | None = None) -> None:
    """Write the public page and its files: ``python -m sign_bridge.ui.landing docs/index.html``."""
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0] if args else "docs/index.html")
    out.write_text(landing_page("web"), encoding="utf-8", newline="\n")
    beside = out.parent / "landing"
    beside.mkdir(exist_ok=True)
    shutil.copyfile(BUNDLE, beside / "page.js")
    for file in sorted(ASSETS.iterdir()):
        shutil.copyfile(file, beside / file.name)
    print("wrote", out, "and", beside)


if __name__ == "__main__":
    main()
