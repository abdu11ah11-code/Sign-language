"""Reaching the laptop from a phone: the Wi-Fi address and a free HTTPS link.

Phone browsers only open the camera on secure (HTTPS) pages, so the phone needs
an ``https://`` address for the laptop. Cloudflare's free "quick tunnel"
(``cloudflared``, no account needed) gives one: a random
``https://<words>.trycloudflare.com`` link that forwards to this laptop while
the app runs. Install it once with ``winget install Cloudflare.cloudflared``
(Windows) or ``brew install cloudflared`` (macOS).
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import threading
from pathlib import Path

from sign_bridge.logging_conf import get_logger

log = get_logger(__name__)

#: The link itself; not ``api.trycloudflare.com``, which cloudflared names in its errors.
_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
#: Asking for a link sometimes times out on Cloudflare's side (after 15 s), so ask again.
ATTEMPTS = 5
_WINDOWS_PLACES = (
    r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
    r"C:\Program Files\cloudflared\cloudflared.exe",
)


def lan_address() -> str | None:
    """This laptop's address on the local network (None when offline)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))     # no packet is sent; picks the outgoing interface
            ip = str(s.getsockname()[0])
    except OSError:
        return None
    return None if ip.startswith("127.") else ip


def find_cloudflared() -> str | None:
    """Path of the ``cloudflared`` program, or None when it is not installed."""
    found = shutil.which("cloudflared")
    if found:
        return found
    if os.name == "nt":
        for place in _WINDOWS_PLACES:
            if Path(place).is_file():
                return place
    return None


class Tunnel:
    """A running Cloudflare quick tunnel to ``http://127.0.0.1:<port>``."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.url: str | None = None
        self.error: str | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._ready = threading.Event()
        self._stopped = False

    def start(self, wait: float = 25.0) -> str | None:
        """Start the tunnel and wait for its link. Returns the link or None.

        Args:
            wait: Seconds to wait for each of the :data:`ATTEMPTS` tries.
        """
        exe = find_cloudflared()
        if exe is None:
            self.error = ("cloudflared is not installed. Install it once with: "
                          "winget install Cloudflare.cloudflared")
            return None
        for attempt in range(1, ATTEMPTS + 1):
            self.error = None
            self._ready.clear()
            try:
                self._proc = subprocess.Popen(
                    [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace")
            except OSError as exc:
                self.error = f"Could not start cloudflared: {exc}"
                return None
            reader = threading.Thread(target=self._read, name="tunnel-log", daemon=True)
            reader.start()
            self._ready.wait(wait)
            if self.url or self._stopped:
                return self.url
            log.info("tunnel_retry", attempt=attempt, reason=self.error)
            self._proc.terminate()      # so a late link cannot appear beside the next try's
            reader.join(5)
            if self.url:                # it came just as time ran out, and is closed now
                self.url = None
        self.error = "Cloudflare gave no link; check your internet and start again."
        return None

    def _read(self) -> None:
        """Read cloudflared's log until the link appears or the program exits."""
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self.url is None:
                m = _URL.search(line)
                if m:
                    self.url = m.group(0)
                    log.info("tunnel_ready", url=self.url)
                    self._ready.set()
        if self.url is None:
            self.error = "cloudflared stopped before giving a link."
        self._ready.set()

    def stop(self) -> None:
        """Close the tunnel if it is still running (safe to call twice)."""
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
