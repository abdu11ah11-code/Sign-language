"""Phone access helpers: Wi-Fi address and the Cloudflare quick tunnel."""

from __future__ import annotations

import pytest

from sign_bridge.web import tunnel


def test_url_pattern_finds_quick_tunnel_link_in_log_line() -> None:
    line = "2026-12-18 INF |  https://brave-lion-42.trycloudflare.com  |"
    match = tunnel._URL.search(line)
    assert match is not None
    assert match.group(0) == "https://brave-lion-42.trycloudflare.com"


def test_url_pattern_ignores_other_hosts() -> None:
    assert tunnel._URL.search("https://example.com/trycloudflare.com") is None


def test_find_cloudflared_prefers_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: "/usr/bin/cloudflared")
    assert tunnel.find_cloudflared() == "/usr/bin/cloudflared"


def test_start_without_cloudflared_sets_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tunnel, "find_cloudflared", lambda: None)
    t = tunnel.Tunnel(8501)
    assert t.start(wait=0) is None
    assert t.error is not None and "winget install" in t.error


def test_lan_address_is_none_when_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    class Offline:
        def __init__(self, *args: object) -> None:
            raise OSError("network unreachable")

    monkeypatch.setattr(tunnel.socket, "socket", Offline)
    assert tunnel.lan_address() is None
