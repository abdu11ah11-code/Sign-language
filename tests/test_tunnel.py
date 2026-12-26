"""Phone access helpers: Wi-Fi address and the Cloudflare quick tunnel."""

from __future__ import annotations

from types import SimpleNamespace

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


def test_url_pattern_ignores_cloudflares_own_address_in_errors() -> None:
    line = 'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": timeout'
    assert tunnel._URL.search(line) is None


class _Cloudflared:
    """Stands in for the program: prints its lines, then exits."""

    runs: list[list[str]] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.stdout = iter(self.runs.pop(0))

    def poll(self) -> int:
        return 0

    def terminate(self) -> None:
        pass


FAILED = ['Post "https://api.trycloudflare.com/tunnel": context deadline exceeded\n']


def test_start_asks_again_when_cloudflare_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tunnel, "find_cloudflared", lambda: "cloudflared")
    monkeypatch.setattr(tunnel.subprocess, "Popen", _Cloudflared)
    _Cloudflared.runs = [FAILED, FAILED, ["|  https://brave-lion-42.trycloudflare.com  |\n"]]
    t = tunnel.Tunnel(8501)
    assert t.start(wait=5) == "https://brave-lion-42.trycloudflare.com"
    assert t.error is None


def test_start_gives_up_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tunnel, "find_cloudflared", lambda: "cloudflared")
    monkeypatch.setattr(tunnel.subprocess, "Popen", _Cloudflared)
    _Cloudflared.runs = [FAILED] * tunnel.ATTEMPTS
    t = tunnel.Tunnel(8501)
    assert t.start(wait=5) is None
    assert t.error is not None and "no link" in t.error
    assert _Cloudflared.runs == []


def test_start_reports_a_program_that_will_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("access denied")

    monkeypatch.setattr(tunnel, "find_cloudflared", lambda: "cloudflared")
    monkeypatch.setattr(tunnel.subprocess, "Popen", refuse)
    t = tunnel.Tunnel(8501)
    assert t.start(wait=0) is None
    assert t.error is not None and "Could not start cloudflared" in t.error


def test_stop_ends_only_a_running_tunnel() -> None:
    class Proc:
        def __init__(self, code: int | None) -> None:
            self.code = code
            self.ended = 0

        def poll(self) -> int | None:
            return self.code

        def terminate(self) -> None:
            self.ended += 1

    t = tunnel.Tunnel(8501)
    t.stop()  # nothing started yet: nothing to end
    running, finished = Proc(None), Proc(0)
    t._proc = running
    t.stop()
    t._proc = finished
    t.stop()
    assert (running.ended, finished.ended) == (1, 0)
    assert t._stopped


def test_find_cloudflared_looks_in_program_files_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Place:
        def __init__(self, path: str) -> None:
            self.path = path

        def is_file(self) -> bool:
            return "x86" not in self.path  # only the 64-bit folder has it

    # Swap the module's own names only: faking os.name for everyone breaks pathlib on Linux.
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: None)
    monkeypatch.setattr(tunnel, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(tunnel, "Path", Place)
    assert tunnel.find_cloudflared() == tunnel._WINDOWS_PLACES[1]


def test_lan_address_ignores_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    class Loopback:
        def __init__(self, *args: object) -> None:
            pass

        def __enter__(self) -> Loopback:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def connect(self, address: object) -> None:
            pass

        def getsockname(self) -> tuple[str, int]:
            return ("127.0.1.1", 5000)

    monkeypatch.setattr(tunnel.socket, "socket", Loopback)
    assert tunnel.lan_address() is None
