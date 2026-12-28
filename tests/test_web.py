"""The phone/PC web app: frame format, access rules and the live WebSocket.

A fake engine stands in for the trained models, so these tests need no
TensorFlow, MediaPipe or camera.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sign_bridge.capture.holistic import LIP_LANDMARK_INDICES, POSE_LANDMARK_INDICES, RAW_DIM
from sign_bridge.web.engine import (
    FRAME_BYTES,
    BadFrame,
    Engine,
    RecognizerSession,
    decode_frame,
    encode_frame,
)

STATIC = Path(__file__).resolve().parents[1] / "src" / "sign_bridge" / "web" / "static"


# ── frame format ─────────────────────────────────────────────────────────────
def test_frame_round_trip() -> None:
    feats = np.linspace(0, 1, RAW_DIM, dtype=np.float32)
    t, res = decode_frame(encode_frame(12.25, feats, left=False, right=True))
    assert t == pytest.approx(12.25)
    assert np.allclose(res.features, feats)
    assert res.hands_visible and res.right_hand_visible and not res.left_hand_visible


@pytest.mark.parametrize("data", [b"", b"x" * (FRAME_BYTES - 4),
                                  np.full(FRAME_BYTES // 4, np.nan, "<f4").tobytes()])
def test_bad_frames_are_refused(data: bytes) -> None:
    with pytest.raises(BadFrame):
        decode_frame(data)


def test_browser_uses_the_same_landmark_layout() -> None:
    """app.js must pick the same pose and lip points as capture/holistic.py."""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    pose = [int(v) for v in re.search(r"const POSE = \[([^\]]*)\]", js).group(1).split(",")]
    lips = [int(v) for v in re.search(r"const LIPS = \[([^\]]*)\]", js, re.S).group(1).split(",")]
    assert tuple(pose) == POSE_LANDMARK_INDICES
    assert tuple(lips) == LIP_LANDMARK_INDICES
    assert "selfieMode: true" in js            # flipped like the desktop webcam


# ── fake engine ──────────────────────────────────────────────────────────────
class _Builder:
    current_word = ""
    pending_sentence = ""
    last_tokens: list[str] = []


class _Pipeline:
    """Locks the sign DOG on the 3rd frame with hands, ends the sentence when hands drop."""

    mode = "segment"

    def __init__(self) -> None:
        self.builder = _Builder()
        self.n = 0

    def process_frame(self, result: Any, now: float) -> Any:
        self.n += 1
        locked = "DOG" if self.n == 3 else None
        sentence = "DOG" if (not result.hands_visible and self.n > 3) else None
        return SimpleNamespace(
            hands_visible=result.hands_visible, phase="signing" if result.hands_visible else "idle",
            current_sign=locked, confidence=0.9 if locked else 0.0, unsure=False, live_sign=None,
            top_predictions=(("DOG", 0.9),) if locked else (), current_word="",
            pending_sentence="", locked_sign=locked, finalized_sentence=sentence)

    def force_end_sentence(self) -> str:
        return "DOG"

    def reset(self) -> None:
        self.n = 0


class FakeEngine:
    def __init__(self, tmp: Path) -> None:
        self.cfg = SimpleNamespace(resolve=lambda p: tmp / p, ai=SimpleNamespace(provider="gemini"))
        self.saved: list[str] = []

    def model_status(self, lang: str) -> dict[str, Any]:
        return {"ready": True, "signs": 250, "models": 3, "error": None}

    def model(self, lang: str) -> Any:
        return SimpleNamespace(labels=["DOG"] * 250, count=3)

    def new_session(self, lang: str) -> RecognizerSession:
        return RecognizerSession(_Pipeline(), lang)

    def signer_ready(self, lang: str, away: bool = False) -> bool:
        return True

    def library(self, lang: str) -> list[str]:
        return ["DOG"]

    def known_signs(self, lang: str, away: bool = False) -> list[str]:
        return ["DOG"]

    def sample_signs(self, lang: str, n: int = 24, away: bool = False) -> list[str]:
        return ["DOG"]

    def ai_ready(self) -> bool:
        return False

    def compose(self, signs: list[str], lang: str, use_ai: bool = True) -> dict[str, Any]:
        self.ai_asked = [*getattr(self, "ai_asked", []), use_ai]
        return {"signs": signs, "sentences": [" ".join(signs).capitalize() + "."],
                "source": "plain", "error": None}

    def plan(self, text: str, lang: str, away: bool = False) -> dict[str, Any]:
        return {"words": [{"word": text, "sign": "DOG"}], "playable": 1, "missing": [], "known": 1}

    def sign_page(self, text: str, lang: str, slow: bool, mirror: bool, height: int,
                  away: bool = False) -> str:
        self.page_away = away
        return f"<!doctype html><p>{text}</p>"

    def save_key(self, key: str) -> None:
        self.saved.append(key)


@pytest.fixture()
def server(tmp_path: Path) -> Any:
    pytest.importorskip("httpx")
    from sign_bridge.web.server import Share, create_app

    engine = FakeEngine(tmp_path)
    share = Share("secret-code-123456789", 8765)
    return engine, share, create_app(engine, share)


def _client(app: Any, host: str) -> Any:
    from starlette.testclient import TestClient

    return TestClient(app, client=(host, 50000))


# ── access ───────────────────────────────────────────────────────────────────
def test_laptop_opens_the_app_without_a_code(server: Any) -> None:
    _, _, app = server
    with _client(app, "127.0.0.1") as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/status").json()["local"] is True


def test_phone_needs_the_code_then_keeps_it(server: Any) -> None:
    _, share, app = server
    with _client(app, "192.168.1.20") as c:
        assert c.get("/api/status").status_code == 403
        r = c.get(f"/?k={share.token}", follow_redirects=False)
        assert r.status_code == 303 and "sb_access" in r.headers["set-cookie"]
        c.cookies.set("sb_access", share.token)
        status = c.get("/api/status").json()
        assert status["local"] is False and status["models"]["asl"]["ready"]


def test_tunnel_traffic_is_not_treated_as_the_laptop(server: Any) -> None:
    _, _, app = server
    with _client(app, "127.0.0.1") as c:
        r = c.get("/api/status", headers={"cf-connecting-ip": "8.8.8.8"})
        assert r.status_code == 403
        assert c.post("/api/key", json={"key": "abcdefghijk"},
                      headers={"cf-ray": "x"}).status_code == 403


# Made up. Put together here so that secret scanners do not take it for a real key.
KEY = "AIza" + "-made-up-key-for-this-test-only-123"


def test_only_the_laptop_can_save_the_ai_key(server: Any) -> None:
    engine, _, app = server
    with _client(app, "127.0.0.1") as c:
        assert c.post("/api/key", json={"key": KEY}).json()["ok"] is True
        wrong = c.post("/api/key", json={"key": "my password"})
        assert wrong.status_code == 400 and "my password" not in wrong.text
    assert engine.saved == [KEY]


def test_vendor_route_only_serves_mediapipe_files(server: Any) -> None:
    _, _, app = server
    with _client(app, "127.0.0.1") as c:
        assert c.get("/vendor/holistic/..%2Fsecrets.toml").status_code == 404
        assert c.get("/vendor/holistic/evil.js").status_code == 404


# ── the API ──────────────────────────────────────────────────────────────────
def test_compose_plan_and_signer(server: Any) -> None:
    _, _, app = server
    with _client(app, "127.0.0.1") as c:
        reply = c.post("/api/compose", json={"signs": ["DOG"], "lang": "asl"}).json()
        assert reply["sentences"] == ["Dog."]
        assert c.get("/api/plan", params={"text": "dog"}).json()["playable"] == 1
        assert "<p>dog</p>" in c.get("/api/signer", params={"text": "dog"}).text


def test_websocket_streams_signs_and_sentences(server: Any) -> None:
    _, share, app = server
    hands = np.full(RAW_DIM, 0.5, np.float32)
    with _client(app, "127.0.0.1") as c, c.websocket_connect("/ws?lang=asl") as ws:
        assert ws.receive_json()["type"] == "loading"
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["models"] == 3
        for i in range(3):
            ws.send_bytes(encode_frame(i / 10, hands, True, True))
        msgs = [json.loads(ws.receive_text()) for _ in range(2)]
        assert msgs[-1]["event"] == "sign" and msgs[-1]["locked"] == "DOG"
        ws.send_bytes(encode_frame(0.4, np.zeros(RAW_DIM, np.float32), False, False))
        end = json.loads(ws.receive_text())
        assert end["event"] == "sentence" and end["sentence"] == "DOG"
        ws.send_text(json.dumps({"cmd": "ping"}))
        assert json.loads(ws.receive_text())["type"] == "pong"


def test_websocket_refuses_strangers(server: Any) -> None:
    from starlette.websockets import WebSocketDisconnect

    _, _, app = server
    with (_client(app, "10.0.0.5") as c, pytest.raises(WebSocketDisconnect),
          c.websocket_connect("/ws") as ws):
        ws.receive_json()


def test_share_links_carry_the_code(server: Any) -> None:
    _, share, _ = server
    share.lan_ip = "192.168.1.9"
    assert share.links()["phone"] == f"http://192.168.1.9:8765/?k={share.token}"
    share.tunnel_url = "https://abc.trycloudflare.com"
    links = share.links()
    assert links["secure"] and links["phone"].startswith("https://abc.trycloudflare.com/?k=")


# ── the public website ───────────────────────────────────────────────────────
@pytest.fixture()
def public_app(tmp_path: Path) -> Any:
    pytest.importorskip("httpx")
    from sign_bridge.web.server import Share, create_app

    engine = FakeEngine(tmp_path)
    return engine, create_app(engine, Share("secret-code-123456789", 7860), public=True)


def test_public_site_needs_no_code(public_app: Any) -> None:
    _, app = public_app
    with _client(app, "10.0.0.5") as c:
        assert c.get("/").status_code == 200
        status = c.get("/api/status").json()
        assert status["hosted"] is True and status["local"] is False
        with c.websocket_connect("/ws?lang=asl") as ws:
            assert ws.receive_json()["type"] == "loading"


def test_public_site_never_trusts_a_local_looking_visitor(public_app: Any) -> None:
    """Behind the host's proxy every visitor can look like 127.0.0.1."""
    engine, app = public_app
    with _client(app, "127.0.0.1") as c:
        assert c.post("/api/key", json={"key": "AIza-test-key"}).status_code == 403
        assert c.get("/api/share").status_code == 403
    assert engine.saved == []


# ── a link shared with other people ──────────────────────────────────────────
def test_visitors_never_get_the_instructor_movements(server: Any) -> None:
    """They are made from ASL Citizen, which may not be passed on."""
    engine, share, app = server
    with _client(app, "127.0.0.1") as c:
        c.get("/api/signer", params={"text": "dog"})
        assert engine.page_away is False
        c.get("/api/signer", params={"text": "dog", "k": share.token}, headers={"cf-ray": "x"})
        assert engine.page_away is True


def test_engine_gives_visitors_no_instructor_signs(monkeypatch: pytest.MonkeyPatch) -> None:
    from sign_bridge.config import load_config
    from sign_bridge.web import engine as mod

    class Lib(list):
        folder = Path()

        def signs(self) -> list[str]:
            return list(self)

    monkeypatch.setattr(mod.InstructorLibrary, "load", classmethod(lambda *a: Lib(["DOG"])))
    monkeypatch.setattr(mod, "model_ready", lambda: True)
    e = mod.Engine(load_config())
    assert e.instructor("asl").signs() == ["DOG"]
    assert e.instructor("asl", away=True).signs() == []


def test_visitors_share_a_limited_number_of_ai_sentences(server: Any) -> None:
    from sign_bridge.web.server import AWAY_AI_PER_MINUTE

    engine, share, app = server
    body = {"signs": ["DOG"], "lang": "asl"}
    with _client(app, "10.0.0.5") as c:
        for _ in range(AWAY_AI_PER_MINUTE + 1):
            assert c.post(f"/api/compose?k={share.token}", json=body).status_code == 200
    assert engine.ai_asked == [True] * AWAY_AI_PER_MINUTE + [False]
    with _client(app, "127.0.0.1") as c:      # the laptop itself is never held back
        c.post("/api/compose", json=body)
    assert engine.ai_asked[-1] is True


def test_warm_up_loads_speech_too(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from sign_bridge.config import load_config
    from sign_bridge.inference import stt

    heard = threading.Event()
    monkeypatch.setattr(Engine, "model", lambda self, lang: None)
    monkeypatch.setattr(stt.SpeechToText, "transcribe", lambda self, audio: heard.set() or "")
    Engine(load_config()).warm_up()
    assert heard.wait(10)


# ── the access code and share links ──────────────────────────────────────────
def _cfg(root: Path) -> Any:
    return SimpleNamespace(
        ai=SimpleNamespace(secrets_file=".streamlit/secrets.toml"),
        resolve=lambda p: root / p,
    )


def test_access_code_is_kept_between_runs(tmp_path: Path) -> None:
    pytest.importorskip("starlette")
    from sign_bridge.web.server import access_token

    first = access_token(_cfg(tmp_path))
    assert len(first) >= 16
    assert (tmp_path / ".streamlit" / "web_access_code").read_text(encoding="utf-8") == first
    assert access_token(_cfg(tmp_path)) == first


def test_a_short_saved_code_is_replaced(tmp_path: Path) -> None:
    pytest.importorskip("starlette")
    from sign_bridge.web.server import access_token

    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "web_access_code").write_text("short\n", encoding="utf-8")
    code = access_token(_cfg(tmp_path))
    assert code != "short" and len(code) >= 16


def test_share_links_fall_back_to_wifi_then_to_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("starlette")
    from sign_bridge.web import server as server_module

    monkeypatch.setattr(server_module, "lan_address", lambda: "192.168.1.9")
    share = server_module.Share("code-1234567890abcdef", 8765)
    links = share.links()
    assert links["lan"] == "http://192.168.1.9:8765"
    assert links["phone"] == "http://192.168.1.9:8765/?k=code-1234567890abcdef"
    assert links["secure"] is False

    monkeypatch.setattr(server_module, "lan_address", lambda: None)
    offline = server_module.Share("code-1234567890abcdef", 8765)
    assert offline.links()["phone"] is None and offline.links()["lan"] is None


# ── small engine helpers ─────────────────────────────────────────────────────
def test_wav_is_mixed_to_mono_and_resampled(tmp_path: Path) -> None:
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    import io

    from sign_bridge.web.engine import wav_to_mono

    stereo = np.zeros((8000, 2), dtype=np.float32)
    stereo[:, 0] = 0.5
    buf = io.BytesIO()
    sf.write(buf, stereo, 8000, format="WAV", subtype="FLOAT")
    mono = wav_to_mono(buf.getvalue())
    assert mono.dtype == np.float32 and mono.ndim == 1
    assert len(mono) == 16000  # one second at 16 kHz
    assert float(np.median(mono)) == pytest.approx(0.25, abs=1e-3)


def test_sign_labels_are_shown_with_spaces() -> None:
    from sign_bridge.web.engine import display

    assert display("THANK_YOU") == "THANK YOU"


def test_a_shared_model_counts_its_members_and_locks_each_call() -> None:
    import threading

    from sign_bridge.web.engine import LoadedModel, _LockedModel

    class Lock:
        def __init__(self) -> None:
            self.held = 0
            self._lock = threading.Lock()

        def __enter__(self) -> None:
            self.held += 1
            self._lock.acquire()

        def __exit__(self, *args: object) -> None:
            self._lock.release()

    class Model:
        input_shape = (None, 30, 10)

        def predict_on_batch(self, x: Any) -> Any:
            return x * 2

    lock = Lock()
    shared = _LockedModel(Model(), lock)  # type: ignore[arg-type]
    assert shared.input_shape == (None, 30, 10) and len(shared) == 1
    assert shared.predict_on_batch(3) == 6 and lock.held == 1
    assert LoadedModel([Model(), Model()], [], None, {}).count == 2
    assert LoadedModel(Model(), [], None, {}).count == 1


def test_finish_with_nothing_buffered_sends_no_old_tokens() -> None:
    pipeline = _Pipeline()
    pipeline.builder.last_tokens = ["DOG"]  # left over from the last sentence
    pipeline.force_end_sentence = lambda: None  # type: ignore[method-assign]
    msg = RecognizerSession(pipeline, "asl").finish()
    assert msg["sentence"] == ""
    assert msg["tokens"] == []
