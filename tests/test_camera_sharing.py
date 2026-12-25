"""The webcam is shared fairly: freed when nobody looks, and a clear way back when it is taken.

Windows gives a webcam to one program at a time. A second program can open it, but
gets no pictures. A device that behaves like that stands in for OpenCV here.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from sign_bridge.capture import webcam
from sign_bridge.capture.webcam import CameraError, ThreadedCamera
from sign_bridge.language.sentence_ai import AiResult


class _Device:
    """One webcam: only the first program that opened it gets pictures."""

    def __init__(self) -> None:
        self.holders: list[object] = []
        self.opened = 0

    def capture(self, index: int) -> _Capture:
        self.opened += 1
        cap = _Capture(self)
        self.holders.append(cap)
        return cap


class _Capture:
    def __init__(self, device: _Device) -> None:
        self._device = device

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV name
        return True

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.001)
        if self._device.holders and self._device.holders[0] is self:
            return True, np.full((2, 2, 3), 7, np.uint8)
        return False, None

    def release(self) -> None:
        if self in self._device.holders:
            self._device.holders.remove(self)


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> _Device:
    dev = _Device()
    monkeypatch.setattr(webcam.cv2, "VideoCapture", dev.capture)
    return dev


@pytest.fixture
def cameras() -> Iterator[list[ThreadedCamera]]:
    made: list[ThreadedCamera] = []
    yield made
    for cam in made:
        cam.release()


def _wait_until(cond: Callable[[], bool], timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met in time")


def test_the_device_is_freed_when_nobody_reads(device: _Device,
                                               cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(idle_seconds=0.1).start()
    cameras.append(cam)
    cam.read()
    _wait_until(lambda: not device.holders)            # a closed browser tab reads no more
    assert cam.is_alive


def test_reading_keeps_the_device(device: _Device, cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(idle_seconds=0.1).start()
    cameras.append(cam)
    for _ in range(30):
        cam.read()
        time.sleep(0.01)
    assert device.opened == 1


def test_a_slow_step_does_not_switch_the_camera_off(device: _Device,
                                                    cameras: list[ThreadedCamera]) -> None:
    """Speak or Finish may wait for the internet: the tab is still open, so keep the camera."""
    tab_open = [True]
    cam = ThreadedCamera(idle_seconds=0.1, wanted=lambda: tab_open[0]).start()
    cameras.append(cam)
    cam.read()
    time.sleep(0.4)
    assert len(device.holders) == 1 and device.opened == 1
    tab_open[0] = False
    _wait_until(lambda: not device.holders)
    tab_open[0] = True                                 # the tab is back, but nobody reads yet
    time.sleep(0.2)
    assert not device.holders


def test_pause_wins_over_an_open_tab(device: _Device, cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(idle_seconds=0.1, wanted=lambda: True).start()
    cameras.append(cam)
    cam.read()
    cam.rest()
    _wait_until(lambda: not device.holders)
    time.sleep(0.2)
    assert not device.holders
    assert cam.read().any()


def test_reading_again_wakes_the_camera(device: _Device, cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(idle_seconds=0.1).start()
    cameras.append(cam)
    cam.read()
    _wait_until(lambda: not device.holders)
    assert cam.read().shape == (2, 2, 3)
    assert device.opened == 2


def test_rest_frees_the_device_at_once(device: _Device, cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(idle_seconds=60).start()
    cameras.append(cam)
    cam.read()
    cam.rest()
    _wait_until(lambda: not device.holders, timeout=0.5)
    assert cam.read().any()                            # and Start brings it back


def test_without_idle_seconds_the_device_is_kept(device: _Device,
                                                 cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera().start()                     # the recorder counts down between clips
    cameras.append(cam)
    cam.read()
    time.sleep(0.2)
    assert len(device.holders) == 1


def test_a_second_copy_gets_the_camera_once_the_first_lets_go(
    device: _Device, cameras: list[ThreadedCamera]
) -> None:
    first = ThreadedCamera(idle_seconds=0.3).start()
    cameras.append(first)
    first.read()                                       # its tab is closed now
    second = ThreadedCamera(reconnect_attempts=2, keep_trying_seconds=3).start()
    cameras.append(second)
    assert not second.ready(0.05)                      # still taken
    assert second.read().any()


def test_a_camera_that_stays_taken_is_given_up(device: _Device,
                                               cameras: list[ThreadedCamera]) -> None:
    first = ThreadedCamera().start()
    second = ThreadedCamera(reconnect_attempts=2, keep_trying_seconds=0.2).start()
    cameras += [first, second]
    with pytest.raises(CameraError):
        second.read()
    assert not second.gave_picture                     # so the app can say "another program has it"
    assert first.read().any()                          # the other program is not disturbed


def test_a_later_glitch_gets_its_own_chance(device: _Device,
                                            cameras: list[ThreadedCamera]) -> None:
    cam = ThreadedCamera(reconnect_attempts=2).start()
    cameras.append(cam)
    for _ in range(3):                                 # three separate glitches in one long talk
        cam.read()
        before = device.opened
        device.holders.clear()
        _wait_until(lambda n=before: device.opened > n)
        cam._frame = None
        cam.read()
    assert cam.is_alive


# ── the screen ───────────────────────────────────────────────────────────
def _screen() -> None:
    import streamlit as st

    from sign_bridge.config import load_config
    from sign_bridge.ui.components import camera_view

    for key, value in {"language": "asl", "running": False, "transcript": [],
                       "high_contrast": False}.items():
        st.session_state.setdefault(key, value)
    config = load_config()
    view = camera_view.render(config, "tab_conv")
    camera_view.run_live_loop(config, [view])


class _TakenCamera:
    """A camera another program is using."""

    gave_picture = False

    def ready(self, timeout: float) -> bool:
        return False

    def read(self) -> np.ndarray:
        raise CameraError("Camera disconnected and could not be recovered.")

    def rest(self) -> None: ...

    def release(self) -> None: ...


def _pipeline() -> SimpleNamespace:
    return SimpleNamespace(
        builder=SimpleNamespace(current_word="", pending_sentence="", last_tokens=()),
        labels=["BED"], vocabulary=["BED"], feature_mode="holistic_lips", model_count=1,
        mode="segment")


def test_a_webcam_that_will_not_open_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    from sign_bridge.ui.components import camera_view

    tries: list[int] = []

    def no_webcam(index: int) -> SimpleNamespace:
        tries.append(index)
        return SimpleNamespace(isOpened=lambda: False)

    monkeypatch.setattr(webcam.cv2, "VideoCapture", no_webcam)
    monkeypatch.setattr(camera_view, "_load_pipeline", lambda *_a: (_pipeline(), None))
    app = testing.AppTest.from_function(_screen, default_timeout=20).run()
    camera_view._open_camera.clear()
    for n in (1, 2):
        app.button(key="tab_conv_start").click().run()
        assert not app.exception
        assert len(tries) == n
        assert app.button(key="tab_conv_start").label == "Start"
        assert "No webcam found" in app.error[0].value


@pytest.mark.parametrize(("last", "said"), [
    ({"sentences": ["Every morning.", "Morning."]}, "Every morning, or Morning."),
    ({"sentences": ["Good night.", "Night."]}, "Every morning."),   # belongs to another sentence
    (None, "Every morning."),
])
def test_speak_says_every_reading(monkeypatch: pytest.MonkeyPatch, last: object,
                                  said: str) -> None:
    from sign_bridge.ui.components import camera_view

    state = {"transcript": [("09:36", "Every morning.", "signer")], "ai_last": last}
    monkeypatch.setattr(camera_view.st, "session_state", state)
    camera_view._speak_last()
    assert state["_pending_speech"] == said


def test_speak_waits_for_the_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    from sign_bridge.ui.components import camera_view

    future: Future[AiResult] = Future()
    state = {"transcript": [("09:36", "MORNING MORNING", "signer")], "ai_last": {"pending": True},
             "_ai_jobs": [{"idx": 0, "future": future, "speak": False}]}
    said: list[str] = []
    monkeypatch.setattr(camera_view.st, "session_state", state)
    monkeypatch.setattr(camera_view, "_speak", lambda text, _slot: said.append(text))
    camera_view._speak_last()
    assert "_pending_speech" not in state
    camera_view._poll_ai(None)
    assert said == []                                  # still writing
    future.set_result(AiResult(("Morning", "Morning"), ("Every morning.", "Morning."), "gemini"))
    camera_view._poll_ai(None)
    assert said == ["Every morning, or Morning."]


def _speaker() -> None:
    import streamlit as st

    from sign_bridge.ui.components import camera_view

    if st.button("Speak"):
        camera_view._speak("Every morning, or Morning.", st.empty())


def test_the_same_sentence_can_be_spoken_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser plays an audio element with the same id only once."""
    testing = pytest.importorskip("streamlit.testing.v1")
    from sign_bridge.tts import TextToSpeech

    monkeypatch.setattr(TextToSpeech, "to_mp3_bytes", lambda *_a: b"the same sound")
    app = testing.AppTest.from_function(_speaker, default_timeout=20).run()
    ids = [app.button[0].click().run().get("audio")[0].proto.id for _ in range(3)]
    assert len(set(ids)) == 3


def test_after_a_failure_the_button_says_start(monkeypatch: pytest.MonkeyPatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    from sign_bridge.ui.components import camera_view

    tries: list[int] = []

    def open_camera(*_args: object) -> _TakenCamera:
        tries.append(1)
        return _TakenCamera()

    open_camera.clear = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setattr(camera_view, "_load_pipeline", lambda *_a: (_pipeline(), None))
    monkeypatch.setattr(camera_view, "_open_camera", open_camera)
    monkeypatch.setattr(camera_view, "_open_tracker", lambda *_a: (object(), None))

    def button(app: object) -> object:
        return app.button(key="tab_conv_start")  # type: ignore[attr-defined]

    app = testing.AppTest.from_function(_screen, default_timeout=20).run()
    assert not app.exception
    assert button(app).label == "Start"
    for n in (1, 2):                                   # the first try, then "press Start"
        button(app).click().run()
        assert not app.exception
        assert len(tries) == n
        assert button(app).label == "Start"
        assert "another program" in app.error[0].value.lower()
        assert "Start" in app.error[0].value
