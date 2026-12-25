"""Tests for the threaded camera (capture/webcam.py) with a faked OpenCV device."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pytest

from sign_bridge.capture import webcam
from sign_bridge.capture.webcam import CameraError, ThreadedCamera


class _FakeCapture:
    """Stand-in for ``cv2.VideoCapture``; behaviour is set per test."""

    opened: list[bool] = []          # isOpened() result for each successive open
    frame: np.ndarray | None = None  # None -> every read fails
    instances: list[_FakeCapture] = []

    def __init__(self, index: int) -> None:
        self.index = index
        self._opened = _FakeCapture.opened.pop(0) if _FakeCapture.opened else True
        self.props: dict[int, float] = {}
        self.released = False
        _FakeCapture.instances.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV name
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.001)
        if _FakeCapture.frame is None:
            return False, None
        return True, _FakeCapture.frame.copy()

    def release(self) -> None:
        self.released = True


@pytest.fixture
def fake_cv2(monkeypatch: pytest.MonkeyPatch) -> type[_FakeCapture]:
    _FakeCapture.opened = []
    _FakeCapture.frame = None
    _FakeCapture.instances = []
    monkeypatch.setattr(webcam.cv2, "VideoCapture", _FakeCapture)
    return _FakeCapture


def _wait_until(cond: Callable[[], bool], timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def test_start_refuses_a_device_that_will_not_open(fake_cv2: type[_FakeCapture]) -> None:
    fake_cv2.opened = [False]
    with pytest.raises(CameraError, match="Cannot open camera index 3"):
        ThreadedCamera(index=3).start()


def test_start_requests_size_and_fps(fake_cv2: type[_FakeCapture]) -> None:
    fake_cv2.frame = np.zeros((2, 2, 3), np.uint8)
    with ThreadedCamera(width=320, height=240, target_fps=15).start():
        props = fake_cv2.instances[0].props
    assert props[webcam.cv2.CAP_PROP_FRAME_WIDTH] == 320
    assert props[webcam.cv2.CAP_PROP_FRAME_HEIGHT] == 240
    assert props[webcam.cv2.CAP_PROP_FPS] == 15


@pytest.mark.parametrize("mirror", [True, False])
def test_read_returns_a_copy_of_the_latest_frame(fake_cv2: type[_FakeCapture],
                                                 mirror: bool) -> None:
    fake_cv2.frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    with ThreadedCamera(mirror=mirror) as cam:
        frame = cam.read()
        expected = fake_cv2.frame[:, ::-1] if mirror else fake_cv2.frame
        np.testing.assert_array_equal(frame, expected)
        frame[:] = 0                                   # caller edits stay local
        assert cam.read().any()


def test_camera_is_marked_dead_when_reopening_fails(fake_cv2: type[_FakeCapture]) -> None:
    fake_cv2.opened = [True, False]                    # first open works, the reopen does not
    cam = ThreadedCamera(reconnect_attempts=2).start()
    try:
        _wait_until(lambda: not cam.is_alive)
        with pytest.raises(CameraError, match="could not be recovered"):
            cam.read()
        assert fake_cv2.instances[0].released          # the broken handle was let go
    finally:
        cam.release()


def test_camera_gives_up_after_a_second_round_of_failures(fake_cv2: type[_FakeCapture]) -> None:
    cam = ThreadedCamera(reconnect_attempts=2).start()  # every open works, every read fails
    try:
        _wait_until(lambda: not cam.is_alive)
        assert len(fake_cv2.instances) == 2            # reopened exactly once
    finally:
        cam.release()


def test_fps_needs_two_frames_and_a_time_span() -> None:
    cam = ThreadedCamera()
    assert cam.fps == 0.0
    cam._frame_times.extend([10.0, 10.0])
    assert cam.fps == 0.0                              # no span yet
    cam._frame_times.clear()
    cam._frame_times.extend([10.0, 10.5, 11.0])
    assert cam.fps == pytest.approx(2.0)


def test_exit_releases_the_device(fake_cv2: type[_FakeCapture]) -> None:
    fake_cv2.frame = np.zeros((2, 2, 3), np.uint8)
    cam = ThreadedCamera().start()
    with cam as same:
        assert same is cam
        assert len(fake_cv2.instances) == 1            # __enter__ did not open a second time
    assert fake_cv2.instances[0].released
