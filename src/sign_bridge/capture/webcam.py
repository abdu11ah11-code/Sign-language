"""Threaded webcam capture.

A background thread continuously pulls frames so the consumer (inference
loop / UI) always reads the *latest* frame without blocking on camera I/O.
Tracks a rolling FPS estimate and survives transient camera disconnects.

Windows gives a webcam to one program at a time: a second one can open it, but
gets no pictures. So the device is let go when nobody has read a frame for a
while (a closed browser tab reads no more), and the next read opens it again.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from types import TracebackType

import cv2

from sign_bridge.logging_conf import get_logger
from sign_bridge.typing import NDArray

log = get_logger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or recovers no frames."""


class ThreadedCamera:
    """Continuously grabs frames from an OpenCV device on a daemon thread.

    Args:
        index: OS camera index.
        width: Requested capture width (driver may adjust).
        height: Requested capture height.
        target_fps: Requested capture FPS.
        mirror: Horizontally flip frames (selfie view).
        reconnect_attempts: Consecutive read failures tolerated before the
            thread tries to reopen the device; after a second full round of
            failures the camera is marked dead and :meth:`read` raises.
        idle_seconds: Let the device go when nobody has read a frame for this
            long; the next :meth:`read` opens it again. None keeps it open.
        wanted: Asked when ``idle_seconds`` have passed. True keeps the device
            open, for a reader that is only busy with something slow.
        keep_trying_seconds: Keep reopening a camera that sends no pictures
            for at least this long before giving up. Another program may be
            about to let go of it.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        mirror: bool = True,
        reconnect_attempts: int = 30,
        idle_seconds: float | None = None,
        wanted: Callable[[], bool] = lambda: False,
        keep_trying_seconds: float = 0.0,
    ) -> None:
        self._index = index
        self._width = width
        self._height = height
        self._target_fps = target_fps
        self._mirror = mirror
        self._reconnect_attempts = reconnect_attempts
        self._idle_seconds = idle_seconds
        self._wanted = wanted
        self._resting = threading.Event()
        self._keep_trying_seconds = keep_trying_seconds

        self._cap: cv2.VideoCapture | None = None
        self._frame: NDArray | None = None
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._dead = threading.Event()
        self._frame_times: deque[float] = deque(maxlen=60)
        self._thread: threading.Thread | None = None
        self._last_read = time.monotonic()
        self._gave_picture = False

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> ThreadedCamera:
        """Open the device and start the grab thread.

        Returns:
            self, for chaining / ``with ThreadedCamera(...).start() as cam``.

        Raises:
            CameraError: If the device cannot be opened at all.
        """
        self._cap = self._open()
        self._last_read = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="camera-grab", daemon=True)
        self._thread.start()
        log.info("camera_started", index=self._index, width=self._width, height=self._height)
        return self

    def _open(self) -> cv2.VideoCapture:
        """Open the device and request the configured size and frame rate.

        Raises:
            CameraError: If OpenCV cannot open the device.
        """
        cap = cv2.VideoCapture(self._index)
        if not cap.isOpened():
            raise CameraError(
                f"Cannot open camera index {self._index}. "
                "Check that it exists and no other app is using it."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._target_fps)
        return cap

    def _close(self) -> None:
        """Let the device go, so another program can use it."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _unread(self) -> bool:
        return self._resting.is_set() or (
            self._idle_seconds is not None
            and time.monotonic() - self._last_read > self._idle_seconds
            and not self._wanted())

    def _sleep_until_read(self) -> None:
        """Free the device until somebody reads again (or the camera is released)."""
        self._resting.set()
        self._close()
        with self._lock:
            self._frame = None
        self._frame_times.clear()
        self._gave_picture = False
        log.info("camera_resting", index=self._index)
        while self._resting.is_set() and not self._stopped.wait(0.02):
            pass
        if not self._stopped.is_set():
            log.info("camera_waking", index=self._index)
            try:
                self._cap = self._open()
            except CameraError:
                self._cap = None  # the grab loop tries again

    def _loop(self) -> None:
        """Grab frames until stopped, resting while nobody reads.

        After ``reconnect_attempts`` failed reads in a row the device is
        reopened. The camera is marked dead when a reopened device fails too
        and ``keep_trying_seconds`` have passed since the last picture.
        """
        failures = 0
        reopened = False
        trouble_since: float | None = None
        while not self._stopped.is_set():
            if self._unread():
                self._sleep_until_read()
                failures, reopened, trouble_since = 0, False, None
                continue

            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None:
                now = time.monotonic()
                if trouble_since is None:
                    trouble_since = now
                patient = now - trouble_since < self._keep_trying_seconds
                failures += 1
                if failures >= self._reconnect_attempts:
                    if reopened and not patient:
                        self._give_up()
                        return
                    log.warning("camera_reconnecting", index=self._index)
                    self._close()
                    try:
                        self._cap = self._open()
                    except CameraError:
                        if not patient:
                            self._give_up()
                            return
                    reopened = True
                    failures = 0
                time.sleep(0.02)
                continue

            failures, reopened, trouble_since = 0, False, None
            if self._mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame
            self._gave_picture = True
            self._frame_times.append(time.monotonic())

    def _give_up(self) -> None:
        log.error("camera_dead", index=self._index, gave_picture=self._gave_picture)
        self._close()
        self._dead.set()

    # ── consumption ──────────────────────────────────────────────────────
    def read(self) -> NDArray:
        """Return a copy of the most recent frame.

        Blocks until the first frame arrives; wakes a resting camera.

        Raises:
            CameraError: If the device died and could not be recovered.
        """
        patience = max(5.0, self._keep_trying_seconds + 2.0)
        if not self.ready(patience):
            if self._dead.is_set():
                raise CameraError("Camera disconnected and could not be recovered.")
            raise CameraError(f"Camera produced no frames within {patience:.0f} s.")
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        return self.read()  # it went to rest in between: wake it

    def ready(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for a picture; False if none came."""
        deadline = time.monotonic() + timeout
        while True:
            self._last_read = time.monotonic()
            self._resting.clear()
            if self._dead.is_set():
                return False
            with self._lock:
                if self._frame is not None:
                    return True
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)

    def rest(self) -> None:
        """Let the device go now (its light turns off); the next read wakes it."""
        self._resting.set()

    @property
    def gave_picture(self) -> bool:
        """True once a picture has come since the camera was opened or woken.

        False on a dead camera means that it opened but never sent one, which
        is what happens while another program is using it.
        """
        return self._gave_picture

    @property
    def fps(self) -> float:
        """Rolling FPS estimate over the last ~60 frames (0.0 until warm)."""
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    @property
    def is_alive(self) -> bool:
        """False once the camera is marked unrecoverable."""
        return not self._dead.is_set()

    def release(self) -> None:
        """Stop the grab thread and release the device."""
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close()
        log.info("camera_released", index=self._index)

    def __enter__(self) -> ThreadedCamera:
        """Start the capture thread (if not running) and return the camera."""
        return self if self._thread is not None else self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the capture thread and release the device."""
        self.release()
