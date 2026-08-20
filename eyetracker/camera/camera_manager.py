from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.camera.frame import CameraFrame
from eyetracker.config import CameraConfig


@dataclass(frozen=True, slots=True)
class CameraDevice:
    index: int
    label: str
    width: int
    height: int
    fps: float
    available: bool = True
    backend: str = ""
    # None: locking was not attempted (config.lock_exposure is False).
    # True/False: attempted, and CameraManager verified by reading the
    # property back rather than trusting cv2's own set() return value,
    # which reports success even on drivers that silently ignore the
    # request (see CameraConfig.lock_exposure).
    exposure_locked: bool | None = None


class CameraManager:
    """Owns capture and exposes one atomic latest-frame slot.

    Frames are intentionally overwritten instead of queued: processing stale
    images makes a gaze pointer feel worse even when nominal throughput rises.
    """

    _READ_FAILURE_LIMIT: Final = 30

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: CameraFrame | None = None
        self._error_lock = threading.Lock()
        self._last_error: str | None = None
        self._active_device: CameraDevice | None = None
        self._capture_fps_ema = 0.0
        self._last_captured_monotonic: float | None = None

    @staticmethod
    def _backend_candidates() -> tuple[int, ...]:
        # Camo can expose a valid device through DirectShow while returning
        # only zero-filled frames. Media Foundation receives its real frames.
        # Other virtual cameras (notably NVIDIA Broadcast) may be DShow-only,
        # so Windows needs a signal-aware fallback instead of one hard-coded API.
        if os.name == "nt":
            return (cv2.CAP_MSMF, cv2.CAP_DSHOW)
        return (cv2.CAP_ANY,)

    @staticmethod
    def _backend_name(backend: int) -> str:
        return {
            cv2.CAP_MSMF: "Media Foundation",
            cv2.CAP_DSHOW: "DirectShow",
            cv2.CAP_ANY: "automatic",
        }.get(backend, str(backend))

    @staticmethod
    def _has_visual_signal(image: object) -> bool:
        """Reject virtual-camera placeholder frames that are entirely black."""
        return bool(getattr(image, "size", 0) and image.max() > 2)

    @staticmethod
    def device_names() -> list[str]:
        """Enumerate DirectShow names without opening any video stream."""
        if os.name != "nt":
            return []
        try:
            from pygrabber.dshow_graph import FilterGraph

            return [str(name).strip() for name in FilterGraph().get_input_devices() if name]
        except Exception:  # noqa: BLE001 - optional Windows COM enumeration boundary
            return []

    @classmethod
    def device_label(cls, index: int) -> str:
        names = cls.device_names()
        return names[index] if 0 <= index < len(names) else f"Camera {index}"

    @classmethod
    def discover(cls, max_index: int = 8) -> list[CameraDevice]:
        devices: list[CameraDevice] = []
        names = cls.device_names()
        # When Windows supplied stable device names, probing past that list
        # only opens nonexistent indices and can trigger noisy virtual drivers.
        probe_count = len(names) if names else max_index
        for index in range(probe_count):
            label = names[index] if index < len(names) else f"Camera {index}"
            detected: CameraDevice | None = None
            for backend in cls._backend_candidates():
                capture = cv2.VideoCapture(index, backend)
                try:
                    if not capture.isOpened():
                        continue
                    frame = None
                    for _ in range(3):
                        ok, candidate = capture.read()
                        if ok and candidate is not None:
                            frame = candidate
                            if cls._has_visual_signal(candidate):
                                break
                    if frame is None or not cls._has_visual_signal(frame):
                        continue
                    height, width = frame.shape[:2]
                    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                    detected = CameraDevice(
                        index,
                        label,
                        width,
                        height,
                        fps,
                        backend=cls._backend_name(backend),
                    )
                    break
                finally:
                    capture.release()
            if detected is not None:
                devices.append(detected)
            elif index < len(names):
                devices.append(CameraDevice(index, label, 0, 0, 0.0, False))
        return devices

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @property
    def last_error(self) -> str | None:
        with self._error_lock:
            return self._last_error

    @property
    def active_device(self) -> CameraDevice | None:
        return self._active_device

    @staticmethod
    def _lock_exposure(
        capture: cv2.VideoCapture, backend: int
    ) -> tuple[bool, NDArray[np.uint8] | None]:
        """Let auto-exposure/white-balance converge once, then freeze them.

        Continuous AE/AWB hunting is a live, previously unaddressed source
        of gaze noise: RAW gaze error was measured to be temporally
        correlated over ~250-300ms (docs/RESEARCH_LOG.md, Finding 9),
        matching typical AGC/AE convergence timescales, and no code
        anywhere in this project locked any camera control before this.

        Returns `(locked, last_frame)`. `locked` reflects the property
        readback after the request, not cv2's own `set()` return value,
        which reports success even on drivers that silently ignore the
        request -- `CAP_PROP_AUTO_EXPOSURE` specifically is known to be
        unreliable through OpenCV's MSMF backend on Windows (this project's
        primary backend). Even the readback cannot fully distinguish "the
        driver is now genuinely manual" from "the property is unsupported
        and always reads back its manual-shaped default" on every driver;
        the definitive check is re-measuring the noise correlation this was
        built to remove, not this flag alone. `last_frame` is the final
        settled frame, a better seed for the first CameraFrame than the
        possibly-still-adjusting frame used earlier only to confirm the
        backend has a real signal.
        """
        last_frame = None
        # ~0.6-0.7s at 30fps: comfortable margin over the measured
        # ~250-300ms AGC/AE convergence window.
        for _ in range(20):
            ok, frame = capture.read()
            if ok and frame is not None:
                last_frame = frame

        # DirectShow's OpenCV binding uses the fractional V4L2-style
        # convention (0.25 manual / 0.75 auto); Media Foundation uses a
        # plain 0/1 flag. Write the convention matching whichever backend
        # actually won, not both -- the wrong one on the right backend has
        # been reported to sometimes toggle the opposite state rather than
        # being a harmless no-op.
        manual_exposure_value = 0.25 if backend == cv2.CAP_DSHOW else 0.0
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_exposure_value)
        capture.set(cv2.CAP_PROP_AUTO_WB, 0)
        # Hold explicitly at the just-converged reading: some drivers drop
        # to a fixed default exposure/WB the instant auto is disabled
        # instead of freezing at the current value.
        current_exposure = capture.get(cv2.CAP_PROP_EXPOSURE)
        current_wb = capture.get(cv2.CAP_PROP_WB_TEMPERATURE)
        if current_exposure:
            capture.set(cv2.CAP_PROP_EXPOSURE, current_exposure)
        if current_wb:
            capture.set(cv2.CAP_PROP_WB_TEMPERATURE, current_wb)

        # On MSMF this readback is weaker than on DSHOW: MSMF's manual
        # value is 0.0, indistinguishable from a driver that does not
        # support the property at all and always reads back a bare
        # default. DSHOW's manual value (0.25) has no such collision. A
        # driver that reports "locked" here on MSMF but still visibly
        # hunts brightness is a real possible outcome of this ambiguity,
        # not a bug in this check -- the only fully conclusive test is
        # re-measuring RAW gaze noise's temporal correlation live.
        reported = capture.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        locked = abs(reported - manual_exposure_value) < 0.05
        return locked, last_frame

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._set_error(None)
        with self._frame_lock:
            self._latest_frame = None
        self._active_device = None
        self._capture_fps_ema = 0.0
        self._last_captured_monotonic = None
        camera_label = self.device_label(self.config.index)
        capture: cv2.VideoCapture | None = None
        image = None
        captured = 0.0
        read_started = 0.0
        selected_backend = ""
        problems: list[str] = []
        for backend in self._backend_candidates():
            candidate_capture = cv2.VideoCapture(self.config.index, backend)
            backend_name = self._backend_name(backend)
            if not candidate_capture.isOpened():
                candidate_capture.release()
                problems.append(f"{backend_name}: cannot open")
                continue
            candidate_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            candidate_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            candidate_capture.set(cv2.CAP_PROP_FPS, self.config.fps)
            candidate_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            last_frame = None
            mismatch: tuple[int, int] | None = None
            read_started = time.perf_counter()
            for _ in range(4):
                ok, candidate_frame = candidate_capture.read()
                captured = time.perf_counter()
                if not ok or candidate_frame is None:
                    continue
                actual_height, actual_width = candidate_frame.shape[:2]
                if (actual_width, actual_height) != (self.config.width, self.config.height):
                    mismatch = (actual_width, actual_height)
                    break
                last_frame = candidate_frame
                if self._has_visual_signal(candidate_frame):
                    break
            if mismatch is not None:
                problems.append(f"{backend_name}: negotiated {mismatch[0]}x{mismatch[1]}")
                candidate_capture.release()
                continue
            if last_frame is None:
                problems.append(f"{backend_name}: no frames")
                candidate_capture.release()
                continue
            if not self._has_visual_signal(last_frame):
                problems.append(f"{backend_name}: black video")
                candidate_capture.release()
                continue
            capture = candidate_capture
            image = last_frame
            selected_backend = backend_name
            break

        if capture is None or image is None:
            details = "; ".join(problems)
            raise RuntimeError(
                f"'{camera_label}' did not return a usable {self.config.width}x"
                f"{self.config.height} video stream. Tried: {details}. "
                "Start the virtual-camera source (for example Camo Studio), then retry."
            )

        exposure_locked = None
        if self.config.lock_exposure:
            exposure_locked, settled_image = self._lock_exposure(capture, backend)
            if settled_image is not None:
                image = settled_image
                captured = time.perf_counter()

        actual_height, actual_width = image.shape[:2]
        actual_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self._active_device = CameraDevice(
            self.config.index,
            camera_label,
            actual_width,
            actual_height,
            actual_fps,
            backend=selected_backend,
            exposure_locked=exposure_locked,
        )
        with self._frame_lock:
            self._latest_frame = CameraFrame(
                sequence=1,
                captured_monotonic=captured,
                timestamp_unix=time.time(),
                read_latency_ms=(captured - read_started) * 1000.0,
                image_bgr=image,
                capture_fps=0.0,
            )
        self._last_captured_monotonic = captured
        self._capture = capture
        self._thread = threading.Thread(
            target=self._capture_loop, name="camera-capture", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        capture, self._capture = self._capture, None
        if capture is not None:
            # Releasing first unblocks backends whose read() is waiting on a
            # disconnected or stalled camera.
            capture.release()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)
        if thread and thread.is_alive():
            self._set_error("Camera capture thread did not stop within the timeout")
        self._thread = None
        self._active_device = None

    def latest_frame(self, after_sequence: int = -1) -> CameraFrame | None:
        with self._frame_lock:
            frame = self._latest_frame
        if frame is None or frame.sequence <= after_sequence:
            return None
        return frame

    def _set_error(self, message: str | None) -> None:
        with self._error_lock:
            self._last_error = message

    def _capture_loop(self) -> None:
        capture = self._capture
        assert capture is not None
        sequence = 1
        failures = 0
        while not self._stop_event.is_set():
            read_started = time.perf_counter()
            ok, image = capture.read()
            captured = time.perf_counter()
            if not ok or image is None:
                failures += 1
                if failures >= self._READ_FAILURE_LIMIT:
                    self._set_error("Camera stopped returning frames")
                    return
                time.sleep(0.005)
                continue
            failures = 0
            sequence += 1
            previous_captured = self._last_captured_monotonic
            if previous_captured is not None:
                instantaneous_fps = 1.0 / max(captured - previous_captured, 1e-9)
                self._capture_fps_ema = (
                    instantaneous_fps
                    if self._capture_fps_ema == 0.0
                    else 0.15 * instantaneous_fps + 0.85 * self._capture_fps_ema
                )
            self._last_captured_monotonic = captured
            frame = CameraFrame(
                sequence=sequence,
                captured_monotonic=captured,
                timestamp_unix=time.time(),
                read_latency_ms=(captured - read_started) * 1000.0,
                image_bgr=image,
                capture_fps=self._capture_fps_ema,
            )
            with self._frame_lock:
                self._latest_frame = frame

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
