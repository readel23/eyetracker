from __future__ import annotations

import threading
import time

from eyetracker.camera.camera_manager import CameraManager
from eyetracker.vision.models import VisionResult
from eyetracker.vision.pipeline import VisionPipeline


class Tracker:
    """Coordinates capture and inference without blocking the Qt thread."""

    def __init__(self, camera: CameraManager, pipeline: VisionPipeline) -> None:
        self.camera = camera
        self.pipeline = pipeline
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._result_lock = threading.Lock()
        self._latest_result: VisionResult | None = None
        self._error_lock = threading.Lock()
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @property
    def last_error(self) -> str | None:
        with self._error_lock:
            return self._last_error or self.camera.last_error

    def start(self) -> None:
        if self.is_running:
            return
        self.camera.start()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._processing_loop, name="vision-inference", daemon=True
        )
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            self.camera.stop()
            raise

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=3.0)
        self.camera.stop()
        self.pipeline.close()
        self._thread = None

    def latest_result(self, after_sequence: int = -1) -> VisionResult | None:
        with self._result_lock:
            result = self._latest_result
        if result is None or result.sequence <= after_sequence:
            return None
        return result

    def _processing_loop(self) -> None:
        last_sequence = -1
        while not self._stop_event.is_set():
            frame = self.camera.latest_frame(last_sequence)
            if frame is None:
                time.sleep(0.001)
                continue
            last_sequence = frame.sequence
            try:
                result = self.pipeline.process(frame)
            except Exception as exc:  # noqa: BLE001 - native CV/ML boundary
                with self._error_lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                return
            with self._result_lock:
                self._latest_result = result
