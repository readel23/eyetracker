from __future__ import annotations

import csv
import queue
import threading
from pathlib import Path

from eyetracker.filtering.fixation import Fixation, FixationDetector
from eyetracker.tracking.gaze_sample import GazeSample, gaze_sample_from_result
from eyetracker.vision.models import VisionResult


class CsvRecorder:
    """Non-blocking gaze recorder. It never stores camera images."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fixation_path = path.with_name(path.stem + ".fixations.csv")
        self._queue: queue.Queue[GazeSample | None] = queue.Queue(maxsize=2048)
        self._thread: threading.Thread | None = None
        self._fixation_detector = FixationDetector()
        self.fixations: list[Fixation] = []
        self.dropped_samples = 0
        self.written_samples = 0
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if self.is_running:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._write_loop, name="gaze-csv-writer", daemon=True
        )
        self._thread.start()

    def submit(self, result: VisionResult) -> None:
        if not self.is_running:
            return
        self.submit_sample(gaze_sample_from_result(result))

    def submit_sample(self, sample: GazeSample) -> None:
        if not self.is_running:
            return
        try:
            self._queue.put_nowait(sample)
        except queue.Full:
            self.dropped_samples += 1

    def stop(self) -> None:
        if not self._thread:
            return
        if self._thread.is_alive():
            try:
                self._queue.put(None, timeout=1.0)
            except queue.Full:
                self.last_error = "CSV writer queue did not drain"
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            self.last_error = "CSV writer did not stop within 3 seconds"
        self._thread = None
        final_fixation = self._fixation_detector.finish()
        if final_fixation is not None:
            self.fixations.append(final_fixation)
        try:
            self._write_fixations()
        except OSError as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _write_loop(self) -> None:
        fieldnames = list(GazeSample.__dataclass_fields__)
        try:
            with self.path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                while True:
                    sample = self._queue.get()
                    if sample is None:
                        break
                    writer.writerow(sample.to_row())
                    self.written_samples += 1
                    if sample.valid:
                        fixation = self._fixation_detector.update(
                            sample.filtered_x, sample.filtered_y, sample.timestamp
                        )
                        if fixation is not None:
                            self.fixations.append(fixation)
        except (OSError, csv.Error) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _write_fixations(self) -> None:
        fieldnames = ("x", "y", "start_time", "duration", "dispersion", "sample_count")
        with self.fixation_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            for fixation in self.fixations:
                writer.writerow(
                    {
                        "x": fixation.x,
                        "y": fixation.y,
                        "start_time": fixation.start_time,
                        "duration": fixation.duration,
                        "dispersion": fixation.dispersion,
                        "sample_count": fixation.sample_count,
                    }
                )
