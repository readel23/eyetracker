from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.benchmark_dialog import BenchmarkDialog, BenchmarkRunResult


class _FakeTracker:
    def __init__(self) -> None:
        self.reads = 0

    def latest_result(self, after_sequence: int = -1):
        del after_sequence
        self.reads += 1


def test_benchmark_instruction_card_does_not_consume_results() -> None:
    app = QApplication.instance() or QApplication([])
    tracker = _FakeTracker()
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    dialog = BenchmarkDialog(tracker, monitor, language="ru")  # type: ignore[arg-type]
    dialog._instruction_until = time.monotonic() + 5.0
    dialog._instruction_resume_pending = True
    dialog.session._phase_started = time.monotonic() - 10.0

    dialog._tick()

    assert dialog.instruction_active
    assert tracker.reads == 0

    dialog._instruction_until = 0.0
    dialog._tick()
    assert tracker.reads == 0
    assert dialog.session.settling
    assert time.monotonic() - dialog.session._phase_started < 0.1

    dialog.session._phase_started -= dialog.session.settle_seconds + 0.01
    dialog._tick()
    assert tracker.reads == 1
    dialog.reject()
    app.processEvents()


def test_benchmark_closes_fullscreen_dialog_before_emitting_result() -> None:
    app = QApplication.instance() or QApplication([])
    tracker = _FakeTracker()
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    dialog = BenchmarkDialog(tracker, monitor, language="ru")  # type: ignore[arg-type]
    observation = ValidationObservation(
        CalibrationTarget(960.0, 540.0, "center"),
        970.0,
        545.0,
        600.0,
    )

    class _CompletedSession:
        def __init__(self) -> None:
            self.complete = True
            self.observations = [observation]
            self.geometry_samples: list[object] = []
            self.temporal_frames: list[object] = []

        @staticmethod
        def update(result: object) -> None:
            del result

    dialog.session = _CompletedSession()  # type: ignore[assignment]
    dialog._instruction_until = 0.0
    dialog._instruction_resume_pending = False
    events: list[str] = []
    results: list[BenchmarkRunResult] = []
    dialog.finished.connect(lambda _code: events.append("finished"))
    dialog.completed.connect(lambda result: (events.append("completed"), results.append(result)))

    dialog._tick()

    assert events == ["finished"]
    app.processEvents()
    assert events == ["finished", "completed"]
    assert results[0].observations == (observation,)
    assert results[0].target_variant == "standard"
