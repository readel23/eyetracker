from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtWidgets import QApplication

from eyetracker.calibration import session as session_module
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.config import ScreenConfig
from eyetracker.dataset.recorder import DatasetRecorder, create_dataset_session
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.dataset_dialog import DatasetCaptureDialog, DatasetPhase
from tests.test_calibration import _vision_result


class _FakeTracker:
    def __init__(self) -> None:
        self.pipeline = None
        self._index = 0

    def latest_result(self, last_sequence: int):
        del last_sequence
        result = replace(
            _vision_result(self._index),
            sequence=self._index,
            timestamp_unix=100.0 + self._index / 30.0,
        )
        self._index += 1
        return result


def _phases(monitor: MonitorGeometry) -> tuple[DatasetPhase, ...]:
    targets = (CalibrationTarget(monitor.pixel_width / 2, monitor.pixel_height / 2, "a"),)
    return tuple(
        DatasetPhase(name=name, targets=targets, title=name, instruction="")
        for name in ("calibration", "still", "motion")
    )


def _dialog(tmp_path):
    QApplication.instance() or QApplication([])
    monitor = MonitorGeometry.from_config(ScreenConfig())
    recorder = DatasetRecorder(
        create_dataset_session(tmp_path),
        monitor,
        _phases(monitor)[0].targets,
        minimum_confidence=0.05,
        minimum_interval_seconds=0.0,
    )
    return DatasetCaptureDialog(_FakeTracker(), monitor, _phases(monitor), recorder)


def test_capture_waits_for_space_before_each_pass(tmp_path):
    """Every pass asks for something different, so none may start unannounced."""
    dialog = _dialog(tmp_path)
    dialog.recorder.start()
    try:
        assert dialog.phase.name == "calibration"
        for _ in range(60):
            dialog._tick()
        # Still on the instruction card, so nothing was recorded.
        assert dialog.recorder.written_samples == 0
    finally:
        dialog.recorder.stop(complete=False)


@pytest.fixture
def steady_clock(monkeypatch):
    """The session reads the wall clock, and a tick loop runs faster than it.

    Without this the collect window never elapses and the capture appears to
    hang on its first target, which is a property of the test loop rather
    than of the dialog.
    """
    state = {"now": 0.0}

    def advance() -> float:
        state["now"] += 1.0 / 30.0
        return state["now"]

    monkeypatch.setattr(session_module.time, "monotonic", advance)
    return state


def test_capture_walks_every_pass_and_labels_what_it_records(tmp_path, steady_clock):
    del steady_clock
    dialog = _dialog(tmp_path)
    dialog.recorder.start()
    seen: list[str] = []
    try:
        for _ in range(3):
            seen.append(dialog.phase.name)
            dialog._awaiting_space = False
            for _ in range(400):
                dialog._tick()
                if dialog._awaiting_space or dialog._stopped:
                    break
        assert seen == ["calibration", "still", "motion"]
    finally:
        if not dialog._stopped:
            dialog.recorder.stop(complete=False)
    assert set(dialog.recorder.phase_counts) <= {"calibration", "still", "motion"}
    assert dialog.recorder.written_samples > 0
