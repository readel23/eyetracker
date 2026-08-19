from __future__ import annotations

import time
from dataclasses import replace

from eyetracker.calibration.passive import PassiveCalibrationManager
from tests.test_calibration import _vision_result


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[float, float, float]] = []

    def adapt_calibration(self, features, x: float, y: float, weight: float) -> bool:
        del features
        self.calls.append((x, y, weight))
        return True


def test_passive_calibration_accepts_stable_recent_gaze() -> None:
    pipeline = FakePipeline()
    manager = PassiveCalibrationManager(pipeline)  # type: ignore[arg-type]
    now = time.time()
    for index in range(9):
        manager.observe(
            replace(
                _vision_result(index, confidence=0.9),
                timestamp_unix=now - 0.20 + index * 0.025,
            )
        )

    assert manager.apply_click(1000.0, 500.0, now)
    assert pipeline.calls == [(1000.0, 500.0, 0.03)]


def test_passive_calibration_rejects_low_confidence_history() -> None:
    pipeline = FakePipeline()
    manager = PassiveCalibrationManager(pipeline)  # type: ignore[arg-type]
    now = time.time()
    for index in range(9):
        manager.observe(
            replace(
                _vision_result(index, confidence=0.2),
                timestamp_unix=now - 0.20 + index * 0.025,
            )
        )

    assert not manager.apply_click(1000.0, 500.0, now)
    assert not pipeline.calls


def test_passive_calibration_rejects_implausibly_distant_click() -> None:
    pipeline = FakePipeline()
    manager = PassiveCalibrationManager(pipeline)  # type: ignore[arg-type]
    now = time.time()
    for index in range(9):
        manager.observe(
            replace(
                _vision_result(index, confidence=0.9),
                timestamp_unix=now - 0.20 + index * 0.025,
            )
        )
    assert not manager.apply_click(50.0, 50.0, now)
    assert not pipeline.calls
