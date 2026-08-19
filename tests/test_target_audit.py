from __future__ import annotations

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.target_audit import suspect_fixation_targets
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry


def _sample(target: tuple[float, float], cue: tuple[float, float]) -> CalibrationSample:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    features[FEATURE_NAMES.index("gaze_yaw")] = np.degrees(np.arctan(cue[0]))
    features[FEATURE_NAMES.index("gaze_pitch")] = np.degrees(np.arctan(cue[1]))
    return CalibrationSample(
        features,
        target[0],
        target[1],
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        600.0,
        np.zeros(3, dtype=np.float64),
        np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
    )


def _grid_samples(*, corrupt: tuple[float, float] | None = None) -> list[CalibrationSample]:
    samples: list[CalibrationSample] = []
    for x in (200.0, 960.0, 1720.0):
        for y in (120.0, 540.0, 960.0):
            cue = ((960.0 - x) / 2800.0, (540.0 - y) / 2800.0)
            if corrupt == (x, y):
                cue = (0.0, 0.0)
            samples.extend(_sample((x, y), cue) for _ in range(12))
    return samples


def test_target_audit_does_not_reject_clean_monotonic_grid() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())

    assert suspect_fixation_targets(_grid_samples(), monitor) == ()


def test_target_audit_finds_center_gaze_mislabeled_as_corner() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())

    suspects = suspect_fixation_targets(_grid_samples(corrupt=(1720.0, 960.0)), monitor)

    assert len(suspects) == 1
    assert (suspects[0].x, suspects[0].y) == (1720.0, 960.0)
