from __future__ import annotations

from eyetracker.calibration.adaptive import needs_precision_rescue, select_adaptive_targets
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry


def _metrics(median: float, p95: float) -> CalibrationMetrics:
    return CalibrationMetrics(
        mean_error_px=median,
        median_error_px=median,
        p95_error_px=p95,
        mean_error_mm=0.0,
        median_error_mm=0.0,
        p95_error_mm=0.0,
        mean_angular_error_deg=0.0,
        accepted_points=7,
    )


def test_adaptive_calibration_selects_only_worst_regions() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    observations = [
        ValidationObservation(CalibrationTarget(100, 100, "a"), 105, 105, 600),
        ValidationObservation(CalibrationTarget(500, 500, "b"), 700, 650, 600),
        ValidationObservation(CalibrationTarget(900, 500, "c"), 1050, 500, 600),
    ]
    targets = select_adaptive_targets(observations, monitor, max_points=1)

    assert len(targets) == 1
    assert targets[0].x == 500
    assert targets[0].region == "adaptive-b"


def test_adaptive_calibration_skips_accurate_validation() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = CalibrationTarget(960, 540, "center")
    assert select_adaptive_targets([ValidationObservation(target, 965, 542, 600)], monitor) == ()


def test_precision_rescue_requires_median_or_tail_failure() -> None:
    assert not needs_precision_rescue(_metrics(11.9, 29.9))
    assert needs_precision_rescue(_metrics(12.1, 25.0))
    assert needs_precision_rescue(_metrics(9.0, 30.1))
