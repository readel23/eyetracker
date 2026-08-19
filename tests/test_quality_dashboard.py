from __future__ import annotations

from dataclasses import replace

from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.quality_dashboard import (
    calibration_quality_grade,
    passive_correction_allowed,
)


def _metrics(median: float, p95: float) -> CalibrationMetrics:
    return CalibrationMetrics(
        mean_error_px=median * 1.1,
        median_error_px=median,
        p95_error_px=p95,
        mean_error_mm=10.0,
        median_error_mm=9.0,
        p95_error_mm=18.0,
        mean_angular_error_deg=1.0,
        accepted_points=7,
        yaw_coverage_deg=18.0,
        pitch_coverage_deg=12.0,
    )


def test_quality_grade_uses_resolution_normalized_error() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    assert calibration_quality_grade(_metrics(20.0, 45.0), monitor) == "GOOD"
    assert calibration_quality_grade(_metrics(25.0, 75.0), monitor) == "FAIR"
    assert calibration_quality_grade(_metrics(41.8, 100.6), monitor) == "NEEDS IMPROVEMENT"
    assert calibration_quality_grade(_metrics(300.0, 500.0), monitor) == "NEEDS IMPROVEMENT"


def test_quality_grade_uses_explicit_pixel_accuracy_target() -> None:
    full_hd = MonitorGeometry.from_config(ScreenConfig())
    four_k = MonitorGeometry.from_config(
        replace(ScreenConfig(), pixel_width=3840, pixel_height=2160)
    )
    assert calibration_quality_grade(_metrics(35.0, 90.0), full_hd) == "FAIR"
    assert calibration_quality_grade(_metrics(35.0, 90.0), four_k) == "FAIR"


def test_quality_grade_rejects_stationary_head_calibration() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    metrics = replace(_metrics(30.0, 60.0), yaw_coverage_deg=3.0, pitch_coverage_deg=2.0)
    assert calibration_quality_grade(metrics, monitor) == "INSUFFICIENT POSE COVERAGE"


def test_quality_grade_includes_measured_pose_drift() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    diagonal = (monitor.pixel_width**2 + monitor.pixel_height**2) ** 0.5

    fair = replace(_metrics(20.0, 40.0), pose_max_drift_px=diagonal * 0.05)
    poor = replace(_metrics(20.0, 40.0), pose_max_drift_px=diagonal * 0.09)

    assert calibration_quality_grade(fair, monitor) == "FAIR"
    assert calibration_quality_grade(poor, monitor) == "NEEDS IMPROVEMENT"


def test_quality_grade_includes_wide_eye_expression_drift() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    diagonal = (monitor.pixel_width**2 + monitor.pixel_height**2) ** 0.5

    fair = replace(_metrics(20.0, 40.0), expression_drift_px=diagonal * 0.04)
    poor = replace(_metrics(20.0, 40.0), expression_drift_px=diagonal * 0.07)

    assert calibration_quality_grade(fair, monitor) == "FAIR"
    assert calibration_quality_grade(poor, monitor) == "NEEDS IMPROVEMENT"


def test_passive_correction_requires_usable_independent_quality() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())

    assert passive_correction_allowed(_metrics(20.0, 45.0), monitor)
    assert passive_correction_allowed(_metrics(35.0, 90.0), monitor)
    assert not passive_correction_allowed(_metrics(41.8, 100.6), monitor)
    assert not passive_correction_allowed(_metrics(300.0, 500.0), monitor)
    assert not passive_correction_allowed(None, monitor)
