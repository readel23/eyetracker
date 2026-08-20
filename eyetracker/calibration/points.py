from __future__ import annotations

from dataclasses import dataclass

from eyetracker.screen.geometry import MonitorGeometry


@dataclass(frozen=True, slots=True)
class CalibrationTarget:
    x: float
    y: float
    region: str


def geometry_foundation_targets(
    monitor: MonitorGeometry, margin_ratio: float = 0.06
) -> tuple[CalibrationTarget, ...]:
    """Five known monitor-plane anchors used only for physical geometry.

    The small inset keeps the complete marker visible while spanning both
    monitor axes. These observations never train the residual screen mapper.
    """
    if not 0.0 < margin_ratio < 0.25:
        raise ValueError("geometry-foundation margin must be inside one quarter of the screen")
    left = monitor.pixel_width * margin_ratio
    right = monitor.pixel_width * (1.0 - margin_ratio)
    top = monitor.pixel_height * margin_ratio
    bottom = monitor.pixel_height * (1.0 - margin_ratio)
    center_x = monitor.pixel_width * 0.5
    center_y = monitor.pixel_height * 0.5
    return (
        CalibrationTarget(center_x, center_y, "geometry-center"),
        CalibrationTarget(left, top, "geometry-top-left"),
        CalibrationTarget(right, top, "geometry-top-right"),
        CalibrationTarget(right, bottom, "geometry-bottom-right"),
        CalibrationTarget(left, bottom, "geometry-bottom-left"),
    )


def calibration_targets(
    monitor: MonitorGeometry, margin_ratio: float = 0.1
) -> tuple[CalibrationTarget, ...]:
    if not 0.0 < margin_ratio < 0.5:
        raise ValueError("target margin ratio must be between zero and one half")
    left = monitor.pixel_width * margin_ratio
    center_x = monitor.pixel_width / 2.0
    right = monitor.pixel_width * (1.0 - margin_ratio)
    top = monitor.pixel_height * margin_ratio
    center_y = monitor.pixel_height / 2.0
    bottom = monitor.pixel_height * (1.0 - margin_ratio)
    return (
        CalibrationTarget(center_x, center_y, "center"),
        CalibrationTarget(left, top, "top-left"),
        CalibrationTarget(right, top, "top-right"),
        CalibrationTarget(right, bottom, "bottom-right"),
        CalibrationTarget(left, bottom, "bottom-left"),
        CalibrationTarget(center_x, top, "top"),
        CalibrationTarget(right, center_y, "right"),
        CalibrationTarget(center_x, bottom, "bottom"),
        CalibrationTarget(left, center_y, "left"),
    )


def dense_calibration_targets(monitor: MonitorGeometry) -> tuple[CalibrationTarget, ...]:
    """A short 5x5 spiral: dense coverage with small consecutive saccades."""
    # The old eight-percent margin never taught the model the taskbar/menu
    # strip or the last few centimeters at either side. Four percent keeps the
    # complete target visible while directly anchoring normal edge UI use.
    #
    # That four percent was applied to width and height identically, which
    # is not the same physical margin on a monitor that is not square: on a
    # typical 598x336mm panel it is ~24mm from the left/right edge but only
    # ~13mm from the top/bottom edge, so the trained grid anchors the
    # vertical edges far more tightly than the horizontal ones -- reported
    # live as the side points visibly sitting further from the screen edge
    # than the top/bottom ones. Deriving both axes' ratios from one common
    # absolute margin (the tighter, height-based one, so this can only pull
    # points closer to the true edge, never further from it) makes the two
    # axes anchor equally.
    margin_mm = 0.04 * monitor.physical_height_mm
    column_margin = margin_mm / monitor.physical_width_mm
    row_margin = margin_mm / monitor.physical_height_mm

    def _even_ratios(margin: float) -> tuple[float, float, float, float, float]:
        step = (1.0 - 2.0 * margin) / 4.0
        return tuple(margin + index * step for index in range(5))

    column_ratios = _even_ratios(column_margin)
    row_ratios = _even_ratios(row_margin)
    spiral = (
        (2, 2),
        (2, 1),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 3),
        (3, 2),
        (3, 1),
        (2, 0),
        (1, 0),
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
        (4, 3),
        (4, 2),
        (4, 1),
        (4, 0),
        (3, 0),
    )
    return tuple(
        CalibrationTarget(
            monitor.pixel_width * column_ratios[column],
            monitor.pixel_height * row_ratios[row],
            "center" if (row, column) == (2, 2) else f"dense-{row}-{column}",
        )
        for row, column in spiral
    )


def validation_targets(monitor: MonitorGeometry) -> tuple[CalibrationTarget, ...]:
    width = monitor.pixel_width
    height = monitor.pixel_height
    return (
        CalibrationTarget(width * 0.46, height * 0.44, "center"),
        CalibrationTarget(width * 0.26, height * 0.24, "inner-top-left"),
        CalibrationTarget(width * 0.74, height * 0.24, "inner-top-right"),
        CalibrationTarget(width * 0.74, height * 0.76, "inner-bottom-right"),
        CalibrationTarget(width * 0.26, height * 0.76, "inner-bottom-left"),
        CalibrationTarget(width * 0.50, height * 0.20, "upper-edge"),
        CalibrationTarget(width * 0.50, height * 0.80, "lower-edge"),
    )


def final_validation_targets(monitor: MonitorGeometry) -> tuple[CalibrationTarget, ...]:
    """Second unseen holdout used after adaptive targets have entered training."""
    width = monitor.pixel_width
    height = monitor.pixel_height
    return (
        CalibrationTarget(width * 0.54, height * 0.56, "center"),
        CalibrationTarget(width * 0.34, height * 0.30, "inner-top-left"),
        CalibrationTarget(width * 0.66, height * 0.30, "inner-top-right"),
        CalibrationTarget(width * 0.66, height * 0.70, "inner-bottom-right"),
        CalibrationTarget(width * 0.34, height * 0.70, "inner-bottom-left"),
        CalibrationTarget(width * 0.20, height * 0.50, "mid-side"),
        CalibrationTarget(width * 0.80, height * 0.50, "mid-side"),
    )


def rescue_validation_targets(monitor: MonitorGeometry) -> tuple[CalibrationTarget, ...]:
    """Third model-selection holdout after an optional precision-rescue pass."""
    width = monitor.pixel_width
    height = monitor.pixel_height
    return (
        CalibrationTarget(width * 0.50, height * 0.58, "center"),
        CalibrationTarget(width * 0.28, height * 0.36, "inner-top-left"),
        CalibrationTarget(width * 0.72, height * 0.36, "inner-top-right"),
        CalibrationTarget(width * 0.72, height * 0.64, "inner-bottom-right"),
        CalibrationTarget(width * 0.28, height * 0.64, "inner-bottom-left"),
        CalibrationTarget(width * 0.42, height * 0.16, "upper-edge"),
        CalibrationTarget(width * 0.58, height * 0.84, "lower-edge"),
    )


def untouched_final_test_targets(
    monitor: MonitorGeometry,
) -> tuple[CalibrationTarget, ...]:
    """Final report-only targets that never participate in model decisions."""
    width = monitor.pixel_width
    height = monitor.pixel_height
    return (
        CalibrationTarget(width * 0.50, height * 0.50, "center"),
        CalibrationTarget(width * 0.16, height * 0.18, "top-left"),
        CalibrationTarget(width * 0.84, height * 0.18, "top-right"),
        CalibrationTarget(width * 0.84, height * 0.82, "bottom-right"),
        CalibrationTarget(width * 0.16, height * 0.82, "bottom-left"),
        CalibrationTarget(width * 0.50, height * 0.12, "upper-edge"),
        CalibrationTarget(width * 0.88, height * 0.50, "right-edge"),
        CalibrationTarget(width * 0.50, height * 0.88, "lower-edge"),
        CalibrationTarget(width * 0.12, height * 0.50, "left-edge"),
    )


def drift_confirmation_targets(
    monitor: MonitorGeometry,
) -> tuple[CalibrationTarget, ...]:
    """Fresh report-only grid after an optional late-session recentering."""
    width = monitor.pixel_width
    height = monitor.pixel_height
    return (
        CalibrationTarget(width * 0.48, height * 0.53, "center"),
        CalibrationTarget(width * 0.20, height * 0.22, "top-left"),
        CalibrationTarget(width * 0.80, height * 0.22, "top-right"),
        CalibrationTarget(width * 0.80, height * 0.78, "bottom-right"),
        CalibrationTarget(width * 0.20, height * 0.78, "bottom-left"),
        CalibrationTarget(width * 0.35, height * 0.14, "upper-edge"),
        CalibrationTarget(width * 0.86, height * 0.62, "right-edge"),
        CalibrationTarget(width * 0.65, height * 0.86, "lower-edge"),
        CalibrationTarget(width * 0.14, height * 0.38, "left-edge"),
    )
