from __future__ import annotations

import math

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry


def select_adaptive_targets(
    observations: list[ValidationObservation],
    monitor: MonitorGeometry,
    max_points: int = 7,
) -> tuple[CalibrationTarget, ...]:
    """Select the worst independently validated regions for one refinement pass."""
    diagonal = math.hypot(monitor.pixel_width, monitor.pixel_height)
    # The release target is roughly 10 px at a steady head.  Use a small
    # resolution-aware threshold so a high-DPI display cannot hide a weak
    # region behind the same absolute pixel allowance.
    threshold = max(10.0, diagonal * 0.003)
    ranked = sorted(
        observations,
        key=lambda item: math.hypot(
            item.predicted_x - item.target.x, item.predicted_y - item.target.y
        ),
        reverse=True,
    )
    selected = [
        CalibrationTarget(item.target.x, item.target.y, f"adaptive-{item.target.region}")
        for item in ranked
        if math.hypot(item.predicted_x - item.target.x, item.predicted_y - item.target.y)
        > threshold
    ]
    return tuple(selected[:max_points])


def needs_precision_rescue(metrics: CalibrationMetrics) -> bool:
    """Request one extra static pass only when the product target was missed."""
    regional = [metrics.edge_error_px, metrics.corner_error_px]
    return bool(
        metrics.median_error_px > 12.0
        or metrics.p95_error_px > 30.0
        or any(math.isfinite(value) and value > 25.0 for value in regional)
    )
