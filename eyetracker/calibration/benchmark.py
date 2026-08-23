from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    angular_screen_error_degrees,
)
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.models import PipelineMetrics

_HEAD_YAW = FEATURE_NAMES.index("head_yaw")
_HEAD_PITCH = FEATURE_NAMES.index("head_pitch")


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    mean_error_px: float
    median_error_px: float
    p90_error_px: float
    p95_error_px: float
    mean_error_mm: float
    mean_angular_error_deg: float
    point_count: int
    median_processing_ms: float = float("nan")
    p95_processing_ms: float = float("nan")
    median_total_latency_ms: float = float("nan")
    p95_total_latency_ms: float = float("nan")
    median_capture_fps: float = float("nan")
    median_vision_fps: float = float("nan")
    dropped_frames: int = 0
    # How much the head actually moved while the run was measured. A run
    # taken with a still head and one taken while the user turns to follow
    # the targets are different measurements of different things, and on
    # recorded pairs they differ by more than a factor of two
    # (docs/RESEARCH_LOG.md). Reporting the error without this is what made
    # the numbers hard to trust.
    head_yaw_spread_deg: float = float("nan")
    head_pitch_spread_deg: float = float("nan")
    # How far the median would move if the same run were repeated. Measured
    # by resampling this run's own targets, because 25 of them is not many
    # and their difficulty varies: on a recorded head-following run the
    # 10-90% band was 40-117 px around a reported 69 px, and splitting that
    # run's frames into halves gave 50 px against 79 px
    # (docs/RESEARCH_LOG.md). A bare number invites comparisons the
    # measurement cannot support.
    median_error_low_px: float = float("nan")
    median_error_high_px: float = float("nan")


def with_runtime_metrics(
    metrics: BenchmarkMetrics, samples: list[PipelineMetrics]
) -> BenchmarkMetrics:
    if not samples:
        return metrics

    def positive_median(values: list[float]) -> float:
        positive = [value for value in values if math.isfinite(value) and value > 0.0]
        return float(np.median(positive)) if positive else float("nan")

    processing = [sample.processing_ms for sample in samples]
    total = [sample.total_latency_ms for sample in samples]
    return replace(
        metrics,
        median_processing_ms=float(np.median(processing)),
        p95_processing_ms=float(np.percentile(processing, 95)),
        median_total_latency_ms=float(np.median(total)),
        p95_total_latency_ms=float(np.percentile(total, 95)),
        median_capture_fps=positive_median([sample.capture_fps for sample in samples]),
        median_vision_fps=positive_median([sample.fps for sample in samples]),
        dropped_frames=max(sample.dropped_frames for sample in samples),
    )


def with_head_motion_metrics(
    metrics: BenchmarkMetrics, samples: Sequence[GeometryValidationSample]
) -> BenchmarkMetrics:
    """Record the head-pose range the run was actually measured over."""
    poses = np.asarray(
        [
            [sample.features[_HEAD_YAW], sample.features[_HEAD_PITCH]]
            for sample in samples
            if np.asarray(sample.features).shape == (len(FEATURE_NAMES),)
        ],
        dtype=np.float64,
    )
    if poses.shape[0] < 10 or not np.all(np.isfinite(poses)):
        return metrics
    low, high = np.percentile(poses, [5.0, 95.0], axis=0)
    return replace(
        metrics,
        head_yaw_spread_deg=float(high[0] - low[0]),
        head_pitch_spread_deg=float(high[1] - low[1]),
    )


def benchmark_targets(
    monitor: MonitorGeometry,
    count: int = 25,
    seed: int = 20260810,
    variant: str = "standard",
) -> tuple[CalibrationTarget, ...]:
    if count <= 0:
        raise ValueError("benchmark target count must be positive")
    if variant not in {"standard", "confirmation"}:
        raise ValueError("unsupported benchmark target variant")
    side = math.ceil(math.sqrt(count))
    if variant == "standard" or side != 5:
        xs = np.linspace(0.08, 0.92, side)
        ys = np.linspace(0.08, 0.92, side)
    else:
        # Shift both axes away from every standard-grid coordinate. This
        # verifies interpolation after the one permitted dense refinement
        # instead of measuring memorized target positions.
        xs = np.asarray([0.13, 0.32, 0.51, 0.70, 0.89], dtype=np.float64)
        ys = np.asarray([0.12, 0.31, 0.49, 0.68, 0.87], dtype=np.float64)
    points = [
        CalibrationTarget(
            float(x * monitor.pixel_width),
            float(y * monitor.pixel_height),
            f"benchmark-{variant}-{row}-{column}",
        )
        for row, y in enumerate(ys)
        for column, x in enumerate(xs)
    ][:count]
    rng = np.random.default_rng(seed + (1 if variant == "confirmation" else 0))
    rng.shuffle(points)
    return tuple(points)


def calculate_benchmark_metrics(
    observations: list[ValidationObservation], monitor: MonitorGeometry
) -> BenchmarkMetrics:
    if not observations:
        raise ValueError("benchmark requires observations")
    pixel_errors: list[float] = []
    millimeter_errors: list[float] = []
    angular_errors: list[float] = []
    for observation in observations:
        dx = observation.predicted_x - observation.target.x
        dy = observation.predicted_y - observation.target.y
        error_px = math.hypot(dx, dy)
        error_mm = math.hypot(dx * monitor.mm_per_pixel_x, dy * monitor.mm_per_pixel_y)
        pixel_errors.append(error_px)
        millimeter_errors.append(error_mm)
        angular_errors.append(angular_screen_error_degrees(observation, monitor))
    low, high = _median_confidence_band(pixel_errors)
    return BenchmarkMetrics(
        mean_error_px=float(np.mean(pixel_errors)),
        median_error_px=float(np.median(pixel_errors)),
        p90_error_px=float(np.percentile(pixel_errors, 90)),
        p95_error_px=float(np.percentile(pixel_errors, 95)),
        mean_error_mm=float(np.mean(millimeter_errors)),
        mean_angular_error_deg=float(np.mean(angular_errors)),
        point_count=len(observations),
        median_error_low_px=low,
        median_error_high_px=high,
    )


def _median_confidence_band(errors: list[float]) -> tuple[float, float]:
    """Resample the run's own targets to bound where its median could land.

    Deterministic: the same observations always give the same band, so two
    reports of one run never disagree with each other.
    """
    values = np.asarray(errors, dtype=np.float64)
    if values.size < 8:
        return float("nan"), float("nan")
    generator = np.random.default_rng(20260823)
    draws = generator.choice(values, size=(2000, values.size), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.percentile(medians, 10)), float(np.percentile(medians, 90))
