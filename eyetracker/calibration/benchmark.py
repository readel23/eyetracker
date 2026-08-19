from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import (
    ValidationObservation,
    angular_screen_error_degrees,
)
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.models import PipelineMetrics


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
    return BenchmarkMetrics(
        mean_error_px=float(np.mean(pixel_errors)),
        median_error_px=float(np.median(pixel_errors)),
        p90_error_px=float(np.percentile(pixel_errors, 90)),
        p95_error_px=float(np.percentile(pixel_errors, 95)),
        mean_error_mm=float(np.mean(millimeter_errors)),
        mean_angular_error_deg=float(np.mean(angular_errors)),
        point_count=len(observations),
    )
