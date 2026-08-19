from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.benchmark import (
    benchmark_targets,
    calculate_benchmark_metrics,
    with_runtime_metrics,
)
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.models import PipelineMetrics


def test_benchmark_has_25_reproducibly_shuffled_targets() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    first = benchmark_targets(monitor)
    second = benchmark_targets(monitor)
    assert len(first) == 25
    assert first == second
    assert len({(point.x, point.y) for point in first}) == 25


def test_confirmation_benchmark_is_disjoint_from_refinement_grid() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    standard = benchmark_targets(monitor)
    confirmation = benchmark_targets(monitor, variant="confirmation")

    assert len(confirmation) == 25
    assert not (
        {(point.x, point.y) for point in standard} & {(point.x, point.y) for point in confirmation}
    )


def test_benchmark_metrics_include_p90_and_p95() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    targets = benchmark_targets(monitor, count=5)
    observations = [
        ValidationObservation(target, target.x + index * 10.0, target.y, 600.0)
        for index, target in enumerate(targets)
    ]
    metrics = calculate_benchmark_metrics(observations, monitor)
    assert metrics.median_error_px == pytest.approx(20.0)
    assert metrics.p95_error_px >= metrics.p90_error_px


def test_benchmark_angular_error_includes_camera_z_offset() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_z_mm=100.0)
    )
    target = benchmark_targets(monitor, count=1)[0]
    observation = ValidationObservation(target, target.x + 100.0, target.y, 600.0)

    metrics = calculate_benchmark_metrics([observation], monitor)

    error_mm = 100.0 * monitor.mm_per_pixel_x
    assert metrics.mean_angular_error_deg == pytest.approx(np.degrees(np.arctan2(error_mm, 700.0)))


def test_benchmark_angular_error_uses_true_eye_origin_and_off_center_vectors() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = benchmark_targets(monitor, count=1)[0]
    prediction_x = target.x + 120.0
    eye_origin = np.asarray([35.0, -20.0, 610.0])
    observation = ValidationObservation(
        target,
        prediction_x,
        target.y,
        9999.0,
        eye_origin,
    )

    metrics = calculate_benchmark_metrics([observation], monitor)

    origin = monitor.camera_offset_mm + eye_origin
    target_vector = np.asarray([*monitor.pixels_to_millimeters(target.x, target.y), 0.0]) - origin
    predicted_vector = (
        np.asarray([*monitor.pixels_to_millimeters(prediction_x, target.y), 0.0]) - origin
    )
    expected = np.degrees(
        np.arccos(
            np.dot(target_vector, predicted_vector)
            / (np.linalg.norm(target_vector) * np.linalg.norm(predicted_vector))
        )
    )
    assert metrics.mean_angular_error_deg == pytest.approx(expected)


def test_benchmark_runtime_summary_preserves_latency_rates_and_drops() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = benchmark_targets(monitor, count=1)[0]
    metrics = calculate_benchmark_metrics(
        [ValidationObservation(target, target.x, target.y, 600.0)], monitor
    )
    samples = [
        PipelineMetrics(2.0, 18.0, 25.0, 48.0, capture_fps=59.0, dropped_frames=2),
        PipelineMetrics(2.5, 22.0, 31.0, 46.0, capture_fps=58.0, dropped_frames=5),
    ]

    enriched = with_runtime_metrics(metrics, samples)

    assert enriched.median_processing_ms == pytest.approx(20.0)
    assert enriched.p95_total_latency_ms == pytest.approx(30.7)
    assert enriched.median_capture_fps == pytest.approx(58.5)
    assert enriched.median_vision_fps == pytest.approx(47.0)
    assert enriched.dropped_frames == 5
