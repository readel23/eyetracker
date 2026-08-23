from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.benchmark import (
    benchmark_targets,
    calculate_benchmark_metrics,
    with_head_motion_metrics,
    with_runtime_metrics,
)
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import GeometryValidationSample, ValidationObservation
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


def _motion_samples(
    yaw_spread: float, pitch_spread: float, count: int = 40
) -> list[GeometryValidationSample]:
    target = CalibrationTarget(100.0, 100.0, "benchmark-standard-0-0")
    samples = []
    for index in range(count):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        offset = index / (count - 1) - 0.5
        features[FEATURE_NAMES.index("head_yaw")] = offset * yaw_spread
        features[FEATURE_NAMES.index("head_pitch")] = offset * pitch_spread
        samples.append(
            GeometryValidationSample(
                target,
                features,
                np.zeros(3, dtype=np.float64),
                np.asarray([0.0, 0.0, -1.0]),
                1.0,
                700.0,
            )
        )
    return samples


def test_benchmark_records_how_much_the_head_moved_during_the_run() -> None:
    """A still-head run and a head-following run measure different things.

    On recorded pairs the same model scored 41 px on the first kind and
    110 px on the second (docs/RESEARCH_LOG.md), so an error number without
    this alongside it cannot be read honestly.
    """
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = CalibrationTarget(100.0, 100.0, "benchmark-standard-0-0")
    metrics = calculate_benchmark_metrics(
        [ValidationObservation(target, 110.0, 105.0, 700.0)], monitor
    )

    still = with_head_motion_metrics(metrics, _motion_samples(0.8, 2.0))
    following = with_head_motion_metrics(metrics, _motion_samples(18.0, 6.0))

    assert still.head_yaw_spread_deg == pytest.approx(0.72, abs=0.1)
    assert following.head_yaw_spread_deg == pytest.approx(16.2, abs=0.5)
    assert following.head_pitch_spread_deg == pytest.approx(5.4, abs=0.3)
    # Unchanged accuracy: this only annotates the conditions.
    assert following.median_error_px == metrics.median_error_px


def test_head_motion_is_left_unreported_when_too_few_frames_were_seen() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = CalibrationTarget(100.0, 100.0, "benchmark-standard-0-0")
    metrics = calculate_benchmark_metrics(
        [ValidationObservation(target, 110.0, 105.0, 700.0)], monitor
    )

    assert np.isnan(with_head_motion_metrics(metrics, []).head_yaw_spread_deg)
    assert np.isnan(
        with_head_motion_metrics(metrics, _motion_samples(5.0, 5.0, 4)).head_yaw_spread_deg
    )


def test_benchmark_median_carries_a_repeat_run_band() -> None:
    """Twenty-five targets of unequal difficulty do not pin a median.

    Resampling a recorded head-following run's own targets put its median
    anywhere from 40 to 117 px against a reported 69 px, and splitting that
    run's frames into halves gave 50 px against 79 px
    (docs/RESEARCH_LOG.md). Without the band, two runs differing only by
    that get read as progress or regression.
    """
    monitor = MonitorGeometry.from_config(ScreenConfig())

    def run(errors: np.ndarray) -> object:
        return calculate_benchmark_metrics(
            [
                ValidationObservation(
                    CalibrationTarget(300.0 + index * 40.0, 500.0, f"t{index}"),
                    300.0 + index * 40.0 + float(error),
                    500.0,
                    600.0,
                )
                for index, error in enumerate(errors)
            ],
            monitor,
        )

    tight = run(np.full(25, 30.0))
    spread = run(np.linspace(2.0, 200.0, 25))

    assert tight.median_error_low_px == pytest.approx(30.0)
    assert tight.median_error_high_px == pytest.approx(30.0)
    assert spread.median_error_low_px < spread.median_error_px < spread.median_error_high_px
    # A band this wide is the point: the same model measured again lands
    # anywhere inside it.
    assert spread.median_error_high_px - spread.median_error_low_px > 30.0


def test_repeat_run_band_is_deterministic_and_needs_enough_targets() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    observations = [
        ValidationObservation(
            CalibrationTarget(300.0 + index * 40.0, 500.0, f"t{index}"),
            300.0 + index * 40.0 + float(error),
            500.0,
            600.0,
        )
        for index, error in enumerate(np.linspace(5.0, 120.0, 20))
    ]

    first = calculate_benchmark_metrics(observations, monitor)
    second = calculate_benchmark_metrics(observations, monitor)

    assert first.median_error_low_px == second.median_error_low_px
    assert first.median_error_high_px == second.median_error_high_px
    assert np.isnan(calculate_benchmark_metrics(observations[:5], monitor).median_error_low_px)
