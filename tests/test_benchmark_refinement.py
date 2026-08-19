from __future__ import annotations

import numpy as np

from eyetracker.calibration.benchmark import BenchmarkMetrics, benchmark_targets
from eyetracker.calibration.benchmark_refinement import (
    benchmark_refinement_rounds,
    refine_from_benchmark,
    should_accept_refinement_confirmation,
)
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import PhysicalRayCalibrationModel
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry


def _feature(target_x: float, target_y: float, monitor: MonitorGeometry) -> np.ndarray:
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    values[FEATURE_NAMES.index("raw_screen_x_normalized")] = (
        target_x / monitor.pixel_width * 0.92 + 0.04
    )
    values[FEATURE_NAMES.index("raw_screen_y_normalized")] = (
        target_y / monitor.pixel_height * 0.88 + 0.06
    )
    values[FEATURE_NAMES.index("head_z")] = 600.0
    return values


def test_dense_benchmark_refinement_is_one_shot_and_confirmation_is_shifted() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    initial_targets = benchmark_targets(monitor, count=9)
    initial_features = np.asarray(
        [_feature(target.x, target.y, monitor) for target in initial_targets for _ in range(3)]
    )
    initial_expected = np.asarray(
        [[target.x, target.y] for target in initial_targets for _ in range(3)]
    )
    model = PhysicalRayCalibrationModel()
    model.fit(initial_features, initial_expected)

    standard = benchmark_targets(monitor)
    samples = [
        GeometryValidationSample(
            target,
            _feature(target.x, target.y, monitor),
            np.asarray([0.0, 0.0, 600.0]),
            np.asarray([0.0, 0.0, -1.0]),
            0.9,
            600.0,
        )
        for target in standard
        for _ in range(5)
    ]
    refinement = refine_from_benchmark(model, samples, monitor)

    assert refinement is not None
    assert refinement.target_count == 25
    assert benchmark_refinement_rounds(refinement.model) == 1
    assert refine_from_benchmark(refinement.model, samples, monitor) is None

    confirmation = benchmark_targets(monitor, variant="confirmation")
    assert not ({(p.x, p.y) for p in standard} & {(p.x, p.y) for p in confirmation})
    errors = [
        np.linalg.norm(
            refinement.model.predict(_feature(target.x, target.y, monitor))
            - np.asarray([target.x, target.y])
        )
        for target in confirmation
    ]
    assert float(np.median(errors)) < 20.0


def _metrics(median: float, p95: float) -> BenchmarkMetrics:
    return BenchmarkMetrics(median, median, p95, p95, 0.0, 0.0, 25)


def test_shifted_confirmation_rolls_back_a_median_gain_with_worse_p95() -> None:
    accepted, reason = should_accept_refinement_confirmation(
        _metrics(45.1, 97.5),
        _metrics(38.3, 118.7),
    )

    assert not accepted
    assert "P95 regressed" in reason


def test_shifted_confirmation_accepts_real_median_and_tail_improvement() -> None:
    accepted, _ = should_accept_refinement_confirmation(
        _metrics(45.0, 100.0),
        _metrics(34.0, 82.0),
    )

    assert accepted


def test_local_screen_residual_falls_back_to_global_map_outside_pose_support() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    targets = benchmark_targets(monitor)
    features: list[np.ndarray] = []
    expected: list[list[float]] = []
    for target in targets:
        for _ in range(3):
            feature = _feature(target.x, target.y, monitor)
            raw_x = feature[FEATURE_NAMES.index("raw_screen_x_normalized")]
            # A repeatable nonlinear residual makes the local component
            # observable independently from the global affine map.
            feature[FEATURE_NAMES.index("raw_screen_y_normalized")] += 0.035 * np.sin(
                raw_x * np.pi * 3.0
            )
            features.append(feature)
            expected.append([target.x, target.y])
    feature_matrix = np.asarray(features)
    model = PhysicalRayCalibrationModel(local_correction=True, residual_alpha=0.05)
    model.fit(feature_matrix, np.asarray(expected))

    probe = feature_matrix[len(feature_matrix) // 3].copy()
    cues = probe[
        [
            FEATURE_NAMES.index("raw_screen_x_normalized"),
            FEATURE_NAMES.index("raw_screen_y_normalized"),
        ]
    ][None, :]
    affine = model._design(model._standardize(cues)) @ model.coefficients
    near = model.predict(probe)
    far = probe.copy()
    far[FEATURE_NAMES.index("head_yaw")] = 0.35

    assert np.linalg.norm(near - affine[0]) > 1.0
    np.testing.assert_allclose(model.predict(far), affine[0], atol=1e-8)

    restored = PhysicalRayCalibrationModel.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.predict(far), affine[0], atol=1e-8)
