from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.benchmark_metrics import (
    calculate_recorded_pose_metrics,
    evaluate_gaze_model_predictions,
)


def test_recorded_pose_metrics_compare_moved_samples_to_same_target_neutral_baseline() -> None:
    targets = np.asarray(
        [[100.0, 100.0]] * 3 + [[900.0, 500.0]] * 3,
        dtype=np.float64,
    )
    predictions = np.asarray(
        [
            [102.0, 98.0],
            [112.0, 98.0],
            [102.0, 118.0],
            [902.0, 498.0],
            [922.0, 498.0],
            [902.0, 528.0],
        ],
        dtype=np.float64,
    )
    yaw = np.asarray([0.0, 12.0, 0.0, 0.0, -14.0, 0.0])
    pitch = np.asarray([0.0, 0.0, 9.0, 0.0, 0.0, -11.0])

    metrics = calculate_recorded_pose_metrics(predictions, targets, yaw, pitch)

    assert metrics.pose_samples == 4
    assert metrics.median_drift_px == pytest.approx(20.0)
    assert metrics.p95_drift_px > metrics.median_drift_px
    assert metrics.yaw_range_deg == pytest.approx(26.0)
    assert metrics.pitch_range_deg == pytest.approx(20.0)


def test_recorded_pose_metrics_report_nan_without_neutral_pose() -> None:
    metrics = calculate_recorded_pose_metrics(
        np.asarray([[10.0, 20.0]]),
        np.asarray([[10.0, 20.0]]),
        np.asarray([12.0]),
        np.asarray([0.0]),
    )
    assert metrics.pose_samples == 0
    assert np.isnan(metrics.median_drift_px)


def test_gaze_evaluation_fits_only_development_targets_and_scores_holdout() -> None:
    rng = np.random.default_rng(31)
    target_points = np.asarray(
        [(x, y) for y in (120.0, 540.0, 960.0) for x in (180.0, 960.0, 1740.0)]
    )
    targets = np.repeat(target_points, 6, axis=0)
    yaw_pattern = np.asarray([0.0, -12.0, 12.0, 0.0, 0.0, 9.0])
    pitch_pattern = np.asarray([0.0, 0.0, 0.0, -9.0, 9.0, 0.0])
    yaw = np.tile(yaw_pattern, len(target_points))
    pitch = np.tile(pitch_pattern, len(target_points))
    raw = targets + np.column_stack((100.0 + yaw * 2.0, np.full(len(targets), -60.0)))
    features = rng.normal(0.0, 0.01, size=(len(targets), len(FEATURE_NAMES)))
    features[:, 0] = raw[:, 0] / 1920.0
    features[:, 1] = raw[:, 1] / 1080.0
    features[:, 5] = yaw
    features[:, 6] = pitch

    evaluation = evaluate_gaze_model_predictions(
        features,
        raw,
        targets,
        np.ones(len(targets)),
        yaw,
        pitch,
    )

    assert evaluation.test_samples < evaluation.recorded_samples
    assert evaluation.median_error_px < evaluation.raw_median_error_px
    assert evaluation.pose.pose_samples > 0
