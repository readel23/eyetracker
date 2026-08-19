from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.comparison import (
    fit_best_calibration_model,
    target_group_split,
)


@dataclass(frozen=True, slots=True)
class RecordedPoseMetrics:
    pose_samples: int
    median_drift_px: float
    p95_drift_px: float
    yaw_range_deg: float
    pitch_range_deg: float


@dataclass(frozen=True, slots=True)
class GazeModelEvaluation:
    recorded_samples: int
    test_samples: int
    calibration_model: str
    raw_median_error_px: float
    median_error_px: float
    mean_error_px: float
    p95_error_px: float
    pose: RecordedPoseMetrics


def calculate_recorded_pose_metrics(
    predictions: NDArray[np.float64],
    targets: NDArray[np.float64],
    head_yaw: NDArray[np.float64],
    head_pitch: NDArray[np.float64],
) -> RecordedPoseMetrics:
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(targets, dtype=np.float64)
    yaw = np.asarray(head_yaw, dtype=np.float64)
    pitch = np.asarray(head_pitch, dtype=np.float64)
    count = predicted.shape[0]
    if (
        predicted.ndim != 2
        or predicted.shape[1] != 2
        or expected.shape != predicted.shape
        or yaw.shape != (count,)
        or pitch.shape != (count,)
    ):
        raise ValueError("recorded pose arrays have incompatible shapes")
    if not all(np.all(np.isfinite(value)) for value in (predicted, expected, yaw, pitch)):
        raise ValueError("recorded pose arrays must be finite")

    neutral = (np.abs(yaw) <= 7.0) & (np.abs(pitch) <= 7.0)
    moved = (np.abs(yaw) >= 8.0) | (np.abs(pitch) >= 6.0)
    groups = np.round(expected, decimals=4)
    drifts: list[float] = []
    for target in np.unique(groups, axis=0):
        target_group = np.all(groups == target, axis=1)
        neutral_group = target_group & neutral
        moved_group = target_group & moved & ~neutral_group
        if not np.any(neutral_group) or not np.any(moved_group):
            continue
        baseline = np.median(predicted[neutral_group], axis=0)
        drifts.extend(np.linalg.norm(predicted[moved_group] - baseline, axis=1).tolist())

    drift_array = np.asarray(drifts, dtype=np.float64)
    return RecordedPoseMetrics(
        pose_samples=int(drift_array.size),
        median_drift_px=(float(np.median(drift_array)) if drift_array.size else float("nan")),
        p95_drift_px=(float(np.percentile(drift_array, 95)) if drift_array.size else float("nan")),
        yaw_range_deg=float(np.ptp(yaw)) if count else 0.0,
        pitch_range_deg=float(np.ptp(pitch)) if count else 0.0,
    )


def evaluate_gaze_model_predictions(
    features: NDArray[np.float64],
    raw_predictions: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    head_yaw: NDArray[np.float64],
    head_pitch: NDArray[np.float64],
) -> GazeModelEvaluation:
    feature_values = np.asarray(features, dtype=np.float64)
    raw = np.asarray(raw_predictions, dtype=np.float64)
    expected = np.asarray(targets, dtype=np.float64)
    sample_weights = np.asarray(weights, dtype=np.float64)
    yaw = np.asarray(head_yaw, dtype=np.float64)
    pitch = np.asarray(head_pitch, dtype=np.float64)
    count = feature_values.shape[0]
    if (
        feature_values.ndim != 2
        or raw.shape != (count, 2)
        or expected.shape != (count, 2)
        or sample_weights.shape != (count,)
        or yaw.shape != (count,)
        or pitch.shape != (count,)
    ):
        raise ValueError("gaze evaluation arrays have incompatible shapes")
    if len(np.unique(np.round(expected, decimals=4), axis=0)) < 5:
        raise ValueError("gaze evaluation requires at least five distinct targets")
    development, test = target_group_split(expected, validation_fraction=0.20, seed=20260811)
    calibration, comparisons = fit_best_calibration_model(
        feature_values[development], expected[development], sample_weights[development]
    )
    calibrated = calibration.predict(feature_values[test])
    errors = np.linalg.norm(calibrated - expected[test], axis=1)
    raw_errors = np.linalg.norm(raw[test] - expected[test], axis=1)
    pose = calculate_recorded_pose_metrics(
        calibrated,
        expected[test],
        yaw[test],
        pitch[test],
    )
    return GazeModelEvaluation(
        recorded_samples=count,
        test_samples=int(np.count_nonzero(test)),
        calibration_model=comparisons[0].name,
        raw_median_error_px=float(np.median(raw_errors)),
        median_error_px=float(np.median(errors)),
        mean_error_px=float(np.mean(errors)),
        p95_error_px=float(np.percentile(errors, 95)),
        pose=pose,
    )
