from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eyetracker.calibration.benchmark import BenchmarkMetrics
from eyetracker.calibration.comparison import target_group_folds
from eyetracker.calibration.dense_appearance_model import DenseAppearanceCalibrationModel
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel, stack_training_data
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.ray_model import (
    PHYSICAL_RAY_FACTORIES,
    PhysicalRayCalibrationModel,
    stabilized_screen_factories,
)
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, observations_for_model
from eyetracker.screen.geometry import MonitorGeometry


@dataclass(frozen=True, slots=True)
class BenchmarkRefinement:
    model: CalibrationModel
    selected_name: str
    holdout_median_px: float
    holdout_p95_px: float
    sample_count: int
    target_count: int


def should_accept_refinement_confirmation(
    baseline: BenchmarkMetrics,
    confirmation: BenchmarkMetrics,
) -> tuple[bool, str]:
    """Gate a temporary dense refinement on a fresh shifted grid.

    A lower median is not allowed to buy a worse tail. The small relative
    tolerance accounts for finite-sample variation between the two grids;
    the combined score must still improve materially.

    `baseline` must be the retained model scored on **the same frames** as
    `confirmation`. Passing the standard run's own metrics instead compares
    two different measurement conditions: across the recorded pairs the
    standard grid holds the head under 1 degree of yaw while the shifted
    confirmation covers 12-27 degrees, which alone lifts P95 from 70-133 px
    to 140-378 px (docs/RESEARCH_LOG.md). Under that comparison the P95
    clause fires on the head moving rather than on the candidate, and it
    rejected four of nine recorded candidates that a same-frames baseline
    accepts -- including one scoring 54/143 px against the retained model's
    83/170 px on those very frames.
    """
    baseline_score = baseline.median_error_px + 0.35 * baseline.p95_error_px
    confirmation_score = confirmation.median_error_px + 0.35 * confirmation.p95_error_px
    if confirmation.p95_error_px > baseline.p95_error_px * 1.05:
        return False, "shifted confirmation P95 regressed"
    if confirmation_score > baseline_score * 0.95:
        return False, "shifted confirmation did not improve median/P95 score"
    return True, "shifted confirmation improved without a P95 regression"


def physical_ray_base(model: CalibrationModel | None) -> PhysicalRayCalibrationModel | None:
    current = model
    for _ in range(8):
        if isinstance(current, PhysicalRayCalibrationModel):
            return current
        current = getattr(current, "base_model", None)
        if current is None:
            return None
    return None


def _stabilized_screen_base(
    model: CalibrationModel | None,
) -> PhysicalRayCalibrationModel | DenseAppearanceCalibrationModel | None:
    current = model
    for _ in range(8):
        if isinstance(current, (PhysicalRayCalibrationModel, DenseAppearanceCalibrationModel)):
            return current
        current = getattr(current, "base_model", None)
        if current is None:
            return None
    return None


def benchmark_refinement_rounds(model: CalibrationModel | None) -> int:
    base = _stabilized_screen_base(model)
    return 0 if base is None else int(base.benchmark_refinement_rounds)


def _as_training_sample(sample: GeometryValidationSample) -> CalibrationSample:
    features = np.asarray(sample.features, dtype=np.float64)
    indices = {
        name: FEATURE_NAMES.index(name)
        for name in ("head_yaw", "head_pitch", "head_roll", "head_z")
    }
    return CalibrationSample(
        features.copy(),
        float(sample.target.x),
        float(sample.target.y),
        max(float(sample.confidence), 0.05),
        float(sample.confidence),
        float(features[indices["head_yaw"]]),
        float(features[indices["head_pitch"]]),
        float(features[indices["head_roll"]]),
        float(features[indices["head_z"]]),
        np.asarray(sample.gaze_origin, dtype=np.float64).copy(),
        np.asarray(sample.gaze_direction, dtype=np.float64).copy(),
        (
            None
            if sample.neural_raw_gaze_origin is None
            else np.asarray(sample.neural_raw_gaze_origin, dtype=np.float64).copy()
        ),
        (
            None
            if sample.neural_raw_gaze_direction is None
            else np.asarray(sample.neural_raw_gaze_direction, dtype=np.float64).copy()
        ),
        sample.head_pose_evidence,
    )


def _replace_spatial_payload(
    payload: dict[str, Any], replacement: dict[str, object]
) -> dict[str, Any]:
    result = dict(payload)
    if result.get("type") in {"physical-ray", "dense-ray-appearance"}:
        return dict(replacement)
    child = result.get("base_model")
    if not isinstance(child, dict):
        raise TypeError("active calibration model has no replaceable stabilized screen base")
    if result.get("type") == "screen-bias-corrected":
        # The dense refit already learns the current global offset. Retaining
        # a bias estimated for the old base would apply that correction twice.
        return _replace_spatial_payload(child, replacement)
    result["base_model"] = _replace_spatial_payload(child, replacement)
    return result


def _target_errors(
    model: CalibrationModel, samples: list[GeometryValidationSample]
) -> tuple[list[float], list[float]]:
    observations = observations_for_model(samples, model)
    errors = [
        float(
            np.hypot(
                observation.predicted_x - observation.target.x,
                observation.predicted_y - observation.target.y,
            )
        )
        for observation in observations
    ]
    grouped: dict[tuple[float, float], list[np.ndarray]] = {}
    for sample in samples:
        prediction = np.asarray(model.predict(sample.features), dtype=np.float64)
        key = (round(sample.target.x, 4), round(sample.target.y, 4))
        grouped.setdefault(key, []).append(prediction)
    stability = []
    for predictions in grouped.values():
        values = np.asarray(predictions, dtype=np.float64)
        center = np.median(values, axis=0)
        stability.append(float(np.percentile(np.linalg.norm(values - center, axis=1), 90.0)))
    return errors, stability


def _select_by_spatial_cross_validation(
    samples: list[GeometryValidationSample],
) -> tuple[str, float, float]:
    targets = np.asarray([[sample.target.x, sample.target.y] for sample in samples])
    factories = stabilized_screen_factories()
    results: list[tuple[float, str, float, float]] = []
    for name, factory in factories.items():
        errors: list[float] = []
        stability: list[float] = []
        try:
            for development, holdout in target_group_folds(targets, maximum_folds=5):
                training = [
                    _as_training_sample(sample)
                    for sample, keep in zip(samples, development, strict=True)
                    if keep
                ]
                features, expected, weights = stack_training_data(training)
                candidate = factory()
                candidate.fit(features, expected, weights)
                fold_samples = [
                    sample for sample, keep in zip(samples, holdout, strict=True) if keep
                ]
                fold_errors, fold_stability = _target_errors(candidate, fold_samples)
                errors.extend(fold_errors)
                stability.extend(fold_stability)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if len(errors) < 20:
            continue
        median = float(np.median(errors))
        p95 = float(np.percentile(errors, 95.0))
        mean = float(np.mean(errors))
        jitter = float(np.median(stability)) if stability else float("inf")
        score = median + 0.35 * p95 + 0.10 * mean + 0.40 * jitter
        results.append((score, name, median, p95))
    if not results:
        raise ValueError("no dense benchmark model survived spatial cross-validation")
    _, name, median, p95 = min(results, key=lambda item: (item[0], item[3], item[2]))
    return name, median, p95


def refine_from_benchmark(
    model: CalibrationModel,
    samples: list[GeometryValidationSample],
    monitor: MonitorGeometry,
) -> BenchmarkRefinement | None:
    """Use one dense grid for refinement, preserving a shifted confirmation grid.

    Candidate family selection uses five target-level folds, so every one of
    the 25 dots is predicted out of fold. After the family is locked, all dots
    fit the deployed mapper. A separate shifted grid remains report-only.
    """
    base = _stabilized_screen_base(model)
    if base is None or base.benchmark_refinement_rounds >= 1:
        return None
    if len(samples) < 100:
        return None
    targets = np.asarray([[sample.target.x, sample.target.y] for sample in samples])
    unique_targets = np.unique(np.round(targets, decimals=4), axis=0)
    if len(unique_targets) < 20:
        return None
    selected_name, holdout_median, holdout_p95 = _select_by_spatial_cross_validation(samples)
    # Reject a refinement whose own spatial holdout is worse than the current
    # product scale. It is better to retain the prior profile than fit a
    # visibly inconsistent benchmark capture.
    if holdout_median > 80.0 or holdout_p95 > 180.0:
        return None

    all_training = [_as_training_sample(sample) for sample in samples]
    features, expected, weights = stack_training_data(all_training)
    pose_support_features = features.copy()
    factories = stabilized_screen_factories()
    refined_base = factories[selected_name]()
    if selected_name in PHYSICAL_RAY_FACTORIES and isinstance(base, PhysicalRayCalibrationModel):
        prior = (base.training_cues, base.training_targets, base.training_weights)
        if all(value is not None for value in prior):
            prior_cues, prior_targets, prior_weights = prior
            assert prior_cues is not None
            assert prior_targets is not None
            assert prior_weights is not None
            normalized = prior_targets / np.asarray(
                [monitor.pixel_width, monitor.pixel_height], dtype=np.float64
            )
            outer = np.any((normalized <= 0.06) | (normalized >= 0.94), axis=1)
            if np.any(outer):
                edge_features = np.zeros(
                    (int(np.count_nonzero(outer)), len(FEATURE_NAMES)), dtype=np.float64
                )
                edge_features[:, FEATURE_NAMES.index("raw_screen_x_normalized")] = prior_cues[
                    outer, 0
                ]
                edge_features[:, FEATURE_NAMES.index("raw_screen_y_normalized")] = prior_cues[
                    outer, 1
                ]
                # Two rows keep the already-aggregated anchors compatible with
                # the ordinary fixation aggregator. Their low total weight
                # preserves reach without overpowering the fresh benchmark.
                features = np.vstack([features, edge_features, edge_features])
                expected = np.vstack([expected, prior_targets[outer], prior_targets[outer]])
                edge_weights = np.maximum(prior_weights[outer], 0.1) * 0.25
                weights = np.concatenate([weights, edge_weights, edge_weights])
    refined_base.fit(features, expected, weights)
    if isinstance(refined_base, PhysicalRayCalibrationModel):
        # Synthetic edge-retention rows contain only ray coordinates. They
        # preserve spatial reach but are not pose observations and therefore
        # must not widen/narrow the measured residual-support envelope.
        refined_base.fit_pose_support(pose_support_features)
    refined_base.benchmark_refinement_rounds = 1
    refined_model = calibration_model_from_dict(
        _replace_spatial_payload(model.to_dict(), refined_base.to_dict())
    )
    return BenchmarkRefinement(
        model=refined_model,
        selected_name=selected_name,
        holdout_median_px=holdout_median,
        holdout_p95_px=holdout_p95,
        sample_count=len(samples),
        target_count=len(unique_targets),
    )
