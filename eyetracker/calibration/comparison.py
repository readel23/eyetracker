from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.blend_model import (
    AppearanceRidgeBlendCalibrationModel,
    GazeBlendCalibrationModel,
)
from eyetracker.calibration.expression_model import ExpressionRobustCalibrationModel
from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.local_appearance_model import LocalAppearanceCalibrationModel
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel


@dataclass(frozen=True, slots=True)
class ModelComparison:
    name: str
    mean_error_px: float
    median_error_px: float
    p95_error_px: float
    fit_ms: float
    prediction_ms_per_sample: float
    stability_p90_px: float = 0.0


def model_selection_score(result: ModelComparison) -> float:
    """Prefer a consistently accurate model over a low-median/high-tail model."""
    return (
        0.45 * result.median_error_px
        + 0.20 * result.mean_error_px
        + 0.35 * result.p95_error_px
        + 0.20 * result.stability_p90_px
    )


MODEL_FACTORIES: dict[str, Callable[[], CalibrationModel]] = {
    "gaze-affine": lambda: RobustGazeCalibrationModel(cue_mode="neural", local_correction=False),
    "gaze-local": lambda: RobustGazeCalibrationModel(cue_mode="neural", local_correction=True),
    "gaze-iris-fusion": lambda: RobustGazeCalibrationModel(cue_mode="fused", local_correction=True),
    "gaze-iris-geometric": lambda: RobustGazeCalibrationModel(
        cue_mode="iris", local_correction=True
    ),
    "gaze-appearance": lambda: RobustGazeCalibrationModel(
        cue_mode="appearance", local_correction=False
    ),
    "gaze-expression-neural": lambda: ExpressionRobustCalibrationModel("neural"),
    "gaze-expression-appearance": lambda: ExpressionRobustCalibrationModel("appearance"),
    "gaze-affine-appearance-blend": lambda: GazeBlendCalibrationModel(0.40),
    # Camera crop, eyelid state and subject domain shift change which branch
    # is reliable.  The first untouched seven-point holdout chooses among a
    # small predeclared blend grid; the final holdout remains fully unseen.
    "gaze-affine-appearance-blend-70": lambda: GazeBlendCalibrationModel(0.70),
    "gaze-affine-appearance-blend-90": lambda: GazeBlendCalibrationModel(0.90),
    "gaze-appearance-ridge-blend": lambda: AppearanceRidgeBlendCalibrationModel(0.40),
    "gaze-local-appearance-6": lambda: LocalAppearanceCalibrationModel(),
    "ridge-safe": lambda: PolynomialRidgeCalibrationModel(degree=1, alpha=8.0),
}

# Composite ratios share the same expensive branches. Cross-validating every
# ratio would refit identical appearance models dozens of times. Base families
# are screened on all target folds; the small predeclared composite grid is
# compared directly on the first independent seven-point holdout.
CROSS_VALIDATION_FACTORY_NAMES = (
    "gaze-affine",
    "gaze-local",
    "gaze-iris-fusion",
    "gaze-iris-geometric",
    "gaze-appearance",
    "gaze-expression-neural",
    "gaze-expression-appearance",
    "gaze-affine-appearance-blend",
    "ridge-safe",
)


def target_group_split(
    targets: NDArray[np.float64], validation_fraction: float = 0.25, seed: int = 20260810
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must be an Nx2 matrix")
    lower = np.min(targets, axis=0)
    span = np.ptp(targets, axis=0)
    safe_span = np.where(span <= 1e-9, 1.0, span)
    normalized = (targets - lower) / safe_span
    # Dense recordings can contain slightly different floating-point targets
    # in one screen region. Spatial cells keep neighboring samples in the same
    # fold instead of leaking virtually identical locations.
    spatial_bins = np.clip(np.floor(normalized * 5.0).astype(int), 0, 4)
    groups = [tuple(int(value) for value in row) for row in spatial_bins]
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 3:
        raise ValueError("model comparison requires at least three distinct targets")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    validation_count = min(
        len(unique_groups) - 2,
        max(1, math.ceil(len(unique_groups) * validation_fraction)),
    )
    validation_groups = set(unique_groups[:validation_count])
    validation_mask = np.asarray([group in validation_groups for group in groups])
    return ~validation_mask, validation_mask


def target_group_folds(
    targets: NDArray[np.float64], maximum_folds: int = 9, seed: int = 20260810
) -> list[tuple[NDArray[np.bool_], NDArray[np.bool_]]]:
    """Return deterministic spatial folds that validate every target once."""
    if maximum_folds < 2:
        raise ValueError("model comparison requires at least two folds")
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must be an Nx2 matrix")
    lower = np.min(targets, axis=0)
    span = np.ptp(targets, axis=0)
    normalized = (targets - lower) / np.where(span <= 1e-9, 1.0, span)
    spatial_bins = np.clip(np.floor(normalized * 7.0).astype(int), 0, 6)
    groups = np.asarray([tuple(int(value) for value in row) for row in spatial_bins])
    unique_groups = np.unique(groups, axis=0)
    if len(unique_groups) < 6:
        raise ValueError("model comparison requires at least six distinct targets")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    validation_buckets = np.array_split(unique_groups, min(maximum_folds, len(unique_groups)))
    folds: list[tuple[NDArray[np.bool_], NDArray[np.bool_]]] = []
    for bucket in validation_buckets:
        validation = np.zeros(len(targets), dtype=np.bool_)
        for group in bucket:
            validation |= np.all(groups == group, axis=1)
        folds.append((~validation, validation))
    return folds


def _target_balanced_errors(
    predicted: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.float64]:
    rounded = np.round(targets, decimals=4)
    unique_targets, inverse = np.unique(rounded, axis=0, return_inverse=True)
    errors = [
        np.linalg.norm(np.median(predicted[inverse == index], axis=0) - target)
        for index, target in enumerate(unique_targets)
    ]
    return np.asarray(errors, dtype=np.float64)


def _target_balanced_stability(
    predicted: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return one within-fixation P90 dispersion value per target.

    Centroid-only scoring can select a model whose median is correct while
    individual frames jump with eyelid state or landmark noise. Giving every
    target one dispersion value preserves target balance and makes that
    instability visible during model selection.
    """
    rounded = np.round(targets, decimals=4)
    unique_targets, inverse = np.unique(rounded, axis=0, return_inverse=True)
    stability: list[float] = []
    for index in range(len(unique_targets)):
        group = predicted[inverse == index]
        center = np.median(group, axis=0)
        distances = np.linalg.norm(group - center, axis=1)
        stability.append(float(np.percentile(distances, 90)))
    return np.asarray(stability, dtype=np.float64)


def compare_calibration_models(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> list[ModelComparison]:
    folds = target_group_folds(targets)
    results: list[ModelComparison] = []
    for name in CROSS_VALIDATION_FACTORY_NAMES:
        factory = MODEL_FACTORIES[name]
        fold_errors: list[NDArray[np.float64]] = []
        fold_stability: list[NDArray[np.float64]] = []
        fit_ms = 0.0
        prediction_ms = 0.0
        prediction_count = 0
        for train_mask, validation_mask in folds:
            model = factory()
            started = time.perf_counter()
            model.fit(features[train_mask], targets[train_mask], weights[train_mask])
            fit_ms += (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            predicted = np.asarray(model.predict(features[validation_mask]), dtype=np.float64)
            prediction_ms += (time.perf_counter() - started) * 1000.0
            prediction_count += int(np.count_nonzero(validation_mask))
            fold_errors.append(_target_balanced_errors(predicted, targets[validation_mask]))
            fold_stability.append(_target_balanced_stability(predicted, targets[validation_mask]))
        errors = np.concatenate(fold_errors)
        stability = np.concatenate(fold_stability)
        results.append(
            ModelComparison(
                name=name,
                mean_error_px=float(np.mean(errors)),
                median_error_px=float(np.median(errors)),
                p95_error_px=float(np.percentile(errors, 95)),
                fit_ms=fit_ms,
                prediction_ms_per_sample=prediction_ms / max(prediction_count, 1),
                stability_p90_px=float(np.median(stability)),
            )
        )
    return sorted(
        results,
        key=lambda result: (
            model_selection_score(result),
            result.p95_error_px,
            result.median_error_px,
        ),
    )


def fit_best_calibration_model(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[CalibrationModel, list[ModelComparison]]:
    comparisons = compare_calibration_models(features, targets, weights)
    model = MODEL_FACTORIES[comparisons[0].name]()
    model.fit(features, targets, weights)
    return model, comparisons
