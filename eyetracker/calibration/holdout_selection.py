from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from eyetracker.calibration.comparison import MODEL_FACTORIES, ModelComparison
from eyetracker.calibration.interfaces import CalibrationModel, stack_training_data
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    calculate_validation_metrics,
    observations_for_model,
)
from eyetracker.screen.geometry import MonitorGeometry


@dataclass(frozen=True, slots=True)
class HoldoutSelection:
    name: str
    model: CalibrationModel
    observations: list[ValidationObservation]
    metrics: CalibrationMetrics
    stability_p90_px: float
    score: float


def holdout_selection_score(metrics: CalibrationMetrics, stability_p90_px: float = 0.0) -> float:
    """Rank unseen targets without trading a steady pointer for a good centroid."""
    return (
        metrics.median_error_px
        + 0.35 * metrics.p95_error_px
        + 0.10 * metrics.mean_error_px
        # A local residual that gains only a few pixels at the target median
        # must not win by adding visibly larger within-fixation motion.  The
        # half-weight keeps correctness dominant while making two pixels of
        # stationary P90 dispersion cost one pixel of selection score.
        + 0.50 * stability_p90_px
    )


def _target_stability_p90(
    samples: Sequence[GeometryValidationSample], model: CalibrationModel
) -> float:
    grouped: dict[tuple[float, float, str], list[np.ndarray]] = {}
    for sample in samples:
        prediction = np.asarray(model.predict(sample.features), dtype=np.float64)
        if prediction.shape == (2,) and np.all(np.isfinite(prediction)):
            key = (sample.target.x, sample.target.y, sample.target.region)
            grouped.setdefault(key, []).append(prediction)
    target_values = []
    for predictions in grouped.values():
        if len(predictions) < 3:
            continue
        values = np.asarray(predictions, dtype=np.float64)
        center = np.median(values, axis=0)
        target_values.append(float(np.percentile(np.linalg.norm(values - center, axis=1), 90)))
    return float(np.median(target_values)) if target_values else float("inf")


def _raw_projection_stability_p90(
    samples: Sequence[GeometryValidationSample], monitor: MonitorGeometry
) -> float:
    """Measure the stabilized physical marker before screen calibration."""
    from eyetracker.calibration.features import FEATURE_NAMES

    x_index = FEATURE_NAMES.index("raw_screen_x_normalized")
    y_index = FEATURE_NAMES.index("raw_screen_y_normalized")
    grouped: dict[tuple[float, float, str], list[np.ndarray]] = {}
    for sample in samples:
        point = np.asarray(
            [
                sample.features[x_index] * monitor.pixel_width,
                sample.features[y_index] * monitor.pixel_height,
            ],
            dtype=np.float64,
        )
        if np.all(np.isfinite(point)):
            key = (sample.target.x, sample.target.y, sample.target.region)
            grouped.setdefault(key, []).append(point)
    target_values = []
    for points in grouped.values():
        if len(points) < 3:
            continue
        values = np.asarray(points, dtype=np.float64)
        center = np.median(values, axis=0)
        target_values.append(float(np.percentile(np.linalg.norm(values - center, axis=1), 90)))
    return float(np.median(target_values)) if target_values else float("inf")


def select_model_on_independent_holdout(
    samples: Sequence[CalibrationSample],
    validation_samples: list[GeometryValidationSample],
    monitor: MonitorGeometry,
    *,
    factories: Mapping[str, Callable[[], CalibrationModel]] | None = None,
    comparisons: Sequence[ModelComparison] = (),
) -> HoldoutSelection:
    """Choose the model family on targets untouched by model fitting.

    Cross-validation over nine calibration dots is useful for screening, but
    it cannot perfectly predict interpolation between those dots. The first
    seven-point validation stage already supplies a clean, independent model
    selection set. Only after this choice may its worst points be used for
    adaptive refinement; reporting happens later on a separate final pass.
    """
    features, targets, weights = stack_training_data(samples)
    candidates = MODEL_FACTORIES if factories is None else factories
    results: list[HoldoutSelection] = []
    raw_stability = _raw_projection_stability_p90(validation_samples, monitor)
    for name, factory in candidates.items():
        try:
            model = factory()
            model.fit(features, targets, weights)
            observations = observations_for_model(validation_samples, model)
            if len(observations) < 5:
                continue
            metrics = calculate_validation_metrics(observations, monitor, list(samples))
            stability = _target_stability_p90(validation_samples, model)
            model.comparison_results = list(comparisons)
            results.append(
                HoldoutSelection(
                    name,
                    model,
                    observations,
                    metrics,
                    stability,
                    holdout_selection_score(metrics, stability),
                )
            )
        except (ValueError, RuntimeError):
            continue
    if not results:
        raise ValueError("no calibration model could be scored on the independent holdout")
    # Calibration is not allowed to make a stationary marker substantially
    # noisier than the stabilized physical projection visible before it. If
    # at least one candidate respects that invariant, unstable candidates are
    # excluded even when their target medians look attractive.
    stability_limit = max(raw_stability * 1.35, raw_stability + 15.0)
    stable_results = [result for result in results if result.stability_p90_px <= stability_limit]
    eligible = stable_results or results
    return min(
        eligible,
        key=lambda result: (
            result.score,
            result.metrics.p95_error_px,
            result.metrics.median_error_px,
        ),
    )
