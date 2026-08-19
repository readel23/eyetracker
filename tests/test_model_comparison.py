from __future__ import annotations

import time

import numpy as np
import pytest

from eyetracker.calibration.comparison import (
    ModelComparison,
    compare_calibration_models,
    fit_best_calibration_model,
    model_selection_score,
    target_group_folds,
    target_group_split,
)
from eyetracker.calibration.ensemble_model import RobustEnsembleCalibrationModel
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.mlp_model import MLPCalibrationModel
from eyetracker.calibration.rbf_model import RBFCalibrationModel


def _synthetic_calibration() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    target_points = np.asarray(
        [(x, y) for y in (100.0, 540.0, 980.0) for x in (160.0, 960.0, 1760.0)]
    )
    targets = np.repeat(target_points, 20, axis=0)
    features = rng.normal(0.0, 0.05, size=(len(targets), len(FEATURE_NAMES)))
    features[:, 0] += targets[:, 0] / 1920.0
    features[:, 1] += targets[:, 1] / 1080.0
    weights = np.ones(len(targets))
    return features, targets, weights


def test_target_split_does_not_leak_targets() -> None:
    _, targets, _ = _synthetic_calibration()
    train, validation = target_group_split(targets)
    train_targets = {tuple(point) for point in targets[train]}
    validation_targets = {tuple(point) for point in targets[validation]}
    assert train_targets.isdisjoint(validation_targets)


def test_target_split_keeps_neighboring_dense_samples_together() -> None:
    targets = np.asarray(
        [(x, y) for y in np.linspace(100.0, 900.0, 20) for x in np.linspace(100.0, 1800.0, 20)]
    )
    train, validation = target_group_split(targets)
    close_indices = np.flatnonzero(
        (targets[:, 0] >= 100.0)
        & (targets[:, 0] <= 250.0)
        & (targets[:, 1] >= 100.0)
        & (targets[:, 1] <= 180.0)
    )

    assert close_indices.size > 1
    assert np.all(train[close_indices] == train[close_indices[0]])
    assert np.all(validation[close_indices] == validation[close_indices[0]])


def test_cross_validation_holds_every_target_out_exactly_once() -> None:
    _, targets, _ = _synthetic_calibration()
    folds = target_group_folds(targets)
    validation_counts = np.zeros(len(targets), dtype=np.int64)
    for train, validation in folds:
        validation_counts += validation.astype(np.int64)
        train_targets = {tuple(point) for point in targets[train]}
        validation_targets = {tuple(point) for point in targets[validation]}
        assert train_targets.isdisjoint(validation_targets)

    np.testing.assert_array_equal(validation_counts, np.ones(len(targets), dtype=np.int64))


def test_all_calibration_models_are_compared_and_best_is_refit() -> None:
    features, targets, weights = _synthetic_calibration()
    comparisons = compare_calibration_models(features, targets, weights)
    model, repeated = fit_best_calibration_model(features, targets, weights)
    assert {result.name for result in comparisons} == {
        "gaze-affine",
        "gaze-local",
        "gaze-iris-fusion",
        "gaze-iris-geometric",
        "gaze-appearance",
        "gaze-expression-neural",
        "gaze-expression-appearance",
        "gaze-affine-appearance-blend",
        "ridge-safe",
    }
    assert [result.name for result in comparisons] == [result.name for result in repeated]
    assert [result.median_error_px for result in comparisons] == pytest.approx(
        [result.median_error_px for result in repeated]
    )
    assert all(result.stability_p90_px >= 0.0 for result in comparisons)
    assert model.is_fitted


def test_model_selection_rejects_low_median_with_catastrophic_tail() -> None:
    unstable = ModelComparison("mlp-24", 160.0, 50.1, 371.9, 73.0, 0.1)
    stable = ModelComparison("ridge-degree-2", 85.0, 72.7, 162.6, 29.9, 0.1)

    assert model_selection_score(stable) < model_selection_score(unstable)


def test_model_selection_completes_under_one_second_on_calibration_sized_data() -> None:
    features, targets, weights = _synthetic_calibration()
    started = time.perf_counter()
    fit_best_calibration_model(features, targets, weights)
    assert time.perf_counter() - started < 1.0


def test_rbf_model_round_trip() -> None:
    features, targets, weights = _synthetic_calibration()
    model = RBFCalibrationModel(alpha=2.0)
    model.fit(features, targets, weights)
    predicted = model.predict(features[:3])
    restored = RBFCalibrationModel.from_dict(model.to_dict())
    assert restored.predict(features[:3]) == pytest.approx(predicted)


def test_robust_ensemble_round_trip() -> None:
    features, targets, weights = _synthetic_calibration()
    model = RobustEnsembleCalibrationModel()
    model.fit(features, targets, weights)
    restored = RobustEnsembleCalibrationModel.from_dict(model.to_dict())

    assert restored.predict(features[:5]) == pytest.approx(model.predict(features[:5]))


def test_mlp_model_round_trip_and_local_adaptation() -> None:
    features, targets, weights = _synthetic_calibration()
    model = MLPCalibrationModel(hidden_units=16, epochs=80)
    model.fit(features, targets, weights)
    before = model.predict(features[0])
    model.adapt(features[0], before + np.asarray([100.0, 0.0]))
    after = model.predict(features[0])
    restored = MLPCalibrationModel.from_dict(model.to_dict())
    assert after[0] > before[0]
    assert restored.predict(features[:3]) == pytest.approx(model.predict(features[:3]))
