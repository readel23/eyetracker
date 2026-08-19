from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.holdout_selection import select_model_on_independent_holdout
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry


class _FeaturePointModel(CalibrationModel):
    def __init__(self, offset: float) -> None:
        self.offset = offset
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, features, targets, sample_weights=None) -> None:
        del features, targets, sample_weights
        self._fitted = True

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        result = matrix[:, :2] + self.offset
        return result[0] if single else result

    def adapt(self, features, target, weight=0.15) -> None:
        del features, target, weight

    def to_dict(self) -> dict[str, object]:
        return {"type": "test-feature-point", "offset": self.offset}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> _FeaturePointModel:
        return cls(float(data["offset"]))


class _JitteryFeaturePointModel(_FeaturePointModel):
    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        result = matrix[:, :2].copy()
        result[:, 0] += matrix[:, 2]
        return result[0] if single else result


def _training_sample(point: NDArray[np.float64]) -> CalibrationSample:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    features[:2] = point
    return CalibrationSample(
        features,
        float(point[0]),
        float(point[1]),
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        600.0,
        np.asarray([0.0, 0.0, 600.0]),
        np.asarray([0.0, 0.0, -1.0]),
    )


def test_independent_holdout_overrides_training_only_model_ranking() -> None:
    points = np.asarray(
        [[300.0, 200.0], [700.0, 300.0], [1100.0, 500.0], [1500.0, 700.0], [1800.0, 900.0]]
    )
    training = [_training_sample(point) for point in points]
    validation: list[GeometryValidationSample] = []
    for index, point in enumerate(points):
        feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        feature[:2] = point
        target = CalibrationTarget(float(point[0]), float(point[1]), f"holdout-{index}")
        validation.extend(
            GeometryValidationSample(
                target,
                feature.copy(),
                np.asarray([0.0, 0.0, 600.0]),
                np.asarray([0.0, 0.0, -1.0]),
                1.0,
                600.0,
            )
            for _ in range(3)
        )

    selection = select_model_on_independent_holdout(
        training,
        validation,
        MonitorGeometry.from_config(ScreenConfig()),
        factories={
            "biased": lambda: _FeaturePointModel(120.0),
            "accurate": lambda: _FeaturePointModel(0.0),
        },
    )

    assert selection.name == "accurate"
    assert selection.metrics.median_error_px == 0.0


def test_independent_holdout_rejects_calibration_that_amplifies_stationary_jitter() -> None:
    points = np.asarray(
        [[300.0, 200.0], [700.0, 300.0], [1100.0, 500.0], [1500.0, 700.0], [1800.0, 900.0]]
    )
    training = [_training_sample(point) for point in points]
    validation: list[GeometryValidationSample] = []
    raw_x = FEATURE_NAMES.index("raw_screen_x_normalized")
    raw_y = FEATURE_NAMES.index("raw_screen_y_normalized")
    for index, point in enumerate(points):
        target = CalibrationTarget(float(point[0]), float(point[1]), f"holdout-{index}")
        for jitter in (-120.0, -60.0, 0.0, 60.0, 120.0):
            feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            feature[:2] = point
            feature[2] = jitter
            feature[raw_x] = point[0] / 1920.0
            feature[raw_y] = point[1] / 1080.0
            validation.append(
                GeometryValidationSample(
                    target,
                    feature,
                    np.asarray([0.0, 0.0, 600.0]),
                    np.asarray([0.0, 0.0, -1.0]),
                    1.0,
                    600.0,
                )
            )

    selection = select_model_on_independent_holdout(
        training,
        validation,
        MonitorGeometry.from_config(ScreenConfig()),
        factories={
            "median-perfect-but-jittery": lambda: _JitteryFeaturePointModel(0.0),
            "slightly-biased-and-steady": lambda: _FeaturePointModel(10.0),
        },
    )

    assert selection.name == "slightly-biased-and-steady"
    assert selection.stability_p90_px == 0.0


def test_near_equal_holdout_accuracy_prefers_visibly_steadier_model() -> None:
    points = np.asarray(
        [[300.0, 200.0], [700.0, 300.0], [1100.0, 500.0], [1500.0, 700.0], [1800.0, 900.0]]
    )
    training = [_training_sample(point) for point in points]
    validation: list[GeometryValidationSample] = []
    raw_x = FEATURE_NAMES.index("raw_screen_x_normalized")
    raw_y = FEATURE_NAMES.index("raw_screen_y_normalized")
    for index, point in enumerate(points):
        target = CalibrationTarget(float(point[0]), float(point[1]), f"holdout-{index}")
        for jitter in (-14.0, -7.0, 0.0, 7.0, 14.0):
            feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            feature[:2] = point
            feature[2] = jitter
            feature[raw_x] = point[0] / 1920.0
            feature[raw_y] = point[1] / 1080.0
            validation.append(
                GeometryValidationSample(
                    target,
                    feature,
                    np.asarray([0.0, 0.0, 600.0]),
                    np.asarray([0.0, 0.0, -1.0]),
                    1.0,
                    600.0,
                )
            )

    selection = select_model_on_independent_holdout(
        training,
        validation,
        MonitorGeometry.from_config(ScreenConfig()),
        factories={
            "centroid-perfect-with-visible-jitter": lambda: _JitteryFeaturePointModel(0.0),
            "three-pixel-bias-and-steady": lambda: _FeaturePointModel(3.0),
        },
    )

    assert selection.name == "three-pixel-bias-and-steady"
    assert selection.stability_p90_px == 0.0
