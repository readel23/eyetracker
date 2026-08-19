from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel


class GazeBlendCalibrationModel(CalibrationModel):
    """Fixed bias/variance blend of neural angles and personal appearance.

    The affine branch extrapolates safely across the monitor. The low-rank
    appearance branch captures person-specific eye response. A fixed weight is
    deliberately used so the small calibration set cannot tune the blend on
    the same targets it is expected to predict.
    """

    def __init__(self, appearance_weight: float = 0.40) -> None:
        if not 0.0 <= appearance_weight <= 1.0:
            raise ValueError("appearance blend weight must be in [0, 1]")
        self.appearance_weight = float(appearance_weight)
        self.affine = RobustGazeCalibrationModel("neural", local_correction=False)
        self.appearance = RobustGazeCalibrationModel("appearance", local_correction=False)

    @property
    def is_fitted(self) -> bool:
        return self.affine.is_fitted and self.appearance.is_fitted

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        self.affine.fit(features, targets, sample_weights)
        self.appearance.fit(features, targets, sample_weights)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        affine = np.asarray(self.affine.predict(features), dtype=np.float64)
        appearance = np.asarray(self.appearance.predict(features), dtype=np.float64)
        return affine * (1.0 - self.appearance_weight) + appearance * self.appearance_weight

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        self.affine.adapt(features, target, weight)
        self.appearance.adapt(features, target, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted gaze blend")
        return {
            "type": "gaze-blend",
            "appearance_weight": self.appearance_weight,
            "affine": self.affine.to_dict(),
            "appearance": self.appearance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "gaze-blend":
            raise ValueError("unsupported gaze blend type")
        affine = data.get("affine")
        appearance = data.get("appearance")
        if not isinstance(affine, dict) or not isinstance(appearance, dict):
            raise TypeError("gaze blend is missing a component")
        model = cls(float(data["appearance_weight"]))
        model.affine = RobustGazeCalibrationModel.from_dict(affine)
        model.appearance = RobustGazeCalibrationModel.from_dict(appearance)
        return model


class AppearanceRidgeBlendCalibrationModel(CalibrationModel):
    """Variance-reducing blend of personal appearance and safe geometry.

    The low-rank appearance branch can be very accurate but occasionally has
    a long tail.  A strongly regularized six-cue Ridge branch is biased on
    some sessions yet complementary on others.  This fixed mixture is merely
    a candidate: the first independent holdout must select it before adaptive
    refitting, so bad sessions retain another family.
    """

    def __init__(self, ridge_weight: float = 0.40) -> None:
        if not 0.0 <= ridge_weight <= 1.0:
            raise ValueError("Ridge blend weight must be in [0, 1]")
        self.ridge_weight = float(ridge_weight)
        self.appearance = RobustGazeCalibrationModel("appearance", local_correction=False)
        self.ridge = PolynomialRidgeCalibrationModel(degree=1, alpha=8.0)

    @property
    def is_fitted(self) -> bool:
        return self.appearance.is_fitted and self.ridge.is_fitted

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        self.appearance.fit(features, targets, sample_weights)
        self.ridge.fit(features, targets, sample_weights)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        appearance = np.asarray(self.appearance.predict(features), dtype=np.float64)
        ridge = np.asarray(self.ridge.predict(features), dtype=np.float64)
        return appearance * (1.0 - self.ridge_weight) + ridge * self.ridge_weight

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        self.appearance.adapt(features, target, weight)
        self.ridge.adapt(features, target, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted appearance/Ridge blend")
        return {
            "type": "appearance-ridge-blend",
            "ridge_weight": self.ridge_weight,
            "appearance": self.appearance.to_dict(),
            "ridge": self.ridge.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "appearance-ridge-blend":
            raise ValueError("unsupported appearance/Ridge blend type")
        appearance = data.get("appearance")
        ridge = data.get("ridge")
        if not isinstance(appearance, dict) or not isinstance(ridge, dict):
            raise TypeError("appearance/Ridge blend is missing a component")
        model = cls(float(data["ridge_weight"]))
        model.appearance = RobustGazeCalibrationModel.from_dict(appearance)
        model.ridge = PolynomialRidgeCalibrationModel.from_dict(ridge)
        return model
