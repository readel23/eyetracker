from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel


class RobustEnsembleCalibrationModel(CalibrationModel):
    """Median consensus of complementary regularized personal models."""

    def __init__(self, models: list[CalibrationModel] | None = None) -> None:
        self.models = models or [
            PolynomialRidgeCalibrationModel(degree=1, alpha=1.0),
            PolynomialRidgeCalibrationModel(degree=1, alpha=10.0),
            PolynomialRidgeCalibrationModel(degree=2, alpha=30.0),
        ]
        if len(self.models) < 3:
            raise ValueError("robust ensemble requires at least three models")

    @property
    def is_fitted(self) -> bool:
        return all(model.is_fitted for model in self.models)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        for model in self.models:
            model.fit(features, targets, sample_weights)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.is_fitted:
            raise RuntimeError("robust ensemble is not fitted")
        predictions = np.asarray(
            [model.predict(features) for model in self.models], dtype=np.float64
        )
        return np.median(predictions, axis=0)

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        for model in self.models:
            model.adapt(features, target, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted robust ensemble")
        return {
            "type": "robust-ensemble",
            "models": [model.to_dict() for model in self.models],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "robust-ensemble":
            raise ValueError("unsupported robust ensemble model type")
        payloads = data.get("models")
        if not isinstance(payloads, list):
            raise TypeError("robust ensemble models must be a list")
        from eyetracker.calibration.model import calibration_model_from_dict

        models = [
            calibration_model_from_dict(payload)
            for payload in payloads
            if isinstance(payload, dict)
        ]
        if len(models) != len(payloads):
            raise ValueError("invalid robust ensemble member")
        return cls(models)
