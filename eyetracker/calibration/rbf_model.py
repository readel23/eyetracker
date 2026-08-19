from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import select_model_features
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.online_correction import OnlineResidualLayer


class RBFCalibrationModel(CalibrationModel):
    """Gaussian radial-basis kernel Ridge model for nonlinear personal correction."""

    def __init__(self, alpha: float = 5.0, gamma: float | None = None) -> None:
        if alpha <= 0:
            raise ValueError("RBF alpha must be positive")
        if gamma is not None and gamma <= 0:
            raise ValueError("RBF gamma must be positive")
        self.alpha = float(alpha)
        self.gamma = gamma
        self.feature_mean: NDArray[np.float64] | None = None
        self.feature_scale: NDArray[np.float64] | None = None
        self.centers: NDArray[np.float64] | None = None
        self.coefficients: NDArray[np.float64] | None = None
        self.online_bias = np.zeros(2, dtype=np.float64)
        self.online_residual = OnlineResidualLayer()

    @property
    def is_fitted(self) -> bool:
        return self.coefficients is not None

    @staticmethod
    def _squared_distances(
        left: NDArray[np.float64], right: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        distances = (
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2.0 * left @ right.T
        )
        return np.maximum(distances, 0.0)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        x = select_model_features(features)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or y.shape != (x.shape[0], 2) or x.shape[0] < 2:
            raise ValueError("RBF features and targets have incompatible shapes")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("RBF calibration data contains non-finite values")
        weights = (
            np.ones(x.shape[0], dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (x.shape[0],) or np.any(weights <= 0):
            raise ValueError("RBF sample weights must be positive and match samples")
        self.feature_mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.feature_scale = np.where(scale < 1e-8, 1.0, scale)
        self.centers = (x - self.feature_mean) / self.feature_scale
        distances = self._squared_distances(self.centers, self.centers)
        if self.gamma is None:
            positive = distances[distances > 1e-10]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            self.gamma = 1.0 / max(median_distance, 1e-6)
        kernel = np.exp(-self.gamma * distances)
        system = kernel + np.diag(self.alpha / weights)
        try:
            self.coefficients = np.linalg.solve(system, y)
        except np.linalg.LinAlgError:
            self.coefficients = np.linalg.lstsq(system, y, rcond=None)[0]

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if (
            self.feature_mean is None
            or self.feature_scale is None
            or self.centers is None
            or self.coefficients is None
            or self.gamma is None
        ):
            raise RuntimeError("RBF calibration model is not fitted")
        values = select_model_features(features)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.feature_mean.shape[0]:
            raise ValueError("RBF calibration feature count does not match model")
        standardized = (values - self.feature_mean) / self.feature_scale
        kernel = np.exp(-self.gamma * self._squared_distances(standardized, self.centers))
        prediction = (
            kernel @ self.coefficients
            + self.online_bias
            + self.online_residual.correction(standardized)
        )
        return prediction[0] if single else prediction

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        if not 0.0 < weight <= 1.0:
            raise ValueError("adaptation weight must be in (0, 1]")
        expected = np.asarray(target, dtype=np.float64)
        if expected.shape != (2,) or not np.all(np.isfinite(expected)):
            raise ValueError("adaptation target must be a finite screen point")
        values = select_model_features(np.asarray(features, dtype=np.float64).reshape(-1))
        residual = np.clip(expected - self.predict(values), -250.0, 250.0)
        assert self.feature_mean is not None and self.feature_scale is not None
        standardized = (values - self.feature_mean) / self.feature_scale
        self.online_residual.add(standardized, residual, weight)

    def to_dict(self) -> dict[str, object]:
        if (
            self.feature_mean is None
            or self.feature_scale is None
            or self.centers is None
            or self.coefficients is None
            or self.gamma is None
        ):
            raise RuntimeError("cannot serialize an unfitted RBF calibration model")
        return {
            "type": "rbf-ridge",
            "alpha": self.alpha,
            "gamma": self.gamma,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "centers": self.centers.tolist(),
            "coefficients": self.coefficients.tolist(),
            "online_bias": self.online_bias.tolist(),
            "online_residual": self.online_residual.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "rbf-ridge":
            raise ValueError("unsupported RBF calibration model type")
        model = cls(alpha=float(data["alpha"]), gamma=float(data["gamma"]))
        model.feature_mean = np.asarray(data["feature_mean"], dtype=np.float64)
        model.feature_scale = np.asarray(data["feature_scale"], dtype=np.float64)
        model.centers = np.asarray(data["centers"], dtype=np.float64)
        model.coefficients = np.asarray(data["coefficients"], dtype=np.float64)
        model.online_bias = np.asarray(data.get("online_bias", [0.0, 0.0]), dtype=np.float64)
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        if model.centers.ndim != 2 or model.coefficients.shape != (model.centers.shape[0], 2):
            raise ValueError("invalid RBF calibration matrices")
        if model.feature_mean.shape != model.feature_scale.shape or model.centers.shape[1] != len(
            model.feature_mean
        ):
            raise ValueError("invalid RBF feature scaler")
        if model.online_bias.shape != (2,):
            raise ValueError("invalid RBF online bias")
        return model
