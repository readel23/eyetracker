from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import select_model_features
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.online_correction import OnlineResidualLayer


class MLPCalibrationModel(CalibrationModel):
    """Small deterministic one-hidden-layer regressor for personal calibration."""

    def __init__(
        self,
        hidden_units: int = 24,
        epochs: int = 220,
        learning_rate: float = 0.015,
        l2: float = 1e-3,
        seed: int = 20260810,
    ) -> None:
        if hidden_units <= 0 or epochs <= 0 or learning_rate <= 0 or l2 < 0:
            raise ValueError("invalid MLP calibration hyperparameters")
        self.hidden_units = int(hidden_units)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.feature_mean: NDArray[np.float64] | None = None
        self.feature_scale: NDArray[np.float64] | None = None
        self.target_mean: NDArray[np.float64] | None = None
        self.target_scale: NDArray[np.float64] | None = None
        self.input_weights: NDArray[np.float64] | None = None
        self.hidden_bias: NDArray[np.float64] | None = None
        self.output_weights: NDArray[np.float64] | None = None
        self.output_bias: NDArray[np.float64] | None = None
        self.online_residual = OnlineResidualLayer()

    @property
    def is_fitted(self) -> bool:
        return self.output_weights is not None

    @staticmethod
    def _validated_data(
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        x = select_model_features(features)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or y.shape != (x.shape[0], 2) or x.shape[0] < 3:
            raise ValueError("MLP features and targets have incompatible shapes")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("MLP calibration data contains non-finite values")
        weights = (
            np.ones(x.shape[0], dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (x.shape[0],) or np.any(weights <= 0):
            raise ValueError("MLP sample weights must be positive and match samples")
        return x, y, weights

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        x, y, weights = self._validated_data(features, targets, sample_weights)
        self.feature_mean = np.average(x, axis=0, weights=weights)
        feature_variance = np.average((x - self.feature_mean) ** 2, axis=0, weights=weights)
        self.feature_scale = np.where(feature_variance < 1e-12, 1.0, np.sqrt(feature_variance))
        self.target_mean = np.average(y, axis=0, weights=weights)
        target_variance = np.average((y - self.target_mean) ** 2, axis=0, weights=weights)
        self.target_scale = np.where(target_variance < 1e-12, 1.0, np.sqrt(target_variance))
        standardized = (x - self.feature_mean) / self.feature_scale
        target_standardized = (y - self.target_mean) / self.target_scale
        normalized_weights = weights / weights.sum()

        rng = np.random.default_rng(self.seed)
        input_count = standardized.shape[1]
        limit = np.sqrt(6.0 / (input_count + self.hidden_units))
        self.input_weights = rng.uniform(-limit, limit, size=(input_count, self.hidden_units))
        self.hidden_bias = np.zeros(self.hidden_units, dtype=np.float64)
        self.output_weights = rng.normal(0.0, 0.05, size=(self.hidden_units, 2))
        self.output_bias = np.zeros(2, dtype=np.float64)
        parameters = (
            self.input_weights,
            self.hidden_bias,
            self.output_weights,
            self.output_bias,
        )
        first_moments = [np.zeros_like(parameter) for parameter in parameters]
        second_moments = [np.zeros_like(parameter) for parameter in parameters]

        for step in range(1, self.epochs + 1):
            hidden = np.tanh(standardized @ self.input_weights + self.hidden_bias)
            predicted = hidden @ self.output_weights + self.output_bias
            output_gradient = 2.0 * normalized_weights[:, None] * (predicted - target_standardized)
            gradients = (
                standardized.T
                @ ((output_gradient @ self.output_weights.T) * (1.0 - hidden * hidden))
                + self.l2 * self.input_weights,
                np.sum((output_gradient @ self.output_weights.T) * (1.0 - hidden * hidden), axis=0),
                hidden.T @ output_gradient + self.l2 * self.output_weights,
                np.sum(output_gradient, axis=0),
            )
            for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
                first_moments[index] *= 0.9
                first_moments[index] += 0.1 * gradient
                second_moments[index] *= 0.999
                second_moments[index] += 0.001 * gradient * gradient
                corrected_first = first_moments[index] / (1.0 - 0.9**step)
                corrected_second = second_moments[index] / (1.0 - 0.999**step)
                parameter -= (
                    self.learning_rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)
                )

    def _standardized(self, features: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        if self.feature_mean is None or self.feature_scale is None:
            raise RuntimeError("MLP calibration model is not fitted")
        values = select_model_features(features)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.feature_mean.shape[0]:
            raise ValueError("MLP calibration feature count does not match model")
        if not np.all(np.isfinite(values)):
            raise ValueError("MLP prediction features must be finite")
        return (values - self.feature_mean) / self.feature_scale, single

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if any(
            value is None
            for value in (
                self.input_weights,
                self.hidden_bias,
                self.output_weights,
                self.output_bias,
                self.target_mean,
                self.target_scale,
            )
        ):
            raise RuntimeError("MLP calibration model is not fitted")
        standardized, single = self._standardized(features)
        assert self.input_weights is not None and self.hidden_bias is not None
        assert self.output_weights is not None and self.output_bias is not None
        assert self.target_mean is not None and self.target_scale is not None
        hidden = np.tanh(standardized @ self.input_weights + self.hidden_bias)
        prediction = (
            (hidden @ self.output_weights + self.output_bias) * self.target_scale
            + self.target_mean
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
        standardized, _ = self._standardized(features)
        residual = np.clip(expected - self.predict(features), -250.0, 250.0)
        self.online_residual.add(standardized[0], residual, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted MLP calibration model")
        arrays = {
            "feature_mean": self.feature_mean,
            "feature_scale": self.feature_scale,
            "target_mean": self.target_mean,
            "target_scale": self.target_scale,
            "input_weights": self.input_weights,
            "hidden_bias": self.hidden_bias,
            "output_weights": self.output_weights,
            "output_bias": self.output_bias,
        }
        if any(value is None for value in arrays.values()):
            raise RuntimeError("cannot serialize incomplete MLP calibration model")
        return {
            "type": "mlp",
            "hidden_units": self.hidden_units,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "seed": self.seed,
            **{name: value.tolist() for name, value in arrays.items() if value is not None},
            "online_residual": self.online_residual.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "mlp":
            raise ValueError("unsupported MLP calibration model type")
        model = cls(
            hidden_units=int(data["hidden_units"]),
            epochs=int(data["epochs"]),
            learning_rate=float(data["learning_rate"]),
            l2=float(data["l2"]),
            seed=int(data["seed"]),
        )
        for name in (
            "feature_mean",
            "feature_scale",
            "target_mean",
            "target_scale",
            "input_weights",
            "hidden_bias",
            "output_weights",
            "output_bias",
        ):
            setattr(model, name, np.asarray(data[name], dtype=np.float64))
        if model.input_weights is None or model.output_weights is None:
            raise ValueError("invalid MLP calibration matrices")
        if model.input_weights.shape[1] != model.hidden_units:
            raise ValueError("invalid MLP hidden layer size")
        if model.output_weights.shape != (model.hidden_units, 2):
            raise ValueError("invalid MLP output layer size")
        if model.feature_mean is None or model.input_weights.shape[0] != len(model.feature_mean):
            raise ValueError("invalid MLP feature scaler")
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        return model
