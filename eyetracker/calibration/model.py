from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import select_model_features
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.online_correction import OnlineResidualLayer


class PolynomialRidgeCalibrationModel(CalibrationModel):
    """Fast personal screen correction using standardized Ridge regression."""

    def __init__(self, degree: int = 1, alpha: float = 1.0) -> None:
        if degree not in (1, 2):
            raise ValueError("calibration polynomial degree must be 1 or 2")
        if alpha < 0:
            raise ValueError("Ridge alpha must be non-negative")
        self.degree = degree
        self.alpha = float(alpha)
        self.feature_mean: NDArray[np.float64] | None = None
        self.feature_scale: NDArray[np.float64] | None = None
        self.coefficients: NDArray[np.float64] | None = None
        self.online_bias = np.zeros(2, dtype=np.float64)
        self.online_residual = OnlineResidualLayer()

    @property
    def is_fitted(self) -> bool:
        return self.coefficients is not None

    def _expand(self, standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        if standardized.ndim != 2:
            raise ValueError("features must be a 2D matrix")
        columns = [np.ones((standardized.shape[0], 1)), standardized]
        if self.degree == 2:
            products = [
                (standardized[:, i] * standardized[:, j])[:, None]
                for i in range(standardized.shape[1])
                for j in range(i, standardized.shape[1])
            ]
            columns.extend(products)
        return np.hstack(columns)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        x = select_model_features(features)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or y.shape != (x.shape[0], 2):
            raise ValueError("features and 2D targets have incompatible shapes")
        if x.shape[0] < 3:
            raise ValueError("not enough calibration samples for Ridge regression")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("calibration data contains non-finite values")
        weights = (
            np.ones(x.shape[0], dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (x.shape[0],) or np.any(weights <= 0):
            raise ValueError("sample weights must be positive and match samples")

        self.feature_mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.feature_scale = np.where(scale < 1e-8, 1.0, scale)
        design = self._expand((x - self.feature_mean) / self.feature_scale)
        weighted_design = design * np.sqrt(weights[:, None])
        weighted_targets = y * np.sqrt(weights[:, None])
        regularization = np.eye(design.shape[1], dtype=np.float64) * self.alpha
        regularization[0, 0] = 0.0
        system = weighted_design.T @ weighted_design + regularization
        rhs = weighted_design.T @ weighted_targets
        try:
            self.coefficients = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            self.coefficients = np.linalg.lstsq(system, rhs, rcond=None)[0]

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.feature_mean is None or self.feature_scale is None or self.coefficients is None:
            raise RuntimeError("calibration model is not fitted")
        values = select_model_features(features)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[1] != self.feature_mean.shape[0]:
            raise ValueError("calibration feature count does not match model")
        standardized = (values - self.feature_mean) / self.feature_scale
        design = self._expand(standardized)
        prediction = (
            design @ self.coefficients
            + self.online_bias
            + self.online_residual.correction(standardized)
        )
        return prediction[0] if prediction.shape[0] == 1 else prediction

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
        if self.feature_mean is None or self.feature_scale is None or self.coefficients is None:
            raise RuntimeError("cannot serialize an unfitted calibration model")
        return {
            "type": "polynomial-ridge",
            "degree": self.degree,
            "alpha": self.alpha,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "online_bias": self.online_bias.tolist(),
            "online_residual": self.online_residual.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "polynomial-ridge":
            raise ValueError("unsupported calibration model type")
        model = cls(degree=int(data["degree"]), alpha=float(data["alpha"]))
        model.feature_mean = np.asarray(data["feature_mean"], dtype=np.float64)
        model.feature_scale = np.asarray(data["feature_scale"], dtype=np.float64)
        model.coefficients = np.asarray(data["coefficients"], dtype=np.float64)
        model.online_bias = np.asarray(data.get("online_bias", [0.0, 0.0]), dtype=np.float64)
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        if model.coefficients.ndim != 2 or model.coefficients.shape[1] != 2:
            raise ValueError("invalid calibration coefficient matrix")
        if model.online_bias.shape != (2,) or not np.all(np.isfinite(model.online_bias)):
            raise ValueError("invalid calibration online bias")
        return model


def calibration_model_from_dict(data: dict[str, object]) -> CalibrationModel:
    model_type = data.get("type")
    if model_type == "polynomial-ridge":
        return PolynomialRidgeCalibrationModel.from_dict(data)
    if model_type == "rbf-ridge":
        from eyetracker.calibration.rbf_model import RBFCalibrationModel

        return RBFCalibrationModel.from_dict(data)
    if model_type == "mlp":
        from eyetracker.calibration.mlp_model import MLPCalibrationModel

        return MLPCalibrationModel.from_dict(data)
    if model_type == "robust-ensemble":
        from eyetracker.calibration.ensemble_model import RobustEnsembleCalibrationModel

        return RobustEnsembleCalibrationModel.from_dict(data)
    if model_type == "robust-gaze-mapper":
        from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel

        return RobustGazeCalibrationModel.from_dict(data)
    if model_type == "expression-robust":
        from eyetracker.calibration.expression_model import ExpressionRobustCalibrationModel

        return ExpressionRobustCalibrationModel.from_dict(data)
    if model_type == "gaze-blend":
        from eyetracker.calibration.blend_model import GazeBlendCalibrationModel

        return GazeBlendCalibrationModel.from_dict(data)
    if model_type == "appearance-ridge-blend":
        from eyetracker.calibration.blend_model import (
            AppearanceRidgeBlendCalibrationModel,
        )

        return AppearanceRidgeBlendCalibrationModel.from_dict(data)
    if model_type == "head-pose-compensated":
        from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel

        return HeadPoseCompensatedCalibrationModel.from_dict(data)
    if model_type == "eye-openness-compensated":
        from eyetracker.calibration.openness_model import (
            EyeOpennessCompensatedCalibrationModel,
        )

        return EyeOpennessCompensatedCalibrationModel.from_dict(data)
    if model_type == "mouth-expression-compensated":
        from eyetracker.calibration.mouth_model import (
            MouthExpressionCompensatedCalibrationModel,
        )

        return MouthExpressionCompensatedCalibrationModel.from_dict(data)
    if model_type == "screen-bias-corrected":
        from eyetracker.calibration.bias_model import ScreenBiasCalibrationModel

        return ScreenBiasCalibrationModel.from_dict(data)
    if model_type == "local-appearance-interpolator":
        from eyetracker.calibration.local_appearance_model import (
            LocalAppearanceCalibrationModel,
        )

        return LocalAppearanceCalibrationModel.from_dict(data)
    if model_type == "physical-ray":
        from eyetracker.calibration.ray_model import PhysicalRayCalibrationModel

        return PhysicalRayCalibrationModel.from_dict(data)
    if model_type == "dense-ray-appearance":
        from eyetracker.calibration.dense_appearance_model import (
            DenseAppearanceCalibrationModel,
        )

        return DenseAppearanceCalibrationModel.from_dict(data)
    raise ValueError(f"unsupported calibration model type: {model_type}")
