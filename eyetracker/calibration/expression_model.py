from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.interfaces import CalibrationModel

_LEFT_OPENNESS = FEATURE_NAMES.index("left_eye_openness")
_RIGHT_OPENNESS = FEATURE_NAMES.index("right_eye_openness")


class ExpressionRobustCalibrationModel(CalibrationModel):
    """Blend a precise appearance model with expression-stable iris geometry.

    ETH-XGaze can shift when the same person opens their eyelids unusually
    wide. During normal eye states the primary mapper is preserved. Outside
    the aperture range observed during calibration, prediction transitions to
    an eye-width-normalized iris mapper whose cues do not use the eyelids.
    """

    def __init__(self, primary_mode: str = "neural") -> None:
        if primary_mode not in {"neural", "appearance"}:
            raise ValueError("expression-robust primary mode must be neural or appearance")
        self.primary_mode = primary_mode
        self.primary = RobustGazeCalibrationModel(
            cue_mode=primary_mode,
            local_correction=primary_mode == "neural",
        )
        self.iris = RobustGazeCalibrationModel(cue_mode="iris", local_correction=True)
        self.openness_center = 0.20
        self.openness_scale = 0.04

    @property
    def is_fitted(self) -> bool:
        return self.primary.is_fitted and self.iris.is_fitted

    @staticmethod
    def _openness(features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("expression-robust mapper requires the current full feature vector")
        return (values[:, _LEFT_OPENNESS] + values[:, _RIGHT_OPENNESS]) * 0.5

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        values = np.asarray(features, dtype=np.float64)
        self.primary.fit(values, targets, sample_weights)
        self.iris.fit(values, targets, sample_weights)
        openness = self._openness(values)
        valid = np.isfinite(openness) & (openness >= 0.03) & (openness <= 0.80)
        if int(np.count_nonzero(valid)) >= 5:
            observed = openness[valid]
            self.openness_center = float(np.median(observed))
            mad = float(np.median(np.abs(observed - self.openness_center))) * 1.4826
            # The floor prevents ordinary landmark jitter or vertical gaze
            # from spuriously flipping between the two calibrated mappers.
            self.openness_scale = max(mad, 0.04)

    def _iris_weight(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        openness = self._openness(features)
        deviation = np.abs(openness - self.openness_center) / self.openness_scale
        transition = np.clip((deviation - 1.25) / 1.75, 0.0, 1.0)
        # Smoothstep avoids a visible discontinuity around the aperture gate.
        weight = transition * transition * (3.0 - 2.0 * transition)
        valid = np.isfinite(openness) & (openness >= 0.03) & (openness <= 0.80)
        return np.where(valid, weight, 0.0)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        primary = np.asarray(self.primary.predict(matrix), dtype=np.float64)
        iris = np.asarray(self.iris.predict(matrix), dtype=np.float64)
        weight = self._iris_weight(matrix)[:, None]
        prediction = primary * (1.0 - weight) + iris * weight
        return prediction[0] if single else prediction

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        self.primary.adapt(features, target, weight)
        self.iris.adapt(features, target, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted expression-robust mapper")
        return {
            "type": "expression-robust",
            "primary_mode": self.primary_mode,
            "primary": self.primary.to_dict(),
            "iris": self.iris.to_dict(),
            "openness_center": self.openness_center,
            "openness_scale": self.openness_scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "expression-robust":
            raise ValueError("unsupported expression-robust mapper type")
        model = cls(str(data["primary_mode"]))
        primary = data.get("primary")
        iris = data.get("iris")
        if not isinstance(primary, dict) or not isinstance(iris, dict):
            raise TypeError("expression-robust mapper is missing a component")
        model.primary = RobustGazeCalibrationModel.from_dict(primary)
        model.iris = RobustGazeCalibrationModel.from_dict(iris)
        model.openness_center = float(data["openness_center"])
        model.openness_scale = float(data["openness_scale"])
        if (
            not np.isfinite(model.openness_center)
            or not np.isfinite(model.openness_scale)
            or model.openness_scale <= 0.0
        ):
            raise ValueError("invalid expression-robust aperture state")
        return model
