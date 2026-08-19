from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel

_LEFT_OPENNESS = FEATURE_NAMES.index("left_eye_openness")
_RIGHT_OPENNESS = FEATURE_NAMES.index("right_eye_openness")


def mean_eye_openness(features: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("eye-openness correction requires the current feature vector")
    openness = (values[:, _LEFT_OPENNESS] + values[:, _RIGHT_OPENNESS]) * 0.5
    return openness[0] if single else openness


class EyeOpennessCompensatedCalibrationModel(CalibrationModel):
    """One-sided, neutral-preserving correction for unusually wide eyes.

    Normal and wide-eye samples share the same center target and head pose, so
    the expression-induced output change is identifiable.  The correction is
    exactly zero throughout the ordinary aperture range and activates only
    beyond a gate between the two measured states.
    """

    def __init__(
        self,
        base_model: CalibrationModel,
        neutral_openness: float,
        activation_gate: float,
        activation_scale: float,
        coefficient: NDArray[np.float64],
        activation_upper: float = 1.35,
    ) -> None:
        self.base_model = base_model
        self.neutral_openness = float(neutral_openness)
        self.activation_gate = float(activation_gate)
        self.activation_scale = float(activation_scale)
        self.coefficient = np.asarray(coefficient, dtype=np.float64)
        self.activation_upper = float(activation_upper)
        self.comparison_results = list(getattr(base_model, "comparison_results", []))
        if (
            not np.all(
                np.isfinite(
                    [
                        self.neutral_openness,
                        self.activation_gate,
                        self.activation_scale,
                        self.activation_upper,
                    ]
                )
            )
            or self.activation_scale <= 0.0
            or self.activation_upper <= 0.0
            or self.coefficient.shape != (2,)
            or not np.all(np.isfinite(self.coefficient))
        ):
            raise ValueError("invalid eye-openness compensation parameters")

    @property
    def is_fitted(self) -> bool:
        return self.base_model.is_fitted

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        raise RuntimeError(
            "fit the spatial model first, then create openness compensation at one target"
        )

    @classmethod
    def fit_from_frames(
        cls,
        base_model: CalibrationModel,
        frames: Sequence[object],
        target: NDArray[np.float64],
    ) -> Self:
        expected = np.asarray(target, dtype=np.float64)
        if expected.shape != (2,) or not np.all(np.isfinite(expected)):
            raise ValueError("expression target must be a finite 2D point")
        grouped: dict[str, list[tuple[float, NDArray[np.float64]]]] = {}
        for frame in frames:
            if str(frame.step_key) not in {"center", "eyes-wide"}:
                continue
            features = np.asarray(frame.sample.features, dtype=np.float64)
            prediction = np.asarray(base_model.predict(features), dtype=np.float64)
            openness = float(mean_eye_openness(features))
            if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
                continue
            if not np.isfinite(openness):
                continue
            grouped.setdefault(str(frame.step_key), []).append((openness, expected - prediction))
        if any(len(grouped.get(key, ())) < 3 for key in ("center", "eyes-wide")):
            raise ValueError("eye-openness compensation needs normal and wide-eye frames")

        center_open = float(np.median([value[0] for value in grouped["center"]]))
        wide_open = float(np.median([value[0] for value in grouped["eyes-wide"]]))
        aperture_delta = wide_open - center_open
        minimum_delta = max(0.018, abs(center_open) * 0.12)
        if aperture_delta < minimum_delta:
            raise ValueError("eyes were not opened far enough for expression calibration")
        center_residual = np.median(
            np.asarray([value[1] for value in grouped["center"]], dtype=np.float64), axis=0
        )
        wide_residual = np.median(
            np.asarray([value[1] for value in grouped["eyes-wide"]], dtype=np.float64), axis=0
        )
        # Ordinary aperture jitter remains below this gate. At the measured
        # wide state activation equals one; modest Ridge shrinkage protects a
        # six-frame estimate without muting the correction.
        gate = center_open + aperture_delta * 0.35
        scale = aperture_delta * 0.65
        coefficient = (wide_residual - center_residual) / 1.08
        return cls(base_model, center_open, gate, scale, coefficient)

    def _activation(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        openness = np.asarray(mean_eye_openness(features), dtype=np.float64).reshape(-1)
        return np.clip(
            (openness - self.activation_gate) / self.activation_scale,
            0.0,
            self.activation_upper,
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        base = np.asarray(self.base_model.predict(matrix), dtype=np.float64)
        result = base + self._activation(matrix)[:, None] * self.coefficient
        return result[0] if single else result

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        values = np.asarray(features, dtype=np.float64)
        correction = np.asarray(self.predict(values), dtype=np.float64) - np.asarray(
            self.base_model.predict(values), dtype=np.float64
        )
        self.base_model.adapt(values, np.asarray(target, dtype=np.float64) - correction, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted eye-openness model")
        return {
            "type": "eye-openness-compensated",
            "base_model": self.base_model.to_dict(),
            "neutral_openness": self.neutral_openness,
            "activation_gate": self.activation_gate,
            "activation_scale": self.activation_scale,
            "activation_upper": self.activation_upper,
            "coefficient": self.coefficient.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "eye-openness-compensated":
            raise ValueError("unsupported eye-openness model type")
        from eyetracker.calibration.model import calibration_model_from_dict

        base_payload = data.get("base_model")
        if not isinstance(base_payload, dict):
            raise TypeError("eye-openness model is missing its base model")
        return cls(
            calibration_model_from_dict(base_payload),
            float(data["neutral_openness"]),
            float(data["activation_gate"]),
            float(data["activation_scale"]),
            np.asarray(data["coefficient"], dtype=np.float64),
            float(data.get("activation_upper", 1.35)),
        )
