from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel

_MOUTH_OPEN = FEATURE_NAMES.index("mouth_openness")
_MOUTH_WIDTH = FEATURE_NAMES.index("mouth_width_normalized")


def mouth_state(features: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    single = values.ndim == 1
    matrix = values[None, :] if single else values
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("mouth compensation requires the current feature vector")
    state = matrix[:, [_MOUTH_OPEN, _MOUTH_WIDTH]]
    return state[0] if single else state


class MouthExpressionCompensatedCalibrationModel(CalibrationModel):
    """Neutral-preserving correction for talking/smiling mouth motion.

    The full-face ETH-XGaze representation contains the lower face. A held
    center target makes its expression-induced displacement observable. This
    wrapper uses only two explicit lip-geometry signals to cancel that
    displacement and is exactly zero throughout normal neutral jitter.
    """

    def __init__(
        self,
        base_model: CalibrationModel,
        neutral_state: NDArray[np.float64],
        state_scale: NDArray[np.float64],
        deadzone: NDArray[np.float64],
        state_lower: NDArray[np.float64],
        state_upper: NDArray[np.float64],
        coefficients: NDArray[np.float64],
    ) -> None:
        self.base_model = base_model
        self.neutral_state = np.asarray(neutral_state, dtype=np.float64)
        self.state_scale = np.asarray(state_scale, dtype=np.float64)
        self.deadzone = np.asarray(deadzone, dtype=np.float64)
        self.state_lower = np.asarray(state_lower, dtype=np.float64)
        self.state_upper = np.asarray(state_upper, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.comparison_results = list(getattr(base_model, "comparison_results", []))
        if (
            any(
                value.shape != (2,)
                for value in (
                    self.neutral_state,
                    self.state_scale,
                    self.deadzone,
                    self.state_lower,
                    self.state_upper,
                )
            )
            or self.coefficients.shape != (4, 2)
            or np.any(self.state_scale <= 0.0)
            or np.any(self.deadzone < 0.0)
        ):
            raise ValueError("invalid mouth-expression compensation parameters")

    @property
    def is_fitted(self) -> bool:
        return self.base_model.is_fitted

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        raise RuntimeError("create mouth compensation from held-target expression frames")

    @classmethod
    def fit_from_frames(
        cls,
        base_model: CalibrationModel,
        frames: Sequence[object],
        target: NDArray[np.float64],
    ) -> Self:
        expected = np.asarray(target, dtype=np.float64)
        grouped: dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = {}
        for frame in frames:
            key = str(frame.step_key)
            if key not in {"center", "mouth-move"}:
                continue
            features = np.asarray(frame.sample.features, dtype=np.float64)
            prediction = np.asarray(base_model.predict(features), dtype=np.float64)
            state = np.asarray(mouth_state(features), dtype=np.float64)
            if np.all(np.isfinite(state)) and np.all(np.isfinite(prediction)):
                grouped.setdefault(key, []).append((state, expected - prediction))
        if any(len(grouped.get(key, ())) < 4 for key in ("center", "mouth-move")):
            raise ValueError("mouth compensation needs neutral and moving-mouth frames")

        neutral_states = np.asarray([state for state, _ in grouped["center"]])
        moved_states = np.asarray([state for state, _ in grouped["mouth-move"]])
        neutral = np.median(neutral_states, axis=0)
        movement = np.percentile(np.abs(moved_states - neutral), 75, axis=0)
        neutral_mad = np.median(np.abs(neutral_states - neutral), axis=0) * 1.4826
        scale = np.maximum(movement, np.asarray([0.025, 0.035]))
        deadzone = np.maximum(neutral_mad * 3.0 / scale, np.asarray([0.10, 0.10]))

        center_residual = np.median(
            np.asarray([residual for _, residual in grouped["center"]]), axis=0
        )
        states = moved_states
        residuals = (
            np.asarray([residual for _, residual in grouped["mouth-move"]]) - center_residual
        )
        standardized = (states - neutral) / scale
        active = np.sign(standardized) * np.maximum(np.abs(standardized) - deadzone, 0.0)
        design = np.column_stack(
            [
                np.minimum(active[:, 0], 0.0),
                np.maximum(active[:, 0], 0.0),
                np.minimum(active[:, 1], 0.0),
                np.maximum(active[:, 1], 0.0),
            ]
        )
        coefficients = np.linalg.solve(
            design.T @ design + np.eye(4, dtype=np.float64) * 0.12,
            design.T @ residuals,
        )
        return cls(
            base_model,
            neutral,
            scale,
            deadzone,
            np.minimum(np.percentile(active, 2, axis=0) - 0.15, 0.0),
            np.maximum(np.percentile(active, 98, axis=0) + 0.15, 0.0),
            coefficients,
        )

    def _design(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        states = np.asarray(mouth_state(features), dtype=np.float64)
        if states.ndim == 1:
            states = states[None, :]
        standardized = (states - self.neutral_state) / self.state_scale
        active = np.sign(standardized) * np.maximum(np.abs(standardized) - self.deadzone, 0.0)
        active = np.clip(active, self.state_lower, self.state_upper)
        return np.column_stack(
            [
                np.minimum(active[:, 0], 0.0),
                np.maximum(active[:, 0], 0.0),
                np.minimum(active[:, 1], 0.0),
                np.maximum(active[:, 1], 0.0),
            ]
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        prediction = np.asarray(self.base_model.predict(matrix), dtype=np.float64)
        prediction += self._design(matrix) @ self.coefficients
        return prediction[0] if single else prediction

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        values = np.asarray(features, dtype=np.float64)
        correction = np.asarray(self.predict(values)) - np.asarray(self.base_model.predict(values))
        self.base_model.adapt(values, np.asarray(target) - correction, weight)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "mouth-expression-compensated",
            "base_model": self.base_model.to_dict(),
            "neutral_state": self.neutral_state.tolist(),
            "state_scale": self.state_scale.tolist(),
            "deadzone": self.deadzone.tolist(),
            "state_lower": self.state_lower.tolist(),
            "state_upper": self.state_upper.tolist(),
            "coefficients": self.coefficients.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        from eyetracker.calibration.model import calibration_model_from_dict

        base = data.get("base_model")
        if data.get("type") != "mouth-expression-compensated" or not isinstance(base, dict):
            raise ValueError("invalid mouth-expression compensated model")
        return cls(
            calibration_model_from_dict(base),
            np.asarray(data["neutral_state"], dtype=np.float64),
            np.asarray(data["state_scale"], dtype=np.float64),
            np.asarray(data["deadzone"], dtype=np.float64),
            np.asarray(data["state_lower"], dtype=np.float64),
            np.asarray(data["state_upper"], dtype=np.float64),
            np.asarray(data["coefficients"], dtype=np.float64),
        )
