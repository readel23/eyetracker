from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.interfaces import CalibrationModel


class ScreenBiasCalibrationModel(CalibrationModel):
    """Constant held-out recentering for session-wide systematic bias."""

    def __init__(self, base_model: CalibrationModel, offset_px: NDArray[np.float64]) -> None:
        self.base_model = base_model
        self.offset_px = np.asarray(offset_px, dtype=np.float64)
        self.comparison_results = list(getattr(base_model, "comparison_results", []))
        if self.offset_px.shape != (2,) or not np.all(np.isfinite(self.offset_px)):
            raise ValueError("screen bias must be a finite 2D offset")
        # Large late-session offsets are allowed only because the calibration
        # dialog always verifies them on a fresh confirmation pass before the
        # profile is committed. The previous 180 px ceiling rejected the real
        # 192 px uniform vertical drift from an otherwise coherent session.
        if np.linalg.norm(self.offset_px) > 450.0:
            raise ValueError("screen bias is too large to apply safely")

    @property
    def is_fitted(self) -> bool:
        return self.base_model.is_fitted

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        raise RuntimeError("fit the spatial model before held-out bias correction")

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self.base_model.predict(features), dtype=np.float64) + self.offset_px

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        self.base_model.adapt(features, np.asarray(target) - self.offset_px, weight)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "screen-bias-corrected",
            "base_model": self.base_model.to_dict(),
            "offset_px": self.offset_px.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        from eyetracker.calibration.model import calibration_model_from_dict

        base = data.get("base_model")
        if data.get("type") != "screen-bias-corrected" or not isinstance(base, dict):
            raise ValueError("invalid screen-bias model")
        return cls(
            calibration_model_from_dict(base),
            np.asarray(data["offset_px"], dtype=np.float64),
        )
