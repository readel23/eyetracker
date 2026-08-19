from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class OnlineResidualLayer:
    max_anchors: int = 64
    max_correction_px: float = 60.0
    centers: list[NDArray[np.float64]] = field(default_factory=list)
    residuals: list[NDArray[np.float64]] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)

    def correction(self, standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.centers:
            return np.zeros((standardized.shape[0], 2), dtype=np.float64)
        centers = np.vstack(self.centers)
        residuals = np.vstack(self.residuals)
        anchor_weights = np.asarray(self.weights, dtype=np.float64)
        distances = np.mean((standardized[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        influences = np.exp(-0.5 * distances) * anchor_weights[None, :]
        numerator = influences @ residuals
        denominator = 1.0 + influences.sum(axis=1, keepdims=True)
        correction = numerator / denominator
        magnitudes = np.linalg.norm(correction, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.max_correction_px / np.maximum(magnitudes, 1e-9))
        return correction * scale

    def add(
        self,
        standardized_feature: NDArray[np.float64],
        residual: NDArray[np.float64],
        weight: float,
    ) -> None:
        if not 0.0 < weight <= 1.0:
            raise ValueError("online residual weight must be in (0, 1]")
        center = np.asarray(standardized_feature, dtype=np.float64).reshape(-1)
        correction = np.asarray(residual, dtype=np.float64).reshape(-1)
        if (
            correction.shape != (2,)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(correction))
        ):
            raise ValueError("online residual anchor must be finite")
        self.centers.append(center.copy())
        self.residuals.append(correction.copy())
        self.weights.append(float(weight))
        while len(self.centers) > self.max_anchors:
            self.centers.pop(0)
            self.residuals.pop(0)
            self.weights.pop(0)

    def to_dict(self) -> dict[str, object]:
        return {
            "max_anchors": self.max_anchors,
            "max_correction_px": self.max_correction_px,
            "centers": [center.tolist() for center in self.centers],
            "residuals": [residual.tolist() for residual in self.residuals],
            # Return a real snapshot. Exposing the live list made a serialized
            # rollback payload mutate when the next passive click was added,
            # leaving centers/residuals/weights with different lengths.
            "weights": list(self.weights),
        }

    @classmethod
    def from_dict(cls, data: object) -> OnlineResidualLayer:
        if not isinstance(data, dict):
            return cls()
        layer = cls(
            max_anchors=int(data.get("max_anchors", 64)),
            max_correction_px=float(data.get("max_correction_px", 60.0)),
        )
        centers = data.get("centers", [])
        residuals = data.get("residuals", [])
        weights = data.get("weights", [])
        if (
            not isinstance(centers, list)
            or not isinstance(residuals, list)
            or not isinstance(weights, list)
        ):
            raise TypeError("invalid online residual layer")
        if not (len(centers) == len(residuals) == len(weights)):
            raise ValueError("online residual arrays have different lengths")
        for center, residual, weight in zip(centers, residuals, weights, strict=True):
            layer.add(
                np.asarray(center, dtype=np.float64),
                np.asarray(residual, dtype=np.float64),
                float(weight),
            )
        return layer
