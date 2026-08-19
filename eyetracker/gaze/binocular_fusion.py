from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.vision.geometry import normalize_vector


@dataclass(frozen=True, slots=True)
class EyeGazeEstimate:
    ray: GazeRay
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("eye gaze confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class BinocularGaze:
    ray: GazeRay
    confidence: float
    left_weight: float
    right_weight: float


def fuse_binocular_gaze(
    left: EyeGazeEstimate | None, right: EyeGazeEstimate | None
) -> BinocularGaze:
    estimates = [estimate for estimate in (left, right) if estimate is not None]
    total_confidence = sum(estimate.confidence for estimate in estimates)
    if not estimates or total_confidence <= 1e-9:
        raise ValueError("binocular fusion requires at least one confident eye")
    left_weight = (left.confidence / total_confidence) if left is not None else 0.0
    right_weight = (right.confidence / total_confidence) if right is not None else 0.0
    origin = np.zeros(3, dtype=np.float64)
    direction = np.zeros(3, dtype=np.float64)
    for estimate, weight in ((left, left_weight), (right, right_weight)):
        if estimate is not None and weight > 0:
            origin += np.asarray(estimate.ray.origin, dtype=np.float64) * weight
            direction += normalize_vector(estimate.ray.direction) * weight
    # Weighted mean is conservative: a single low-quality eye cannot inflate confidence.
    confidence = sum(
        estimate.confidence * weight
        for estimate, weight in ((left, left_weight), (right, right_weight))
        if estimate is not None
    )
    return BinocularGaze(
        ray=GazeRay(origin=origin, direction=normalize_vector(direction)),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        left_weight=left_weight,
        right_weight=right_weight,
    )
