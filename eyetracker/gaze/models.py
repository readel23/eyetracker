from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class GazeRay:
    """A gaze ray in the OpenCV camera coordinate system, measured in mm."""

    origin: NDArray[np.float64]
    direction: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GazePrediction:
    yaw: float
    pitch: float
    vector_3d: NDArray[np.float64]
    confidence: float
    ray: GazeRay
    inference_ms: float
    backend: str
    normalized_face_bgr: NDArray[np.uint8] | None = None
    # Penultimate ETH-XGaze representation. It retains person-specific eye
    # appearance that is lost when the network is reduced to only yaw/pitch.
    # Calibration may use it, but live rendering and recording never need to
    # keep the normalized face image itself.
    appearance_embedding: NDArray[np.float64] | None = None
    # Preserve the neural camera-space ray before optional pose-consistency
    # stabilization so diagnostics can localize upstream model leakage.
    raw_ray: GazeRay | None = None
    raw_vector_3d: NDArray[np.float64] | None = None
    # The full-face ETH-XGaze backend has no independent per-eye output.
    # A separately validated binocular calibrator may populate these fields;
    # leaving them as None is intentionally different from copying the fused
    # direction into both eyes.
    left_eye_ray: GazeRay | None = None
    right_eye_ray: GazeRay | None = None
    left_eye_gaze_confidence: float = 0.0
    right_eye_gaze_confidence: float = 0.0
    per_eye_source: str = ""
    left_eye_input_confidence: float = 0.0
    right_eye_input_confidence: float = 0.0
