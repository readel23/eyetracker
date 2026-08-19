from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.models import EyeObservation, FaceObservation, HeadPose

from .models import GazePrediction


class GazeEstimator(ABC):
    @abstractmethod
    def predict(
        self,
        image_bgr: NDArray[np.uint8],
        face: FaceObservation,
        left_eye: EyeObservation | None,
        right_eye: EyeObservation | None,
        head_pose: HeadPose,
    ) -> GazePrediction:
        """Predict gaze in camera coordinates from appearance and head pose."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""
