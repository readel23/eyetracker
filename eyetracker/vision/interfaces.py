from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.models import FaceObservation, HeadPose


class FaceLandmarker(ABC):
    @abstractmethod
    def detect(self, image_bgr: NDArray[np.uint8], timestamp_ms: int) -> FaceObservation | None:
        """Return one face or None when tracking is lost."""

    @abstractmethod
    def close(self) -> None:
        """Release native inference resources."""


class HeadPoseEstimator(ABC):
    @abstractmethod
    def estimate(
        self,
        face: FaceObservation,
        image_size: tuple[int, int],
    ) -> HeadPose:
        """Estimate pose for image size `(width, height)`."""
