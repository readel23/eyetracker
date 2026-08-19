from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.geometry import eye_aspect_ratio, padded_bounding_box
from eyetracker.vision.models import EyeObservation, FaceObservation

# Each sequence follows: outer, upper1, upper2, inner, lower2, lower1.
LEFT_EYE_POINTS = np.asarray([33, 160, 158, 133, 153, 144])
RIGHT_EYE_POINTS = np.asarray([362, 385, 387, 263, 373, 380])


class EyeCropper:
    """Extracts roll-normalized crops while preserving original-frame boxes."""

    def __init__(self, output_size: tuple[int, int] = (224, 224)) -> None:
        self.output_size = output_size

    def crop_pair(
        self, image_bgr: NDArray[np.uint8], face: FaceObservation
    ) -> tuple[EyeObservation | None, EyeObservation | None]:
        return (
            self._crop(image_bgr, face, LEFT_EYE_POINTS),
            self._crop(image_bgr, face, RIGHT_EYE_POINTS),
        )

    def _crop(
        self,
        image_bgr: NDArray[np.uint8],
        face: FaceObservation,
        indices: NDArray[np.int64],
    ) -> EyeObservation | None:
        if face.landmarks_pixels.shape[0] <= int(indices.max()):
            return None
        height, width = image_bgr.shape[:2]
        points = face.landmarks_pixels[indices, :2]
        aspect_ratio = eye_aspect_ratio(points)
        x1, y1, x2, y2 = padded_bounding_box(points, (width, height), padding_ratio=0.75)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None

        # Correct in-plane head roll using the two eye corners. A full virtual
        # camera normalization is intentionally reserved for the gaze backend.
        outer, inner = points[0], points[3]
        angle = float(np.degrees(np.arctan2(inner[1] - outer[1], inner[0] - outer[0])))
        wx1, wy1, wx2, wy2 = padded_bounding_box(points, (width, height), padding_ratio=1.5)
        working_image = image_bgr[wy1:wy2, wx1:wx2]
        working_points = points - np.asarray([wx1, wy1], dtype=np.float64)
        working_height, working_width = working_image.shape[:2]
        center = tuple(np.mean(working_points, axis=0).astype(float))
        transform = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            working_image,
            transform,
            (working_width, working_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        homogeneous = np.column_stack([working_points, np.ones(working_points.shape[0])])
        rotated_points = homogeneous @ transform.T
        rx1, ry1, rx2, ry2 = padded_bounding_box(
            rotated_points, (working_width, working_height), padding_ratio=0.75
        )
        crop = rotated[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, self.output_size, interpolation=cv2.INTER_AREA)
        visible = float(
            np.mean(
                (points[:, 0] >= 0)
                & (points[:, 0] < width)
                & (points[:, 1] >= 0)
                & (points[:, 1] < height)
            )
        )
        confidence = float(np.clip(visible * min(1.0, aspect_ratio / 0.18), 0.0, 1.0))
        return EyeObservation(crop, (x1, y1, x2, y2), aspect_ratio, confidence)
