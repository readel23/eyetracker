from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def blur_variance(image_bgr: NDArray[np.uint8]) -> float:
    if image_bgr.size == 0:
        return 0.0
    height, width = image_bgr.shape[:2]
    if width > 320:
        scale = 320 / width
        image_bgr = cv2.resize(
            image_bgr,
            (320, max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blur_confidence(image_bgr: NDArray[np.uint8], reference_variance: float) -> float:
    if reference_variance <= 0:
        raise ValueError("reference_variance must be positive")
    return float(np.clip(blur_variance(image_bgr) / reference_variance, 0.0, 1.0))


def face_image_quality_confidence(
    image_bgr: NDArray[np.uint8],
    landmarks_pixels: NDArray[np.float64],
    reference_variance: float,
) -> float:
    """Score sharpness/exposure where the gaze model actually sees the face.

    Whole-frame sharpness is misleading when a crisp background surrounds an
    out-of-focus face. The loose landmark box also avoids measuring only the
    high-contrast eye contours.
    """
    if landmarks_pixels.ndim != 2 or landmarks_pixels.shape[1] < 2:
        return 0.0
    points = landmarks_pixels[:, :2]
    finite = points[np.all(np.isfinite(points), axis=1)]
    if finite.size == 0:
        return 0.0
    height, width = image_bgr.shape[:2]
    lower = np.floor(np.min(finite, axis=0)).astype(int)
    upper = np.ceil(np.max(finite, axis=0)).astype(int)
    padding = max(4, round(max(upper[0] - lower[0], upper[1] - lower[1]) * 0.10))
    x1 = max(0, int(lower[0]) - padding)
    y1 = max(0, int(lower[1]) - padding)
    x2 = min(width, int(upper[0]) + padding + 1)
    y2 = min(height, int(upper[1]) + padding + 1)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    face_region = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    contrast = float(np.std(gray))
    # Full trust throughout normal indoor exposure, with a soft falloff only
    # near clipped black/white and near-zero contrast.
    exposure = min((mean - 15.0) / 35.0, (240.0 - mean) / 30.0)
    exposure_confidence = float(np.clip(exposure, 0.0, 1.0))
    contrast_confidence = float(np.clip(contrast / 18.0, 0.0, 1.0))
    return float(
        np.clip(
            blur_confidence(face_region, reference_variance)
            * exposure_confidence
            * contrast_confidence,
            0.0,
            1.0,
        )
    )


def pose_confidence(yaw: float, pitch: float, roll: float) -> float:
    """Softly reduce trust outside the pose range represented by the gaze model."""
    normalized = max(abs(yaw) / 55.0, abs(pitch) / 40.0, abs(roll) / 40.0)
    return float(np.clip(1.15 - normalized, 0.1, 1.0))
