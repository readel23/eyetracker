from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.models import HeadPose

# Canonical MediaPipe metric-face points in OpenCV camera axes. These are
# model geometry, not user/screen offsets. The symmetric 64 mm interocular
# distance is subsequently scaled by the jointly fitted monocular origin scale.
FACE_CENTER_MODEL_MM = np.asarray([0.0, -23.4808767, 33.3833200], dtype=np.float64)
LEFT_EYE_CENTER_MODEL_MM = np.asarray([-32.0, -37.5148300, 40.0994100], dtype=np.float64)
RIGHT_EYE_CENTER_MODEL_MM = np.asarray([32.0, -37.5148300, 40.0994100], dtype=np.float64)
EYE_CENTER_MODEL_MM = (LEFT_EYE_CENTER_MODEL_MM + RIGHT_EYE_CENTER_MODEL_MM) * 0.5

# Horizontal visible iris diameter. Population mean ~11.7 mm with a standard
# deviation around 0.4 mm (~3.5%) in adults, essentially independent of age,
# sex or ethnicity -- far tighter than interpupillary distance or overall face
# size (~10%+ population spread). This is a biometric constant (see
# docs/RESEARCH_LOG.md for the derivation), not a tuning parameter: it is the
# one metric reference every user's own face already provides, used to resolve
# the focal-length/object-scale ambiguity that a monocular multi-view face fit
# cannot otherwise separate, without requiring a printed calibration target.
IRIS_DIAMETER_MM = 11.7
_LEFT_IRIS = np.arange(468, 473)
_RIGHT_IRIS = np.arange(473, 478)


def iris_diameter_px(landmarks_pixels: NDArray[np.float64]) -> float | None:
    """Return the mean left/right visible iris diameter in pixels, or None.

    The iris is a circle in 3D, so it projects to an ellipse whose major axis
    equals the true diameter regardless of gaze direction; only the minor axis
    foreshortens. Taking the larger of the two cardinal chords per eye keeps
    the measurement stable across gaze direction without needing eye pose.
    """
    if landmarks_pixels.shape[0] <= int(_RIGHT_IRIS.max()):
        return None
    diameters = []
    for indices in (_LEFT_IRIS, _RIGHT_IRIS):
        points = landmarks_pixels[indices, :2]
        centre, perimeter = points[0], points[1:]
        if perimeter.shape[0] != 4:
            return None
        radii = np.linalg.norm(perimeter - centre, axis=1)
        if not np.all(np.isfinite(radii)) or float(np.min(radii)) <= 0.5:
            return None
        horizontal = float(np.linalg.norm(perimeter[0] - perimeter[2]))
        vertical = float(np.linalg.norm(perimeter[1] - perimeter[3]))
        diameters.append(max(horizontal, vertical))
    return 0.5 * (diameters[0] + diameters[1])


def pose_rotation_translation(
    pose: HeadPose,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    if pose.rotation_vector is None or pose.translation_vector is None:
        return None
    rotation_vector = np.asarray(pose.rotation_vector, dtype=np.float64).reshape(-1)
    translation = np.asarray(pose.translation_vector, dtype=np.float64).reshape(-1)
    if (
        rotation_vector.shape != (3,)
        or translation.shape != (3,)
        or not np.all(np.isfinite(rotation_vector))
        or not np.all(np.isfinite(translation))
    ):
        return None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    return np.asarray(rotation, dtype=np.float64), translation.copy()


def eye_origins_from_pose(
    pose: HeadPose,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    state = pose_rotation_translation(pose)
    if state is None:
        return None
    rotation, translation = state
    return (
        translation + rotation @ LEFT_EYE_CENTER_MODEL_MM,
        translation + rotation @ RIGHT_EYE_CENTER_MODEL_MM,
    )
