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
