from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.geometry import normalize_vector


def gaze_angles_to_vector(pitch: float, yaw: float) -> NDArray[np.float64]:
    """Convert ETH-XGaze `(pitch, yaw)` radians to a camera-space direction."""
    vector = -np.asarray(
        [math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)],
        dtype=np.float64,
    )
    return normalize_vector(vector)


def gaze_vector_to_angles(vector: NDArray[np.float64]) -> tuple[float, float]:
    """Return `(pitch, yaw)` radians for a unit camera-space gaze vector."""
    x, y, z = normalize_vector(vector)
    pitch = math.asin(float(np.clip(-y, -1.0, 1.0)))
    yaw = math.atan2(float(-x), float(-z))
    return pitch, yaw


def camera_matrix(image_size: tuple[int, int]) -> NDArray[np.float64]:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    focal = float(max(width, height))
    return np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def normalized_camera_matrix(
    image_size: tuple[int, int], focal_length: float
) -> NDArray[np.float64]:
    width, height = image_size
    if width <= 0 or height <= 0 or focal_length <= 0:
        raise ValueError("normalized camera dimensions and focal length must be positive")
    return np.asarray(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compute_normalizing_rotation(
    center: NDArray[np.float64], head_rotation: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Build the head-aware camera normalization rotation from ETH-XGaze."""
    if head_rotation.shape != (3, 3):
        raise ValueError("head rotation must be 3x3")
    z_axis = normalize_vector(center.reshape(3))
    head_x_axis = normalize_vector(head_rotation[:, 0])
    cross = np.cross(z_axis, head_x_axis)
    # The usual ETH-XGaze frame uses the projected head-x axis.  At a profile
    # pose where it is almost parallel to the view ray that projection is ill
    # conditioned: normalising numerical noise makes the crop roll jump by
    # many degrees.  In that singular neighbourhood construct a deterministic
    # orthogonal frame from the world axis least aligned with the view ray.
    # This affects only a genuinely unobservable roll configuration.
    if float(np.linalg.norm(cross)) <= 1e-3:
        canonical_axes = np.eye(3, dtype=np.float64)
        helper = canonical_axes[int(np.argmin(np.abs(canonical_axes @ z_axis)))]
        cross = np.cross(z_axis, helper)
    y_axis = normalize_vector(cross)
    x_axis = normalize_vector(np.cross(y_axis, z_axis))
    return np.vstack([x_axis, y_axis, z_axis])


def perspective_normalization_matrix(
    source_camera: NDArray[np.float64],
    target_camera: NDArray[np.float64],
    normalizing_rotation: NDArray[np.float64],
    source_distance: float,
    target_distance: float,
) -> NDArray[np.float64]:
    if source_distance <= 0 or target_distance <= 0:
        raise ValueError("normalization distances must be positive")
    scale = np.diag([1.0, 1.0, target_distance / source_distance])
    return target_camera @ (scale @ normalizing_rotation) @ np.linalg.inv(source_camera)


def denormalize_gaze_vector(
    normalized_vector: NDArray[np.float64], normalizing_rotation: NDArray[np.float64]
) -> NDArray[np.float64]:
    if normalizing_rotation.shape != (3, 3):
        raise ValueError("normalizing rotation must be 3x3")
    return normalize_vector(normalized_vector @ normalizing_rotation)
