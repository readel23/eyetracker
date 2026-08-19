from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.pose_benchmark import PoseCalibrationFrame
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees


@dataclass(frozen=True, slots=True)
class CameraOrientationEstimate:
    rotation_deg: NDArray[np.float64]
    sample_count: int
    median_dispersion_deg: float


def _alignment_rotation(
    source: NDArray[np.float64], destination: NDArray[np.float64]
) -> NDArray[np.float64]:
    source = source / np.linalg.norm(source)
    destination = destination / np.linalg.norm(destination)
    cosine = float(np.clip(source @ destination, -1.0, 1.0))
    axis = np.cross(source, destination)
    sine = float(np.linalg.norm(axis))
    if sine < 1e-9:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)
        raise ValueError("camera eye-origin alignment is ambiguous")
    rotation, _ = cv2.Rodrigues(axis / sine * math.atan2(sine, cosine))
    return np.asarray(rotation, dtype=np.float64)


def estimate_camera_aim_from_eye_origins(
    frames: Sequence[PoseCalibrationFrame],
    monitor: MonitorGeometry,
    *,
    neutral_eye_y_mm: float = 0.0,
) -> CameraOrientationEstimate:
    """Align a calibrated camera's optical coordinates to the screen.

    During the center cards the user's binocular origin is assumed to be near
    the horizontal/vertical center of the visible monitor. Unlike neutral head
    angles, the metric eye-origin vector and the measured physical lens anchor
    constrain camera yaw/pitch without confusing them with facial rotation.
    """
    origins = []
    center_x = monitor.pixel_width / 2.0
    center_y = monitor.pixel_height / 2.0
    for frame in frames:
        if frame.step_key != "center":
            continue
        sample = frame.sample
        if (
            abs(sample.target_x - center_x) > monitor.pixel_width * 0.04
            or abs(sample.target_y - center_y) > monitor.pixel_height * 0.04
        ):
            continue
        origin = np.asarray(sample.gaze_origin, dtype=np.float64)
        distance = float(np.linalg.norm(origin))
        if origin.shape == (3,) and np.all(np.isfinite(origin)) and 200.0 <= distance <= 2000.0:
            origins.append(origin)
    if len(origins) < 8:
        raise ValueError("camera aim needs at least eight neutral eye origins")
    values = np.asarray(origins, dtype=np.float64)
    distances = np.linalg.norm(values, axis=1) * monitor.camera_origin_scale
    source = np.median(values / np.linalg.norm(values, axis=1)[:, None], axis=0)
    source /= np.linalg.norm(source)
    distance = float(np.median(distances))
    delta_x = -float(monitor.camera_offset_mm[0])
    delta_y = float(neutral_eye_y_mm - monitor.camera_offset_mm[1])
    transverse_squared = delta_x**2 + delta_y**2
    if transverse_squared >= (distance * 0.85) ** 2:
        raise ValueError("physical camera anchor is incompatible with the measured eye distance")
    destination = np.asarray(
        [delta_x, delta_y, math.sqrt(distance**2 - transverse_squared)],
        dtype=np.float64,
    )
    rotation = _alignment_rotation(source, destination)
    deviations = np.degrees(
        np.arccos(
            np.clip(
                (values / np.linalg.norm(values, axis=1)[:, None]) @ source,
                -1.0,
                1.0,
            )
        )
    )
    dispersion = float(np.median(deviations))
    if dispersion > 4.0:
        raise ValueError("neutral eye origin was not stable enough to align the camera")
    rotation_deg = np.asarray(rotation_matrix_to_euler_degrees(rotation), dtype=np.float64)
    if np.any(np.abs(rotation_deg) > np.asarray([40.0, 40.0, 15.0])):
        raise ValueError("camera aim estimate is outside the safe installation range")
    return CameraOrientationEstimate(rotation_deg, len(values), dispersion)


def _nearest_rotation(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    left, _, right = np.linalg.svd(matrix)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return rotation


def _angular_distance_degrees(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    relative = left.T @ right
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def estimate_camera_orientation(
    frames: Sequence[PoseCalibrationFrame],
) -> CameraOrientationEstimate:
    """Measure repeatable neutral face alignment for diagnostics.

    This is not an identifiable camera-to-monitor rotation: physical camera
    tilt and the user's comfortable neutral head angle are confounded.

    The inverse neutral rotation is returned only as a repeatable alignment
    diagnostic. It must not overwrite the physical camera rotation.
    """
    matrices: list[NDArray[np.float64]] = []
    weights: list[float] = []
    for frame in frames:
        if frame.step_key != "center":
            continue
        sample = frame.sample
        angles = np.asarray(
            [sample.head_yaw, sample.head_pitch, sample.head_roll], dtype=np.float64
        )
        if not np.all(np.isfinite(angles)) or np.max(np.abs(angles)) > 45.0:
            continue
        matrices.append(euler_degrees_to_matrix(angles))
        weights.append(max(float(sample.weight), 0.01))
    if len(matrices) < 5:
        raise ValueError("camera orientation needs at least five neutral head frames")

    rotations = np.asarray(matrices, dtype=np.float64)
    sample_weights = np.asarray(weights, dtype=np.float64)
    head_rotation = _nearest_rotation(
        np.einsum("n,nij->ij", sample_weights, rotations) / np.sum(sample_weights)
    )
    deviations = np.asarray(
        [_angular_distance_degrees(head_rotation, rotation) for rotation in rotations],
        dtype=np.float64,
    )
    median = float(np.median(deviations))
    mad = float(np.median(np.abs(deviations - median))) * 1.4826
    limit = max(2.5, median + 3.5 * max(mad, 0.25))
    inliers = deviations <= limit
    if int(np.count_nonzero(inliers)) >= 5 and not np.all(inliers):
        rotations = rotations[inliers]
        sample_weights = sample_weights[inliers]
        head_rotation = _nearest_rotation(
            np.einsum("n,nij->ij", sample_weights, rotations) / np.sum(sample_weights)
        )
        deviations = np.asarray(
            [_angular_distance_degrees(head_rotation, rotation) for rotation in rotations],
            dtype=np.float64,
        )

    dispersion = float(np.median(deviations))
    if dispersion > 4.5:
        raise ValueError("neutral head alignment was not stable enough to report")
    # This inverse is useful for comparing sessions, but remains confounded
    # with the user's neutral head orientation.
    camera_to_monitor = head_rotation.T
    rotation_deg = np.asarray(rotation_matrix_to_euler_degrees(camera_to_monitor), dtype=np.float64)
    limits = np.asarray([35.0, 35.0, 25.0], dtype=np.float64)
    if np.any(np.abs(rotation_deg) > limits):
        raise ValueError("neutral head alignment is outside the diagnostic range")
    return CameraOrientationEstimate(rotation_deg, len(rotations), dispersion)
