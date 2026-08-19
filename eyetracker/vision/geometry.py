from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must not exceed high")
    return min(high, max(low, value))


def normalized_to_pixels(
    landmarks: NDArray[np.float64], width: int, height: int
) -> NDArray[np.float64]:
    if landmarks.ndim != 2 or landmarks.shape[1] < 2:
        raise ValueError("landmarks must have shape (N, 2+)")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    result = landmarks.copy().astype(np.float64)
    result[:, 0] *= width
    result[:, 1] *= height
    return result


def padded_bounding_box(
    points: NDArray[np.float64],
    image_size: tuple[int, int],
    padding_ratio: float = 0.35,
) -> tuple[int, int, int, int]:
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        raise ValueError("points must have shape (N, 2+) and not be empty")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if padding_ratio < 0:
        raise ValueError("padding_ratio must be non-negative")

    minimum = points[:, :2].min(axis=0)
    maximum = points[:, :2].max(axis=0)
    span = np.maximum(maximum - minimum, 1.0)
    padding = span * padding_ratio
    x1 = math.floor(clamp(minimum[0] - padding[0], 0, width - 1))
    y1 = math.floor(clamp(minimum[1] - padding[1], 0, height - 1))
    x2 = math.ceil(clamp(maximum[0] + padding[0], x1 + 1, width))
    y2 = math.ceil(clamp(maximum[1] + padding[1], y1 + 1, height))
    return x1, y1, x2, y2


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]))


def eye_aspect_ratio(points: NDArray[np.float64]) -> float:
    """Compute EAR for [outer, upper1, upper2, inner, lower2, lower1]."""
    if points.shape[0] != 6 or points.shape[1] < 2:
        raise ValueError("eye points must have shape (6, 2+)")
    horizontal = euclidean_distance(points[0], points[3])
    if horizontal <= 1e-9:
        return 0.0
    vertical_a = euclidean_distance(points[1], points[5])
    vertical_b = euclidean_distance(points[2], points[4])
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def normalize_vector(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= 1e-12:
        raise ValueError("cannot normalize a zero-length vector")
    return vector.astype(np.float64) / magnitude


def rotation_matrix_to_euler_degrees(matrix: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return `(yaw, pitch, roll)` from a right-handed 3×3 rotation matrix."""
    if matrix.shape != (3, 3):
        raise ValueError("rotation matrix must be 3x3")
    sy = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))
        yaw = math.atan2(float(-matrix[2, 0]), sy)
        roll = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
    else:
        pitch = math.atan2(float(-matrix[1, 2]), float(matrix[1, 1]))
        yaw = math.atan2(float(-matrix[2, 0]), sy)
        roll = 0.0
    return tuple(math.degrees(value) for value in (yaw, pitch, roll))
