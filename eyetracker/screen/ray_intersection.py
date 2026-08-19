from __future__ import annotations

import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import (
    MonitorGeometry,
    ScreenPoint,
    camera_direction_to_monitor,
    camera_point_to_monitor,
)
from eyetracker.vision.geometry import normalize_vector


def intersect_gaze_ray_with_monitor(
    ray: GazeRay,
    monitor: MonitorGeometry,
    *,
    parallel_epsilon: float = 1e-8,
) -> ScreenPoint:
    """Intersect a camera-space gaze ray with the monitor plane at screen z=0."""
    origin = np.asarray(ray.origin, dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        return ScreenPoint.invalid("invalid ray origin")
    try:
        direction = normalize_vector(np.asarray(ray.direction, dtype=np.float64))
    except ValueError:
        return ScreenPoint.invalid("invalid ray direction")

    origin_screen = camera_point_to_monitor(origin, monitor)
    direction_screen = normalize_vector(camera_direction_to_monitor(direction, monitor))
    denominator = float(direction_screen[2])
    if abs(denominator) <= parallel_epsilon:
        return ScreenPoint.invalid("ray is parallel to monitor")
    distance = -float(origin_screen[2]) / denominator
    if distance <= 0:
        return ScreenPoint.invalid("monitor is behind gaze direction")

    intersection = origin_screen + distance * direction_screen
    x_mm, y_mm = float(intersection[0]), float(intersection[1])
    raw_x, raw_y = monitor.millimeters_to_pixels(x_mm, y_mm)
    inside = monitor.contains_mm(x_mm, y_mm)
    return ScreenPoint(
        raw_x=raw_x,
        raw_y=raw_y,
        x_mm=x_mm,
        y_mm=y_mm,
        ray_distance_mm=distance,
        valid=inside,
        inside=inside,
        reason="" if inside else "intersection is outside monitor bounds",
    )
