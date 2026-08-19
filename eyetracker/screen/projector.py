from __future__ import annotations

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry, ScreenPoint
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor


class ScreenProjector:
    """Projects camera-space gaze rays onto one or more monitor planes."""

    def __init__(self, monitors: list[MonitorGeometry]) -> None:
        if not monitors:
            raise ValueError("at least one monitor geometry is required")
        self.monitors = tuple(monitors)

    def project(self, ray: GazeRay) -> ScreenPoint:
        # V1 has one active monitor. Keeping a list here preserves the intended
        # multi-monitor architecture without pretending selection is solved.
        return intersect_gaze_ray_with_monitor(ray, self.monitors[0])
