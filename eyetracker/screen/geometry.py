from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from eyetracker.compat import StrEnum
from eyetracker.config import ScreenConfig


class CameraPlacement(StrEnum):
    TOP_CENTER = "top-center"
    BOTTOM_CENTER = "bottom-center"
    CUSTOM = "custom"


@dataclass(frozen=True, slots=True)
class MonitorGeometry:
    pixel_width: int
    pixel_height: int
    physical_width_mm: float
    physical_height_mm: float
    camera_offset_mm: NDArray[np.float64]
    name: str = "Primary monitor"
    monitor_rotation_deg: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    camera_rotation_deg: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    camera_origin_scale: float = 1.0
    gaze_bias_rotation: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )
    camera_geometry_source: str = "fallback-config"
    camera_geometry_confidence: float = 0.0
    camera_geometry_residual_mm: float = math.nan
    camera_geometry_observations: int = 0

    def __post_init__(self) -> None:
        if self.pixel_width <= 0 or self.pixel_height <= 0:
            raise ValueError("monitor pixel dimensions must be positive")
        if self.physical_width_mm <= 0 or self.physical_height_mm <= 0:
            raise ValueError("monitor physical dimensions must be positive")
        offset = np.asarray(self.camera_offset_mm, dtype=np.float64)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValueError("camera offset must be a finite 3D vector")
        monitor_rotation = np.asarray(self.monitor_rotation_deg, dtype=np.float64)
        camera_rotation = np.asarray(self.camera_rotation_deg, dtype=np.float64)
        gaze_bias = np.asarray(self.gaze_bias_rotation, dtype=np.float64)
        if monitor_rotation.shape != (3,) or not np.all(np.isfinite(monitor_rotation)):
            raise ValueError("monitor rotation must be a finite yaw/pitch/roll vector")
        if camera_rotation.shape != (3,) or not np.all(np.isfinite(camera_rotation)):
            raise ValueError("camera rotation must be a finite yaw/pitch/roll vector")
        if not math.isfinite(self.camera_origin_scale) or self.camera_origin_scale <= 0.0:
            raise ValueError("camera origin scale must be positive and finite")
        if gaze_bias.shape != (3, 3) or not np.all(np.isfinite(gaze_bias)):
            raise ValueError("gaze bias rotation must be a finite 3x3 matrix")
        if not np.allclose(gaze_bias.T @ gaze_bias, np.eye(3), atol=1e-4):
            raise ValueError("gaze bias rotation must be orthonormal")
        if not 0.0 <= self.camera_geometry_confidence <= 1.0:
            raise ValueError("camera geometry confidence must be in [0, 1]")
        if self.camera_geometry_observations < 0:
            raise ValueError("camera geometry observation count cannot be negative")
        object.__setattr__(self, "camera_offset_mm", offset)
        object.__setattr__(self, "monitor_rotation_deg", monitor_rotation)
        object.__setattr__(self, "camera_rotation_deg", camera_rotation)
        object.__setattr__(self, "camera_origin_scale", float(self.camera_origin_scale))
        object.__setattr__(self, "gaze_bias_rotation", gaze_bias)

    @classmethod
    def from_config(cls, config: ScreenConfig) -> MonitorGeometry:
        placement = CameraPlacement(config.camera_placement)
        if placement is CameraPlacement.TOP_CENTER:
            camera_offset = np.asarray(
                [
                    0.0,
                    -(config.physical_height_mm / 2.0 + config.camera_gap_mm),
                    config.camera_offset_z_mm,
                ],
                dtype=np.float64,
            )
        elif placement is CameraPlacement.BOTTOM_CENTER:
            camera_offset = np.asarray(
                [
                    0.0,
                    config.physical_height_mm / 2.0 + config.camera_gap_mm,
                    config.camera_offset_z_mm,
                ],
                dtype=np.float64,
            )
        else:
            camera_offset = np.asarray(
                [
                    config.camera_offset_x_mm,
                    config.camera_offset_y_mm,
                    config.camera_offset_z_mm,
                ],
                dtype=np.float64,
            )
        return cls(
            pixel_width=config.pixel_width,
            pixel_height=config.pixel_height,
            physical_width_mm=config.physical_width_mm,
            physical_height_mm=config.physical_height_mm,
            camera_offset_mm=camera_offset,
            monitor_rotation_deg=np.asarray(
                [
                    config.monitor_yaw_deg,
                    config.monitor_pitch_deg,
                    config.monitor_roll_deg,
                ],
                dtype=np.float64,
            ),
            camera_rotation_deg=np.asarray(
                [
                    config.camera_yaw_deg,
                    config.camera_pitch_deg,
                    config.camera_roll_deg,
                ],
                dtype=np.float64,
            ),
        )

    @property
    def mm_per_pixel_x(self) -> float:
        return self.physical_width_mm / self.pixel_width

    @property
    def mm_per_pixel_y(self) -> float:
        return self.physical_height_mm / self.pixel_height

    def millimeters_to_pixels(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        x = (x_mm / self.physical_width_mm + 0.5) * self.pixel_width
        y = (y_mm / self.physical_height_mm + 0.5) * self.pixel_height
        return x, y

    def pixels_to_millimeters(self, x: float, y: float) -> tuple[float, float]:
        x_mm = (x / self.pixel_width - 0.5) * self.physical_width_mm
        y_mm = (y / self.pixel_height - 0.5) * self.physical_height_mm
        return x_mm, y_mm

    def contains_mm(self, x_mm: float, y_mm: float, tolerance_mm: float = 0.0) -> bool:
        return (
            -self.physical_width_mm / 2.0 - tolerance_mm
            <= x_mm
            <= self.physical_width_mm / 2.0 + tolerance_mm
            and -self.physical_height_mm / 2.0 - tolerance_mm
            <= y_mm
            <= self.physical_height_mm / 2.0 + tolerance_mm
        )


def euler_degrees_to_matrix(rotation_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a right-handed yaw(Y), pitch(X), roll(Z) rotation matrix.

    Screen/camera coordinates use X right, Y down and Z toward the user. A
    positive camera pitch therefore aims its optical axis upward.
    """
    yaw, pitch, roll = np.radians(np.asarray(rotation_deg, dtype=np.float64))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rotate_yaw = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rotate_pitch = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    rotate_roll = np.asarray([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return rotate_roll @ rotate_yaw @ rotate_pitch


def head_rotation_camera_to_monitor(
    rotation_camera: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    """Re-express a camera-frame head rotation in the monitor's own frame.

    solvePnP reports head orientation relative to the *lens*, so a camera
    mounted below or above the panel and aimed at the face makes an upright,
    screen-facing user read as a large constant pitch (a measured mount 168 mm
    below screen centre produced -14.8 deg). That value is correct for every
    internal consumer -- gaze normalization, features and the pose correction
    all live in camera coordinates -- but it is not what a person reading a
    head-angle readout means by "level". This conversion exists for display
    and reporting only.
    """
    rotation = np.asarray(rotation_camera, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError("head rotation must be a 3x3 matrix")
    return euler_degrees_to_matrix(monitor.camera_rotation_deg) @ rotation


def camera_point_to_monitor(
    point_camera: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    point = np.asarray(point_camera, dtype=np.float64)
    if point.shape != (3,):
        raise ValueError("camera point must contain three coordinates")
    return monitor.camera_offset_mm + euler_degrees_to_matrix(monitor.camera_rotation_deg) @ (
        point * monitor.camera_origin_scale
    )


def camera_direction_to_monitor(
    direction_camera: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    direction = np.asarray(direction_camera, dtype=np.float64)
    if direction.shape != (3,):
        raise ValueError("camera direction must contain three coordinates")
    return (
        euler_degrees_to_matrix(monitor.camera_rotation_deg)
        @ monitor.gaze_bias_rotation
        @ direction
    )


def monitor_point_to_world(
    point_monitor: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    point = np.asarray(point_monitor, dtype=np.float64)
    if point.shape != (3,):
        raise ValueError("monitor point must contain three coordinates")
    return euler_degrees_to_matrix(monitor.monitor_rotation_deg) @ point


def camera_point_to_world(
    point_camera: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    return monitor_point_to_world(camera_point_to_monitor(point_camera, monitor), monitor)


def camera_direction_to_world(
    direction_camera: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    return euler_degrees_to_matrix(monitor.monitor_rotation_deg) @ camera_direction_to_monitor(
        direction_camera, monitor
    )


@dataclass(frozen=True, slots=True)
class ScreenPoint:
    raw_x: float
    raw_y: float
    x_mm: float
    y_mm: float
    ray_distance_mm: float
    valid: bool
    inside: bool
    reason: str = ""
    calibrated_x: float | None = None
    calibrated_y: float | None = None
    filtered_x: float | None = None
    filtered_y: float | None = None
    display_x: float | None = None
    display_y: float | None = None

    @property
    def screen_x(self) -> float:
        if self.display_x is not None:
            return self.display_x
        return self.filtered_x if self.filtered_x is not None else self.corrected_x

    @property
    def screen_y(self) -> float:
        if self.display_y is not None:
            return self.display_y
        return self.filtered_y if self.filtered_y is not None else self.corrected_y

    @property
    def corrected_x(self) -> float:
        return self.calibrated_x if self.calibrated_x is not None else self.raw_x

    @property
    def corrected_y(self) -> float:
        return self.calibrated_y if self.calibrated_y is not None else self.raw_y

    @property
    def calibrated(self) -> bool:
        return self.calibrated_x is not None and self.calibrated_y is not None

    def with_calibration(self, x: float, y: float, monitor: MonitorGeometry) -> ScreenPoint:
        finite = math.isfinite(x) and math.isfinite(y)
        inside = finite and 0.0 <= x <= monitor.pixel_width and 0.0 <= y <= monitor.pixel_height
        return replace(
            self,
            # Keep the unbounded calibrated value for honest metrics, but a
            # finite prediction remains displayable at the nearest boundary.
            valid=finite,
            inside=inside,
            reason="" if inside else "calibrated point is outside monitor bounds",
            calibrated_x=float(x),
            calibrated_y=float(y),
            display_x=float(np.clip(x, 0.0, monitor.pixel_width)) if finite else None,
            display_y=float(np.clip(y, 0.0, monitor.pixel_height)) if finite else None,
        )

    def with_filter(
        self, x: float, y: float, monitor: MonitorGeometry | None = None
    ) -> ScreenPoint:
        display_x = self.display_x
        display_y = self.display_y
        if monitor is not None and math.isfinite(x) and math.isfinite(y):
            display_x = float(np.clip(x, 0.0, monitor.pixel_width))
            display_y = float(np.clip(y, 0.0, monitor.pixel_height))
        return replace(
            self,
            filtered_x=float(x),
            filtered_y=float(y),
            display_x=display_x,
            display_y=display_y,
        )

    @classmethod
    def invalid(cls, reason: str) -> ScreenPoint:
        return cls(
            raw_x=math.nan,
            raw_y=math.nan,
            x_mm=math.nan,
            y_mm=math.nan,
            ray_distance_mm=math.nan,
            valid=False,
            inside=False,
            reason=reason,
        )
