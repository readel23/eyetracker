from __future__ import annotations

import math

import numpy as np
import pytest

from eyetracker.config import ScreenConfig
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_point_to_monitor,
    euler_degrees_to_matrix,
    monitor_point_to_world,
)
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor


def _monitor(**changes: object) -> MonitorGeometry:
    values = {
        "pixel_width": 1920,
        "pixel_height": 1080,
        "physical_width_mm": 531.0,
        "physical_height_mm": 299.0,
        "camera_placement": "top-center",
        "camera_gap_mm": 12.0,
    }
    values.update(changes)
    return MonitorGeometry.from_config(ScreenConfig(**values))


def _ray_to_screen_mm(monitor: MonitorGeometry, target_x: float, target_y: float) -> GazeRay:
    origin_camera = np.asarray([0.0, 0.0, 600.0])
    origin_screen = monitor.camera_offset_mm + origin_camera
    target = np.asarray([target_x, target_y, 0.0])
    direction = target - origin_screen
    direction /= np.linalg.norm(direction)
    return GazeRay(origin_camera, direction)


def test_top_center_camera_projects_screen_center() -> None:
    monitor = _monitor()
    point = intersect_gaze_ray_with_monitor(_ray_to_screen_mm(monitor, 0.0, 0.0), monitor)
    assert point.valid
    assert point.raw_x == pytest.approx(960.0)
    assert point.raw_y == pytest.approx(540.0)
    assert point.x_mm == pytest.approx(0.0)
    assert point.y_mm == pytest.approx(0.0)


def test_monitor_corner_maps_to_pixel_corner() -> None:
    monitor = _monitor()
    point = intersect_gaze_ray_with_monitor(
        _ray_to_screen_mm(
            monitor, monitor.physical_width_mm / 2.0, monitor.physical_height_mm / 2.0
        ),
        monitor,
    )
    assert point.valid
    assert point.raw_x == pytest.approx(1920.0)
    assert point.raw_y == pytest.approx(1080.0)


def test_outside_intersection_retains_raw_coordinates_but_is_invalid() -> None:
    monitor = _monitor()
    point = intersect_gaze_ray_with_monitor(_ray_to_screen_mm(monitor, 400.0, 0.0), monitor)
    assert not point.valid
    assert not point.inside
    assert point.raw_x > monitor.pixel_width
    assert point.reason == "intersection is outside monitor bounds"


def test_parallel_and_away_rays_are_rejected() -> None:
    monitor = _monitor()
    parallel = intersect_gaze_ray_with_monitor(
        GazeRay(np.asarray([0.0, 0.0, 600.0]), np.asarray([1.0, 0.0, 0.0])), monitor
    )
    away = intersect_gaze_ray_with_monitor(
        GazeRay(np.asarray([0.0, 0.0, 600.0]), np.asarray([0.0, 0.0, 1.0])), monitor
    )
    assert not parallel.valid and math.isnan(parallel.raw_x)
    assert parallel.reason == "ray is parallel to monitor"
    assert not away.valid and math.isnan(away.raw_y)
    assert away.reason == "monitor is behind gaze direction"


def test_pixel_millimeter_conversion_round_trip() -> None:
    monitor = _monitor()
    x_mm, y_mm = monitor.pixels_to_millimeters(1234.5, 678.25)
    x, y = monitor.millimeters_to_pixels(x_mm, y_mm)
    assert x == pytest.approx(1234.5)
    assert y == pytest.approx(678.25)


def test_custom_camera_offsets_are_preserved() -> None:
    monitor = _monitor(
        camera_placement="custom",
        camera_offset_x_mm=42.0,
        camera_offset_y_mm=-33.0,
        camera_offset_z_mm=15.0,
    )
    np.testing.assert_allclose(monitor.camera_offset_mm, [42.0, -33.0, 15.0])


def test_default_preset_places_camera_below_current_screen() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())

    assert monitor.camera_offset_mm[0] == pytest.approx(0.0)
    assert monitor.camera_offset_mm[1] > monitor.physical_height_mm / 2.0
    assert monitor.camera_offset_mm[2] == pytest.approx(0.0)


def test_rotated_camera_ray_intersects_known_monitor_point() -> None:
    monitor = _monitor(camera_yaw_deg=8.0, camera_pitch_deg=14.0, camera_roll_deg=-3.0)
    origin_camera = np.asarray([12.0, -18.0, 610.0])
    target_monitor = np.asarray([120.0, -65.0, 0.0])
    origin_monitor = camera_point_to_monitor(origin_camera, monitor)
    direction_monitor = target_monitor - origin_monitor
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    direction_camera = camera_rotation.T @ direction_monitor

    point = intersect_gaze_ray_with_monitor(GazeRay(origin_camera, direction_camera), monitor)

    assert point.valid
    assert point.x_mm == pytest.approx(target_monitor[0])
    assert point.y_mm == pytest.approx(target_monitor[1])


def test_monitor_tilt_changes_world_scene_without_changing_local_dimensions() -> None:
    monitor = _monitor(monitor_yaw_deg=12.0, monitor_pitch_deg=-7.0, monitor_roll_deg=4.0)
    local = np.asarray([monitor.physical_width_mm / 2.0, monitor.physical_height_mm / 2.0, 0.0])
    world = monitor_point_to_world(local, monitor)

    assert np.linalg.norm(world) == pytest.approx(np.linalg.norm(local))
    assert not np.allclose(world, local)


def test_monocular_scale_and_gaze_bias_are_applied_consistently() -> None:
    scale = 1.35
    bias = euler_degrees_to_matrix(np.asarray([3.0, -2.0, 1.0]))
    base = _monitor()
    monitor = MonitorGeometry(
        base.pixel_width,
        base.pixel_height,
        base.physical_width_mm,
        base.physical_height_mm,
        base.camera_offset_mm,
        monitor_rotation_deg=base.monitor_rotation_deg,
        camera_rotation_deg=base.camera_rotation_deg,
        camera_origin_scale=scale,
        gaze_bias_rotation=bias,
    )
    reported_origin = np.asarray([15.0, -25.0, 440.0])
    target_monitor = np.asarray([-95.0, 70.0, 0.0])
    corrected_origin = camera_point_to_monitor(reported_origin, monitor)
    corrected_direction = target_monitor - corrected_origin
    reported_direction = bias.T @ corrected_direction

    point = intersect_gaze_ray_with_monitor(GazeRay(reported_origin, reported_direction), monitor)

    assert point.x_mm == pytest.approx(target_monitor[0])
    assert point.y_mm == pytest.approx(target_monitor[1])


def test_calibrated_outside_point_keeps_honest_coordinate_but_clamps_display() -> None:
    monitor = _monitor()
    point = intersect_gaze_ray_with_monitor(
        GazeRay(np.asarray([0.0, 0.0, 600.0]), np.asarray([0.0, 0.0, -1.0])),
        monitor,
    )

    calibrated = point.with_calibration(-120.0, monitor.pixel_height + 75.0, monitor)

    assert calibrated.valid
    assert not calibrated.inside
    assert calibrated.corrected_x == -120.0
    assert calibrated.corrected_y == monitor.pixel_height + 75.0
    assert calibrated.screen_x == 0.0
    assert calibrated.screen_y == monitor.pixel_height
