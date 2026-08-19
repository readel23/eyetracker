from __future__ import annotations

from dataclasses import replace

import numpy as np

from eyetracker.calibration.geometry_motion import GeometryMotionSession
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from tests.test_calibration import _vision_result


def _motion_result(sequence: int, origin: np.ndarray, *, yaw: float = 0.0):
    result = _vision_result(sequence)
    direction = np.asarray([0.0, 0.0, -1.0])
    ray = GazeRay(origin.copy(), direction)
    return replace(
        result,
        gaze=replace(result.gaze, ray=ray, raw_ray=ray),
        head_pose=replace(
            result.head_pose,
            yaw=yaw,
            tx=float(origin[0]),
            ty=float(origin[1]),
            tz=float(origin[2]),
        ),
    )


def test_geometry_motion_finishes_from_measured_xyz_parallax() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=48,
    )
    session.restart_settle(0.0)
    sequence = 0
    for _ in range(18):
        sequence += 1
        session.update(
            _motion_result(sequence, np.asarray([0.0, -25.0, 610.0])),
            now=float(sequence),
        )
    for origin in (
        np.asarray([-25.0, -25.0, 610.0]),
        np.asarray([25.0, -25.0, 610.0]),
        np.asarray([0.0, -45.0, 610.0]),
        np.asarray([0.0, -5.0, 610.0]),
        np.asarray([0.0, -25.0, 580.0]),
        np.asarray([0.0, -25.0, 640.0]),
    ):
        for _ in range(10):
            sequence += 1
            session.update(_motion_result(sequence, origin), now=float(sequence))

    assert session.complete
    assert not session.timed_out
    np.testing.assert_allclose(session.coverage_mm, [50.0, 40.0, 60.0])
    assert {sample.geometry_motion_step for sample in session.samples} == {
        "neutral",
        "left",
        "right",
        "up",
        "down",
        "near",
        "far",
    }


def test_geometry_motion_learns_mirrored_xy_translation_convention() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=42,
    )
    session.restart_settle(0.0)
    sequence = 0

    def feed(origin: np.ndarray, count: int = 8) -> None:
        nonlocal sequence
        for _ in range(count):
            sequence += 1
            session.update(_motion_result(sequence, origin), now=float(sequence))

    feed(np.asarray([0.0, -25.0, 610.0]), 16)
    # Mirrored backend: physical left/up increase camera X/Y.
    feed(np.asarray([25.0, -25.0, 610.0]))
    assert session._left_translation_sign == 1.0
    feed(np.asarray([-25.0, -25.0, 610.0]))
    feed(np.asarray([0.0, -5.0, 610.0]))
    assert session._up_translation_sign == 1.0
    feed(np.asarray([0.0, -45.0, 610.0]))
    feed(np.asarray([0.0, -25.0, 580.0]))
    feed(np.asarray([0.0, -25.0, 640.0]))

    assert session.complete


def test_geometry_motion_does_not_confuse_head_rotation_with_translation() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(monitor, settle_seconds=0.0, timeout_seconds=100.0)
    session.restart_settle(0.0)
    for sequence in range(1, 15):
        session.update(
            _motion_result(sequence, np.asarray([0.0, -25.0, 610.0])),
            now=float(sequence),
        )

    session.update(
        _motion_result(9, np.asarray([50.0, -25.0, 610.0]), yaw=20.0),
        now=9.0,
    )

    assert all(sample.geometry_motion_step == "neutral" for sample in session.samples)
    assert not any(sample.gaze_origin[0] == 50.0 for sample in session.samples)
    assert not session.complete


def test_geometry_motion_uses_the_pipeline_confidence_floor() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=42,
    )
    session.restart_settle(0.0)

    for sequence in range(1, 15):
        result = replace(
            _motion_result(sequence, np.asarray([0.0, -25.0, 610.0])),
            confidence=0.06,
        )
        session.update(result, now=float(sequence))

    assert session.step_key == "left"
    assert session.step_sample_count == 0


def test_geometry_motion_counts_depth_trajectory_before_endpoint_is_reached() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=42,
    )
    session.restart_settle(0.0)
    sequence = 0

    def feed(origin: np.ndarray, count: int = 8) -> None:
        nonlocal sequence
        for _ in range(count):
            sequence += 1
            session.update(_motion_result(sequence, origin), now=float(sequence))

    feed(np.asarray([0.0, -25.0, 610.0]), 16)
    feed(np.asarray([-25.0, -25.0, 610.0]))
    feed(np.asarray([25.0, -25.0, 610.0]))
    feed(np.asarray([0.0, -45.0, 610.0]))
    feed(np.asarray([0.0, -5.0, 610.0]))
    assert session.step_key == "near"

    progress_before = session.progress
    for z in (605.0, 600.0, 595.0):
        feed(np.asarray([0.0, -25.0, z]), 2)

    assert sum(sample.geometry_motion_step == "near" for sample in session.samples) >= 4
    assert session.progress > progress_before
    assert session.step_key == "near"

    feed(np.asarray([0.0, -25.0, 580.0]), 8)
    assert session.step_key == "far"


def test_geometry_motion_depth_uses_physical_camera_distance_not_z_sign() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=42,
    )
    session.restart_settle(0.0)
    sequence = 0

    def feed(origin: np.ndarray, count: int = 8) -> None:
        nonlocal sequence
        for _ in range(count):
            sequence += 1
            session.update(_motion_result(sequence, origin), now=float(sequence))

    feed(np.asarray([0.0, -25.0, -610.0]), 16)
    feed(np.asarray([-25.0, -25.0, -610.0]))
    feed(np.asarray([25.0, -25.0, -610.0]))
    feed(np.asarray([0.0, -45.0, -610.0]))
    feed(np.asarray([0.0, -5.0, -610.0]))
    assert session.step_key == "near"

    # With this coordinate convention, moving closer makes Z numerically
    # larger.  A sign-based Z gate would reject every one of these frames.
    feed(np.asarray([0.0, -25.0, -580.0]))
    assert session.step_key == "far"
    feed(np.asarray([0.0, -25.0, -640.0]))
    assert session.complete


def test_geometry_motion_rejects_cross_axis_frames_before_the_solver() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    session = GeometryMotionSession(
        monitor,
        settle_seconds=0.0,
        timeout_seconds=100.0,
        min_samples=42,
    )
    session.restart_settle(0.0)
    sequence = 0

    def feed(origin: np.ndarray, count: int = 8) -> None:
        nonlocal sequence
        for _ in range(count):
            sequence += 1
            session.update(_motion_result(sequence, origin), now=float(sequence))

    feed(np.asarray([0.0, -25.0, 610.0]), 16)
    feed(np.asarray([-25.0, -25.0, 610.0]))
    feed(np.asarray([25.0, -25.0, 610.0]))
    assert session.step_key == "up"

    # This was the real failure pattern: the state had advanced to "up",
    # while the head was still displaced strongly along X.
    feed(np.asarray([100.0, -45.0, 610.0]))
    assert not any(sample.geometry_motion_step == "up" for sample in session.samples)
    assert "cross-axis motion" in session.status

    feed(np.asarray([0.0, -45.0, 610.0]))
    assert session.step_key == "down"
