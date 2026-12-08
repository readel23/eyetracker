from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from eyetracker.calibration.camera_orientation import (
    estimate_camera_aim_from_eye_origins,
    estimate_camera_orientation,
)
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.mouth_model import MouthExpressionCompensatedCalibrationModel
from eyetracker.calibration.openness_model import EyeOpennessCompensatedCalibrationModel
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import (
    FAST_POSE_PROTOCOL,
    POSE_PROTOCOL,
    POSE_STEPS,
    PoseCalibrationFrame,
    PoseRobustnessSession,
    expression_metrics_for_model,
    pose_coverage_degrees,
    pose_metrics_for_model,
    should_accept_expression_refinement,
    should_accept_pose_refinement,
    translation_coverage_mm,
)
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import CalibrationSample
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.models import HeadPose
from tests.test_calibration import _vision_result


def test_pose_steps_require_actual_pose_change() -> None:
    (
        center,
        eyes_wide,
        mouth_move,
        left,
        right,
        up,
        down,
        tilt_left,
        tilt_right,
        shift_left,
        shift_right,
        shift_up,
        shift_down,
        near,
        far,
    ) = POSE_STEPS
    assert center.accepts(2.0, -1.0)
    assert not center.accepts(12.0, 0.0)
    assert eyes_wide.accepts(2.0, -1.0)
    assert mouth_move.accepts(2.0, -1.0)
    assert left.accepts(-10.0, 0.0)
    assert left.accepts(-3.0, 0.0)
    assert left.accepts(-18.0, 0.0)
    assert left.accepts(-30.0, 0.0)
    assert not left.accepts(-50.0, 0.0)
    assert right.accepts(10.0, 0.0)
    assert right.accepts(18.0, 0.0)
    assert right.accepts(30.0, 0.0)
    assert not right.accepts(50.0, 0.0)
    assert not left.accepts(10.0, 0.0)
    assert not right.accepts(-10.0, 0.0)
    assert not left.accepts(3.0, 0.0)
    assert up.accepts(0.0, -8.0)
    assert down.accepts(0.0, 8.0)
    assert not up.accepts(0.0, 8.0)
    assert not down.accepts(0.0, -8.0)
    assert not up.accepts(0.0, 2.0)
    assert shift_left.accepts(0.0, 0.0, head_x=-25.0)
    assert shift_left.accepts(0.0, 0.0, head_x=-8.0)
    assert shift_right.accepts(0.0, 0.0, head_x=25.0)
    assert shift_up.accepts(0.0, 0.0, head_y=-20.0)
    assert shift_down.accepts(0.0, 0.0, head_y=20.0)
    assert near.accepts(0.0, 0.0, head_z=570.0, neutral_z=600.0)
    assert far.accepts(0.0, 0.0, head_z=630.0, neutral_z=600.0)
    assert near.accepts(0.0, 0.0, head_z=590.0, neutral_z=600.0)
    assert far.accepts(0.0, 0.0, head_z=610.0, neutral_z=600.0)
    assert not near.accepts(0.0, 0.0, head_z=595.0, neutral_z=600.0)
    assert shift_left.accepts(-10.0, 0.0, head_x=-25.0)
    assert not shift_left.accepts(-18.0, 0.0, head_x=-25.0)
    assert tilt_left.accepts(0.0, 0.0, roll=-8.0)
    assert tilt_right.accepts(0.0, 0.0, roll=8.0)
    assert not tilt_left.accepts(0.0, 0.0, roll=8.0)
    assert not tilt_right.accepts(0.0, 0.0, roll=-8.0)
    assert not tilt_left.accepts(0.0, 0.0, roll=-1.0)
    # A tilt taken while also turning the head measures the two axes at once
    # and cannot separate them, which is exactly what the roll leg exists to
    # avoid.
    assert not tilt_left.accepts(20.0, 0.0, roll=-8.0)
    assert not tilt_right.accepts(0.0, 20.0, roll=8.0)


def test_pose_steps_use_comfortable_neutral_for_bottom_camera() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    assert session.accepts(2.0, -12.0)

    session.neutral_pose = (2.0, -12.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "left"
    )
    assert session.accepts(-7.0, -12.0)
    assert not session.accepts(2.0, -12.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "up"
    )
    assert session.accepts(2.0, -19.0)
    assert not session.accepts(2.0, -12.0)


def _prior_center_translation_samples(
    monitor: MonitorGeometry,
) -> list[CalibrationSample]:
    samples = []
    positions = ((-25.0, 0.0), (25.0, 0.0), (0.0, -20.0), (0.0, 20.0))
    for x, y in positions:
        for _ in range(12):
            origin = np.asarray([x, y, 610.0], dtype=np.float64)
            direction = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
            samples.append(
                CalibrationSample(
                    np.zeros(len(FEATURE_NAMES), dtype=np.float64),
                    monitor.pixel_width / 2.0,
                    monitor.pixel_height / 2.0,
                    1.0,
                    0.9,
                    0.0,
                    0.0,
                    0.0,
                    origin[2],
                    origin,
                    direction,
                    origin.copy(),
                    direction.copy(),
                )
            )
    return samples


def test_pose_session_reuses_prior_center_translation_only_as_training() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    samples = _prior_center_translation_samples(monitor)

    session = PoseRobustnessSession(
        monitor,
        prior_center_motion_samples=samples,
    )

    assert session.reused_center_motion_count == len(samples)
    assert len(session.steps) == len(FAST_POSE_PROTOCOL) - 4
    assert not any(
        step.pass_key == "training" and step.pose.key.startswith("shift-") for step in session.steps
    )
    assert {
        step.pose.key
        for step in session.steps
        if step.pass_key == "selection" and step.pose.key.startswith("shift-")
    } == {"shift-left", "shift-right", "shift-up", "shift-down"}
    assert {frame.step_key for frame in session.training_frames} == {
        "shift-left",
        "shift-right",
        "shift-up",
        "shift-down",
    }
    assert {frame.pass_key for frame in session.training_frames} == {"reused-training"}
    assert session.held_out_frames == []
    # The same samples already belong to spatial calibration and must not be
    # appended a second time to screen-model training.
    assert session.training_samples == []


def test_pose_session_keeps_full_protocol_when_prior_motion_is_incomplete() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    samples = _prior_center_translation_samples(monitor)[:20]

    session = PoseRobustnessSession(
        monitor,
        prior_center_motion_samples=samples,
    )

    assert session.reused_center_motion_count == 0
    assert session.steps == list(FAST_POSE_PROTOCOL)
    assert session.training_frames == []


def test_motion_sweep_progresses_early_but_requires_full_extent() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    session.neutral_pose = (0.0, 0.0)
    session.neutral_translation = (0.0, 0.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "left"
    )
    session.settling = False
    session._points.extend([(960.0, 540.0)] * session.min_samples)
    session._poses.extend([(-3.0, 0.0)] * session.min_samples)

    assert session._motion_extent_fraction() == pytest.approx(0.3)
    assert session.progress > session.step_index / len(session.steps)
    assert session.progress < (session.step_index + 1) / len(session.steps)

    session._poses.append((-10.0, 0.0))
    assert session._motion_extent_fraction() == 1.0


def test_translation_progress_uses_calibrated_physical_scale() -> None:
    monitor = replace(
        MonitorGeometry.from_config(ScreenConfig()),
        camera_origin_scale=2.0,
    )
    session = PoseRobustnessSession(monitor)
    session.neutral_pose = (0.0, 0.0)
    session.neutral_translation = (10.0, 20.0, 600.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "shift-left"
    )
    session.settling = False
    session._points.extend([(960.0, 540.0)] * session.min_samples)
    # A 13 mm solvePnP delta represents 26 physical millimetres at scale 2.
    session._translations.extend([(10.0 - 13.0, 20.0, 600.0)] * session.min_samples)

    assert session.accepts(0.0, 0.0, 10.0 - 13.0, 20.0, 600.0)
    assert session._motion_extent_fraction() == 1.0
    assert session.progress > session.step_index / len(session.steps)


def test_translation_coverage_reports_calibrated_physical_millimetres() -> None:
    sample = CalibrationSample(
        np.zeros(len(FEATURE_NAMES)),
        960.0,
        540.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        600.0,
        np.asarray([10.0, 20.0, 600.0]),
        np.asarray([0.0, 0.0, -1.0]),
    )
    moved = replace(sample, gaze_origin=np.asarray([30.0, 10.0, 630.0]))

    coverage = translation_coverage_mm(
        [PoseCalibrationFrame("center", sample), PoseCalibrationFrame("shift-right", moved)],
        origin_scale=1.5,
    )

    assert coverage == pytest.approx((30.0, 15.0, 45.0))


def test_pose_turn_accepts_confidence_that_the_live_pipeline_marks_valid() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    session.neutral_pose = (0.0, 0.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "left"
    )
    session.settling = False
    started = session._phase_started
    result = replace(
        _vision_result(1, confidence=0.06),
        head_pose=HeadPose(yaw=-10.0, pitch=0.0, tz=600.0, confidence=1.0),
    )

    session.update(result, now=started + 0.1)

    assert len(session._points) == 1
    assert "frame accepted" in session.capture_status


def test_pose_turn_learns_mirrored_yaw_convention_from_instructed_left() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "left"
    )

    # In this backend convention, a physical left turn increases numeric yaw.
    assert not session.accepts(12.0, -1.0)
    assert not session.accepts(12.1, -1.0)
    assert session.accepts(11.9, -1.0)
    assert session._yaw_convention == -1.0

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "right"
    )
    assert session.accepts(-8.0, -1.0)
    assert not session.accepts(12.0, -1.0)


def test_pose_tilt_learns_mirrored_pitch_convention_from_instructed_up() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "up"
    )

    assert not session.accepts(2.0, 8.0)
    assert not session.accepts(2.0, 8.1)
    assert session.accepts(2.0, 7.9)
    assert session._pitch_convention == -1.0

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "down"
    )
    assert session.accepts(2.0, -10.0)
    assert not session.accepts(2.0, 8.0)


def test_pose_tilt_flags_conflict_when_down_moves_the_same_way_as_up() -> None:
    """ "up" locks its sign convention trusting that the user actually tilted
    up; there is no way to tell a mirrored backend from a user who tilted
    down instead during that specific instruction. "down" cross-checks: its
    own excursion must be the opposite sign of whatever "up" measured. If
    the user (or a confusing on-screen instruction) makes both legs move the
    same physical way -- exactly what a user reported after a live session,
    "up counted as down and down counted as up" -- every canonical pitch
    this session derives from the locked convention is unreliable, and
    pitch_convention_conflict must say so instead of silently misreading
    every later up/down/shift-up/shift-down frame.
    """
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "up"
    )
    assert not session.accepts(2.0, 8.0)
    assert not session.accepts(2.0, 8.1)
    assert session.accepts(2.0, 7.9)
    assert session._pitch_convention == -1.0
    assert not session.pitch_convention_conflict

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "down"
    )
    # Same sign, same direction as "up" measured, sustained for the whole
    # leg and never once reaching the opposite excursion -- the user did not
    # tilt the opposite way this time.
    for _ in range(PoseRobustnessSession._CONFLICT_CONTRADICTING_FRAMES):
        session.accepts(2.0, 8.0)

    assert session.pitch_convention_conflict


def test_pose_turn_flags_conflict_when_right_moves_the_same_way_as_left() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "left"
    )
    assert not session.accepts(12.0, -1.0)
    assert not session.accepts(12.1, -1.0)
    assert session.accepts(11.9, -1.0)
    assert session._yaw_convention == -1.0
    assert not session.yaw_convention_conflict

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "right"
    )
    for _ in range(PoseRobustnessSession._CONFLICT_CONTRADICTING_FRAMES):
        session.accepts(12.0, -1.0)

    assert session.yaw_convention_conflict


def test_confirming_leg_that_reaches_the_opposite_turn_never_conflicts() -> None:
    """The instruction spanning both yaw legs asks for an oscillation.

    "Slowly turn left, right, left, then right once more" is shown once and
    covers the "left" and "right" legs together, and the intra-manoeuvre
    settle window is only 0.20 s. So the "right" leg genuinely begins with
    the head still parked left and genuinely returns left mid-leg. Neither
    may be read as the user having moved the same physical way twice: a leg
    that does reach the opposite turn has confirmed the convention, however
    many locked-side frames surround it.
    """
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "left"
    )
    for yaw in (12.0, 12.1, 11.9):
        session.accepts(yaw, -1.0)
    assert session._yaw_convention == -1.0

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "right"
    )
    # Still parked at the left extreme right after the 0.20 s settle window.
    for _ in range(20):
        session.accepts(12.0, -1.0)
    # Reaches the instructed right turn.
    for _ in range(10):
        session.accepts(-8.0, -1.0)
    # Swings back left again, as the same instruction asked.
    for _ in range(3 * PoseRobustnessSession._CONFLICT_CONTRADICTING_FRAMES):
        session.accepts(12.0, -1.0)

    assert not session.yaw_convention_conflict


def test_confirming_tilt_that_reaches_the_opposite_direction_never_conflicts() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (2.0, -1.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "up"
    )
    for pitch in (8.0, 8.1, 7.9):
        session.accepts(2.0, pitch)
    assert session._pitch_convention == -1.0

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "down"
    )
    for _ in range(20):
        session.accepts(2.0, 8.0)
    for _ in range(10):
        session.accepts(2.0, -10.0)
    for _ in range(3 * PoseRobustnessSession._CONFLICT_CONTRADICTING_FRAMES):
        session.accepts(2.0, 8.0)

    assert not session.pitch_convention_conflict


def test_pose_turn_reports_exact_reason_when_a_frame_is_rejected() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    session.neutral_pose = (0.0, 0.0)
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, item in enumerate(session.steps) if item.pose.key == "left"
    )
    session.settling = False
    started = session._phase_started

    session.update(_vision_result(1, confidence=0.04), now=started + 0.1)

    assert len(session._points) == 0
    assert session.capture_status == "confidence 0.04 is below 0.05"


def test_pose_drift_is_relative_to_center_prediction() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    session.median_points.update(
        {
            "center": (960.0, 540.0),
            "left": (990.0, 580.0),
            "right": (960.0, 520.0),
        }
    )
    assert session.drifts["left"] == pytest.approx(50.0)
    assert session.drifts["right"] == pytest.approx(20.0)


def test_pose_session_can_retry_only_one_failed_direction() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    session.step_index = len(session.steps)
    session.complete = True

    session.schedule_retry("left", now=123.0)

    assert not session.complete
    assert session.step.key == "left"
    assert len(session.steps) == len(FAST_POSE_PROTOCOL) + 1
    assert session._phase_started == 123.0
    with pytest.raises(RuntimeError):
        session.schedule_retry("right")


def _metrics(median: float, p95: float) -> CalibrationMetrics:
    return CalibrationMetrics(
        mean_error_px=median,
        median_error_px=median,
        p95_error_px=p95,
        mean_error_mm=10.0,
        median_error_mm=10.0,
        p95_error_mm=20.0,
        mean_angular_error_deg=1.0,
        accepted_points=7,
    )


def test_pose_refinement_requires_pose_gain_without_spatial_regression() -> None:
    keys = ("center", "left", "right", "up", "down")
    drift_keys = ("left", "right", "up", "down")
    baseline_errors = {key: 200.0 for key in keys}
    baseline_drifts = {key: 160.0 for key in drift_keys}
    candidate_errors = {key: 150.0 for key in keys}
    candidate_drifts = {key: 100.0 for key in drift_keys}

    assert should_accept_pose_refinement(
        _metrics(100.0, 200.0),
        _metrics(102.0, 205.0),
        baseline_errors,
        baseline_drifts,
        candidate_errors,
        candidate_drifts,
    )
    assert not should_accept_pose_refinement(
        _metrics(100.0, 200.0),
        _metrics(90.0, 220.0),
        baseline_errors,
        baseline_drifts,
        candidate_errors,
        candidate_drifts,
    )
    assert not should_accept_pose_refinement(
        _metrics(100.0, 200.0),
        _metrics(100.0, 200.0),
        baseline_errors,
        baseline_drifts,
        {key: 195.0 for key in keys},
        {key: 155.0 for key in drift_keys},
    )


def test_pose_refinement_accepts_large_live_gain_with_small_static_fluctuation() -> None:
    keys = ("center", "left", "right", "up", "down")
    drift_keys = ("left", "right", "up", "down")

    assert should_accept_pose_refinement(
        _metrics(74.0, 161.0),
        _metrics(79.0, 164.0),
        {key: 712.0 for key in keys},
        {key: 788.0 for key in drift_keys},
        {key: 165.0 for key in keys},
        {key: 194.0 for key in drift_keys},
    )


def test_expression_refinement_requires_wide_eye_gain_without_spatial_regression() -> None:
    assert should_accept_expression_refinement(
        _metrics(40.0, 90.0),
        _metrics(40.5, 92.0),
        {"center": 30.0, "eyes-wide": 180.0},
        160.0,
        {"center": 30.0, "eyes-wide": 50.0},
        35.0,
    )
    assert not should_accept_expression_refinement(
        _metrics(40.0, 90.0),
        _metrics(42.0, 100.0),
        {"center": 30.0, "eyes-wide": 180.0},
        160.0,
        {"center": 30.0, "eyes-wide": 40.0},
        25.0,
    )


def test_pose_session_splits_training_and_held_out_frames() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()))
    poses = {
        "center": (0.0, 0.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "eyes-wide": (0.0, 0.0, 0.0, 0.0, 600.0, 0.30, 0.0),
        "mouth-move": (0.0, 0.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "left": (-10.0, 0.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "right": (10.0, 0.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "up": (0.0, -8.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "down": (0.0, 8.0, 0.0, 0.0, 600.0, 0.20, 0.0),
        "tilt-left": (0.0, 0.0, 0.0, 0.0, 600.0, 0.20, -8.0),
        "tilt-right": (0.0, 0.0, 0.0, 0.0, 600.0, 0.20, 8.0),
        "shift-left": (0.0, 0.0, -25.0, 0.0, 600.0, 0.20, 0.0),
        "shift-right": (0.0, 0.0, 25.0, 0.0, 600.0, 0.20, 0.0),
        "shift-up": (0.0, 0.0, 0.0, -20.0, 600.0, 0.20, 0.0),
        "shift-down": (0.0, 0.0, 0.0, 20.0, 600.0, 0.20, 0.0),
        "near": (0.0, 0.0, 0.0, 0.0, 575.0, 0.20, 0.0),
        "far": (0.0, 0.0, 0.0, 0.0, 625.0, 0.20, 0.0),
    }
    sequence = 0
    now = session._phase_started
    while not session.complete:
        step_key = session.step.key
        yaw, pitch, head_x, head_y, head_z, openness, roll = poses[step_key]
        now += 1.0
        session.update(None, now=now)
        # More ticks than min_samples, spanning comfortably past
        # collect_seconds, so the step-advance boundary (both elapsed >=
        # collect_seconds and count >= min_samples) lands cleanly on the
        # min_samples-th tick regardless of the current collect_seconds
        # tuning, instead of coinciding with it by coincidence. Breaks as
        # soon as the step advances so leftover ticks in this batch are
        # never misfiled under the next step with this step's stale pose.
        # 0.11s, not 0.1s: collect_seconds=0.80 is an exact multiple of
        # 0.1, so eight 0.1 increments can land a hair under 0.80 in binary
        # floating point and silently need a ninth tick to clear the
        # `elapsed >= collect_seconds` check.
        for _ in range(20):
            if session.step.key != step_key:
                break
            sequence += 1
            now += 0.11
            result = replace(
                _vision_result(sequence),
                head_pose=HeadPose(
                    yaw=yaw,
                    pitch=pitch,
                    roll=roll,
                    tx=head_x,
                    ty=head_y,
                    tz=head_z,
                    confidence=1.0,
                ),
            )
            features = result.calibration_features.copy()
            features[FEATURE_NAMES.index("left_eye_openness")] = openness
            features[FEATURE_NAMES.index("right_eye_openness")] = openness
            if session.step.key == "mouth-move":
                features[FEATURE_NAMES.index("mouth_openness")] = 0.10
            features[FEATURE_NAMES.index("head_x")] = head_x
            features[FEATURE_NAMES.index("head_y")] = head_y
            features[FEATURE_NAMES.index("head_z")] = head_z
            result = replace(result, calibration_features=features)
            session.update(result, now=now)

    assert session.complete
    training_steps = sum(step.pass_key == "training" for step in FAST_POSE_PROTOCOL)
    held_out_steps = sum(step.pass_key == "selection" for step in FAST_POSE_PROTOCOL)
    assert len(session.training_samples) == training_steps * session.min_samples
    assert len(session.training_frames) == training_steps * session.min_samples
    assert len(session.held_out_frames) == held_out_steps * session.min_samples
    assert {frame.step_key for frame in session.training_frames} == {
        "center",
        "left",
        "right",
        "up",
        "down",
        "tilt-left",
        "tilt-right",
        "shift-left",
        "shift-right",
        "shift-up",
        "shift-down",
        "near",
        "far",
    }
    assert {frame.step_key for frame in session.held_out_frames} == {
        "center",
        "left",
        "right",
        "up",
        "down",
        "tilt-left",
        "tilt-right",
        "shift-left",
        "shift-right",
        "shift-up",
        "shift-down",
        "near",
        "far",
    }
    assert {frame.pass_key for frame in session.training_frames} == {"training"}
    assert {frame.pass_key for frame in session.held_out_frames} == {"selection"}


def test_factor_protocol_separates_each_holdout_with_an_opposite_leg() -> None:
    yaw = [step for step in POSE_PROTOCOL if step.maneuver_key == "yaw"]
    assert [(step.pose.key, step.pass_key) for step in yaw] == [
        ("left", "training"),
        ("right", "training"),
        ("left", "selection"),
        ("right", "selection"),
    ]
    assert len({step.maneuver_instruction for step in yaw}) == 1


def _pose_feature(target_x: float, target_y: float) -> np.ndarray:
    feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    horizontal = (target_x / 2560.0 - 0.5) * 2.0
    vertical = (target_y / 1440.0 - 0.5) * 2.0
    feature[FEATURE_NAMES.index("gaze_yaw")] = np.degrees(np.arctan(0.47 * horizontal))
    feature[FEATURE_NAMES.index("gaze_pitch")] = np.degrees(np.arctan(0.31 * vertical))
    return feature


def _pose_frame(
    step_key: str,
    head_yaw: float,
    head_pitch: float,
    head_roll: float = 0.0,
    openness: float = 0.20,
    head_x: float = 0.0,
    head_y: float = 0.0,
) -> PoseCalibrationFrame:
    feature = _pose_feature(1280.0, 720.0)
    # Emulate the systematic camera/model drift observed while the eyes keep
    # the center target fixated and only the head moves.
    feature[FEATURE_NAMES.index("gaze_yaw")] += head_yaw * 0.25
    feature[FEATURE_NAMES.index("gaze_pitch")] += head_pitch * 0.25
    feature[FEATURE_NAMES.index("head_yaw")] = head_yaw
    feature[FEATURE_NAMES.index("head_pitch")] = head_pitch
    feature[FEATURE_NAMES.index("head_roll")] = head_roll
    feature[FEATURE_NAMES.index("head_x")] = head_x
    feature[FEATURE_NAMES.index("head_y")] = head_y
    feature[FEATURE_NAMES.index("face_center_x_normalized")] = head_x / 600.0
    feature[FEATURE_NAMES.index("face_center_y_normalized")] = head_y / 600.0
    feature[FEATURE_NAMES.index("left_eye_openness")] = openness
    feature[FEATURE_NAMES.index("right_eye_openness")] = openness
    sample = CalibrationSample(
        features=feature,
        target_x=1280.0,
        target_y=720.0,
        weight=1.0,
        confidence=1.0,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        head_roll=head_roll,
        head_distance_mm=600.0,
        gaze_origin=np.asarray([head_x, head_y, 600.0], dtype=np.float64),
        gaze_direction=np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
    )
    return PoseCalibrationFrame(step_key, sample)


def test_motion_compensation_learns_translation_without_changing_neutral() -> None:
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    features = np.asarray([_pose_feature(x, y) for x, y in targets for _ in range(3)])
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(features, np.repeat(targets, 3, axis=0))
    specs = (
        ("center", 0.0, 0.0, 0.0, 0.0),
        ("left", -12.0, 0.0, 0.0, 0.0),
        ("right", 12.0, 0.0, 0.0, 0.0),
        ("up", 0.0, -9.0, 0.0, 0.0),
        ("down", 0.0, 9.0, 0.0, 0.0),
        ("shift-left", 0.0, 0.0, -35.0, 0.0),
        ("shift-right", 0.0, 0.0, 35.0, 0.0),
        ("shift-up", 0.0, 0.0, 0.0, -28.0),
        ("shift-down", 0.0, 0.0, 0.0, 28.0),
    )
    frames = []
    for key, yaw, pitch, head_x, head_y in specs:
        for jitter in (-0.15, -0.05, 0.05, 0.15):
            frame = _pose_frame(
                key,
                yaw + jitter,
                pitch - jitter * 0.2,
                head_x=head_x + jitter,
                head_y=head_y - jitter,
            )
            sample_features = frame.sample.features.copy()
            sample_features[FEATURE_NAMES.index("gaze_yaw")] += yaw * 0.25 + head_x * 0.055
            sample_features[FEATURE_NAMES.index("gaze_pitch")] += pitch * 0.25 + head_y * 0.06
            frames.append(
                PoseCalibrationFrame(key, replace(frame.sample, features=sample_features))
            )

    target = CalibrationTarget(1280.0, 720.0, "pose-center")
    candidate = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([target.x, target.y], dtype=np.float64)
    )
    _, baseline_drifts = pose_metrics_for_model(frames, base, target)
    _, candidate_drifts = pose_metrics_for_model(frames, candidate, target)

    assert candidate.neutral_pose.shape == (4,)
    assert max(candidate_drifts.values()) < max(baseline_drifts.values()) * 0.25
    neutral = _pose_feature(1280.0, 720.0)
    assert candidate.predict(neutral) == pytest.approx(base.predict(neutral))
    restored = calibration_model_from_dict(candidate.to_dict())
    assert restored.predict(
        np.asarray([frame.sample.features for frame in frames])
    ) == pytest.approx(candidate.predict(np.asarray([frame.sample.features for frame in frames])))


def test_pose_compensation_learns_only_identifiable_center_target_drift() -> None:
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    calibration_features = np.asarray(
        [_pose_feature(point[0], point[1]) for point in targets for _ in range(3)]
    )
    repeated_targets = np.repeat(targets, 3, axis=0)
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(calibration_features, repeated_targets)

    poses = {
        "center": (0.0, 0.0),
        "left": (-12.0, 0.0),
        "right": (12.0, 0.0),
        "up": (0.0, -9.0),
        "down": (0.0, 9.0),
    }
    frames = [
        _pose_frame(step, yaw + jitter, pitch - jitter * 0.25)
        for step, (yaw, pitch) in poses.items()
        for jitter in (-0.20, -0.08, 0.08, 0.20)
    ]
    target = CalibrationTarget(1280.0, 720.0, "pose-center")
    candidate = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base,
        frames,
        np.asarray([target.x, target.y], dtype=np.float64),
    )

    _, baseline_drifts = pose_metrics_for_model(frames, base, target)
    _, candidate_drifts = pose_metrics_for_model(frames, candidate, target)

    assert max(baseline_drifts.values()) > 80.0
    assert max(candidate_drifts.values()) < max(baseline_drifts.values()) * 0.25
    center_probe = _pose_feature(1280.0, 720.0)
    assert candidate.predict(center_probe) == pytest.approx(base.predict(center_probe))
    restored = calibration_model_from_dict(candidate.to_dict())
    probes = np.asarray([frame.sample.features for frame in frames])
    assert restored.predict(probes) == pytest.approx(candidate.predict(probes))

    legacy_payload = candidate.to_dict()
    legacy_payload["coefficients"] = np.asarray(
        [[0.0, 0.0], [12.0, -4.0], [3.0, 8.0]], dtype=np.float64
    ).tolist()
    legacy = calibration_model_from_dict(legacy_payload)
    assert np.all(np.isfinite(legacy.predict(probes)))


def test_pose_compensation_gain_preserves_neutral_and_scales_only_the_correction() -> None:
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    calibration_features = np.asarray(
        [_pose_feature(point[0], point[1]) for point in targets for _ in range(3)]
    )
    repeated_targets = np.repeat(targets, 3, axis=0)
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(calibration_features, repeated_targets)
    frames = [
        _pose_frame(step, yaw + jitter, pitch - jitter * 0.25)
        for step, yaw, pitch in (
            ("center", 0.0, 0.0),
            ("left", -12.0, 0.0),
            ("right", 12.0, 0.0),
            ("up", 0.0, -9.0),
            ("down", 0.0, 9.0),
        )
        for jitter in (-0.20, -0.08, 0.08, 0.20)
    ]
    full = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base,
        frames,
        np.asarray([1280.0, 720.0], dtype=np.float64),
    )
    quarter = full.scaled(0.25)
    neutral = _pose_feature(1280.0, 720.0)
    moved = _pose_frame("right", 12.0, 0.0).sample.features

    assert quarter.predict(neutral) == pytest.approx(base.predict(neutral))
    assert quarter.predict(moved) - base.predict(moved) == pytest.approx(
        (full.predict(moved) - base.predict(moved)) * 0.25
    )
    with pytest.raises(ValueError):
        full.scaled(0.0)


def test_pose_coverage_uses_dedicated_head_movement_frames() -> None:
    frames = [
        _pose_frame("center", 1.0, -2.0, 0.5),
        _pose_frame("left", -11.0, -1.0, -2.0),
        _pose_frame("right", 13.0, 0.0, 3.0),
        _pose_frame("up", 0.0, -10.0, 1.0),
        _pose_frame("down", 0.0, 9.0, -1.0),
    ]

    assert pose_coverage_degrees(frames) == pytest.approx((24.0, 19.0, 5.0))


def test_wide_eye_correction_is_zero_at_normal_and_reduces_expression_drift() -> None:
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    calibration_features = np.asarray(
        [_pose_feature(point[0], point[1]) for point in targets for _ in range(3)]
    )
    repeated_targets = np.repeat(targets, 3, axis=0)
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(calibration_features, repeated_targets)

    frames: list[PoseCalibrationFrame] = []
    for step, openness, yaw_bias, pitch_bias in (
        ("center", 0.20, 0.0, 0.0),
        ("eyes-wide", 0.31, 2.4, -1.7),
    ):
        for jitter in (-0.12, -0.05, 0.0, 0.06, 0.13, 0.18):
            frame = _pose_frame(step, jitter, -jitter * 0.2, openness=openness + jitter * 0.01)
            features = frame.sample.features.copy()
            features[FEATURE_NAMES.index("gaze_yaw")] += yaw_bias
            features[FEATURE_NAMES.index("gaze_pitch")] += pitch_bias
            frames.append(
                PoseCalibrationFrame(
                    step,
                    replace(frame.sample, features=features),
                )
            )
    target = CalibrationTarget(1280.0, 720.0, "pose-center")
    candidate = EyeOpennessCompensatedCalibrationModel.fit_from_frames(
        base,
        frames,
        np.asarray([target.x, target.y], dtype=np.float64),
    )

    _, baseline_drift = expression_metrics_for_model(frames, base, target)
    _, candidate_drift = expression_metrics_for_model(frames, candidate, target)
    normal = next(frame.sample.features for frame in frames if frame.step_key == "center")

    assert candidate.predict(normal) == pytest.approx(base.predict(normal))
    assert candidate_drift < baseline_drift * 0.20
    restored = calibration_model_from_dict(candidate.to_dict())
    probes = np.asarray([frame.sample.features for frame in frames])
    assert restored.predict(probes) == pytest.approx(candidate.predict(probes))


def test_mouth_expression_correction_preserves_neutral_and_cancels_lip_drift() -> None:
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    calibration_features = np.asarray(
        [_pose_feature(point[0], point[1]) for point in targets for _ in range(3)]
    )
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(calibration_features, np.repeat(targets, 3, axis=0))
    frames = []
    for step in ("center", "mouth-move"):
        for index, jitter in enumerate((-0.12, -0.05, 0.0, 0.06, 0.13, 0.18)):
            frame = _pose_frame(step, jitter, -jitter * 0.2)
            features = frame.sample.features.copy()
            if step == "mouth-move":
                features[FEATURE_NAMES.index("mouth_openness")] = 0.08 + index * 0.01
                features[FEATURE_NAMES.index("mouth_width_normalized")] = 0.55 + index * 0.015
                features[FEATURE_NAMES.index("gaze_yaw")] += 2.2 + index * 0.08
                features[FEATURE_NAMES.index("gaze_pitch")] -= 1.6 + index * 0.05
            frames.append(PoseCalibrationFrame(step, replace(frame.sample, features=features)))

    candidate = MouthExpressionCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([1280.0, 720.0], dtype=np.float64)
    )
    neutral = next(frame.sample.features for frame in frames if frame.step_key == "center")
    mouth = np.asarray(
        [frame.sample.features for frame in frames if frame.step_key == "mouth-move"]
    )
    target = np.asarray([1280.0, 720.0])

    assert candidate.predict(neutral) == pytest.approx(base.predict(neutral))
    assert np.median(np.linalg.norm(candidate.predict(mouth) - target, axis=1)) < (
        np.median(np.linalg.norm(base.predict(mouth) - target, axis=1)) * 0.4
    )
    restored = calibration_model_from_dict(candidate.to_dict())
    assert restored.predict(mouth) == pytest.approx(candidate.predict(mouth))


def test_camera_orientation_is_inferred_from_stable_neutral_face() -> None:
    expected_rotation = np.asarray([4.0, -12.0, 2.0], dtype=np.float64)
    neutral_head = rotation_matrix_to_euler_degrees(euler_degrees_to_matrix(expected_rotation).T)
    frames = [
        _pose_frame(
            "center",
            neutral_head[0] + jitter,
            neutral_head[1] - jitter * 0.35,
            neutral_head[2] + jitter * 0.20,
        )
        for jitter in (-0.30, -0.20, -0.10, 0.0, 0.08, 0.16, 0.24, 0.32)
    ]
    # One bad neutral frame must not tilt the whole virtual installation.
    frames.append(_pose_frame("center", 28.0, -24.0, 15.0))

    estimate = estimate_camera_orientation(frames)

    np.testing.assert_allclose(
        euler_degrees_to_matrix(estimate.rotation_deg),
        euler_degrees_to_matrix(expected_rotation),
        atol=0.012,
    )
    assert estimate.sample_count == 8
    assert estimate.median_dispersion_deg < 1.0


def test_camera_aim_uses_metric_eye_origin_and_physical_bottom_anchor() -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig(pixel_width=2560, pixel_height=1440))
    frames = []
    for jitter in (-1.2, -0.8, -0.4, -0.1, 0.1, 0.3, 0.6, 0.9, 1.1, 1.4):
        frame = _pose_frame("center", 0.0, 0.0)
        origin = np.asarray([-12.0 + jitter, 2.0 - jitter * 0.1, 633.0 + jitter])
        frames.append(
            PoseCalibrationFrame(
                "center",
                replace(frame.sample, gaze_origin=origin),
            )
        )

    estimate = estimate_camera_aim_from_eye_origins(frames, monitor)
    median_origin = np.median(np.asarray([frame.sample.gaze_origin for frame in frames]), axis=0)
    eye_monitor = (
        monitor.camera_offset_mm + euler_degrees_to_matrix(estimate.rotation_deg) @ median_origin
    )

    assert estimate.rotation_deg[1] == pytest.approx(15.0, abs=2.0)
    assert eye_monitor[0] == pytest.approx(0.0, abs=2.0)
    assert eye_monitor[1] == pytest.approx(0.0, abs=2.0)


def test_depth_aware_pose_compensation_round_trips_through_a_saved_profile() -> None:
    """The five-state variant is what a real session with near/far produces.

    An earlier test covers the four-state (rotation + face-centre) form. Once
    the depth legs are present the model gains a fifth state and an 11-row
    coefficient block, which is the shape a live profile now actually stores,
    so its serialization needs its own cover.
    """
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    features = np.asarray([_pose_feature(x, y) for x, y in targets for _ in range(3)])
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(features, np.repeat(targets, 3, axis=0))
    specs = (
        ("center", 0.0, 0.0, 0.0, 0.0, 0.0),
        ("left", -12.0, 0.0, 0.0, 0.0, 0.0),
        ("right", 12.0, 0.0, 0.0, 0.0, 0.0),
        ("up", 0.0, -9.0, 0.0, 0.0, 0.0),
        ("down", 0.0, 9.0, 0.0, 0.0, 0.0),
        ("shift-left", 0.0, 0.0, -30.0, 0.0, 0.0),
        ("shift-right", 0.0, 0.0, 30.0, 0.0, 0.0),
        ("shift-up", 0.0, 0.0, 0.0, -24.0, 0.0),
        ("shift-down", 0.0, 0.0, 0.0, 24.0, 0.0),
        ("near", 0.0, 0.0, 0.0, 0.0, -45.0),
        ("far", 0.0, 0.0, 0.0, 0.0, 45.0),
    )
    frames = []
    for step, yaw, pitch, head_x, head_y, depth in specs:
        for jitter in (-0.20, -0.08, 0.08, 0.20):
            frame = _pose_frame(
                step, yaw + jitter, pitch - jitter * 0.25, head_x=head_x, head_y=head_y
            )
            features = frame.sample.features.copy()
            features[FEATURE_NAMES.index("head_z")] = 600.0 + depth
            features[FEATURE_NAMES.index("gaze_pitch")] += depth * 0.05
            frames.append(PoseCalibrationFrame(step, replace(frame.sample, features=features)))

    candidate = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([1280.0, 720.0], dtype=np.float64), basis_order=1
    )

    assert candidate.neutral_pose.shape == (5,)
    assert candidate.coefficients.shape == (11, 2)
    every_feature = np.asarray([frame.sample.features for frame in frames])
    restored = calibration_model_from_dict(candidate.to_dict())
    assert restored.predict(every_feature) == pytest.approx(candidate.predict(every_feature))


def test_roll_becomes_a_modelled_axis_once_the_tilt_legs_are_present() -> None:
    """Roll was the one axis with no leg, and no state in this model.

    It still varied by 4-11 degrees in every recorded session, but only as a
    by-product of turning the head, leaving it about 0.9 correlated with yaw
    and therefore unidentifiable -- partialling yaw out of the benchmark runs
    gave roll slopes scattered from -36 to +18 px/deg (docs/RESEARCH_LOG.md).
    With its own leg it becomes a sixth state, and the state vector stays a
    prefix so older profiles keep deserializing.
    """
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    features = np.asarray([_pose_feature(x, y) for x, y in targets for _ in range(3)])
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(features, np.repeat(targets, 3, axis=0))
    specs = (
        ("center", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("left", -12.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("right", 12.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("up", 0.0, -9.0, 0.0, 0.0, 0.0, 0.0),
        ("down", 0.0, 9.0, 0.0, 0.0, 0.0, 0.0),
        ("tilt-left", 0.0, 0.0, -10.0, 0.0, 0.0, 0.0),
        ("tilt-right", 0.0, 0.0, 10.0, 0.0, 0.0, 0.0),
        ("shift-left", 0.0, 0.0, 0.0, -30.0, 0.0, 0.0),
        ("shift-right", 0.0, 0.0, 0.0, 30.0, 0.0, 0.0),
        ("shift-up", 0.0, 0.0, 0.0, 0.0, -24.0, 0.0),
        ("shift-down", 0.0, 0.0, 0.0, 0.0, 24.0, 0.0),
        ("near", 0.0, 0.0, 0.0, 0.0, 0.0, -45.0),
        ("far", 0.0, 0.0, 0.0, 0.0, 0.0, 45.0),
    )
    frames = []
    for step, yaw, pitch, roll, head_x, head_y, depth in specs:
        for jitter in (-0.20, -0.08, 0.08, 0.20):
            frame = _pose_frame(
                step, yaw + jitter, pitch - jitter * 0.25, roll, head_x=head_x, head_y=head_y
            )
            values = frame.sample.features.copy()
            values[FEATURE_NAMES.index("head_z")] = 600.0 + depth
            # A roll-only leak: nothing else in the state moves on these legs.
            values[FEATURE_NAMES.index("gaze_yaw")] += roll * 0.30
            frames.append(PoseCalibrationFrame(step, replace(frame.sample, features=values)))

    target = CalibrationTarget(1280.0, 720.0, "pose-center")
    candidate = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([target.x, target.y], dtype=np.float64), basis_order=1
    )

    assert candidate.neutral_pose.shape == (6,)
    assert candidate.coefficients.shape == (13, 2)
    _, baseline_drifts = pose_metrics_for_model(frames, base, target)
    _, candidate_drifts = pose_metrics_for_model(frames, candidate, target)
    assert max(baseline_drifts[key] for key in ("tilt-left", "tilt-right")) > 80.0
    assert max(candidate_drifts[key] for key in ("tilt-left", "tilt-right")) < 25.0
    neutral = _pose_feature(1280.0, 720.0)
    neutral[FEATURE_NAMES.index("head_z")] = 600.0
    assert candidate.predict(neutral) == pytest.approx(base.predict(neutral))
    every = np.asarray([frame.sample.features for frame in frames])
    restored = calibration_model_from_dict(candidate.to_dict())
    assert restored.predict(every) == pytest.approx(candidate.predict(every))


def test_tilt_confirmation_flags_a_conflict_only_when_the_second_leg_never_tips_back() -> None:
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (0.0, 0.0)
    session.neutral_roll = 0.0
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "tilt-left"
    )
    for roll in (9.0, 9.1, 8.9):
        session.accepts(0.0, 0.0, roll=roll)
    assert session._roll_convention == -1.0
    assert not session.roll_convention_conflict

    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "tilt-right"
    )
    # Parked at the previous extreme, then the instructed opposite tip.
    for _ in range(20):
        session.accepts(0.0, 0.0, roll=9.0)
    for _ in range(10):
        session.accepts(0.0, 0.0, roll=-9.0)
    assert not session.roll_convention_conflict

    stuck = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    stuck.neutral_pose = (0.0, 0.0)
    stuck.neutral_roll = 0.0
    stuck.neutral_translation = (0.0, 0.0, 600.0)
    stuck.step_index = next(
        index for index, step in enumerate(stuck.steps) if step.pose.key == "tilt-left"
    )
    for roll in (9.0, 9.1, 8.9):
        stuck.accepts(0.0, 0.0, roll=roll)
    stuck.step_index = next(
        index for index, step in enumerate(stuck.steps) if step.pose.key == "tilt-right"
    )
    for _ in range(PoseRobustnessSession._CONFLICT_CONTRADICTING_FRAMES):
        stuck.accepts(0.0, 0.0, roll=9.0)

    assert stuck.roll_convention_conflict


def test_a_leg_that_cannot_reach_the_sample_target_is_released_not_stuck() -> None:
    """Nothing else ends a leg, so the sample target must have a way out.

    Raising it from 8 to 24 steadies each leg's median -- the correction's
    held-out worst-leg error follows 570/sqrt(frames) px (docs/RESEARCH_LOG.md)
    -- but it also triples how long a user whose frames keep getting rejected
    would sit on one instruction with no escape.
    """
    session = PoseRobustnessSession(MonitorGeometry.from_config(ScreenConfig()), settle_seconds=0.0)
    session.neutral_pose = (0.0, 0.0)
    session.neutral_roll = 0.0
    session.neutral_translation = (0.0, 0.0, 600.0)
    session.step_index = next(
        index for index, step in enumerate(session.steps) if step.pose.key == "left"
    )
    session.settling = False
    started = session._phase_started

    def turn(sequence: int, now: float) -> None:
        session.update(
            replace(
                _vision_result(sequence),
                head_pose=HeadPose(yaw=-12.0, pitch=0.0, tz=600.0, confidence=1.0),
            ),
            now=now,
        )

    for index in range(session._RELIEF_MIN_SAMPLES):
        turn(index + 1, started + 0.1 * (index + 1))
    assert session.step.key == "left"
    assert len(session._points) == session._RELIEF_MIN_SAMPLES
    assert session._RELIEF_MIN_SAMPLES < session.min_samples

    # Still short of min_samples, but well past the relief window.
    turn(500, started + PoseRobustnessSession._RELIEF_SECONDS + 1.0)

    assert session.step.key != "left"


def _six_state_frames(roll_gain: float, interaction_gain: float) -> list[PoseCalibrationFrame]:
    # Turning the head rolls it a little and tilting it turns a little: the
    # real captures show yaw legs at roll -6/+5 deg and a tilt leg at yaw
    # +5 deg. That incidental coupling is what makes the product term
    # identifiable at all -- the legs never *deliberately* combine the two.
    specs = (
        ("center", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("left", -12.0, 0.0, -6.0, 0.0, 0.0, 0.0),
        ("right", 12.0, 0.0, 5.0, 0.0, 0.0, 0.0),
        ("up", 0.0, -9.0, -1.0, 0.0, 0.0, 0.0),
        ("down", 0.0, 9.0, -1.0, 0.0, 0.0, 0.0),
        ("tilt-left", -1.0, 0.0, -10.0, 0.0, 0.0, 0.0),
        ("tilt-right", 5.0, 0.0, 10.0, 0.0, 0.0, 0.0),
        ("shift-left", 0.0, 0.0, 0.0, -30.0, 0.0, 0.0),
        ("shift-right", 0.0, 0.0, 0.0, 30.0, 0.0, 0.0),
        ("shift-up", 0.0, 0.0, 0.0, 0.0, -24.0, 0.0),
        ("shift-down", 0.0, 0.0, 0.0, 0.0, 24.0, 0.0),
        ("near", 0.0, 0.0, 0.0, 0.0, 0.0, -45.0),
        ("far", 0.0, 0.0, 0.0, 0.0, 0.0, 45.0),
    )
    frames = []
    for step, yaw, pitch, roll, head_x, head_y, depth in specs:
        for jitter in (-0.20, -0.08, 0.08, 0.20):
            frame = _pose_frame(
                step, yaw + jitter, pitch - jitter * 0.25, roll, head_x=head_x, head_y=head_y
            )
            values = frame.sample.features.copy()
            values[FEATURE_NAMES.index("head_z")] = 600.0 + depth
            values[FEATURE_NAMES.index("gaze_yaw")] += (
                roll * roll_gain + yaw * roll * interaction_gain
            )
            frames.append(PoseCalibrationFrame(step, replace(frame.sample, features=values)))
    return frames


def test_rotation_interaction_basis_captures_a_combined_turn_and_tilt() -> None:
    """The tilt legs isolate roll on purpose, so the mixed case is unobserved.

    They refuse a tilt taken while the head also turns, which is what makes
    the roll coefficient identifiable -- and also what leaves the combined
    yaw-and-roll case, the one natural head-following actually produces,
    outside anything an additive basis can express. Adding just the three
    rotation products took the head-following benchmark from 84 to 60 px and
    from 76 to 68 px on the two sessions that have a roll leg
    (docs/RESEARCH_LOG.md).
    """
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    features = np.asarray([_pose_feature(x, y) for x, y in targets for _ in range(3)])
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(features, np.repeat(targets, 3, axis=0))
    frames = _six_state_frames(roll_gain=0.30, interaction_gain=0.04)
    target = np.asarray([1280.0, 720.0], dtype=np.float64)

    additive = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, target, basis_order=1
    )
    interacting = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, target, basis_order=3
    )

    assert additive.coefficients.shape == (13, 2)
    assert interacting.coefficients.shape == (16, 2)
    # A frame that turns *and* tilts at once, which no leg ever measured.
    combined = _pose_frame("left", -12.0, 0.0, -14.0).sample.features.copy()
    combined[FEATURE_NAMES.index("head_z")] = 600.0
    combined[FEATURE_NAMES.index("gaze_yaw")] += -14.0 * 0.30 + -12.0 * -14.0 * 0.04
    assert abs(interacting.predict(combined)[0] - 1280.0) < abs(
        additive.predict(combined)[0] - 1280.0
    )
    every = np.asarray([frame.sample.features for frame in frames])
    restored = calibration_model_from_dict(interacting.to_dict())
    assert restored.predict(every) == pytest.approx(interacting.predict(every))


def test_rotation_interactions_need_a_measured_roll_axis() -> None:
    """A session captured before the tilt legs existed has no roll to cross."""
    targets = np.asarray(
        [(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)],
        dtype=np.float64,
    )
    features = np.asarray([_pose_feature(x, y) for x, y in targets for _ in range(3)])
    base = RobustGazeCalibrationModel("neural", local_correction=False)
    base.fit(features, np.repeat(targets, 3, axis=0))
    frames = [
        frame for frame in _six_state_frames(0.3, 0.0) if not frame.step_key.startswith("tilt-")
    ]

    with pytest.raises(ValueError, match="roll"):
        HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, frames, np.asarray([1280.0, 720.0], dtype=np.float64), basis_order=3
        )
