from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.pose_benchmark import PoseCalibrationFrame
from eyetracker.calibration.session import CalibrationSample
from eyetracker.config import ScreenConfig
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.gaze.pose_consistency import (
    PoseConsistentRayCorrector,
    stabilization_is_safe,
)
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import FaceObservation, HeadPose


def _frames(phase: float, monitor: MonitorGeometry | None = None) -> list[PoseCalibrationFrame]:
    specs = (
        ("center", 0.0, 0.0, 0.0, 0.0, 600.0),
        ("left", -22.0, 0.0, 0.0, 0.0, 600.0),
        ("right", 22.0, 0.0, 0.0, 0.0, 600.0),
        ("up", 0.0, -15.0, 0.0, 0.0, 600.0),
        ("down", 0.0, 15.0, 0.0, 0.0, 600.0),
        ("shift-left", 0.0, 0.0, -42.0, 0.0, 600.0),
        ("shift-right", 0.0, 0.0, 42.0, 0.0, 600.0),
        ("shift-up", 0.0, 0.0, 0.0, -32.0, 600.0),
        ("shift-down", 0.0, 0.0, 0.0, 32.0, 600.0),
        ("near", 0.0, 0.0, 0.0, 0.0, 560.0),
        ("far", 0.0, 0.0, 0.0, 0.0, 640.0),
    )
    frames: list[PoseCalibrationFrame] = []
    for step, nominal_yaw, nominal_pitch, nominal_x, nominal_y, nominal_z in specs:
        for index in range(7):
            jitter = math.sin(index * 1.7 + phase) * 0.35
            yaw = nominal_yaw + jitter
            pitch = nominal_pitch - jitter * 0.4
            head_x = nominal_x + jitter * 1.5
            head_y = nominal_y - jitter
            head_z = nominal_z + jitter * 0.8
            origin = np.asarray([head_x, head_y, head_z], dtype=np.float64)
            expected = normalize_vector(
                -origin
                if monitor is None
                else monitor.gaze_bias_rotation.T
                @ (
                    euler_degrees_to_matrix(monitor.camera_rotation_deg).T
                    @ (-monitor.camera_offset_mm)
                    - origin * monitor.camera_origin_scale
                )
            )
            expected_pitch, expected_yaw = gaze_vector_to_angles(expected)
            # Deliberately emulate asymmetric model pose leakage. The target
            # remains the monitor center throughout.
            leaked_pitch = (
                math.degrees(expected_pitch)
                + 0.43 * pitch
                + (0.018 if head_y >= 0.0 else 0.025) * head_y
                + (0.021 if head_z >= 600.0 else 0.028) * (head_z - 600.0)
                + 0.8
            )
            leaked_yaw = (
                math.degrees(expected_yaw)
                - (0.54 if yaw >= 0.0 else 0.46) * yaw
                + 0.022 * head_x
                - 0.008 * (head_z - 600.0)
                - 0.6
            )
            direction = gaze_angles_to_vector(math.radians(leaked_pitch), math.radians(leaked_yaw))
            features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            for name, value in {
                "gaze_yaw": leaked_yaw,
                "gaze_pitch": leaked_pitch,
                "gaze_vector_x": direction[0],
                "gaze_vector_y": direction[1],
                "gaze_vector_z": direction[2],
                "head_yaw": yaw,
                "head_pitch": pitch,
                "head_x": head_x,
                "head_y": head_y,
                "head_z": head_z,
                "face_center_x_normalized": head_x / 900.0,
                "face_center_y_normalized": head_y / 700.0,
            }.items():
                features[FEATURE_NAMES.index(name)] = value
            sample = CalibrationSample(
                features=features,
                target_x=960.0,
                target_y=540.0,
                weight=1.0,
                confidence=1.0,
                head_yaw=yaw,
                head_pitch=pitch,
                head_roll=0.0,
                head_distance_mm=head_z,
                gaze_origin=origin,
                gaze_direction=direction,
            )
            frames.append(PoseCalibrationFrame(step, sample))
    return frames


def test_pose_consistent_ray_corrector_generalizes_to_independent_pass() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(
            pixel_width=1920,
            pixel_height=1080,
            physical_width_mm=531.0,
            physical_height_mm=299.0,
            camera_placement="custom",
            camera_offset_x_mm=0.0,
            camera_offset_y_mm=0.0,
            camera_offset_z_mm=0.0,
        )
    )
    training = _frames(0.1)
    independent = _frames(0.9)
    corrector = PoseConsistentRayCorrector.fit_from_frames(training, monitor)
    before = PoseConsistentRayCorrector.center_error_metrics(independent, monitor)
    after = PoseConsistentRayCorrector.center_error_metrics(independent, monitor, corrector)

    assert before[2] > 250.0
    assert "head_z" in corrector.state_feature_names
    assert after[0] < before[0] * 0.08
    assert after[1] < before[1] * 0.08
    assert after[2] < 20.0

    restored = PoseConsistentRayCorrector.from_dict(corrector.to_dict())
    sample = independent[8].sample
    np.testing.assert_allclose(
        restored.correct_feature_direction(sample.features, sample.gaze_direction),
        corrector.correct_feature_direction(sample.features, sample.gaze_direction),
    )


def _add_independent_roll_leakage(
    frames: list[PoseCalibrationFrame], phase: float
) -> list[PoseCalibrationFrame]:
    result: list[PoseCalibrationFrame] = []
    for index, frame in enumerate(frames):
        roll = 13.0 * math.sin(index * 0.71 + phase)
        pitch, yaw = gaze_vector_to_angles(frame.sample.gaze_direction)
        leaked_direction = gaze_angles_to_vector(
            pitch + math.radians(0.31 * roll),
            yaw - math.radians(0.24 * roll),
        )
        features = frame.sample.features.copy()
        for name, value in {
            "head_roll": roll,
            "gaze_pitch": math.degrees(pitch) + 0.31 * roll,
            "gaze_yaw": math.degrees(yaw) - 0.24 * roll,
            "gaze_vector_x": leaked_direction[0],
            "gaze_vector_y": leaked_direction[1],
            "gaze_vector_z": leaked_direction[2],
        }.items():
            features[FEATURE_NAMES.index(name)] = value
        result.append(
            replace(
                frame,
                sample=replace(
                    frame.sample,
                    features=features,
                    head_roll=roll,
                    gaze_direction=leaked_direction,
                ),
            )
        )
    return result


def test_pose_corrector_models_independently_observed_roll_leakage() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_y_mm=0.0)
    )
    training = _add_independent_roll_leakage(_frames(0.2), 0.1)
    independent = _add_independent_roll_leakage(_frames(1.0), 1.3)

    corrector = PoseConsistentRayCorrector.fit_from_frames(training, monitor)
    before = PoseConsistentRayCorrector.center_error_metrics(independent, monitor)
    after = PoseConsistentRayCorrector.center_error_metrics(independent, monitor, corrector)

    assert "head_roll" in corrector.state_feature_names
    assert after[1] < before[1] * 0.20
    assert after[2] < 30.0


def test_expression_frames_are_not_used_as_pose_labels() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_y_mm=0.0)
    )
    frames = _frames(0.2)
    poisoned = frames[0].sample
    poison_direction = gaze_angles_to_vector(0.4, -0.4)
    for key in ("eyes-wide", "mouth-move"):
        frames.extend(
            PoseCalibrationFrame(
                key,
                CalibrationSample(
                    features=poisoned.features,
                    target_x=poisoned.target_x,
                    target_y=poisoned.target_y,
                    weight=1.0,
                    confidence=1.0,
                    head_yaw=0.0,
                    head_pitch=0.0,
                    head_roll=0.0,
                    head_distance_mm=600.0,
                    gaze_origin=poisoned.gaze_origin,
                    gaze_direction=poison_direction,
                ),
            )
            for _ in range(20)
        )
    corrector = PoseConsistentRayCorrector.fit_from_frames(frames, monitor)
    metrics = PoseConsistentRayCorrector.center_error_metrics(frames, monitor, corrector)

    assert "eyes-wide" not in metrics[3]
    assert "mouth-move" not in metrics[3]


def test_expected_center_ray_accounts_for_existing_bias_rotation() -> None:
    base = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_y_mm=0.0)
    )
    monitor = replace(
        base,
        camera_rotation_deg=np.asarray([2.0, 7.0, -1.0]),
        gaze_bias_rotation=euler_degrees_to_matrix(np.asarray([4.0, -3.0, 0.5])),
        camera_origin_scale=1.25,
    )
    training = _frames(0.3, monitor)
    independent = _frames(1.1, monitor)
    corrector = PoseConsistentRayCorrector.fit_from_frames(training, monitor)
    before = PoseConsistentRayCorrector.center_error_metrics(independent, monitor)
    after = PoseConsistentRayCorrector.center_error_metrics(independent, monitor, corrector)

    assert after[2] < 25.0
    assert after[1] < before[1] * 0.10


def test_pose_correction_updates_both_eye_directions_without_moving_origins() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_y_mm=0.0)
    )
    corrector = PoseConsistentRayCorrector.fit_from_frames(_frames(0.2), monitor)
    left_origin = np.asarray([-32.0, -35.0, 620.0])
    right_origin = np.asarray([32.0, -35.0, 620.0])
    left_direction = normalize_vector(np.asarray([0.05, 0.02, -1.0]))
    right_direction = normalize_vector(np.asarray([-0.04, 0.02, -1.0]))
    fused = normalize_vector(left_direction + right_direction)
    gaze = GazePrediction(
        0.0,
        0.0,
        fused,
        0.9,
        GazeRay(np.asarray([0.0, -35.0, 620.0]), fused),
        1.0,
        "synthetic",
        left_eye_ray=GazeRay(left_origin, left_direction),
        right_eye_ray=GazeRay(right_origin, right_direction),
        left_eye_gaze_confidence=0.9,
        right_eye_gaze_confidence=0.8,
        per_eye_source="synthetic-binocular",
    )
    landmarks = np.zeros((478, 3), dtype=np.float64)
    landmarks[[33, 133, 362, 263], :2] = np.asarray(
        [[0.35, 0.47], [0.45, 0.47], [0.55, 0.47], [0.65, 0.47]]
    )
    face = FaceObservation(landmarks, landmarks.copy(), 1.0)
    pose = HeadPose(yaw=18.0, pitch=-7.0, confidence=1.0)

    result = corrector.correct_prediction(gaze, pose, face)

    assert result.left_eye_ray is not None
    assert result.right_eye_ray is not None
    np.testing.assert_allclose(result.left_eye_ray.origin, left_origin)
    np.testing.assert_allclose(result.right_eye_ray.origin, right_origin)
    assert not np.allclose(result.left_eye_ray.direction, left_direction)
    assert not np.allclose(result.right_eye_ray.direction, right_direction)
    assert result.per_eye_source == "synthetic-binocular"


def test_stabilization_ceilings_are_absolute_and_refuse_a_large_improvement() -> None:
    """Pins the behaviour that keeps this stage off on high-leak sessions.

    Measured on a real run: the uncorrected ray carried a 321 px worst-stage
    and 366 px P95 pose leak, and the cross-validated correction cut those to
    139 px and 184 px -- still outside the 140/180 px ceilings, so it is
    refused and the 321 px stays. Making the ceilings relative to the
    uncorrected ray does admit it, and was reverted because end-to-end replay
    showed no net benefit (docs/RESEARCH_LOG.md). This test exists so that
    trade is a deliberate, visible choice rather than an accident.
    """
    baseline = (62.0, 366.0, 321.0)
    candidate = (66.0, 184.0, 139.0)

    assert not stabilization_is_safe(
        baseline,
        candidate,
        required_gain=0.10,
        regression_tolerance=0.05,
        p95_limit_px=180.0,
        stage_limit_px=140.0,
    )
    assert stabilization_is_safe(
        baseline,
        candidate,
        required_gain=0.10,
        regression_tolerance=0.05,
        p95_limit_px=max(180.0, baseline[1]),
        stage_limit_px=max(140.0, baseline[2]),
    )


def test_stabilization_still_refuses_to_push_a_clean_ray_past_the_ceiling() -> None:
    """A ray already inside the release bar may not be dragged outside it."""
    baseline = (39.0, 82.0, 44.0)
    candidate = (30.0, 190.0, 150.0)

    assert not stabilization_is_safe(
        baseline,
        candidate,
        required_gain=0.10,
        regression_tolerance=0.05,
        p95_limit_px=180.0,
        stage_limit_px=140.0,
    )


def test_stabilization_refuses_a_correction_that_regresses_any_metric() -> None:
    baseline = (62.0, 366.0, 321.0)
    regressed_median = (90.0, 150.0, 120.0)

    assert not stabilization_is_safe(
        baseline,
        regressed_median,
        required_gain=0.10,
        regression_tolerance=0.05,
        p95_limit_px=180.0,
        stage_limit_px=140.0,
    )


def test_stabilization_requires_a_material_gain_not_merely_no_regression() -> None:
    baseline = (60.0, 200.0, 150.0)
    barely_better = (59.0, 198.0, 149.0)

    assert not stabilization_is_safe(
        baseline,
        barely_better,
        required_gain=0.10,
        regression_tolerance=0.05,
        p95_limit_px=180.0,
        stage_limit_px=140.0,
    )
