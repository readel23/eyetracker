from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from eyetracker.calibration.camera_extrinsics import (
    _has_forward_screen_intersections,
    estimate_camera_extrinsics,
)
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.session import CalibrationSample
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_point_to_monitor,
    euler_degrees_to_matrix,
)
from eyetracker.vision.head_pose import HeadPoseEvidence, SolvePnPHeadPoseEstimator


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _head_pose_evidence(camera_to_monitor: np.ndarray) -> HeadPoseEvidence:
    rotation_vector, _ = cv2.Rodrigues(camera_to_monitor.T)
    return HeadPoseEvidence(
        np.zeros((len(SolvePnPHeadPoseEstimator.MODEL_POINTS), 2), dtype=np.float64),
        (1280, 720),
        rotation_vector.reshape(3),
        np.asarray([0.0, 0.0, 640.0]),
        0.95,
    )


def test_mirrored_extrinsics_branch_is_rejected_by_ray_cheirality() -> None:
    origins = np.asarray([[0.0, 0.0, 600.0], [20.0, -10.0, 610.0]])
    targets = np.asarray([[-200.0, -100.0, 0.0], [200.0, 100.0, 0.0]])
    forward_directions = np.asarray(
        [_unit(target - origin) for target, origin in zip(targets, origins, strict=True)]
    )

    assert _has_forward_screen_intersections(
        np.eye(3),
        np.asarray([0.0, 160.0, 20.0]),
        origins,
        forward_directions,
        targets,
        np.eye(3),
    )
    assert not _has_forward_screen_intersections(
        np.eye(3),
        np.asarray([0.0, 500.0, -1300.0]),
        origins,
        -forward_directions,
        targets,
        np.eye(3),
    )


def test_extrinsics_are_recovered_from_targets_lens_anchor_and_eye_parallax() -> None:
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    true_rotation_deg = np.asarray([4.0, 14.0, -1.5])
    true_rotation = euler_degrees_to_matrix(true_rotation_deg)
    true_translation = np.asarray([7.0, 171.0, 14.0])
    true_scale = 1.12
    true_bias = euler_degrees_to_matrix(np.asarray([2.0, -3.0, 0.8]))
    samples = []
    lens_frames = []
    center_frames = []
    target_fractions = np.linspace(0.08, 0.92, 5)
    for target_y in target_fractions:
        for target_x in target_fractions:
            x = float(target_x * monitor.pixel_width)
            y = float(target_y * monitor.pixel_height)
            x_mm, y_mm = monitor.pixels_to_millimeters(x, y)
            target = np.asarray([x_mm, y_mm, 0.0])
            for repeat in range(8):
                phase = repeat * np.pi / 4.0 + target_x * 0.3 + target_y * 0.2
                origin = np.asarray(
                    [
                        42.0 * np.sin(phase),
                        -28.0 + 32.0 * np.cos(phase),
                        610.0 + 12.0 * np.sin(phase * 0.7),
                    ]
                )
                expected_camera = _unit(
                    true_rotation.T @ (target - true_translation) - true_scale * origin
                )
                raw = _unit(true_bias.T @ expected_camera)
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        x,
                        y,
                        1.0,
                        0.9,
                        0.0,
                        0.0,
                        0.0,
                        origin[2],
                        origin,
                        raw,
                    )
                )
    for index in range(24):
        origin = np.asarray([15.0 * np.sin(index), -25.0 + 8.0 * np.cos(index), 610.0])
        lens_raw = _unit(true_bias.T @ _unit(-origin))
        lens_frames.append(FoundationFrame(origin, lens_raw, 0.9))
        center_expected = _unit(true_rotation.T @ -true_translation - true_scale * origin)
        center_frames.append(FoundationFrame(origin, _unit(true_bias.T @ center_expected), 0.9))

    estimate = estimate_camera_extrinsics(samples, lens_frames, center_frames, monitor)

    np.testing.assert_allclose(estimate.monitor.camera_offset_mm, true_translation, atol=3.0)
    np.testing.assert_allclose(estimate.monitor.camera_rotation_deg, true_rotation_deg, atol=1.0)
    assert estimate.monitor.camera_origin_scale == pytest.approx(true_scale, abs=0.03)
    assert estimate.residual_p95_mm < 2.0
    assert estimate.confidence > 0.75
    assert estimate.center_observation_count == len(center_frames)
    assert estimate.observation_count == len(samples) + len(center_frames)
    probe_eye = np.asarray([18.0, -31.0, 625.0])
    expected_world = true_translation + true_rotation @ (probe_eye * true_scale)
    np.testing.assert_allclose(
        camera_point_to_monitor(probe_eye, estimate.monitor),
        expected_world,
        atol=8.0,
    )

    with pytest.raises(ValueError, match="screen-center observations"):
        estimate_camera_extrinsics(samples, lens_frames, [], monitor)


def test_extrinsics_reject_unobservable_eye_origin_motion() -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    origin = np.asarray([0.0, -25.0, 610.0])
    samples = []
    for y in np.linspace(0.1, 0.9, 3):
        for x in np.linspace(0.1, 0.9, 3):
            target_x = float(x * monitor.pixel_width)
            target_y = float(y * monitor.pixel_height)
            x_mm, y_mm = monitor.pixels_to_millimeters(target_x, target_y)
            direction = _unit(np.asarray([x_mm, y_mm, 0.0]) - origin)
            for _ in range(5):
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        target_x,
                        target_y,
                        1.0,
                        0.9,
                        0.0,
                        0.0,
                        0.0,
                        origin[2],
                        origin.copy(),
                        direction,
                    )
                )
    lens_frames = [FoundationFrame(origin, _unit(-origin), 0.9) for _ in range(12)]
    center_frames = [FoundationFrame(origin, _unit(-origin), 0.9) for _ in range(12)]

    with pytest.raises(ValueError, match="eye-origin parallax"):
        estimate_camera_extrinsics(samples, lens_frames, center_frames, monitor)


def test_guided_translation_axes_decouple_camera_pitch_from_eye_height() -> None:
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    true_rotation_deg = np.asarray([3.0, 11.0, -2.0])
    true_rotation = euler_degrees_to_matrix(true_rotation_deg)
    true_translation = np.asarray([6.0, 165.0, 18.0])
    true_scale = 1.0
    true_bias = euler_degrees_to_matrix(np.asarray([1.5, -2.5, 0.0]))
    samples: list[CalibrationSample] = []
    for target_y in np.linspace(0.1, 0.9, 3):
        for target_x in np.linspace(0.1, 0.9, 3):
            x = float(target_x * monitor.pixel_width)
            y = float(target_y * monitor.pixel_height)
            x_mm, y_mm = monitor.pixels_to_millimeters(x, y)
            target = np.asarray([x_mm, y_mm, 0.0])
            for repeat in range(6):
                origin = np.asarray([8.0 * np.sin(repeat), -30.0 + 5.0 * np.cos(repeat), 640.0])
                expected = _unit(
                    true_rotation.T @ (target - true_translation) - true_scale * origin
                )
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        x,
                        y,
                        1.0,
                        0.95,
                        0.0,
                        0.0,
                        0.0,
                        origin[2],
                        origin,
                        _unit(true_bias.T @ expected),
                    )
                )
    neutral = np.asarray([2.0, -30.0, 640.0])
    world_offsets = {
        "neutral": np.zeros(3),
        # The user does not translate on a perfect rail: horizontal movement
        # includes opposite depth leakage. It must remain a consistency check,
        # not rotate the camera away from the independently screen-facing pose.
        "left": np.asarray([-32.0, 0.0, 12.0]),
        "right": np.asarray([32.0, 0.0, -12.0]),
        "up": np.asarray([0.0, -25.0, 0.0]),
        "down": np.asarray([0.0, 25.0, 0.0]),
        "near": np.asarray([0.0, 0.0, -35.0]),
        "far": np.asarray([0.0, 0.0, 35.0]),
    }
    center_x, center_y = monitor.pixel_width / 2.0, monitor.pixel_height / 2.0
    for step, world_offset in world_offsets.items():
        for repeat in range(8):
            jitter_world = np.asarray([0.2 * np.sin(repeat), 0.2 * np.cos(repeat), 0.0])
            origin = neutral + true_rotation.T @ (world_offset + jitter_world) / true_scale
            expected = _unit(true_rotation.T @ -true_translation - true_scale * origin)
            samples.append(
                CalibrationSample(
                    np.zeros(len(FEATURE_NAMES)),
                    center_x,
                    center_y,
                    1.0,
                    0.95,
                    0.0,
                    0.0,
                    0.0,
                    origin[2],
                    origin,
                    _unit(true_bias.T @ expected),
                    geometry_motion_step=step,
                )
            )
    lens_frames = []
    center_frames = []
    for repeat in range(16):
        origin = neutral + np.asarray([0.1 * np.sin(repeat), 0.1 * np.cos(repeat), 0.0])
        lens_frames.append(FoundationFrame(origin, _unit(true_bias.T @ _unit(-origin)), 0.95))
        center_expected = _unit(true_rotation.T @ -true_translation - true_scale * origin)
        center_frames.append(
            FoundationFrame(
                origin,
                _unit(true_bias.T @ center_expected),
                0.95,
                _head_pose_evidence(true_rotation),
            )
        )

    measured_anchor = true_translation + np.asarray([2.0, -3.0, 1.0])
    estimate = estimate_camera_extrinsics(
        samples,
        lens_frames,
        center_frames,
        monitor,
        camera_anchor_mm=measured_anchor,
    )

    np.testing.assert_allclose(estimate.monitor.camera_rotation_deg, true_rotation_deg, atol=0.5)
    np.testing.assert_array_equal(estimate.monitor.camera_offset_mm, measured_anchor)
    assert estimate.monitor.camera_origin_scale == true_scale
    assert estimate.split_rotation_deg < 1.0
    assert estimate.split_scale_relative < 0.05
    assert estimate.guided_axis_disagreement_deg > 5.0
    assert estimate.position_source == "measured-monitor-mount"
    assert estimate.monitor.camera_geometry_source.startswith("measured-mount+")
    assert estimate.unconstrained_translation_mm is not None
    np.testing.assert_allclose(estimate.unconstrained_translation_mm, true_translation, atol=5.0)
    assert estimate.anchor_disagreement_mm == pytest.approx(np.sqrt(14.0), abs=2.0)

    anchor_keys = []
    for sample in samples:
        if sample.geometry_motion_step:
            continue
        key = (sample.target_x, sample.target_y)
        if key not in anchor_keys and len(anchor_keys) < 5:
            anchor_keys.append(key)
    screen_anchors = [
        sample
        for sample in samples
        if not sample.geometry_motion_step and (sample.target_x, sample.target_y) in anchor_keys
    ]
    automatic = estimate_camera_extrinsics(
        samples,
        lens_frames,
        center_frames,
        monitor,
        camera_anchor_mm=None,
        screen_anchor_samples=screen_anchors,
    )
    assert automatic.position_source == "automatic-five-screen-anchor"
    assert automatic.monitor.camera_geometry_source == "automatic-five-anchor-head-pose"
    assert automatic.screen_anchor_observation_count == len(screen_anchors)
    np.testing.assert_allclose(automatic.monitor.camera_offset_mm, true_translation, atol=5.0)
    np.testing.assert_allclose(automatic.monitor.gaze_bias_rotation, true_bias, atol=0.02)

    # A person's face can have a different metric scale than the canonical
    # solvePnP model.  Preserve every measured direction and physical target,
    # but make the raw eye origins 1/1.35 as large.  The combined five-anchor
    # + XYZ-parallax solve must recover that scale instead of moving the camera
    # along Z to hide a 15-20 cm distance error.
    personal_scale = 1.35

    def scaled_sample(sample: CalibrationSample) -> CalibrationSample:
        return replace(
            sample,
            gaze_origin=np.asarray(sample.gaze_origin) / personal_scale,
            neural_raw_gaze_origin=(
                None
                if sample.neural_raw_gaze_origin is None
                else np.asarray(sample.neural_raw_gaze_origin) / personal_scale
            ),
        )

    scaled_samples = [scaled_sample(sample) for sample in samples]
    scaled_screen_anchors = [scaled_sample(sample) for sample in screen_anchors]
    scaled_lens_frames = [
        replace(frame, origin=np.asarray(frame.origin) / personal_scale) for frame in lens_frames
    ]
    scaled_center_frames = [
        replace(frame, origin=np.asarray(frame.origin) / personal_scale) for frame in center_frames
    ]
    scaled_automatic = estimate_camera_extrinsics(
        scaled_samples,
        scaled_lens_frames,
        scaled_center_frames,
        monitor,
        screen_anchor_samples=scaled_screen_anchors,
    )
    assert scaled_automatic.monitor.camera_origin_scale == pytest.approx(personal_scale, abs=0.03)
    np.testing.assert_allclose(
        scaled_automatic.monitor.camera_offset_mm, true_translation, atol=5.0
    )
    np.testing.assert_allclose(
        camera_point_to_monitor(neutral / personal_scale, scaled_automatic.monitor),
        true_translation + true_rotation @ neutral,
        atol=7.0,
    )
    assert scaled_automatic.split_scale_relative < 0.05

    scaled_measured_mount = estimate_camera_extrinsics(
        scaled_samples,
        scaled_lens_frames,
        scaled_center_frames,
        monitor,
        camera_anchor_mm=true_translation,
        screen_anchor_samples=scaled_screen_anchors,
    )
    np.testing.assert_array_equal(scaled_measured_mount.monitor.camera_offset_mm, true_translation)
    assert scaled_measured_mount.monitor.camera_origin_scale == pytest.approx(
        personal_scale, abs=0.03
    )

    # personal_face_scale_known=True: a direct geometric measurement (the
    # iris-anchored automatic_intrinsics.personal_face_scale, applied to every
    # gaze_origin upstream via CameraIntrinsics.face_scale before these
    # samples were ever produced) is already active, so this solver must not
    # attempt its own, noisier, gaze-residual-based rediscovery of the same
    # 1.35x factor -- even though the same evidence that made it observable
    # two calls above (five screen anchors + guided parallax) is still
    # present here. It should instead trust the already-scaled origins and
    # leave scale at 1.0, both in the free-XYZ and measured-mount branches.
    scale_already_known = estimate_camera_extrinsics(
        scaled_samples,
        scaled_lens_frames,
        scaled_center_frames,
        monitor,
        screen_anchor_samples=scaled_screen_anchors,
        personal_face_scale_known=True,
    )
    assert scale_already_known.monitor.camera_origin_scale == 1.0

    measured_mount_scale_already_known = estimate_camera_extrinsics(
        scaled_samples,
        scaled_lens_frames,
        scaled_center_frames,
        monitor,
        camera_anchor_mm=true_translation,
        screen_anchor_samples=scaled_screen_anchors,
        personal_face_scale_known=True,
    )
    assert measured_mount_scale_already_known.monitor.camera_origin_scale == 1.0

    foundation_only = estimate_camera_extrinsics(
        (),
        lens_frames,
        center_frames,
        monitor,
        screen_anchor_samples=screen_anchors,
    )
    assert foundation_only.monitor.camera_geometry_source == "automatic-five-anchor-head-pose"
    assert foundation_only.monitor.camera_origin_scale == 1.0
    np.testing.assert_allclose(foundation_only.monitor.camera_offset_mm, true_translation, atol=5.0)
    np.testing.assert_allclose(
        foundation_only.monitor.camera_rotation_deg, true_rotation_deg, atol=0.5
    )


def test_guided_extrinsics_exclude_edge_ray_error_from_camera_xyz() -> None:
    """A biased screen edge must not define camera XYZ."""
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    true_rotation = euler_degrees_to_matrix(np.asarray([2.0, 12.0, -1.0]))
    true_translation = np.asarray([5.0, 170.0, 12.0])
    true_scale = 1.0
    center_x, center_y = monitor.pixel_width / 2.0, monitor.pixel_height / 2.0
    samples: list[CalibrationSample] = []
    for y in np.linspace(0.1, 0.9, 3):
        for x in np.linspace(0.1, 0.9, 3):
            target_x, target_y = x * monitor.pixel_width, y * monitor.pixel_height
            target = np.asarray([*monitor.pixels_to_millimeters(target_x, target_y), 0.0])
            for repeat in range(6):
                origin = np.asarray([repeat - 3.0, -25.0, 620.0])
                direction = _unit(
                    true_rotation.T @ (target - true_translation) - true_scale * origin
                )
                # Deliberately corrupt one edge target. Robust XYZ must remain
                # observable; the later independent RAW P95 gate owns rejection.
                if x < 0.2:
                    direction = _unit(direction + np.asarray([0.0, 0.16, 0.0]))
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        target_x,
                        target_y,
                        1.0,
                        0.95,
                        0.0,
                        0.0,
                        0.0,
                        origin[2],
                        origin,
                        direction,
                    )
                )
    neutral = np.asarray([0.0, -25.0, 620.0])
    for step, offset in {
        "neutral": np.zeros(3),
        "left": np.asarray([-35.0, 0.0, 0.0]),
        "right": np.asarray([35.0, 0.0, 0.0]),
        "up": np.asarray([0.0, -25.0, 0.0]),
        "down": np.asarray([0.0, 25.0, 0.0]),
        "near": np.asarray([0.0, 0.0, -35.0]),
        "far": np.asarray([0.0, 0.0, 35.0]),
    }.items():
        for repeat in range(8):
            origin = neutral + true_rotation.T @ offset / true_scale
            expected = _unit(true_rotation.T @ -true_translation - true_scale * origin)
            samples.append(
                CalibrationSample(
                    np.zeros(len(FEATURE_NAMES)),
                    center_x,
                    center_y,
                    1.0,
                    0.95,
                    0.0,
                    0.0,
                    0.0,
                    origin[2],
                    origin,
                    expected,
                    geometry_motion_step=step,
                )
            )
    lens_frames = []
    center_frames = []
    evidence = _head_pose_evidence(true_rotation)
    for _ in range(16):
        lens_frames.append(FoundationFrame(neutral, _unit(-neutral), 0.95))
        center_direction = _unit(true_rotation.T @ -true_translation - true_scale * neutral)
        center_frames.append(FoundationFrame(neutral, center_direction, 0.95, evidence))

    estimate = estimate_camera_extrinsics(samples, lens_frames, center_frames, monitor)

    assert estimate.residual_p95_mm < 2.0
    np.testing.assert_allclose(estimate.monitor.camera_rotation_deg, [2.0, 12.0, -1.0], atol=0.5)
    np.testing.assert_allclose(estimate.monitor.camera_offset_mm, true_translation, atol=5.0)
    assert estimate.monitor.camera_origin_scale == 1.0
