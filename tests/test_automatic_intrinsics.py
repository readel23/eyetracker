from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    estimate_automatic_intrinsics,
)
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator


def _synthetic_observations(noise_px: float = 0.25) -> list[IntrinsicsObservation]:
    matrix = np.asarray([[930.0, 0.0, 638.0], [0.0, 918.0, 361.0], [0.0, 0.0, 1.0]])
    observations = []
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            rotation = np.radians(np.asarray([pitch, yaw, 1.5 * np.sin(row + column)]))
            translation = np.asarray(
                [55.0 * np.sin(column), 38.0 * np.cos(row), 590.0 + 25.0 * np.sin(row + column)]
            )
            points, _ = cv2.projectPoints(
                SolvePnPHeadPoseEstimator.MODEL_POINTS,
                rotation,
                translation,
                matrix,
                np.zeros(5),
            )
            rng = np.random.default_rng(row * 10 + column)
            points = points.reshape(-1, 2) + rng.normal(
                0.0, noise_px, (len(SolvePnPHeadPoseEstimator.MODEL_POINTS), 2)
            )
            facial_rotation, _ = cv2.Rodrigues(rotation)
            observations.append(
                IntrinsicsObservation(
                    points,
                    (1280, 720),
                    yaw,
                    pitch,
                    np.mean(points, axis=0) / np.asarray([1280.0, 720.0]),
                    facial_rotation,
                )
            )
    return observations


def test_multiview_face_intrinsics_recovers_stable_pinhole_model() -> None:
    estimate = estimate_automatic_intrinsics(_synthetic_observations(), camera_index=3)

    assert estimate.intrinsics.camera_index == 3
    assert estimate.intrinsics.source == "automatic-face-pinhole"
    assert estimate.intrinsics.confidence == estimate.confidence
    assert estimate.rms_px < 0.5
    assert estimate.p95_view_rms_px < 0.7
    assert estimate.split_focal_difference_relative < 0.05
    assert estimate.cross_holdout_p95_px < 0.7
    assert estimate.principal_point_uncertainty_px < 30.0
    assert estimate.rotation_agreement_p95_deg < 1.0
    assert abs(estimate.intrinsics.matrix[0, 0] - 930.0) < 35.0
    assert abs(estimate.intrinsics.matrix[1, 1] - 918.0) < 35.0
    np.testing.assert_array_equal(estimate.intrinsics.distortion, np.zeros(5))


def test_multiview_face_intrinsics_constrains_the_principal_point_to_the_image_centre() -> None:
    """A face only covers the image centre, where the principal point is not
    identifiable and merely absorbs landmark noise. It must stay pinned to the
    geometric centre so focal length remains well conditioned, even when the
    synthetic truth is deliberately offset from it (638/361 here)."""
    estimate = estimate_automatic_intrinsics(_synthetic_observations(), camera_index=3)

    assert estimate.intrinsics.matrix[0, 2] == pytest.approx(1280.0 / 2.0)
    assert estimate.intrinsics.matrix[1, 2] == pytest.approx(720.0 / 2.0)
    # A pinned parameter has no fitted spread, so it must not keep contributing
    # a penalty term that would silently inflate the reported confidence.
    assert estimate.principal_point_uncertainty_px == pytest.approx(0.0)


def test_intrinsics_ignore_non_rigid_eye_and_jaw_shape_mismatch() -> None:
    observations = []
    # The chin and eye corners vary with identity, eyelid motion and tracking
    # state.  A camera model must not bend to explain those non-rigid points.
    non_rigid = np.asarray([2, 3, 4, 5, 6])
    base = _synthetic_observations()
    for index, item in enumerate(base):
        points = item.landmark_points_px.copy()
        phase = index / max(len(base) - 1, 1)
        points[non_rigid, 0] += 7.0 + 5.0 * np.sin(phase * np.pi * 2.0)
        points[non_rigid, 1] += np.asarray([10.0, -5.0, 4.0, -7.0, 8.0])
        observations.append(
            IntrinsicsObservation(
                points,
                item.frame_size_px,
                item.yaw_deg,
                item.pitch_deg,
                item.face_center_normalized,
                item.facial_rotation_matrix,
            )
        )

    estimate = estimate_automatic_intrinsics(observations, camera_index=0)

    assert estimate.rms_px < 0.5
    assert estimate.p95_view_rms_px < 0.7
    assert abs(estimate.intrinsics.matrix[0, 0] - 930.0) < 35.0
    assert abs(estimate.intrinsics.matrix[1, 1] - 918.0) < 35.0


def test_multiview_face_intrinsics_rejects_unobservable_pose_coverage() -> None:
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg * 0.1,
            item.pitch_deg * 0.1,
            item.face_center_normalized,
            item.facial_rotation_matrix,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="under-observed"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def test_multiview_face_intrinsics_rejects_unobservable_principal_point() -> None:
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg,
            item.pitch_deg,
            np.asarray([0.5, 0.5]),
            item.facial_rotation_matrix,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="principal point is under-observed"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def test_multiview_face_intrinsics_rejects_independent_rotation_disagreement() -> None:
    wrong_rotation, _ = cv2.Rodrigues(np.asarray([0.9, 0.0, 0.0]))
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg,
            item.pitch_deg,
            item.face_center_normalized,
            wrong_rotation,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="independent facial rotation"):
        estimate_automatic_intrinsics(observations, camera_index=0)
