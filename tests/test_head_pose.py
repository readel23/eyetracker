from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.head_pose import (
    SolvePnPHeadPoseEstimator,
    rotation_from_facial_transformation,
)
from eyetracker.vision.models import FaceObservation


def _synthetic_face(
    noise_px: float = 0.0,
    *,
    matrix: np.ndarray | None = None,
    translation: np.ndarray | None = None,
    face_scale: float = 1.0,
) -> FaceObservation:
    width, height = 1280, 720
    if matrix is None:
        matrix = np.asarray(
            [[1280.0, 0.0, width / 2.0], [0.0, 1280.0, height / 2.0], [0.0, 0.0, 1.0]]
        )
    rotation = np.asarray([[0.04], [0.12], [-0.02]], dtype=np.float64)
    if translation is None:
        translation = np.asarray([[10.0], [-5.0], [650.0]], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        SolvePnPHeadPoseEstimator.MODEL_POINTS * face_scale,
        rotation,
        translation,
        matrix,
        np.zeros(4),
    )
    pixels = np.zeros((478, 3), dtype=np.float64)
    selected = projected.reshape(-1, 2)
    if noise_px:
        selected = selected.copy()
        selected[0] += np.asarray([noise_px, -noise_px])
    pixels[SolvePnPHeadPoseEstimator.LANDMARK_INDICES, :2] = selected
    normalized = pixels.copy()
    normalized[:, 0] /= width
    normalized[:, 1] /= height
    return FaceObservation(normalized, pixels, 0.95)


def test_head_pose_uses_reprojection_quality_for_confidence() -> None:
    estimator = SolvePnPHeadPoseEstimator()
    clean = estimator.estimate(_synthetic_face(), (1280, 720))
    noisy = estimator.estimate(_synthetic_face(30.0), (1280, 720))

    assert clean.tz == pytest.approx(650.0, rel=0.02)
    assert clean.confidence > 0.94
    assert noisy.confidence < clean.confidence
    expected_rotation, _ = cv2.Rodrigues(np.asarray([[0.04], [0.12], [-0.02]], dtype=np.float64))
    expected_yaw, expected_pitch, expected_roll = rotation_matrix_to_euler_degrees(
        expected_rotation
    )
    assert clean.yaw == pytest.approx(expected_yaw, abs=0.1)
    assert clean.pitch == pytest.approx(expected_pitch, abs=0.1)
    assert clean.roll == pytest.approx(expected_roll, abs=0.1)


def test_non_rigid_chin_and_eye_contours_do_not_bias_metric_pose() -> None:
    clean_face = _synthetic_face()
    moved_pixels = clean_face.landmarks_pixels.copy()
    rigid = set(SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS.tolist())
    non_rigid = [
        landmark
        for position, landmark in enumerate(SolvePnPHeadPoseEstimator.LANDMARK_INDICES)
        if position not in rigid
    ]
    moved_pixels[non_rigid, :2] += np.asarray([18.0, 24.0])
    moved_face = FaceObservation(
        clean_face.landmarks_normalized,
        moved_pixels,
        clean_face.confidence,
    )

    clean = SolvePnPHeadPoseEstimator().estimate(clean_face, (1280, 720))
    moved = SolvePnPHeadPoseEstimator().estimate(moved_face, (1280, 720))

    np.testing.assert_allclose(moved.translation_vector, clean.translation_vector, atol=1e-5)
    np.testing.assert_allclose(moved.rotation_vector, clean.rotation_vector, atol=1e-5)


def _make_intrinsics(face_scale: float) -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_index=0,
        calibration_width=1280,
        calibration_height=720,
        matrix=np.asarray([[1280.0, 0.0, 640.0], [0.0, 1280.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(5),
        rms_error=0.5,
        image_count=36,
        source="automatic-face-pinhole",
        face_scale=face_scale,
    )


def test_unscaled_model_biases_distance_for_a_larger_than_canonical_face() -> None:
    """A user whose face is genuinely 15% larger than the canonical model,
    viewed with no face_scale correction (today's live default until a
    personal_face_scale has been calibrated and applied), should solve to a
    distance biased below the true one -- solvePnP fits a too-small assumed
    object more closely to the camera to reproduce the same apparent size.
    This is the mechanism behind the ~444mm-vs-~600-680mm-true live distance
    error in docs/RESEARCH_LOG.md.
    """
    true_translation = np.asarray([[10.0], [-5.0], [650.0]], dtype=np.float64)
    face = _synthetic_face(translation=true_translation, face_scale=1.15)

    estimate = SolvePnPHeadPoseEstimator().estimate(face, (1280, 720))

    assert estimate.tz < 650.0 * 0.95


def test_rigid_solve_ignores_intrinsics_face_scale() -> None:
    """CameraIntrinsics.face_scale (automatic_intrinsics.personal_face_scale)
    is measured entirely from the eye-corner/iris pair -- LANDMARK_INDICES
    positions 3-6, none of which are in RIGID_POINT_POSITIONS (nose,
    forehead, temples, cheeks). An earlier version of this test asserted
    that applying it here recovers the true distance for a uniformly
    15%-larger synthetic face; that was only true because the synthetic
    fixture scales all 11 points isotropically. A real recorded session
    (docs/RESEARCH_LOG.md, the entry following "acceptance gate was still
    calibrated...") measured the opposite for an actual human face: applying
    the eye-derived scale to these rigid points took the solved distance
    from +0.1% of a 695mm tape measurement to -12/-19% off. This solve must
    therefore ignore intrinsics.face_scale entirely and stay pinned to the
    unscaled-canonical-model bias, matching
    test_unscaled_model_biases_distance_for_a_larger_than_canonical_face
    regardless of what face_scale is set to.
    """
    true_translation = np.asarray([[10.0], [-5.0], [650.0]], dtype=np.float64)
    face = _synthetic_face(translation=true_translation, face_scale=1.15)

    unscaled = SolvePnPHeadPoseEstimator().estimate(face, (1280, 720))
    with_face_scale = SolvePnPHeadPoseEstimator(_make_intrinsics(1.15)).estimate(
        face, (1280, 720)
    )

    assert with_face_scale.tz == pytest.approx(unscaled.tz, rel=1e-6)
    assert with_face_scale.tz < 650.0 * 0.95


def test_default_face_scale_is_unscaled_canonical_model() -> None:
    """CameraIntrinsics with no face_scale specified (checkerboard-sourced
    intrinsics, or any legacy/older saved profile) must reproduce today's
    plain canonical-model behaviour exactly, not a silently different one."""
    face = _synthetic_face()

    without_intrinsics = SolvePnPHeadPoseEstimator().estimate(face, (1280, 720))
    with_default_scale = SolvePnPHeadPoseEstimator(_make_intrinsics(1.0)).estimate(
        face, (1280, 720)
    )

    np.testing.assert_allclose(
        with_default_scale.translation_vector, without_intrinsics.translation_vector, atol=0.5
    )


def test_head_pose_model_uses_mediapipe_camera_coordinate_convention() -> None:
    np.testing.assert_allclose(
        SolvePnPHeadPoseEstimator.MODEL_POINTS,
        [
            [0.0, 0.0, 0.0],
            [0.0, -93.88643, 29.94069],
            [0.0, 82.76513, 32.11112],
            [-44.45859, -37.90856, 43.02182],
            [44.45859, -37.90856, 43.02182],
            [-18.56432, -37.12110, 37.17700],
            [18.56432, -37.12110, 37.17700],
            [-77.43095, -34.91864, 94.80771],
            [77.43095, -34.91864, 94.80771],
            [-76.64182, -17.99997, 99.11471],
            [76.64182, -17.99997, 99.11471],
        ],
        atol=1e-8,
    )
    # Chin is below the nose in both the model and image coordinate systems;
    # positive model Z points away from the camera.
    assert SolvePnPHeadPoseEstimator.MODEL_POINTS[2, 1] > 0.0
    assert np.all(SolvePnPHeadPoseEstimator.MODEL_POINTS[1:, 2] > 0.0)


def test_full_face_transformation_never_breaks_pnp_rotation_translation_pair() -> None:
    face = _synthetic_face()
    expected_vector = np.asarray([[-0.06], [0.045], [0.025]], dtype=np.float64)
    expected_rotation, _ = cv2.Rodrigues(expected_vector)
    axes = np.diag(np.asarray([1.0, -1.0, -1.0], dtype=np.float64))
    transformation = np.eye(4, dtype=np.float64)
    # Include a harmless uniform scale to verify polar decomposition.
    transformation[:3, :3] = (axes @ expected_rotation @ axes) * 1.015
    face = FaceObservation(
        face.landmarks_normalized,
        face.landmarks_pixels,
        face.confidence,
        transformation,
    )

    estimated = SolvePnPHeadPoseEstimator().estimate(face, (1280, 720))
    pnp_rotation, _ = cv2.Rodrigues(np.asarray([[0.04], [0.12], [-0.02]], dtype=np.float64))
    expected_yaw, expected_pitch, expected_roll = rotation_matrix_to_euler_degrees(pnp_rotation)

    assert estimated.yaw == pytest.approx(expected_yaw, abs=0.05)
    assert estimated.pitch == pytest.approx(expected_pitch, abs=0.05)
    assert estimated.roll == pytest.approx(expected_roll, abs=0.05)
    assert estimated.tz == pytest.approx(650.0, rel=0.02)
    np.testing.assert_allclose(
        rotation_from_facial_transformation(transformation), expected_rotation, atol=1e-8
    )
    recovered_rotation, _ = cv2.Rodrigues(estimated.rotation_vector)
    np.testing.assert_allclose(recovered_rotation, pnp_rotation, atol=2e-3)


def test_invalid_or_implausibly_disagreeing_face_transform_falls_back_to_pnp() -> None:
    face = _synthetic_face()
    invalid = np.eye(4, dtype=np.float64)
    invalid[0, 0] = np.nan
    assert rotation_from_facial_transformation(invalid) is None

    opposite = np.eye(4, dtype=np.float64)
    opposite[:3, :3], _ = cv2.Rodrigues(np.asarray([[0.0], [math.pi], [0.0]]))
    face = FaceObservation(
        face.landmarks_normalized,
        face.landmarks_pixels,
        face.confidence,
        opposite,
    )
    estimated = SolvePnPHeadPoseEstimator().estimate(face, (1280, 720))
    expected_rotation, _ = cv2.Rodrigues(np.asarray([[0.04], [0.12], [-0.02]]))
    expected = rotation_matrix_to_euler_degrees(expected_rotation)
    assert (estimated.yaw, estimated.pitch, estimated.roll) == pytest.approx(expected, abs=0.1)
