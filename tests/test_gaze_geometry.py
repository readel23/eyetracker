from __future__ import annotations

import math

import numpy as np
import pytest

from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.geometry import (
    camera_matrix,
    compute_normalizing_rotation,
    denormalize_gaze_vector,
    gaze_angles_to_vector,
    gaze_vector_to_angles,
    normalized_camera_matrix,
    perspective_normalization_matrix,
)


def test_zero_gaze_angles_point_toward_camera() -> None:
    vector = gaze_angles_to_vector(0.0, 0.0)
    np.testing.assert_allclose(vector, [0.0, 0.0, -1.0], atol=1e-9)


def test_gaze_angle_vector_round_trip() -> None:
    expected_pitch = math.radians(-12.0)
    expected_yaw = math.radians(18.0)
    vector = gaze_angles_to_vector(expected_pitch, expected_yaw)
    pitch, yaw = gaze_vector_to_angles(vector)
    assert pitch == pytest.approx(expected_pitch)
    assert yaw == pytest.approx(expected_yaw)


def test_centered_head_has_identity_normalization() -> None:
    center = np.asarray([0.0, 0.0, 600.0])
    rotation = compute_normalizing_rotation(center, np.eye(3))
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-9)
    denormalized = denormalize_gaze_vector(np.asarray([0.0, 0.0, -1.0]), rotation)
    np.testing.assert_allclose(denormalized, [0.0, 0.0, -1.0], atol=1e-9)


def test_near_singular_normalization_stays_a_proper_rotation() -> None:
    """A view ray parallel to head-x has no observable crop-roll direction."""
    center = np.asarray([600.0, 1e-5, 0.0])
    head_rotation = np.eye(3)
    rotation = compute_normalizing_rotation(center, head_rotation)

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(rotation[2], center / np.linalg.norm(center), atol=1e-10)


def test_equal_cameras_and_distance_produce_identity_warp() -> None:
    camera = normalized_camera_matrix((224, 224), 960.0)
    projection = perspective_normalization_matrix(camera, camera, np.eye(3), 600.0, 600.0)
    np.testing.assert_allclose(projection, np.eye(3), atol=1e-9)


def test_source_camera_uses_long_image_edge_as_focal_length() -> None:
    matrix = camera_matrix((1280, 720))
    np.testing.assert_allclose(
        matrix,
        [[1280.0, 0.0, 640.0], [0.0, 1280.0, 360.0], [0.0, 0.0, 1.0]],
    )


def test_normalization_matches_upstream_eth_xgaze_numeric_fixture() -> None:
    """Guard the row/column and sign conventions used by upstream ptgaze.

    The expected values were produced independently from ptgaze's
    HeadPoseNormalizer equations (z=center, y=z x head-x, x=y x z), followed
    by K_norm @ diag(1, 1, 600 / distance) @ R_norm @ inv(K_source).
    """
    center = np.asarray([125.0, -42.0, 730.0])
    head_rotation = np.asarray(
        [
            [0.946998063816, -0.191860333641, -0.257651469051],
            [0.133091898350, 0.964309984343, -0.228894737139],
            [0.292371704723, 0.182471549759, 0.938734744114],
        ]
    )
    source_camera = np.asarray([[935.0, 0.0, 641.0], [0.0, 928.0, 359.0], [0.0, 0.0, 1.0]])
    target_camera = normalized_camera_matrix((224, 224), 960.0)

    rotation = compute_normalizing_rotation(center, head_rotation)
    np.testing.assert_allclose(
        rotation,
        [
            [0.971917792403, 0.175912140018, -0.156303307082],
            [-0.164260871018, 0.982776338064, 0.084670157638],
            [0.168505700387, -0.056617915330, 0.984073290259],
        ],
        atol=1e-11,
    )

    projection = perspective_normalization_matrix(
        source_camera,
        target_camera,
        rotation,
        float(np.linalg.norm(center)),
        600.0,
    )
    np.testing.assert_allclose(
        projection,
        [
            [1.014230788311, 0.176451199439, -774.373205541762],
            [-0.152326983758, 1.011138300865, -94.927816927105],
            [0.000145766867, -0.000049347111, 0.720224454054],
        ],
        atol=1e-11,
    )


def test_gaze_denormalization_matches_upstream_row_vector_convention() -> None:
    rotation = np.asarray(
        [
            [0.971917792403, 0.175912140018, -0.156303307082],
            [-0.164260871018, 0.982776338064, 0.084670157638],
            [0.168505700387, -0.056617915330, 0.984073290259],
        ]
    )
    normalized = gaze_angles_to_vector(math.radians(-9.0), math.radians(14.0))
    np.testing.assert_allclose(
        normalized,
        [-0.238943435618, 0.156434465040, -0.958349775772],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        denormalize_gaze_vector(normalized, rotation),
        [-0.419416838122, 0.165966806058, -0.892493437055],
        atol=1e-11,
    )


def test_eth_xgaze_centers_match_upstream_mediapipe_metric_face_model() -> None:
    np.testing.assert_allclose(
        ETHXGazeEstimator._FACE_CENTER_MODEL_MM,
        [0.0, -23.4808767, 33.3833200],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        ETHXGazeEstimator._EYE_CENTER_MODEL_MM,
        [0.0, -37.5148300, 40.0994100],
        atol=1e-8,
    )


def test_onnx_cache_name_is_bound_to_checkpoint_contents(tmp_path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"checkpoint A")
    first = ETHXGazeEstimator._onnx_cache_path(checkpoint, (224, 224))
    checkpoint.write_bytes(b"checkpoint B")
    second = ETHXGazeEstimator._onnx_cache_path(checkpoint, (224, 224))

    assert first != second
    assert ETHXGazeEstimator._ONNX_EXPORT_VERSION in first.name
    assert first.name.endswith(".224x224.onnx")
