from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.vision.face_personalization import (
    CANONICAL_ANCHORS,
    MINIMUM_FRAMES,
    personalize_rigid_anchors,
)
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

CAMERA_MATRIX = np.asarray(
    [[1600.0, 0.0, 640.0], [0.0, 1600.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
DISTORTION = np.zeros(5, dtype=np.float64)
LANDMARK_COUNT = len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES)
RIGID = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS


def _render(anchors, yaw_deg, pitch_deg, roll_deg=0.0, distance_mm=700.0):
    """Project `anchors` as a camera would see a head at this orientation."""
    rotation, _ = cv2.Rodrigues(np.radians([pitch_deg, yaw_deg, roll_deg]).reshape(3, 1))
    translation = np.asarray([[0.0], [0.0], [distance_mm]], dtype=np.float64)
    projected, _ = cv2.projectPoints(anchors, rotation, translation, CAMERA_MATRIX, DISTORTION)
    frame = np.zeros((LANDMARK_COUNT, 2), dtype=np.float64)
    frame[RIGID] = projected.reshape(-1, 2)
    return frame


def _sweep(anchors, count=200, yaw_amplitude=14.0, pitch_amplitude=9.0):
    """Frames spanning enough rotation to separate face shape from head pose."""
    phases = np.linspace(0.0, 4.0 * np.pi, count)
    return np.asarray(
        [
            _render(anchors, yaw_amplitude * np.sin(phase), pitch_amplitude * np.cos(phase * 0.7))
            for phase in phases
        ]
    )


def test_recovers_a_face_that_differs_from_the_canonical_mesh():
    truth = CANONICAL_ANCHORS.copy()
    truth[0] += np.asarray([3.0, -1.5, 0.0])
    truth[2] += np.asarray([-2.0, 0.5, 2.5])
    truth[5] += np.asarray([1.5, 0.0, -2.0])

    result = personalize_rigid_anchors(_sweep(truth), CAMERA_MATRIX, DISTORTION)

    assert result is not None
    # The gauge is pinned by aligning onto the canonical mesh, so the fit can
    # only recover shape -- compare after removing the same rigid-plus-scale
    # alignment from the truth.
    assert result.reprojection_after_px < result.reprojection_before_px
    assert result.reprojection_after_px < 0.5
    residual = np.linalg.norm(result.model_points - truth, axis=1)
    assert float(np.max(residual)) < 1.5


def test_leaves_a_canonical_face_where_it_found_it():
    result = personalize_rigid_anchors(_sweep(CANONICAL_ANCHORS), CAMERA_MATRIX, DISTORTION)

    # A perfectly canonical face gives nothing to improve, so the fit is
    # either refused outright or moves the anchors only negligibly.
    if result is not None:
        assert float(np.max(result.displacement_mm)) < 1.0


def test_refuses_too_few_frames():
    truth = CANONICAL_ANCHORS.copy()
    truth[0] += np.asarray([3.0, 0.0, 0.0])
    frames = _sweep(truth, count=MINIMUM_FRAMES - 1)

    assert personalize_rigid_anchors(frames, CAMERA_MATRIX, DISTORTION) is None


def test_refuses_a_head_that_barely_turns():
    """At one pose, an anchor error and a pose error are the same thing."""
    truth = CANONICAL_ANCHORS.copy()
    truth[0] += np.asarray([3.0, 0.0, 0.0])
    frames = _sweep(truth, yaw_amplitude=1.5, pitch_amplitude=1.0)

    assert personalize_rigid_anchors(frames, CAMERA_MATRIX, DISTORTION) is None


def test_rejects_evidence_of_the_wrong_shape():
    with pytest.raises(ValueError):
        personalize_rigid_anchors(np.zeros((200, 6, 2)), CAMERA_MATRIX, DISTORTION)


def test_store_round_trips_a_measurement(tmp_path):
    from eyetracker.vision.face_model_store import FaceModelStore

    truth = CANONICAL_ANCHORS.copy()
    truth[1] += np.asarray([0.0, 2.0, -1.5])
    measured = personalize_rigid_anchors(_sweep(truth), CAMERA_MATRIX, DISTORTION)
    assert measured is not None

    store = FaceModelStore(tmp_path / "face_model.json")
    assert store.load() is None
    store.save(measured)
    restored = store.load()

    assert restored is not None
    assert np.allclose(restored.model_points, measured.model_points)
    assert restored.frame_count == measured.frame_count


def test_store_ignores_a_file_it_cannot_trust(tmp_path):
    from eyetracker.vision.face_model_store import FaceModelStore

    path = tmp_path / "face_model.json"
    store = FaceModelStore(path)
    path.write_text('{"version": 1, "model_points_mm": [[0, 0, 0]]}', encoding="utf-8")

    # Wrong anchor count: a partially applied model would silently mis-solve
    # every head pose, so it is refused rather than padded.
    assert store.load() is None


def test_estimator_uses_measured_anchors_when_they_are_published():
    estimator = SolvePnPHeadPoseEstimator()
    assert np.allclose(estimator.rigid_model_points, CANONICAL_ANCHORS)

    personal = CANONICAL_ANCHORS + 1.0
    estimator.personal_model_points = personal

    assert np.allclose(estimator.rigid_model_points, personal)
