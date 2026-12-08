from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from eyetracker.camera.calibration import (
    CameraCalibrationStore,
    CameraIntrinsics,
    calibrate_camera_from_points,
    chessboard_observation,
)


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_index=2,
        calibration_width=1280,
        calibration_height=720,
        matrix=np.asarray([[900.0, 0.0, 640.0], [0.0, 880.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion=np.asarray([0.05, -0.02, 0.001, -0.001, 0.0]),
        rms_error=0.21,
        image_count=20,
    )


def test_intrinsics_scale_and_store_for_alternate_resolution(tmp_path: Path) -> None:
    original = _intrinsics()
    scaled = original.scaled(640, 360)
    assert scaled.matrix[0, 0] == pytest.approx(450.0)
    assert scaled.matrix[1, 1] == pytest.approx(440.0)
    assert scaled.matrix[0, 2] == pytest.approx(320.0)
    store = CameraCalibrationStore(tmp_path / "intrinsics.json")
    store.save(original)
    restored = store.load(2, 1280, 720)
    resized = store.load(2, 640, 360)
    assert restored is not None and restored.matrix == pytest.approx(original.matrix)
    assert resized is not None and resized.matrix == pytest.approx(scaled.matrix)
    assert store.load(2, 640, 480) is None
    assert store.load(7, 1280, 720) is None


def test_intrinsics_fingerprint_changes_with_the_optical_model() -> None:
    original = _intrinsics()
    identical = CameraIntrinsics.from_dict(original.to_dict())
    changed = CameraIntrinsics.from_dict(original.to_dict())
    changed.matrix[0, 0] += 1.0

    assert original.fingerprint == identical.fingerprint
    assert original.fingerprint != changed.fingerprint


def test_face_scale_defaults_to_unscaled_and_round_trips(tmp_path: Path) -> None:
    default = _intrinsics()
    assert default.face_scale == 1.0

    personalized = CameraIntrinsics(
        camera_index=default.camera_index,
        calibration_width=default.calibration_width,
        calibration_height=default.calibration_height,
        matrix=default.matrix,
        distortion=default.distortion,
        rms_error=default.rms_error,
        image_count=default.image_count,
        source="automatic-face-pinhole",
        face_scale=1.15,
    )
    restored = CameraIntrinsics.from_dict(personalized.to_dict())
    assert restored.face_scale == pytest.approx(1.15)

    # A dict saved before this field existed must default to the unscaled
    # canonical model, not raise or silently invent a value.
    legacy_dict = personalized.to_dict()
    del legacy_dict["face_scale"]
    assert CameraIntrinsics.from_dict(legacy_dict).face_scale == 1.0

    # face_scale is not a resolution-dependent pixel quantity, so it must
    # survive .scaled() unchanged, and must persist through the on-disk store.
    assert personalized.scaled(640, 360).face_scale == pytest.approx(1.15)
    store = CameraCalibrationStore(tmp_path / "intrinsics.json")
    store.save(personalized)
    loaded = store.load(
        personalized.camera_index, personalized.calibration_width, personalized.calibration_height
    )
    assert loaded is not None and loaded.face_scale == pytest.approx(1.15)


def test_face_scale_changes_the_fingerprint() -> None:
    """face_scale changes the eye-origin/head-pose geometry computed from this
    intrinsics object just as much as the camera matrix does (see
    vision/head_pose.py, gaze/ethxgaze.py), so a calibration profile fitted
    against one value must not be silently reused after it changes."""
    base = _intrinsics()
    rescaled = CameraIntrinsics.from_dict({**base.to_dict(), "face_scale": 1.15})

    assert base.fingerprint != rescaled.fingerprint


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, 0.4, 2.5, float("nan"), float("inf")])
def test_face_scale_rejects_implausible_values(bad_scale: float) -> None:
    with pytest.raises(ValueError):
        CameraIntrinsics(
            camera_index=0,
            calibration_width=1280,
            calibration_height=720,
            matrix=np.asarray([[900.0, 0.0, 640.0], [0.0, 880.0, 360.0], [0.0, 0.0, 1.0]]),
            distortion=np.asarray([0.05, -0.02, 0.001, -0.001, 0.0]),
            rms_error=0.21,
            image_count=20,
            face_scale=bad_scale,
        )


def test_calibration_recovers_synthetic_camera() -> None:
    columns, rows = 9, 6
    board = np.zeros((columns * rows, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * 25.0
    matrix = np.asarray([[850.0, 0.0, 640.0], [0.0, 830.0, 360.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    for index in range(12):
        rotation = np.asarray(
            [[0.03 * (index - 5)], [0.02 * ((index % 4) - 2)], [0.01 * index]],
            dtype=np.float64,
        )
        translation = np.asarray(
            [[-80.0 + index * 12], [-45.0 + (index % 3) * 30], [650.0 + index * 15]],
            dtype=np.float64,
        )
        projected, _ = cv2.projectPoints(board, rotation, translation, matrix, distortion)
        object_points.append(board.copy())
        image_points.append(projected.astype(np.float32))

    calibrated = calibrate_camera_from_points(object_points, image_points, (1280, 720), 0)
    assert calibrated.rms_error < 0.01
    assert calibrated.matrix[0, 0] == pytest.approx(850.0, rel=0.02)
    assert calibrated.matrix[1, 1] == pytest.approx(830.0, rel=0.02)


def test_chessboard_observation_returns_none_without_board() -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert chessboard_observation(blank, (9, 6), 25.0) is None


def test_calibration_rejects_a_bad_checkerboard_view() -> None:
    columns, rows = 9, 6
    board = np.zeros((columns * rows, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * 25.0
    matrix = np.asarray([[900.0, 0.0, 640.0], [0.0, 880.0, 360.0], [0.0, 0.0, 1.0]])
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    rng = np.random.default_rng(77)
    for index in range(12):
        rotation = np.asarray([[0.03 * index], [-0.015 * index], [0.01 * index]])
        translation = np.asarray([[-70.0 + index * 12], [-30.0 + index * 5], [650.0]])
        projected, _ = cv2.projectPoints(board, rotation, translation, matrix, np.zeros(5))
        if index == 7:
            projected = projected + rng.normal(0.0, 18.0, projected.shape)
        object_points.append(board.copy())
        image_points.append(projected.astype(np.float32))

    calibrated = calibrate_camera_from_points(object_points, image_points, (1280, 720), 0)

    assert calibrated.rejected_image_count >= 1
    assert calibrated.image_count <= 11
    assert max(calibrated.per_view_errors) < 1.0


def test_calibration_refits_after_five_view_rejections(monkeypatch) -> None:
    object_points = [np.zeros((54, 3), dtype=np.float32) for _ in range(14)]
    image_points = [np.zeros((54, 1, 2), dtype=np.float32) for _ in range(14)]
    solve_sizes: list[int] = []

    def fake_calibrate(objects, images, image_size, matrix, distortion):
        del images, image_size, matrix, distortion
        solve_sizes.append(len(objects))
        errors = np.full((len(objects), 1), 0.1, dtype=np.float64)
        if len(solve_sizes) <= 5:
            errors[-1, 0] = 8.0
        return (
            0.1,
            np.eye(3, dtype=np.float64),
            np.zeros(5, dtype=np.float64),
            (),
            (),
            np.empty(0),
            np.empty(0),
            errors,
        )

    monkeypatch.setattr(cv2, "calibrateCameraExtended", fake_calibrate)
    calibrated = calibrate_camera_from_points(object_points, image_points, (1280, 720), 0)

    assert solve_sizes == [14, 13, 12, 11, 10, 9]
    assert calibrated.rejected_image_count == 5
    assert calibrated.image_count == len(calibrated.per_view_errors) == 9


def _automatic(fx: float, camera_index: int = 0) -> CameraIntrinsics:
    matrix = np.asarray(
        [[fx, 0.0, 640.0], [0.0, fx / 1.05, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return CameraIntrinsics(
        matrix=matrix,
        distortion=np.zeros(5, dtype=np.float64),
        rms_error=1.0,
        image_count=30,
        calibration_width=1280,
        calibration_height=720,
        camera_index=camera_index,
    )


def test_focal_length_is_pooled_across_calibrations_of_one_camera(tmp_path: Path) -> None:
    """A lens does not change; the solver's answer for it does.

    Over 24 recorded sessions of one fixed camera the automatic estimate
    spanned 1375-1790 px, a 26% spread that scales the whole metric geometry.
    Reprojecting each session's own observations with the median from the
    other sessions costs 2.1% more error than its own fit
    (docs/RESEARCH_LOG.md), so the spread is noise worth averaging away.
    """
    store = CameraCalibrationStore(tmp_path / "cameras.json")
    for focal in (1375.0, 1610.0, 1783.0, 1506.0, 1657.0):
        store.record_automatic_estimate(_automatic(focal))
    fresh = _automatic(1783.0)

    pooled = store.pooled_automatic(fresh)

    assert pooled.matrix[0, 0] == pytest.approx(1610.0)
    # Only the overall scale is pooled: the fx/fy ratio is stable across
    # sessions and carries a per-user face-shape effect that belongs here.
    assert pooled.matrix[0, 0] / pooled.matrix[1, 1] == pytest.approx(
        fresh.matrix[0, 0] / fresh.matrix[1, 1]
    )
    assert pooled.matrix[0, 2] == pytest.approx(fresh.matrix[0, 2])


def test_pooling_waits_for_enough_history_and_stays_per_camera(tmp_path: Path) -> None:
    store = CameraCalibrationStore(tmp_path / "cameras.json")
    fresh = _automatic(1783.0)

    assert store.pooled_automatic(fresh).matrix[0, 0] == pytest.approx(1783.0)

    for focal in (1400.0, 1450.0):
        store.record_automatic_estimate(_automatic(focal))
    assert store.pooled_automatic(fresh).matrix[0, 0] == pytest.approx(1783.0)

    store.record_automatic_estimate(_automatic(1500.0))
    assert store.pooled_automatic(fresh).matrix[0, 0] == pytest.approx(1450.0)
    # Another camera's history must not pool into this one.
    assert store.pooled_automatic(_automatic(1783.0, camera_index=1)).matrix[0, 0] == pytest.approx(
        1783.0
    )


def test_pooled_history_is_short_enough_to_follow_a_changed_lens(tmp_path: Path) -> None:
    store = CameraCalibrationStore(tmp_path / "cameras.json")
    for _ in range(9):
        store.record_automatic_estimate(_automatic(1600.0))
    for _ in range(5):
        store.record_automatic_estimate(_automatic(900.0))

    assert store.pooled_automatic(_automatic(900.0)).matrix[0, 0] == pytest.approx(900.0)
