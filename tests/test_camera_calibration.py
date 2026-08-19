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
