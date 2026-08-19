from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from eyetracker.calibration.automatic_intrinsics import IntrinsicsObservation
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import PoseCalibrationFrame
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.run_store import (
    CALIBRATION_RUN_VERSION,
    CalibrationRunStore,
    migrate_feature_matrix,
)
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, TemporalValidationFrame
from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.head_pose import HeadPoseEvidence, SolvePnPHeadPoseEstimator


def _sample(features: np.ndarray, x: float, y: float) -> CalibrationSample:
    evidence = HeadPoseEvidence(
        np.zeros((len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES), 2), dtype=np.float64),
        (1280, 720),
        np.zeros(3, dtype=np.float64),
        np.asarray([0.0, 0.0, 600.0]),
        0.8,
    )
    return CalibrationSample(
        features=features,
        target_x=x,
        target_y=y,
        weight=1.0,
        confidence=0.9,
        head_yaw=0.0,
        head_pitch=0.0,
        head_roll=0.0,
        head_distance_mm=600.0,
        gaze_origin=np.asarray([0.0, 0.0, 600.0]),
        gaze_direction=np.asarray([0.0, 0.0, -1.0]),
        neural_raw_gaze_origin=np.asarray([1.0, 2.0, 603.0]),
        neural_raw_gaze_direction=np.asarray([0.1, 0.0, -0.995]),
        head_pose_evidence=evidence,
        timestamp_unix=1234.5,
    )


def test_numeric_calibration_run_round_trip_contains_no_images(tmp_path) -> None:
    points = np.asarray([(x, y) for y in (100.0, 540.0, 980.0) for x in (160.0, 960.0, 1760.0)])
    repeated_points = np.repeat(points, 2, axis=0)
    features = np.zeros((len(repeated_points), len(FEATURE_NAMES)), dtype=np.float64)
    features[:, 0] = repeated_points[:, 0] / 100.0
    features[:, 1] = repeated_points[:, 1] / 100.0
    training = [
        _sample(feature, *point) for feature, point in zip(features, repeated_points, strict=True)
    ]
    training[0] = replace(training[0], geometry_motion_step="left")
    model = RobustGazeCalibrationModel("neural", False)
    model.fit(features, repeated_points)
    target = CalibrationTarget(960.0, 540.0, "center")
    validation = [
        GeometryValidationSample(
            target,
            features[8],
            np.asarray([0.0, 0.0, 600.0]),
            np.asarray([0.0, 0.0, -1.0]),
            0.9,
            600.0,
            timestamp_unix=1234.75,
            displayed_x=948.0,
            displayed_y=532.0,
        )
    ]
    temporal = [
        TemporalValidationFrame(
            target,
            1234.70,
            950.0,
            530.0,
            940.0,
            525.0,
            "settling",
            0.9,
        ),
        TemporalValidationFrame(
            target,
            1234.75,
            950.0,
            530.0,
            948.0,
            532.0,
            "collecting",
            0.9,
        ),
    ]
    metrics = CalibrationMetrics(10.0, 9.0, 20.0, 2.0, 1.8, 4.0, 0.5, 7)
    store = CalibrationRunStore(tmp_path)

    path = store.save(
        training_samples=training,
        validation_samples=validation,
        validation_temporal_frames=temporal,
        pose_frames=[PoseCalibrationFrame("center", training[8], "confirmation")],
        model=model,
        monitor=MonitorGeometry.from_config(ScreenConfig()),
        metrics=metrics,
        selected_model_name="gaze-affine",
        foundation_screen_samples=training[:10],
        raw_foundation_monitor=MonitorGeometry.from_config(ScreenConfig()),
        raw_selection_samples=validation,
        raw_confirmation_samples=validation,
        raw_baseline_metrics=metrics,
        raw_selection_metrics=metrics,
        raw_confirmation_metrics=metrics,
    )

    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"]))
        assert metadata["privacy"].startswith("numeric calibration features")
        assert metadata["version"] == CALIBRATION_RUN_VERSION == 16
        assert metadata["head_pose_evidence_schema"]["estimator"] == "solvePnP-rigid-face-v1"
        assert metadata["head_pose_evidence_schema"]["solve_point_positions"] == [
            0,
            1,
            7,
            8,
            9,
            10,
        ]
        assert metadata["camera_extrinsics"]["source"] == "fallback-config"
        assert metadata["camera_extrinsics"]["observation_basis"] == ["fallback"]
        assert metadata["camera_extrinsics"]["confidence"] == 0.0
        assert metadata["camera_extrinsics"]["observation_count"] == 0
        assert metadata["camera_extrinsics"]["rejection_reason"] == ""
        assert math.isnan(metadata["camera_extrinsics"]["residual_mm"])
        assert metadata["counts"] == {
            "training": 18,
            "validation": 1,
            "validation_temporal": 2,
            "pose": 1,
            "foundation_camera": 0,
            "foundation_center": 0,
            "foundation_screen": 10,
            "intrinsics": 0,
            "raw_selection": 1,
            "raw_confirmation": 1,
            "rejected_raw_confirmation": 0,
        }
        assert metadata["ray_corrector"] is None
        assert metadata["raw_foundation_geometry"] == metadata["geometry"]
        assert metadata["raw_validation"]["baseline"]["median_error_px"] == 9.0
        assert metadata["raw_validation"]["selection"]["median_error_px"] == 9.0
        assert metadata["raw_validation"]["confirmation"]["p95_error_px"] == 20.0
        assert payload["training_features"].shape == (18, len(FEATURE_NAMES))
        assert payload["training_neural_raw_gaze_directions"].shape == (18, 3)
        assert payload["training_geometry_motion_steps"].tolist() == ["left", *([""] * 17)]
        assert payload["training_timestamps_unix"].tolist() == [1234.5] * 18
        np.testing.assert_allclose(
            payload["training_neural_raw_gaze_origins"][0], [1.0, 2.0, 603.0]
        )
        assert payload["validation_gaze_directions"].shape == (1, 3)
        assert payload["validation_neural_raw_gaze_directions"].shape == (1, 3)
        assert payload["validation_timestamps_unix"].tolist() == [1234.75]
        assert payload["validation_displayed_points"].tolist() == [[948.0, 532.0]]
        assert payload["validation_temporal_phases"].tolist() == ["settling", "collecting"]
        assert payload["validation_temporal_timestamps_unix"].tolist() == [1234.7, 1234.75]
        assert payload["validation_temporal_displayed_points"].tolist() == [
            [940.0, 525.0],
            [948.0, 532.0],
        ]
        assert payload["pose_steps"].tolist() == ["center"]
        assert payload["pose_passes"].tolist() == ["confirmation"]
        assert payload["pose_gaze_origins"].shape == (1, 3)
        assert payload["pose_raw_gaze_origins"].shape == (1, 3)
        assert payload["pose_raw_gaze_directions"].shape == (1, 3)
        assert payload["training_head_pose_landmark_points_px"].shape == (18, 11, 2)
        assert payload["training_head_pose_evidence_present"].all()
        assert payload["validation_head_pose_evidence_present"].tolist() == [False]
        assert payload["pose_head_pose_frame_sizes_px"].tolist() == [[1280, 720]]
        assert payload["foundation_camera_origins"].shape == (0, 3)
        assert payload["foundation_camera_confidence"].shape == (0,)
        assert payload["foundation_center_confidence"].shape == (0,)
        assert payload["foundation_center_directions"].shape == (0, 3)
        assert payload["foundation_screen_features"].shape == (10, len(FEATURE_NAMES))
        assert payload["foundation_screen_targets"].shape == (10, 2)
        assert payload["foundation_screen_gaze_origins"].shape == (10, 3)
        assert payload["intrinsics_landmark_points_px"].shape == (0, 11, 2)
        assert payload["raw_selection_features"].shape == (1, len(FEATURE_NAMES))
        assert payload["raw_selection_targets"].tolist() == [[960.0, 540.0]]
        assert payload["raw_confirmation_neural_raw_gaze_origins"].shape == (1, 3)
        assert payload["raw_confirmation_timestamps_unix"].tolist() == [1234.75]
        assert payload["raw_confirmation_displayed_points"].tolist() == [[948.0, 532.0]]
        assert payload["rejected_raw_confirmation_targets"].shape == (0, 2)
        assert not any(
            token in key
            for key in payload.files
            for token in ("source_bgr", "camera_image", "video")
        )


def test_numeric_run_preserves_automatic_intrinsics_observations(tmp_path) -> None:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    sample = _sample(features, 960.0, 540.0)
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-3)
    model_features = np.repeat(features[None, :], 5, axis=0)
    model_features[:, 0] = np.arange(5, dtype=np.float64)
    model.fit(model_features, np.column_stack((np.arange(5), np.arange(5))))
    points = np.arange(22, dtype=np.float64).reshape(11, 2)
    rotation = np.eye(3, dtype=np.float64)
    observation = IntrinsicsObservation(
        points,
        (1280, 720),
        8.0,
        -4.0,
        np.asarray([0.48, 0.52]),
        rotation,
    )

    path = CalibrationRunStore(tmp_path).save(
        training_samples=[sample],
        validation_samples=[],
        pose_frames=[],
        model=model,
        monitor=MonitorGeometry.from_config(ScreenConfig()),
        metrics=CalibrationMetrics(10.0, 9.0, 20.0, 2.0, 1.8, 4.0, 0.5, 7),
        intrinsics_observations=[observation],
    )

    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"]))
        assert metadata["counts"]["intrinsics"] == 1
        np.testing.assert_allclose(payload["intrinsics_landmark_points_px"][0], points)
        assert payload["intrinsics_frame_sizes_px"].tolist() == [[1280, 720]]
        np.testing.assert_allclose(payload["intrinsics_initial_yaw_pitch_deg"][0], [8.0, -4.0])
        np.testing.assert_allclose(payload["intrinsics_facial_rotation_matrices"][0], rotation)
        assert payload["intrinsics_facial_rotation_present"].tolist() == [True]


def test_failed_calibration_run_is_saved_without_inventing_final_metrics(tmp_path) -> None:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    sample = _sample(features, 960.0, 540.0)

    path = CalibrationRunStore(tmp_path).save(
        training_samples=[sample],
        validation_samples=[],
        pose_frames=[],
        model=None,
        monitor=MonitorGeometry.from_config(ScreenConfig()),
        metrics=None,
        status="failed",
        failure_reason="RAW P95 repeatability failed",
    )

    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"]))
        assert metadata["status"] == "failed"
        assert metadata["failure_reason"] == "RAW P95 repeatability failed"
        assert metadata["model"] is None
        assert metadata["metrics"] is None
        assert payload["training_features"].shape == (1, len(FEATURE_NAMES))
        assert payload["validation_temporal_targets"].shape == (0, 2)


def test_old_run_features_are_migrated_by_name_not_position() -> None:
    old_names = [name for name in FEATURE_NAMES if not name.startswith("mouth_")]
    old = np.arange(len(old_names), dtype=np.float64)[None, :]

    migrated = migrate_feature_matrix(old, old_names)

    assert migrated.shape == (1, len(FEATURE_NAMES))
    for source_index, name in enumerate(old_names):
        assert migrated[0, FEATURE_NAMES.index(name)] == source_index
    assert migrated[0, FEATURE_NAMES.index("mouth_openness")] == 0.0
    assert migrated[0, FEATURE_NAMES.index("mouth_width_normalized")] == 0.0
