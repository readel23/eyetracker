from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from eyetracker.calibration.automatic_intrinsics import IntrinsicsObservation
from eyetracker.calibration.camera_extrinsics import CameraExtrinsicsEstimate
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.pose_benchmark import PoseCalibrationFrame
from eyetracker.calibration.profile import (
    CalibrationMetrics,
    geometry_fingerprint,
)
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, TemporalValidationFrame
from eyetracker.compat import UTC
from eyetracker.gaze.ray_corrector import RayCorrector
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.head_pose import HeadPoseEvidence, SolvePnPHeadPoseEstimator

CALIBRATION_RUN_VERSION = 17


def _default_run_directory() -> Path:
    override = os.environ.get("OPENGAZE_CALIBRATION_RUNS")
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "calibration_runs"


def _features(items: Sequence[object]) -> np.ndarray:
    if not items:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.asarray([item.features for item in items], dtype=np.float64)


def _head_pose_evidence_payload(prefix: str, items: Sequence[object]) -> dict[str, np.ndarray]:
    """Serialize privacy-preserving solvePnP evidence with an explicit mask."""
    point_count = len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES)
    count = len(items)
    points = np.full((count, point_count, 2), np.nan, dtype=np.float64)
    frame_sizes = np.zeros((count, 2), dtype=np.int32)
    rotations = np.full((count, 3), np.nan, dtype=np.float64)
    translations = np.full((count, 3), np.nan, dtype=np.float64)
    confidences = np.full(count, np.nan, dtype=np.float64)
    present = np.zeros(count, dtype=np.bool_)
    for index, item in enumerate(items):
        evidence = getattr(item, "head_pose_evidence", None)
        if not isinstance(evidence, HeadPoseEvidence):
            continue
        evidence_points = np.asarray(evidence.landmark_points_px, dtype=np.float64)
        if evidence_points.shape != (point_count, 2):
            continue
        points[index] = evidence_points
        frame_sizes[index] = evidence.frame_size_px
        rotations[index] = np.asarray(evidence.rotation_vector, dtype=np.float64).reshape(3)
        translations[index] = np.asarray(evidence.translation_vector_mm, dtype=np.float64).reshape(
            3
        )
        confidences[index] = float(evidence.confidence)
        present[index] = True
    return {
        f"{prefix}_head_pose_landmark_points_px": points,
        f"{prefix}_head_pose_frame_sizes_px": frame_sizes,
        f"{prefix}_head_pose_rotation_vectors": rotations,
        f"{prefix}_head_pose_translation_vectors_mm": translations,
        f"{prefix}_head_pose_confidence": confidences,
        f"{prefix}_head_pose_evidence_present": present,
    }


def _intrinsics_observation_payload(
    items: Sequence[IntrinsicsObservation],
) -> dict[str, np.ndarray]:
    """Serialize the numeric multi-view input used by automatic intrinsics."""
    point_count = len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES)
    count = len(items)
    points = np.full((count, point_count, 2), np.nan, dtype=np.float64)
    sizes = np.zeros((count, 2), dtype=np.int32)
    poses = np.full((count, 2), np.nan, dtype=np.float64)
    centers = np.full((count, 2), np.nan, dtype=np.float64)
    rotations = np.full((count, 3, 3), np.nan, dtype=np.float64)
    rotation_present = np.zeros(count, dtype=np.bool_)
    iris_diameters = np.full(count, np.nan, dtype=np.float64)
    depths_mm = np.full(count, np.nan, dtype=np.float64)
    for index, item in enumerate(items):
        item_points = np.asarray(item.landmark_points_px, dtype=np.float64)
        item_center = np.asarray(item.face_center_normalized, dtype=np.float64)
        if item_points.shape != (point_count, 2) or item_center.shape != (2,):
            raise ValueError("automatic intrinsics observation has invalid numeric shape")
        points[index] = item_points
        sizes[index] = item.frame_size_px
        poses[index] = [item.yaw_deg, item.pitch_deg]
        centers[index] = item_center
        if item.facial_rotation_matrix is not None:
            rotation = np.asarray(item.facial_rotation_matrix, dtype=np.float64)
            if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
                raise ValueError("automatic intrinsics observation has invalid facial rotation")
            rotations[index] = rotation
            rotation_present[index] = True
        iris_diameters[index] = item.iris_diameter_px
        depths_mm[index] = item.depth_mm
    return {
        "intrinsics_landmark_points_px": points,
        "intrinsics_frame_sizes_px": sizes,
        "intrinsics_initial_yaw_pitch_deg": poses,
        "intrinsics_face_centers_normalized": centers,
        "intrinsics_facial_rotation_matrices": rotations,
        "intrinsics_facial_rotation_present": rotation_present,
        # NaN for runs recorded before this field existed, or frames where the
        # iris was not detected -- personal_face_scale() already treats NaN as
        # "no measurement" and falls back to the unscaled canonical model.
        "intrinsics_iris_diameter_px": iris_diameters,
        # NaN for runs recorded before AutomaticIntrinsicsSession required
        # near/far depth coverage, or frames where head-pose depth was
        # unavailable -- see IntrinsicsObservation.depth_mm.
        "intrinsics_depth_mm": depths_mm,
    }


def _geometry_validation_payload(
    prefix: str,
    items: Sequence[GeometryValidationSample],
) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_features": _features(items),
        f"{prefix}_targets": np.asarray(
            [[item.target.x, item.target.y] for item in items], dtype=np.float64
        ).reshape(-1, 2),
        f"{prefix}_regions": np.asarray([item.target.region for item in items], dtype="U64"),
        f"{prefix}_confidence": np.asarray([item.confidence for item in items], dtype=np.float64),
        f"{prefix}_distance_mm": np.asarray([item.distance_mm for item in items], dtype=np.float64),
        f"{prefix}_timestamps_unix": np.asarray(
            [item.timestamp_unix for item in items], dtype=np.float64
        ),
        f"{prefix}_displayed_points": np.asarray(
            [[item.displayed_x, item.displayed_y] for item in items], dtype=np.float64
        ).reshape(-1, 2),
        f"{prefix}_gaze_origins": np.asarray(
            [item.gaze_origin for item in items], dtype=np.float64
        ).reshape(-1, 3),
        f"{prefix}_gaze_directions": np.asarray(
            [item.gaze_direction for item in items], dtype=np.float64
        ).reshape(-1, 3),
        f"{prefix}_neural_raw_gaze_origins": np.asarray(
            [
                item.neural_raw_gaze_origin
                if item.neural_raw_gaze_origin is not None
                else item.gaze_origin
                for item in items
            ],
            dtype=np.float64,
        ).reshape(-1, 3),
        f"{prefix}_neural_raw_gaze_directions": np.asarray(
            [
                item.neural_raw_gaze_direction
                if item.neural_raw_gaze_direction is not None
                else item.gaze_direction
                for item in items
            ],
            dtype=np.float64,
        ).reshape(-1, 3),
    }


def _temporal_validation_payload(
    prefix: str,
    items: Sequence[TemporalValidationFrame],
) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_temporal_targets": np.asarray(
            [[item.target.x, item.target.y] for item in items], dtype=np.float64
        ).reshape(-1, 2),
        f"{prefix}_temporal_regions": np.asarray(
            [item.target.region for item in items], dtype="U64"
        ),
        f"{prefix}_temporal_timestamps_unix": np.asarray(
            [item.timestamp_unix for item in items], dtype=np.float64
        ),
        f"{prefix}_temporal_unfiltered_points": np.asarray(
            [[item.unfiltered_x, item.unfiltered_y] for item in items], dtype=np.float64
        ).reshape(-1, 2),
        f"{prefix}_temporal_displayed_points": np.asarray(
            [[item.displayed_x, item.displayed_y] for item in items], dtype=np.float64
        ).reshape(-1, 2),
        f"{prefix}_temporal_phases": np.asarray([item.phase for item in items], dtype="U16"),
        f"{prefix}_temporal_confidence": np.asarray(
            [item.confidence for item in items], dtype=np.float64
        ),
    }


def migrate_feature_matrix(
    values: np.ndarray,
    source_feature_names: Sequence[str],
) -> np.ndarray:
    """Map any saved feature schema into the current schema by field name."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(source_feature_names):
        raise ValueError("saved feature matrix does not match its feature_names metadata")
    if len(set(source_feature_names)) != len(source_feature_names):
        raise ValueError("saved feature_names contains duplicates")
    migrated = np.zeros((matrix.shape[0], len(FEATURE_NAMES)), dtype=np.float64)
    destination = {name: index for index, name in enumerate(FEATURE_NAMES)}
    copied = 0
    for source_index, name in enumerate(source_feature_names):
        target_index = destination.get(str(name))
        if target_index is not None:
            migrated[:, target_index] = matrix[:, source_index]
            copied += 1
    if copied < 20:
        raise ValueError("saved run has too few recognized calibration features")
    return migrated


class CalibrationRunStore:
    """Persist privacy-preserving numeric evidence for calibration debugging."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or _default_run_directory()

    def save(
        self,
        *,
        training_samples: Sequence[CalibrationSample],
        validation_samples: Sequence[GeometryValidationSample],
        validation_temporal_frames: Sequence[TemporalValidationFrame] = (),
        pose_frames: Sequence[PoseCalibrationFrame],
        model: CalibrationModel | None,
        monitor: MonitorGeometry,
        metrics: CalibrationMetrics | None,
        context: dict[str, object] | None = None,
        selected_model_name: str = "",
        foundation_camera_frames: Sequence[FoundationFrame] = (),
        foundation_center_frames: Sequence[FoundationFrame] = (),
        foundation_screen_samples: Sequence[CalibrationSample] = (),
        intrinsics_observations: Sequence[IntrinsicsObservation] = (),
        ray_corrector: RayCorrector | None = None,
        raw_foundation_monitor: MonitorGeometry | None = None,
        raw_selection_samples: Sequence[GeometryValidationSample] = (),
        raw_confirmation_samples: Sequence[GeometryValidationSample] = (),
        rejected_raw_confirmation_samples: Sequence[GeometryValidationSample] = (),
        raw_baseline_metrics: CalibrationMetrics | None = None,
        raw_selection_metrics: CalibrationMetrics | None = None,
        raw_confirmation_metrics: CalibrationMetrics | None = None,
        status: str = "completed",
        failure_reason: str = "",
        camera_extrinsics_error: str = "",
        camera_extrinsics_estimate: CameraExtrinsicsEstimate | None = None,
    ) -> Path:
        if status not in {"completed", "failed"}:
            raise ValueError("calibration run status must be completed or failed")
        created = datetime.now(UTC)
        metadata = {
            "version": CALIBRATION_RUN_VERSION,
            "created_at": created.isoformat(),
            "privacy": (
                "numeric calibration features and selected rigid landmarks only; "
                "no camera images or video"
            ),
            "feature_names": list(FEATURE_NAMES),
            "head_pose_evidence_schema": {
                "estimator": "solvePnP-rigid-face-v1",
                "landmark_indices": SolvePnPHeadPoseEstimator.LANDMARK_INDICES.tolist(),
                "model_points_mm": np.round(SolvePnPHeadPoseEstimator.MODEL_POINTS, 8).tolist(),
                "solve_point_positions": (SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS.tolist()),
                "camera_axes": "OpenCV: +X right, +Y down, +Z away from lens",
                "frame_size_order": ["width", "height"],
            },
            "geometry": geometry_fingerprint(monitor),
            "camera_extrinsics": {
                "source": monitor.camera_geometry_source,
                "observation_basis": (
                    [
                        "measured-monitor-mount",
                        "screen-facing-head-pose",
                        "guided-center-rays",
                        "lens-fixation",
                        "eye-origin-parallax",
                    ]
                    if monitor.camera_geometry_source.startswith("measured-mount+")
                    else (
                        [
                            "guided-opposite-translations",
                            "screen-facing-head-pose",
                            "guided-center-rays",
                            "five-screen-anchor-rays",
                            "lens-fixation",
                            "eye-origin-parallax",
                        ]
                        if monitor.camera_geometry_source
                        in {
                            "automatic-screen-facing-head-pose",
                            "automatic-five-anchor-head-pose",
                        }
                        else ["screen-target-rays", "lens-fixation", "eye-origin-parallax"]
                    )
                    if monitor.camera_geometry_source.startswith("automatic")
                    else ["fallback"]
                ),
                "position_source": (
                    str(camera_extrinsics_estimate.position_source)
                    if camera_extrinsics_estimate is not None
                    else (
                        "measured-monitor-mount"
                        if monitor.camera_geometry_source.startswith("measured-mount+")
                        else "automatic-or-fallback"
                    )
                ),
                "confidence": monitor.camera_geometry_confidence,
                "residual_mm": monitor.camera_geometry_residual_mm,
                "observation_count": monitor.camera_geometry_observations,
                "screen_anchor_observation_count": int(
                    getattr(camera_extrinsics_estimate, "screen_anchor_observation_count", 0)
                ),
                "rejection_reason": str(camera_extrinsics_error),
                "unconstrained_candidate_xyz_mm": (
                    None
                    if getattr(camera_extrinsics_estimate, "unconstrained_translation_mm", None)
                    is None
                    else np.asarray(
                        camera_extrinsics_estimate.unconstrained_translation_mm,
                        dtype=np.float64,
                    ).tolist()
                ),
                "anchor_disagreement_mm": (
                    None
                    if not math.isfinite(
                        float(
                            getattr(
                                camera_extrinsics_estimate,
                                "anchor_disagreement_mm",
                                math.nan,
                            )
                        )
                    )
                    else float(camera_extrinsics_estimate.anchor_disagreement_mm)
                ),
            },
            "context": context or {},
            "selected_model_name": selected_model_name,
            "status": status,
            "failure_reason": str(failure_reason),
            "ray_corrector": None if ray_corrector is None else ray_corrector.to_dict(),
            "raw_foundation_geometry": (
                None
                if raw_foundation_monitor is None
                else geometry_fingerprint(raw_foundation_monitor)
            ),
            "raw_validation": {
                "baseline": (
                    None if raw_baseline_metrics is None else asdict(raw_baseline_metrics)
                ),
                "selection": (
                    None if raw_selection_metrics is None else asdict(raw_selection_metrics)
                ),
                "confirmation": (
                    None if raw_confirmation_metrics is None else asdict(raw_confirmation_metrics)
                ),
            },
            "metrics": None if metrics is None else asdict(metrics),
            "model": None if model is None else model.to_dict(),
            "counts": {
                "training": len(training_samples),
                "validation": len(validation_samples),
                "validation_temporal": len(validation_temporal_frames),
                "pose": len(pose_frames),
                "foundation_camera": len(foundation_camera_frames),
                "foundation_center": len(foundation_center_frames),
                "foundation_screen": len(foundation_screen_samples),
                "intrinsics": len(intrinsics_observations),
                "raw_selection": len(raw_selection_samples),
                "raw_confirmation": len(raw_confirmation_samples),
                "rejected_raw_confirmation": len(rejected_raw_confirmation_samples),
            },
        }
        training_targets = np.asarray(
            [[sample.target_x, sample.target_y] for sample in training_samples],
            dtype=np.float64,
        ).reshape(-1, 2)
        validation_targets = np.asarray(
            [[sample.target.x, sample.target.y] for sample in validation_samples],
            dtype=np.float64,
        ).reshape(-1, 2)
        pose_samples = [frame.sample for frame in pose_frames]
        head_pose_payload: dict[str, np.ndarray] = {}
        for prefix, items in (
            ("training", training_samples),
            ("validation", validation_samples),
            ("pose", pose_samples),
            ("foundation_camera", foundation_camera_frames),
            ("foundation_center", foundation_center_frames),
            ("foundation_screen", foundation_screen_samples),
            ("raw_selection", raw_selection_samples),
            ("raw_confirmation", raw_confirmation_samples),
            ("rejected_raw_confirmation", rejected_raw_confirmation_samples),
        ):
            head_pose_payload.update(_head_pose_evidence_payload(prefix, items))
        intrinsics_payload = _intrinsics_observation_payload(intrinsics_observations)
        raw_validation_payload = {}
        for prefix, items in (
            ("raw_selection", raw_selection_samples),
            ("raw_confirmation", raw_confirmation_samples),
            ("rejected_raw_confirmation", rejected_raw_confirmation_samples),
        ):
            raw_validation_payload.update(_geometry_validation_payload(prefix, items))
        temporal_validation_payload = _temporal_validation_payload(
            "validation", validation_temporal_frames
        )

        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / created.strftime("calibration-%Y%m%d-%H%M%S-%f.npz")
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as output:
            np.savez_compressed(
                output,
                metadata_json=np.asarray(json.dumps(metadata, separators=(",", ":"))),
                training_features=_features(training_samples),
                training_targets=training_targets,
                training_weights=np.asarray(
                    [sample.weight for sample in training_samples], dtype=np.float64
                ),
                training_geometry_motion_steps=np.asarray(
                    [sample.geometry_motion_step for sample in training_samples], dtype="U16"
                ),
                training_timestamps_unix=np.asarray(
                    [sample.timestamp_unix for sample in training_samples], dtype=np.float64
                ),
                training_gaze_origins=np.asarray(
                    [sample.gaze_origin for sample in training_samples], dtype=np.float64
                ).reshape(-1, 3),
                training_gaze_directions=np.asarray(
                    [sample.gaze_direction for sample in training_samples], dtype=np.float64
                ).reshape(-1, 3),
                training_neural_raw_gaze_origins=np.asarray(
                    [
                        sample.neural_raw_gaze_origin
                        if sample.neural_raw_gaze_origin is not None
                        else sample.gaze_origin
                        for sample in training_samples
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                training_neural_raw_gaze_directions=np.asarray(
                    [
                        sample.neural_raw_gaze_direction
                        if sample.neural_raw_gaze_direction is not None
                        else sample.gaze_direction
                        for sample in training_samples
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                validation_features=_features(validation_samples),
                validation_targets=validation_targets,
                validation_regions=np.asarray(
                    [sample.target.region for sample in validation_samples], dtype="U64"
                ),
                validation_confidence=np.asarray(
                    [sample.confidence for sample in validation_samples], dtype=np.float64
                ),
                validation_distance_mm=np.asarray(
                    [sample.distance_mm for sample in validation_samples], dtype=np.float64
                ),
                validation_timestamps_unix=np.asarray(
                    [sample.timestamp_unix for sample in validation_samples], dtype=np.float64
                ),
                validation_displayed_points=np.asarray(
                    [[sample.displayed_x, sample.displayed_y] for sample in validation_samples],
                    dtype=np.float64,
                ).reshape(-1, 2),
                validation_gaze_origins=np.asarray(
                    [sample.gaze_origin for sample in validation_samples], dtype=np.float64
                ).reshape(-1, 3),
                validation_gaze_directions=np.asarray(
                    [sample.gaze_direction for sample in validation_samples], dtype=np.float64
                ).reshape(-1, 3),
                validation_neural_raw_gaze_origins=np.asarray(
                    [
                        sample.neural_raw_gaze_origin
                        if sample.neural_raw_gaze_origin is not None
                        else sample.gaze_origin
                        for sample in validation_samples
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                validation_neural_raw_gaze_directions=np.asarray(
                    [
                        sample.neural_raw_gaze_direction
                        if sample.neural_raw_gaze_direction is not None
                        else sample.gaze_direction
                        for sample in validation_samples
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                pose_features=_features(pose_samples),
                pose_steps=np.asarray([frame.step_key for frame in pose_frames], dtype="U16"),
                pose_passes=np.asarray([frame.pass_key for frame in pose_frames], dtype="U16"),
                pose_timestamps_unix=np.asarray(
                    [sample.timestamp_unix for sample in pose_samples], dtype=np.float64
                ),
                pose_targets=np.asarray(
                    [[sample.target_x, sample.target_y] for sample in pose_samples],
                    dtype=np.float64,
                ).reshape(-1, 2),
                pose_gaze_origins=np.asarray(
                    [sample.gaze_origin for sample in pose_samples], dtype=np.float64
                ).reshape(-1, 3),
                pose_gaze_directions=np.asarray(
                    [sample.gaze_direction for sample in pose_samples], dtype=np.float64
                ).reshape(-1, 3),
                pose_raw_gaze_origins=np.asarray(
                    [
                        frame.raw_gaze_origin
                        if frame.raw_gaze_origin is not None
                        else frame.sample.gaze_origin
                        for frame in pose_frames
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                pose_raw_gaze_directions=np.asarray(
                    [
                        frame.raw_gaze_direction
                        if frame.raw_gaze_direction is not None
                        else frame.sample.gaze_direction
                        for frame in pose_frames
                    ],
                    dtype=np.float64,
                ).reshape(-1, 3),
                foundation_camera_origins=np.asarray(
                    [frame.origin for frame in foundation_camera_frames], dtype=np.float64
                ).reshape(-1, 3),
                foundation_camera_directions=np.asarray(
                    [frame.direction for frame in foundation_camera_frames], dtype=np.float64
                ).reshape(-1, 3),
                foundation_camera_confidence=np.asarray(
                    [frame.confidence for frame in foundation_camera_frames], dtype=np.float64
                ),
                foundation_center_origins=np.asarray(
                    [frame.origin for frame in foundation_center_frames], dtype=np.float64
                ).reshape(-1, 3),
                foundation_center_directions=np.asarray(
                    [frame.direction for frame in foundation_center_frames], dtype=np.float64
                ).reshape(-1, 3),
                foundation_center_confidence=np.asarray(
                    [frame.confidence for frame in foundation_center_frames], dtype=np.float64
                ),
                foundation_screen_features=_features(foundation_screen_samples),
                foundation_screen_targets=np.asarray(
                    [[sample.target_x, sample.target_y] for sample in foundation_screen_samples],
                    dtype=np.float64,
                ).reshape(-1, 2),
                foundation_screen_weights=np.asarray(
                    [sample.weight for sample in foundation_screen_samples], dtype=np.float64
                ),
                foundation_screen_gaze_origins=np.asarray(
                    [sample.gaze_origin for sample in foundation_screen_samples],
                    dtype=np.float64,
                ).reshape(-1, 3),
                foundation_screen_gaze_directions=np.asarray(
                    [sample.gaze_direction for sample in foundation_screen_samples],
                    dtype=np.float64,
                ).reshape(-1, 3),
                **head_pose_payload,
                **intrinsics_payload,
                **raw_validation_payload,
                **temporal_validation_payload,
            )
        temporary.replace(path)
        return path
