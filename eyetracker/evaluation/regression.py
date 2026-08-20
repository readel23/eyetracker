from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    estimate_automatic_intrinsics,
)
from eyetracker.calibration.camera_extrinsics import estimate_camera_extrinsics
from eyetracker.calibration.comparison import fit_best_calibration_model
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.run_store import migrate_feature_matrix
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    angular_screen_error_degrees,
    calculate_validation_metrics,
)
from eyetracker.gaze.models import GazeRay
from eyetracker.gaze.personal_selection import (
    RAW_CONFIRMATION_P95_RATIO,
    RAW_MEDIAN_LIMIT_PX,
    RAW_P95_LIMIT_PX,
    RAW_P95_SELECTION_TOLERANCE,
    RAW_REQUIRED_SCORE_GAIN,
    fit_personal_ray_candidates,
)
from eyetracker.gaze.ray_corrector import RayCorrector, ray_corrector_from_dict
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.head_pose import HeadPoseEvidence

EVALUATION_VERSION = 4


@dataclass(frozen=True, slots=True)
class RegressionPolicy:
    """Statistical acceptance margins, never geometric corrections."""

    median_relative: float = 0.03
    median_absolute_px: float = 2.0
    p95_relative: float = 0.03
    p95_absolute_px: float = 3.0
    regional_relative: float = 0.05
    regional_absolute_px: float = 3.0
    bucket_relative: float = 0.05
    bucket_absolute_px: float = 4.0
    stability_relative: float = 0.05
    stability_absolute_px: float = 3.0
    minimum_improvement_relative: float = 0.01
    minimum_improvement_px: float = 1.0


def _monitor_from_geometry(geometry: dict[str, Any]) -> MonitorGeometry:
    return MonitorGeometry(
        pixel_width=int(geometry["pixel_width"]),
        pixel_height=int(geometry["pixel_height"]),
        physical_width_mm=float(geometry["physical_width_mm"]),
        physical_height_mm=float(geometry["physical_height_mm"]),
        camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(
            geometry.get("monitor_rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64
        ),
        camera_rotation_deg=np.asarray(
            geometry.get("camera_rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64
        ),
        camera_origin_scale=float(geometry.get("camera_origin_scale", 1.0)),
        gaze_bias_rotation=np.asarray(
            geometry.get("gaze_bias_rotation", np.eye(3)), dtype=np.float64
        ),
    )


def _monitor(metadata: dict[str, Any]) -> MonitorGeometry:
    geometry = metadata.get("geometry")
    if not isinstance(geometry, dict):
        raise TypeError("recorded run has no monitor geometry")
    return _monitor_from_geometry(geometry)


def _features(
    archive: np.lib.npyio.NpzFile, key: str, metadata: dict[str, Any]
) -> NDArray[np.float64]:
    names = metadata.get("feature_names")
    if not isinstance(names, list):
        raise TypeError("recorded run has no feature_names schema")
    return migrate_feature_matrix(
        np.asarray(archive[key], dtype=np.float64), [str(name) for name in names]
    )


def _input_fingerprint(arrays: dict[str, NDArray[Any]]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _regions(targets: NDArray[np.float64], monitor: MonitorGeometry) -> NDArray[np.str_]:
    normalized = targets / np.asarray([monitor.pixel_width, monitor.pixel_height])
    horizontal_edge = (normalized[:, 0] <= 0.20) | (normalized[:, 0] >= 0.80)
    vertical_edge = (normalized[:, 1] <= 0.20) | (normalized[:, 1] >= 0.80)
    return np.where(
        horizontal_edge & vertical_edge,
        "corners",
        np.where(horizontal_edge | vertical_edge, "edges", "center"),
    )


def _stage_metrics(
    predictions: NDArray[np.float64],
    targets: NDArray[np.float64],
    origins: NDArray[np.float64],
    monitor: MonitorGeometry,
    mask: NDArray[np.bool_] | None = None,
) -> dict[str, float | int]:
    valid = np.all(np.isfinite(predictions), axis=1) & np.all(np.isfinite(targets), axis=1)
    if mask is not None:
        valid &= mask
    predictions = predictions[valid]
    targets = targets[valid]
    origins = origins[valid]
    if not len(predictions):
        return {"samples": 0, "targets": 0}
    rounded = np.round(targets, 4)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    observations: list[ValidationObservation] = []
    stability = []
    for index, target in enumerate(unique):
        group = predictions[inverse == index]
        group_origins = origins[inverse == index]
        center = np.median(group, axis=0)
        origin = np.median(group_origins, axis=0)
        observations.append(
            ValidationObservation(
                target=CalibrationTarget(float(target[0]), float(target[1]), "evaluation"),
                predicted_x=float(center[0]),
                predicted_y=float(center[1]),
                distance_mm=float(abs(origin[2])),
                eye_origin_camera_mm=origin,
            )
        )
        stability.append(float(np.percentile(np.linalg.norm(group - center, axis=1), 90)))
    errors = np.asarray(
        [
            math.hypot(item.predicted_x - item.target.x, item.predicted_y - item.target.y)
            for item in observations
        ],
        dtype=np.float64,
    )
    errors_mm = np.asarray(
        [
            math.hypot(
                (item.predicted_x - item.target.x) * monitor.mm_per_pixel_x,
                (item.predicted_y - item.target.y) * monitor.mm_per_pixel_y,
            )
            for item in observations
        ]
    )
    angular = np.asarray(
        [angular_screen_error_degrees(item, monitor) for item in observations], dtype=np.float64
    )
    region_names = _regions(unique, monitor)

    def region_median(name: str) -> float:
        values = errors[region_names == name]
        return float(np.median(values)) if len(values) else math.nan

    return {
        "samples": int(np.count_nonzero(valid)),
        "targets": len(unique),
        "mean_px": float(np.mean(errors)),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "mean_mm": float(np.mean(errors_mm)),
        "median_mm": float(np.median(errors_mm)),
        "p95_mm": float(np.percentile(errors_mm, 95)),
        "mean_angular_deg": float(np.mean(angular)),
        "stability_p90_px": float(np.median(stability)),
        "center_px": region_median("center"),
        "edges_px": region_median("edges"),
        "corners_px": region_median("corners"),
    }


_MIN_BUCKET_SPAN = {
    "yaw_deg": 3.0,
    "pitch_deg": 3.0,
    "roll_deg": 3.0,
    "translation_x_mm": 10.0,
    "translation_y_mm": 10.0,
    "distance_mm": 15.0,
    "combined_motion": 1.0,
}


def _bucket_report(
    predictions: NDArray[np.float64],
    targets: NDArray[np.float64],
    origins: NDArray[np.float64],
    states: dict[str, NDArray[np.float64]],
    monitor: MonitorGeometry,
) -> tuple[dict[str, Any], dict[str, float]]:
    reports: dict[str, Any] = {}
    drifts: dict[str, float] = {}
    rounded_targets = np.round(targets, 4)
    for name, values in states.items():
        finite = np.isfinite(values)
        if np.count_nonzero(finite) < 9:
            continue
        span = float(np.ptp(values[finite]))
        if span < _MIN_BUCKET_SPAN[name]:
            continue
        lower, upper = np.quantile(values[finite], [1.0 / 3.0, 2.0 / 3.0])
        if upper - lower <= 1e-9:
            continue
        masks = {
            "low": finite & (values <= lower),
            "middle": finite & (values > lower) & (values < upper),
            "high": finite & (values >= upper),
        }
        reports[name] = {
            "bounds": [float(lower), float(upper)],
            "span": span,
            "buckets": {
                label: _stage_metrics(predictions, targets, origins, monitor, mask)
                for label, mask in masks.items()
            },
        }
        target_drifts = []
        for target in np.unique(rounded_targets, axis=0):
            target_mask = np.all(rounded_targets == target, axis=1)
            centers = []
            for mask in masks.values():
                group = predictions[target_mask & mask]
                group = group[np.all(np.isfinite(group), axis=1)]
                if len(group) >= 2:
                    centers.append(np.median(group, axis=0))
            if len(centers) >= 2:
                centers_array = np.asarray(centers)
                target_drifts.append(
                    max(
                        float(np.linalg.norm(left - right))
                        for index, left in enumerate(centers_array)
                        for right in centers_array[index + 1 :]
                    )
                )
        if target_drifts:
            drifts[name] = float(np.percentile(target_drifts, 95))
    return reports, drifts


def _ray_predictions(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    monitor: MonitorGeometry,
) -> NDArray[np.float64]:
    predictions = []
    for origin, direction in zip(origins, directions, strict=True):
        hit = intersect_gaze_ray_with_monitor(GazeRay(origin, direction), monitor)
        predictions.append([hit.raw_x, hit.raw_y])
    return np.asarray(predictions, dtype=np.float64)


def _corrected_ray_predictions(
    corrector: RayCorrector,
    features: NDArray[np.float64],
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    monitor: MonitorGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    predictions = []
    corrected_origins = []
    for feature, origin, direction in zip(features, origins, directions, strict=True):
        ray = corrector.correct_feature_ray(feature, GazeRay(origin, direction))
        hit = intersect_gaze_ray_with_monitor(ray, monitor)
        predictions.append([hit.raw_x, hit.raw_y])
        corrected_origins.append(np.asarray(ray.origin, dtype=np.float64))
    return np.asarray(predictions, dtype=np.float64), np.asarray(
        corrected_origins, dtype=np.float64
    )


def _head_pose_evidence_objects(
    archive: np.lib.npyio.NpzFile,
    prefix: str,
    count: int,
) -> list[HeadPoseEvidence | None]:
    keys = {
        "points": f"{prefix}_head_pose_landmark_points_px",
        "sizes": f"{prefix}_head_pose_frame_sizes_px",
        "rotations": f"{prefix}_head_pose_rotation_vectors",
        "translations": f"{prefix}_head_pose_translation_vectors_mm",
        "confidences": f"{prefix}_head_pose_confidence",
        "present": f"{prefix}_head_pose_evidence_present",
    }
    if any(key not in archive.files for key in keys.values()):
        return [None] * count
    points = np.asarray(archive[keys["points"]], dtype=np.float64)
    sizes = np.asarray(archive[keys["sizes"]], dtype=np.int32)
    rotations = np.asarray(archive[keys["rotations"]], dtype=np.float64)
    translations = np.asarray(archive[keys["translations"]], dtype=np.float64)
    confidences = np.asarray(archive[keys["confidences"]], dtype=np.float64)
    present = np.asarray(archive[keys["present"]], dtype=np.bool_)
    if (
        len(points) != count
        or sizes.shape != (count, 2)
        or rotations.shape != (count, 3)
        or translations.shape != (count, 3)
        or confidences.shape != (count,)
        or present.shape != (count,)
    ):
        raise ValueError(f"{prefix} head-pose evidence arrays are inconsistent")
    evidence: list[HeadPoseEvidence | None] = []
    for index in range(count):
        if not present[index]:
            evidence.append(None)
            continue
        evidence.append(
            HeadPoseEvidence(
                points[index],
                (int(sizes[index, 0]), int(sizes[index, 1])),
                rotations[index],
                translations[index],
                float(confidences[index]),
            )
        )
    return evidence


def _saved_validation_samples(
    archive: np.lib.npyio.NpzFile,
    metadata: dict[str, Any],
    prefix: str,
) -> list[GeometryValidationSample]:
    required = (
        f"{prefix}_features",
        f"{prefix}_targets",
        f"{prefix}_regions",
        f"{prefix}_confidence",
        f"{prefix}_distance_mm",
        f"{prefix}_neural_raw_gaze_origins",
        f"{prefix}_neural_raw_gaze_directions",
    )
    if any(key not in archive.files for key in required):
        return []
    features = _features(archive, f"{prefix}_features", metadata)
    targets = np.asarray(archive[f"{prefix}_targets"], dtype=np.float64)
    regions = np.asarray(archive[f"{prefix}_regions"], dtype="U64")
    confidences = np.asarray(archive[f"{prefix}_confidence"], dtype=np.float64)
    distances = np.asarray(archive[f"{prefix}_distance_mm"], dtype=np.float64)
    origins = np.asarray(archive[f"{prefix}_neural_raw_gaze_origins"], dtype=np.float64)
    directions = np.asarray(archive[f"{prefix}_neural_raw_gaze_directions"], dtype=np.float64)
    count = len(features)
    if (
        targets.shape != (count, 2)
        or regions.shape != (count,)
        or confidences.shape != (count,)
        or distances.shape != (count,)
        or origins.shape != (count, 3)
        or directions.shape != (count, 3)
    ):
        raise ValueError(f"{prefix} validation arrays are inconsistent")
    evidence = _head_pose_evidence_objects(archive, prefix, count)
    timestamps = (
        np.asarray(archive[f"{prefix}_timestamps_unix"], dtype=np.float64)
        if f"{prefix}_timestamps_unix" in archive.files
        else np.full(count, np.nan, dtype=np.float64)
    )
    displayed = (
        np.asarray(archive[f"{prefix}_displayed_points"], dtype=np.float64)
        if f"{prefix}_displayed_points" in archive.files
        else np.full((count, 2), np.nan, dtype=np.float64)
    )
    if timestamps.shape != (count,) or displayed.shape != (count, 2):
        raise ValueError(f"{prefix} temporal validation arrays are inconsistent")
    return [
        GeometryValidationSample(
            CalibrationTarget(float(target[0]), float(target[1]), str(region)),
            feature,
            origin,
            direction,
            float(confidence),
            float(distance),
            origin.copy(),
            direction.copy(),
            pose_evidence,
            float(timestamp),
            float(display_point[0]),
            float(display_point[1]),
        )
        for feature, target, region, confidence, distance, origin, direction, pose_evidence, timestamp, display_point in zip(
            features,
            targets,
            regions,
            confidences,
            distances,
            origins,
            directions,
            evidence,
            timestamps,
            displayed,
            strict=True,
        )
    ]


def _temporal_trace_report(
    timestamps: NDArray[np.float64],
    targets: NDArray[np.float64],
    unfiltered: NDArray[np.float64] | None,
    displayed: NDArray[np.float64] | None,
    origins: NDArray[np.float64],
    monitor: MonitorGeometry,
    continuous_trace: dict[str, NDArray[Any]] | None = None,
) -> dict[str, Any]:
    """Report the observed post-filter cursor without inventing missing timing.

    Current run schema stores frames collected after the target settling
    interval. That is sufficient for stationary jitter and frame cadence, but
    not for honest target-transition latency; the latter remains explicitly
    unavailable until continuous transition frames are recorded.
    """
    count = len(targets)
    if (
        unfiltered is None
        or displayed is None
        or timestamps.shape != (count,)
        or displayed.shape != (count, 2)
    ):
        return {
            "available": False,
            "reason": "run predates timestamped post-filter display traces",
        }
    valid = (
        np.isfinite(timestamps)
        & np.all(np.isfinite(unfiltered), axis=1)
        & np.all(np.isfinite(displayed), axis=1)
    )
    if np.count_nonzero(valid) < 3:
        return {"available": False, "reason": "too few finite display-trace frames"}
    unfiltered_metrics = _stage_metrics(unfiltered, targets, origins, monitor, valid)
    displayed_metrics = _stage_metrics(displayed, targets, origins, monitor, valid)
    cadence_timestamps = timestamps
    cadence_targets = targets
    if continuous_trace is not None:
        cadence_timestamps = np.asarray(continuous_trace["timestamps"], dtype=np.float64)
        cadence_targets = np.asarray(continuous_trace["targets"], dtype=np.float64)
    same_target = np.all(np.isclose(cadence_targets[1:], cadence_targets[:-1], atol=1e-4), axis=1)
    deltas = np.diff(cadence_timestamps)
    cadence = deltas[same_target & np.isfinite(deltas) & (deltas > 0.0)]
    raw_stability = float(unfiltered_metrics.get("stability_p90_px", math.nan))
    display_stability = float(displayed_metrics.get("stability_p90_px", math.nan))
    report: dict[str, Any] = {
        "available": True,
        "frames": int(np.count_nonzero(valid)),
        "unfiltered_stability_p90_px": raw_stability,
        "displayed_stability_p90_px": display_stability,
        "stability_ratio": (
            display_stability / raw_stability if raw_stability > 1e-9 else math.nan
        ),
        "median_frame_interval_ms": (
            float(np.median(cadence) * 1000.0) if len(cadence) else math.nan
        ),
        "p95_frame_interval_ms": (
            float(np.percentile(cadence, 95) * 1000.0) if len(cadence) else math.nan
        ),
        "continuous_transition_trace": continuous_trace is not None,
    }
    if continuous_trace is None:
        report.update(
            {
                "settling_latency_available": False,
                "settling_latency_reason": "only post-settle collection frames are recorded",
            }
        )
        return report
    report.update(_settling_latency_report(continuous_trace))
    return report


def _load_temporal_trace(
    archive: np.lib.npyio.NpzFile,
    prefix: str,
) -> dict[str, NDArray[Any]] | None:
    stem = f"{prefix}_temporal" if prefix else "temporal"
    keys = {
        "targets": f"{stem}_targets",
        "timestamps": f"{stem}_timestamps_unix",
        "unfiltered": f"{stem}_unfiltered_points",
        "displayed": f"{stem}_displayed_points",
        "phases": f"{stem}_phases",
        "confidence": f"{stem}_confidence",
    }
    if any(key not in archive.files for key in keys.values()):
        return None
    result: dict[str, NDArray[Any]] = {
        "targets": np.asarray(archive[keys["targets"]], dtype=np.float64),
        "timestamps": np.asarray(archive[keys["timestamps"]], dtype=np.float64),
        "unfiltered": np.asarray(archive[keys["unfiltered"]], dtype=np.float64),
        "displayed": np.asarray(archive[keys["displayed"]], dtype=np.float64),
        "phases": np.asarray(archive[keys["phases"]], dtype="U16"),
        "confidence": np.asarray(archive[keys["confidence"]], dtype=np.float64),
    }
    count = len(result["targets"])
    if (
        result["targets"].shape != (count, 2)
        or result["timestamps"].shape != (count,)
        or result["unfiltered"].shape != (count, 2)
        or result["displayed"].shape != (count, 2)
        or result["phases"].shape != (count,)
        or result["confidence"].shape != (count,)
    ):
        raise ValueError("continuous temporal trace arrays are inconsistent")
    if np.any(~np.isin(result["phases"], ["settling", "collecting"])):
        raise ValueError("continuous temporal trace contains an unknown phase")
    return result


def _settling_latency_report(trace: dict[str, NDArray[Any]]) -> dict[str, Any]:
    targets = np.asarray(trace["targets"], dtype=np.float64)
    timestamps = np.asarray(trace["timestamps"], dtype=np.float64)
    unfiltered = np.asarray(trace["unfiltered"], dtype=np.float64)
    displayed = np.asarray(trace["displayed"], dtype=np.float64)
    phases = np.asarray(trace["phases"], dtype="U16")
    if len(targets) < 6:
        return {
            "settling_latency_available": False,
            "settling_latency_reason": "too few continuous transition frames",
        }
    changes = np.flatnonzero(np.any(~np.isclose(targets[1:], targets[:-1], atol=1e-4), axis=1)) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(targets)]))
    endpoints: list[NDArray[np.float64] | None] = []
    for start, end in zip(starts, ends, strict=True):
        mask = (phases[start:end] == "collecting") & np.all(
            np.isfinite(unfiltered[start:end]), axis=1
        )
        values = unfiltered[start:end][mask]
        endpoints.append(np.median(values, axis=0) if len(values) >= 3 else None)

    def settled_at(
        values: NDArray[np.float64],
        endpoint: NDArray[np.float64],
        tolerance: float,
        segment_timestamps: NDArray[np.float64],
    ) -> float | None:
        inside = np.all(np.isfinite(values), axis=1) & (
            np.linalg.norm(values - endpoint, axis=1) <= tolerance
        )
        sustained = 3
        for index in range(max(len(inside) - sustained + 1, 0)):
            if bool(np.all(inside[index : index + sustained])):
                return float(segment_timestamps[index])
        return None

    unfiltered_latency: list[float] = []
    displayed_latency: list[float] = []
    filter_added_latency: list[float] = []
    amplitudes: list[float] = []
    for segment in range(1, len(starts)):
        previous_endpoint = endpoints[segment - 1]
        endpoint = endpoints[segment]
        if previous_endpoint is None or endpoint is None:
            continue
        amplitude = float(np.linalg.norm(endpoint - previous_endpoint))
        if not math.isfinite(amplitude) or amplitude <= 1e-6:
            continue
        # Standard 90%-of-step settling criterion. It scales with the actual
        # measured transition and introduces no screen-space correction.
        tolerance = 0.10 * amplitude
        start, end = int(starts[segment]), int(ends[segment])
        segment_timestamps = timestamps[start:end]
        if not len(segment_timestamps) or not math.isfinite(segment_timestamps[0]):
            continue
        raw_time = settled_at(unfiltered[start:end], endpoint, tolerance, segment_timestamps)
        display_time = settled_at(displayed[start:end], endpoint, tolerance, segment_timestamps)
        amplitudes.append(amplitude)
        if raw_time is not None:
            unfiltered_latency.append((raw_time - segment_timestamps[0]) * 1000.0)
        if display_time is not None:
            displayed_latency.append((display_time - segment_timestamps[0]) * 1000.0)
        if raw_time is not None and display_time is not None:
            filter_added_latency.append(max((display_time - raw_time) * 1000.0, 0.0))
    transition_count = max(len(starts) - 1, 0)
    if not displayed_latency:
        return {
            "settling_latency_available": False,
            "settling_latency_reason": "display output never met sustained 90%-step settling",
            "transition_count": transition_count,
            "settled_transition_count": 0,
        }

    def summary(values: list[float], percentile: float = 50.0) -> float:
        return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))

    return {
        "settling_latency_available": True,
        "settling_definition": "three consecutive frames within 10% of measured step amplitude",
        "transition_count": transition_count,
        "settled_transition_count": len(displayed_latency),
        "median_transition_amplitude_px": summary(amplitudes),
        "unfiltered_settling_median_ms": (
            summary(unfiltered_latency) if unfiltered_latency else math.nan
        ),
        "displayed_settling_median_ms": summary(displayed_latency),
        "displayed_settling_p95_ms": summary(displayed_latency, 95.0),
        "filter_added_settling_median_ms": (
            summary(filter_added_latency) if filter_added_latency else math.nan
        ),
        "filter_added_settling_p95_ms": (
            summary(filter_added_latency, 95.0) if filter_added_latency else math.nan
        ),
    }


def _raw_observations(
    samples: list[GeometryValidationSample],
    monitor: MonitorGeometry,
    corrector: RayCorrector | None = None,
) -> list[ValidationObservation]:
    grouped: dict[tuple[float, float, str], list[NDArray[np.float64]]] = {}
    for sample in samples:
        ray = GazeRay(sample.gaze_origin, sample.gaze_direction)
        if corrector is not None:
            ray = corrector.correct_feature_ray(sample.features, ray)
        hit = intersect_gaze_ray_with_monitor(ray, monitor)
        if math.isfinite(hit.raw_x) and math.isfinite(hit.raw_y):
            key = (sample.target.x, sample.target.y, sample.target.region)
            grouped.setdefault(key, []).append(
                np.asarray([hit.raw_x, hit.raw_y, *ray.origin], dtype=np.float64)
            )
    observations = []
    for (target_x, target_y, region), points in grouped.items():
        if len(points) < 3:
            continue
        point = np.median(np.asarray(points), axis=0)
        observations.append(
            ValidationObservation(
                CalibrationTarget(target_x, target_y, region),
                float(point[0]),
                float(point[1]),
                float(abs(point[4])),
                point[2:5].copy(),
            )
        )
    return observations


def _personal_ray_replay(
    training_samples: list[CalibrationSample],
    selection_samples: list[GeometryValidationSample],
    confirmation_samples: list[GeometryValidationSample],
    lens_frames: list[FoundationFrame],
    center_frames: list[FoundationFrame],
    foundation_monitor: MonitorGeometry,
) -> tuple[dict[str, Any], RayCorrector | None, MonitorGeometry]:
    if not selection_samples or not confirmation_samples:
        return (
            {
                "available": False,
                "reason": "run predates separate RAW selection/confirmation datasets",
            },
            None,
            foundation_monitor,
        )
    baseline_observations = _raw_observations(selection_samples, foundation_monitor)
    if len(baseline_observations) < 5:
        return (
            {"available": True, "accepted": False, "reason": "RAW selection coverage is invalid"},
            None,
            foundation_monitor,
        )
    baseline = calculate_validation_metrics(
        baseline_observations, foundation_monitor, training_samples
    )
    personal_monitor, fitted = fit_personal_ray_candidates(
        training_samples,
        selection_samples,
        lens_frames,
        center_frames,
        foundation_monitor,
    )
    scored = []
    for candidate in fitted:
        metrics = calculate_validation_metrics(
            candidate.validation.observations,
            personal_monitor,
            training_samples,
        )
        score = metrics.median_error_px + 0.35 * metrics.p95_error_px + 0.10 * metrics.mean_error_px
        scored.append((score, metrics, candidate))
    selected_corrector: RayCorrector | None = None
    selected_monitor = foundation_monitor
    selected_name = "two-anchor-foundation"
    selection_metrics = baseline
    if scored:
        _, candidate_metrics, candidate = min(
            scored,
            key=lambda item: (
                item[0],
                item[1].p95_error_px,
                item[1].median_error_px,
            ),
        )
        baseline_score = baseline.median_error_px + 0.35 * baseline.p95_error_px
        candidate_score = candidate_metrics.median_error_px + 0.35 * candidate_metrics.p95_error_px
        if candidate_score < baseline_score * (
            1.0 - RAW_REQUIRED_SCORE_GAIN
        ) and candidate_metrics.p95_error_px <= baseline.p95_error_px * (
            1.0 + RAW_P95_SELECTION_TOLERANCE
        ):
            selected_corrector = candidate.corrector
            selected_monitor = personal_monitor
            selected_name = candidate.name
            selection_metrics = candidate_metrics
    if selected_corrector is None and (
        baseline.median_error_px > RAW_MEDIAN_LIMIT_PX or baseline.p95_error_px > RAW_P95_LIMIT_PX
    ):
        return (
            {
                "available": True,
                "accepted": False,
                "reason": "neither foundation nor personal candidate passed RAW selection",
                "baseline_selection": asdict(baseline),
                "candidate_count": len(scored),
            },
            None,
            foundation_monitor,
        )
    confirmation_observations = _raw_observations(
        confirmation_samples,
        selected_monitor,
        selected_corrector,
    )
    if len(confirmation_observations) < 5:
        return (
            {
                "available": True,
                "accepted": False,
                "reason": "RAW confirmation coverage is invalid",
                "selected": selected_name,
            },
            None,
            foundation_monitor,
        )
    confirmation = calculate_validation_metrics(
        confirmation_observations,
        selected_monitor,
        training_samples,
    )
    rejected_candidate = None
    confirmation_failed = (
        confirmation.median_error_px > RAW_MEDIAN_LIMIT_PX
        or confirmation.p95_error_px > RAW_P95_LIMIT_PX
        or confirmation.p95_error_px > selection_metrics.p95_error_px * RAW_CONFIRMATION_P95_RATIO
    )
    if confirmation_failed and selected_corrector is not None:
        rejected_candidate = {
            "name": selected_name,
            "selection": asdict(selection_metrics),
            "confirmation": asdict(confirmation),
        }
        selected_corrector = None
        selected_monitor = foundation_monitor
        selected_name = "two-anchor-foundation"
        selection_metrics = baseline
        confirmation_observations = _raw_observations(confirmation_samples, foundation_monitor)
        confirmation = calculate_validation_metrics(
            confirmation_observations,
            foundation_monitor,
            training_samples,
        )
        confirmation_failed = (
            confirmation.median_error_px > RAW_MEDIAN_LIMIT_PX
            or confirmation.p95_error_px > RAW_P95_LIMIT_PX
            or confirmation.p95_error_px
            > selection_metrics.p95_error_px * RAW_CONFIRMATION_P95_RATIO
        )
    report = {
        "available": True,
        "accepted": not confirmation_failed,
        "selected": selected_name,
        "candidate_count": len(scored),
        "baseline_selection": asdict(baseline),
        "selection": asdict(selection_metrics),
        "confirmation": asdict(confirmation),
        "rejected_candidate": rejected_candidate,
    }
    if confirmation_failed:
        report["reason"] = "fresh RAW confirmation failed"
        return report, None, foundation_monitor
    return report, selected_corrector, selected_monitor


def _head_pose_reprojection_report(
    archive: np.lib.npyio.NpzFile,
    metadata: dict[str, Any],
    *,
    prefix: str = "validation",
) -> dict[str, Any]:
    """Reproject recorded solvePnP evidence with the exact optical model used.

    This is intentionally diagnostic: it exposes whether distance/head-pose
    errors originate before camera-to-monitor geometry. It never adjusts gaze
    or accepts an intrinsics candidate.
    """
    required = {
        "points": f"{prefix}_head_pose_landmark_points_px",
        "sizes": f"{prefix}_head_pose_frame_sizes_px",
        "rotations": f"{prefix}_head_pose_rotation_vectors",
        "translations": f"{prefix}_head_pose_translation_vectors_mm",
        "present": f"{prefix}_head_pose_evidence_present",
    }
    missing = [key for key in required.values() if key not in archive.files]
    if missing:
        return {
            "available": False,
            "reason": "legacy run has no numeric solvePnP correspondences",
        }
    schema = metadata.get("head_pose_evidence_schema")
    if not isinstance(schema, dict):
        return {"available": False, "reason": "head-pose evidence schema is missing"}
    model_points = np.asarray(schema.get("model_points_mm"), dtype=np.float64)
    solve_positions_value = schema.get("solve_point_positions")
    solve_positions = (
        np.arange(len(model_points), dtype=np.int64)
        if solve_positions_value is None
        else np.asarray(solve_positions_value, dtype=np.int64)
    )
    points = np.asarray(archive[required["points"]], dtype=np.float64)
    sizes = np.asarray(archive[required["sizes"]], dtype=np.int32)
    rotations = np.asarray(archive[required["rotations"]], dtype=np.float64)
    translations = np.asarray(archive[required["translations"]], dtype=np.float64)
    present = np.asarray(archive[required["present"]], dtype=np.bool_)
    if (
        model_points.ndim != 2
        or model_points.shape[1:] != (3,)
        or solve_positions.ndim != 1
        or len(solve_positions) < 4
        or np.any(solve_positions < 0)
        or np.any(solve_positions >= len(model_points))
        or len(np.unique(solve_positions)) != len(solve_positions)
        or points.shape != (len(present), len(model_points), 2)
        or sizes.shape != (len(present), 2)
        or rotations.shape != (len(present), 3)
        or translations.shape != (len(present), 3)
    ):
        return {"available": False, "reason": "head-pose evidence arrays are inconsistent"}
    valid = (
        present
        & np.all(np.isfinite(points), axis=(1, 2))
        & np.all(np.isfinite(rotations), axis=1)
        & np.all(np.isfinite(translations), axis=1)
        & np.all(sizes > 0, axis=1)
        & (translations[:, 2] > 1.0)
    )
    if not np.any(valid):
        return {
            "available": False,
            "reason": "run contains no valid solvePnP evidence",
            "recorded_frames": len(present),
        }
    context = metadata.get("context")
    intrinsics = context.get("camera_intrinsics") if isinstance(context, dict) else None
    calibrated = isinstance(intrinsics, dict)
    if calibrated:
        # The schema's model_points_mm is the static canonical model; the
        # personal face scale actually in effect at capture time travels on
        # the recorded camera_intrinsics (CameraIntrinsics.face_scale), not on
        # the schema, so it must be applied here to replay the exact geometry
        # that produced this evidence rather than silently reprojecting
        # against the unscaled model.
        model_points = model_points * float(intrinsics.get("face_scale", 1.0))
    errors = []
    point_p95 = []
    all_landmark_errors = []
    all_landmark_point_p95 = []
    valid_indices = np.flatnonzero(valid)
    for index in valid_indices:
        width, height = (int(value) for value in sizes[index])
        if calibrated:
            matrix = np.asarray(intrinsics.get("matrix"), dtype=np.float64)
            distortion = np.asarray(intrinsics.get("distortion"), dtype=np.float64).reshape(-1)
            source_width = int(intrinsics.get("calibration_width", width))
            source_height = int(intrinsics.get("calibration_height", height))
            if matrix.shape != (3, 3) or distortion.size < 4:
                return {"available": False, "reason": "recorded camera intrinsics are invalid"}
            matrix = matrix.copy()
            matrix[0, 0] *= width / source_width
            matrix[0, 2] *= width / source_width
            matrix[1, 1] *= height / source_height
            matrix[1, 2] *= height / source_height
        else:
            focal = float(max(width, height))
            matrix = np.asarray(
                [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            distortion = np.zeros(4, dtype=np.float64)
        projected, _ = cv2.projectPoints(
            model_points,
            rotations[index].reshape(3, 1),
            translations[index].reshape(3, 1),
            matrix,
            distortion,
        )
        residuals = np.linalg.norm(projected.reshape(-1, 2) - points[index], axis=1)
        solve_residuals = residuals[solve_positions]
        errors.append(float(np.sqrt(np.mean(solve_residuals**2))))
        point_p95.append(float(np.percentile(solve_residuals, 95)))
        all_landmark_errors.append(float(np.sqrt(np.mean(residuals**2))))
        all_landmark_point_p95.append(float(np.percentile(residuals, 95)))
    errors_array = np.asarray(errors, dtype=np.float64)
    point_p95_array = np.asarray(point_p95, dtype=np.float64)
    kept_translations = translations[valid]
    kept_rotations = np.degrees(rotations[valid])
    unique_sizes = np.unique(sizes[valid], axis=0)
    return {
        "available": True,
        "intrinsics_source": "calibrated" if calibrated else "approximate-fallback",
        "recorded_frames": len(present),
        "valid_frames": len(errors_array),
        "solve_point_count": len(solve_positions),
        "median_rms_px": float(np.median(errors_array)),
        "p95_rms_px": float(np.percentile(errors_array, 95)),
        "p95_landmark_residual_px": float(np.percentile(point_p95_array, 95)),
        "all_evidence_median_rms_px": float(np.median(all_landmark_errors)),
        "all_evidence_p95_rms_px": float(np.percentile(all_landmark_errors, 95)),
        "all_evidence_p95_landmark_residual_px": float(np.percentile(all_landmark_point_p95, 95)),
        "translation_span_mm": np.ptp(kept_translations, axis=0).tolist(),
        "rotation_vector_span_deg": np.ptp(kept_rotations, axis=0).tolist(),
        "distance_median_mm": float(np.median(kept_translations[:, 2])),
        "distance_span_mm": float(np.ptp(kept_translations[:, 2])),
        "frame_sizes_px": unique_sizes.tolist(),
    }


def _automatic_intrinsics_replay(
    archive: np.lib.npyio.NpzFile, metadata: dict[str, Any]
) -> dict[str, Any]:
    keys = {
        "points": "intrinsics_landmark_points_px",
        "sizes": "intrinsics_frame_sizes_px",
        "poses": "intrinsics_initial_yaw_pitch_deg",
        "centers": "intrinsics_face_centers_normalized",
        "rotations": "intrinsics_facial_rotation_matrices",
        "rotation_present": "intrinsics_facial_rotation_present",
    }
    if any(key not in archive.files for key in keys.values()):
        return {
            "available": False,
            "reason": "legacy run has no automatic-intrinsics observations",
        }
    points = np.asarray(archive[keys["points"]], dtype=np.float64)
    sizes = np.asarray(archive[keys["sizes"]], dtype=np.int32)
    poses = np.asarray(archive[keys["poses"]], dtype=np.float64)
    centers = np.asarray(archive[keys["centers"]], dtype=np.float64)
    rotations = np.asarray(archive[keys["rotations"]], dtype=np.float64)
    rotation_present = np.asarray(archive[keys["rotation_present"]], dtype=np.bool_)
    count = len(points)
    if count == 0:
        return {"available": False, "reason": "run used saved or fallback intrinsics"}
    if (
        points.shape[1:] != (11, 2)
        or sizes.shape != (count, 2)
        or poses.shape != (count, 2)
        or centers.shape != (count, 2)
        or rotations.shape != (count, 3, 3)
        or rotation_present.shape != (count,)
    ):
        return {"available": False, "reason": "automatic-intrinsics arrays are inconsistent"}
    # Runs recorded before schema v16 have no iris measurement at all; treat
    # every observation as "not measured" (NaN) rather than rejecting the run,
    # exactly as personal_face_scale() already handles a per-observation NaN.
    if "intrinsics_iris_diameter_px" in archive.files:
        iris = np.asarray(archive["intrinsics_iris_diameter_px"], dtype=np.float64)
        if iris.shape != (count,):
            return {"available": False, "reason": "automatic-intrinsics arrays are inconsistent"}
    else:
        iris = np.full(count, np.nan, dtype=np.float64)
    # Same fallback for schema v17's depth_mm (near/far coverage requirement).
    if "intrinsics_depth_mm" in archive.files:
        depths = np.asarray(archive["intrinsics_depth_mm"], dtype=np.float64)
        if depths.shape != (count,):
            return {"available": False, "reason": "automatic-intrinsics arrays are inconsistent"}
    else:
        depths = np.full(count, np.nan, dtype=np.float64)
    observations = [
        IntrinsicsObservation(
            points[index],
            (int(sizes[index, 0]), int(sizes[index, 1])),
            float(poses[index, 0]),
            float(poses[index, 1]),
            centers[index],
            rotations[index] if rotation_present[index] else None,
            float(iris[index]),
            float(depths[index]),
        )
        for index in range(count)
    ]
    context = metadata.get("context")
    camera_index = int(context.get("camera_index", 0)) if isinstance(context, dict) else 0
    try:
        estimate = estimate_automatic_intrinsics(observations, camera_index)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {"available": True, "accepted": False, "reason": str(exc), "frames": count}
    recorded = context.get("camera_intrinsics") if isinstance(context, dict) else None
    recorded_matrix = (
        np.asarray(recorded.get("matrix"), dtype=np.float64)
        if isinstance(recorded, dict) and recorded.get("matrix") is not None
        else None
    )
    matrix_delta = (
        float(np.linalg.norm(estimate.intrinsics.matrix - recorded_matrix))
        if recorded_matrix is not None and recorded_matrix.shape == (3, 3)
        else math.nan
    )
    return {
        "available": True,
        "accepted": True,
        "frames": count,
        "matrix": estimate.intrinsics.matrix.tolist(),
        "recorded_matrix_l2_delta": matrix_delta,
        "rms_px": estimate.rms_px,
        "p95_view_rms_px": estimate.p95_view_rms_px,
        "cross_holdout_p95_px": estimate.cross_holdout_p95_px,
        "focal_uncertainty_relative": estimate.focal_uncertainty_relative,
        "principal_point_uncertainty_px": estimate.principal_point_uncertainty_px,
        "rotation_agreement_median_deg": estimate.rotation_agreement_median_deg,
        "rotation_agreement_p95_deg": estimate.rotation_agreement_p95_deg,
        "confidence": estimate.confidence,
    }


def _evaluate_stages(
    predictions: dict[str, NDArray[np.float64]],
    targets: NDArray[np.float64],
    origins: NDArray[np.float64],
    features: NDArray[np.float64],
    monitor: MonitorGeometry,
    stage_origins: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, Any]:
    indices = {name: FEATURE_NAMES.index(name) for name in FEATURE_NAMES}
    yaw = features[:, indices["head_yaw"]]
    pitch = features[:, indices["head_pitch"]]
    roll = features[:, indices["head_roll"]]
    translation_x = origins[:, 0] - np.median(origins[:, 0])
    translation_y = origins[:, 1] - np.median(origins[:, 1])
    rotation_magnitude = np.linalg.norm(
        np.column_stack([yaw - np.median(yaw), pitch - np.median(pitch), roll - np.median(roll)]),
        axis=1,
    )
    translation_magnitude = np.hypot(translation_x, translation_y)
    rotation_scale = max(float(np.percentile(rotation_magnitude, 75)), 1.0)
    translation_scale = max(float(np.percentile(translation_magnitude, 75)), 1.0)
    states = {
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "translation_x_mm": translation_x,
        "translation_y_mm": translation_y,
        "distance_mm": origins[:, 2],
        "combined_motion": np.hypot(
            rotation_magnitude / rotation_scale,
            translation_magnitude / translation_scale,
        ),
    }
    report = {}
    for name, values in predictions.items():
        evaluated_origins = (
            stage_origins[name] if stage_origins is not None and name in stage_origins else origins
        )
        buckets, drift = _bucket_report(values, targets, evaluated_origins, states, monitor)
        report[name] = {
            "overall": _stage_metrics(values, targets, evaluated_origins, monitor),
            "buckets": buckets,
            "pose_drift_p95_px": drift,
        }
    return report


def evaluate_recorded_run(path: Path, *, refit_current: bool = True) -> dict[str, Any]:
    """Evaluate only independent frames; training frames are never reported."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        monitor = _monitor(metadata)
        if "validation_features" in archive.files:
            run_type = "calibration"
            features = _features(archive, "validation_features", metadata)
            targets = np.asarray(archive["validation_targets"], dtype=np.float64)
            timestamps = np.asarray(
                archive["validation_timestamps_unix"]
                if "validation_timestamps_unix" in archive.files
                else np.full(len(features), np.nan),
                dtype=np.float64,
            )
            displayed_points = (
                np.asarray(archive["validation_displayed_points"], dtype=np.float64)
                if "validation_displayed_points" in archive.files
                else None
            )
            continuous_temporal_trace = _load_temporal_trace(archive, "validation")
            origins = np.asarray(archive["validation_gaze_origins"], dtype=np.float64)
            directions = np.asarray(archive["validation_gaze_directions"], dtype=np.float64)
            raw_origins = np.asarray(
                archive[
                    "validation_neural_raw_gaze_origins"
                    if "validation_neural_raw_gaze_origins" in archive.files
                    else "validation_gaze_origins"
                ],
                dtype=np.float64,
            )
            raw_directions = np.asarray(
                archive[
                    "validation_neural_raw_gaze_directions"
                    if "validation_neural_raw_gaze_directions" in archive.files
                    else "validation_gaze_directions"
                ],
                dtype=np.float64,
            )
            raw_available = "validation_neural_raw_gaze_directions" in archive.files
            training_raw_available = "training_neural_raw_gaze_directions" in archive.files
            training_features = _features(archive, "training_features", metadata)
            training_targets = np.asarray(archive["training_targets"], dtype=np.float64)
            training_weights = np.asarray(archive["training_weights"], dtype=np.float64)
            training_origins = np.asarray(
                archive[
                    "training_neural_raw_gaze_origins"
                    if training_raw_available
                    else "training_gaze_origins"
                ],
                dtype=np.float64,
            )
            training_directions = np.asarray(
                archive[
                    "training_neural_raw_gaze_directions"
                    if training_raw_available
                    else "training_gaze_directions"
                ],
                dtype=np.float64,
            )
            lens_origins = np.asarray(
                archive["foundation_camera_origins"]
                if "foundation_camera_origins" in archive.files
                else np.empty((0, 3)),
                dtype=np.float64,
            )
            lens_directions = np.asarray(
                archive["foundation_camera_directions"]
                if "foundation_camera_directions" in archive.files
                else np.empty((0, 3)),
                dtype=np.float64,
            )
            center_origins = np.asarray(
                archive["foundation_center_origins"]
                if "foundation_center_origins" in archive.files
                else np.empty((0, 3)),
                dtype=np.float64,
            )
            center_directions = np.asarray(
                archive["foundation_center_directions"]
                if "foundation_center_directions" in archive.files
                else np.empty((0, 3)),
                dtype=np.float64,
            )
            lens_confidence = np.asarray(
                archive["foundation_camera_confidence"]
                if "foundation_camera_confidence" in archive.files
                else np.ones(len(lens_origins)),
                dtype=np.float64,
            )
            center_confidence = np.asarray(
                archive["foundation_center_confidence"]
                if "foundation_center_confidence" in archive.files
                else np.ones(len(center_origins)),
                dtype=np.float64,
            )
            indices = {name: FEATURE_NAMES.index(name) for name in FEATURE_NAMES}
            motion_steps = (
                np.asarray(archive["training_geometry_motion_steps"], dtype="U16")
                if "training_geometry_motion_steps" in archive.files
                else np.full(len(training_features), "", dtype="U1")
            )
            training_timestamps = np.asarray(
                archive["training_timestamps_unix"]
                if "training_timestamps_unix" in archive.files
                else np.full(len(training_features), np.nan),
                dtype=np.float64,
            )
            training_evidence = _head_pose_evidence_objects(
                archive, "training", len(training_features)
            )
            lens_evidence = _head_pose_evidence_objects(
                archive, "foundation_camera", len(lens_origins)
            )
            center_evidence = _head_pose_evidence_objects(
                archive, "foundation_center", len(center_origins)
            )
            if "foundation_screen_targets" in archive.files:
                screen_features = _features(archive, "foundation_screen_features", metadata)
                screen_targets = np.asarray(archive["foundation_screen_targets"], dtype=np.float64)
                screen_weights = np.asarray(archive["foundation_screen_weights"], dtype=np.float64)
                screen_origins = np.asarray(
                    archive["foundation_screen_gaze_origins"], dtype=np.float64
                )
                screen_directions = np.asarray(
                    archive["foundation_screen_gaze_directions"], dtype=np.float64
                )
                screen_evidence = _head_pose_evidence_objects(
                    archive, "foundation_screen", len(screen_targets)
                )
                screen_anchor_samples = [
                    CalibrationSample(
                        feature,
                        float(target[0]),
                        float(target[1]),
                        float(weight),
                        float(math.sqrt(max(weight, 0.0))),
                        float(feature[indices["head_yaw"]]),
                        float(feature[indices["head_pitch"]]),
                        float(feature[indices["head_roll"]]),
                        float(feature[indices["head_z"]]),
                        origin,
                        direction,
                        origin.copy(),
                        direction.copy(),
                        evidence,
                    )
                    for feature, target, weight, origin, direction, evidence in zip(
                        screen_features,
                        screen_targets,
                        screen_weights,
                        screen_origins,
                        screen_directions,
                        screen_evidence,
                        strict=True,
                    )
                ]
            else:
                screen_anchor_samples = []
            training_samples = [
                CalibrationSample(
                    feature,
                    float(target[0]),
                    float(target[1]),
                    float(weight),
                    float(math.sqrt(max(weight, 0.0))),
                    float(feature[indices["head_yaw"]]),
                    float(feature[indices["head_pitch"]]),
                    float(feature[indices["head_roll"]]),
                    float(feature[indices["head_z"]]),
                    origin,
                    direction,
                    origin.copy(),
                    direction.copy(),
                    pose_evidence,
                    str(motion_step),
                    float(timestamp),
                )
                for feature, target, weight, origin, direction, pose_evidence, motion_step, timestamp in zip(
                    training_features,
                    training_targets,
                    training_weights,
                    training_origins,
                    training_directions,
                    training_evidence,
                    motion_steps,
                    training_timestamps,
                    strict=True,
                )
            ]
            if lens_confidence.shape != (len(lens_origins),):
                raise ValueError("camera-anchor confidence evidence is inconsistent")
            if center_confidence.shape != (len(center_origins),):
                raise ValueError("center-anchor confidence evidence is inconsistent")
            lens_frames = [
                FoundationFrame(origin, direction, float(confidence), evidence)
                for origin, direction, confidence, evidence in zip(
                    lens_origins,
                    lens_directions,
                    lens_confidence,
                    lens_evidence,
                    strict=True,
                )
            ]
            center_frames = [
                FoundationFrame(origin, direction, float(confidence), evidence)
                for origin, direction, confidence, evidence in zip(
                    center_origins,
                    center_directions,
                    center_confidence,
                    center_evidence,
                    strict=True,
                )
            ]
            raw_selection_samples = _saved_validation_samples(archive, metadata, "raw_selection")
            raw_confirmation_samples = _saved_validation_samples(
                archive, metadata, "raw_confirmation"
            )
            foundation_geometry = metadata.get("raw_foundation_geometry")
            foundation_monitor = (
                _monitor_from_geometry(foundation_geometry)
                if isinstance(foundation_geometry, dict)
                else monitor
            )
            model_payload = metadata.get("model")
            predictions: dict[str, NDArray[np.float64]] = {}
            stage_origins: dict[str, NDArray[np.float64]] = {}
            current_extrinsics: dict[str, Any] | None = None
            current_personal_ray: dict[str, Any] = {
                "available": False,
                "reason": "current refit disabled",
            }
            if isinstance(model_payload, dict):
                model = calibration_model_from_dict(model_payload)
                predictions["stored_final"] = np.asarray(model.predict(features), dtype=np.float64)
            stored_ray_payload = metadata.get("ray_corrector")
            if isinstance(stored_ray_payload, dict) and raw_available:
                try:
                    stored_corrector = ray_corrector_from_dict(stored_ray_payload)
                    stored_ray_predictions, stored_ray_origins = _corrected_ray_predictions(
                        stored_corrector,
                        features,
                        raw_origins,
                        raw_directions,
                        monitor,
                    )
                except (TypeError, ValueError, RuntimeError, np.linalg.LinAlgError):
                    pass
                else:
                    predictions["stored_ray_replay"] = stored_ray_predictions
                    stage_origins["stored_ray_replay"] = stored_ray_origins
            can_refit_current = (
                refit_current
                and len(training_features) >= 9
                and len(np.unique(np.round(training_targets, 4), axis=0)) >= 5
            )
            if can_refit_current:
                current, comparisons = fit_best_calibration_model(
                    training_features, training_targets, training_weights
                )
                predictions["current_inner_cv_refit"] = np.asarray(
                    current.predict(features), dtype=np.float64
                )
                selected_current = comparisons[0].name
                current_personal_ray, current_ray_corrector, current_ray_monitor = (
                    _personal_ray_replay(
                        training_samples,
                        raw_selection_samples,
                        raw_confirmation_samples,
                        lens_frames,
                        center_frames,
                        foundation_monitor,
                    )
                )
                if current_personal_ray.get("accepted"):
                    if current_ray_corrector is None:
                        predictions["current_personal_ray"] = _ray_predictions(
                            raw_origins,
                            raw_directions,
                            current_ray_monitor,
                        )
                        stage_origins["current_personal_ray"] = raw_origins
                    else:
                        current_predictions, current_origins = _corrected_ray_predictions(
                            current_ray_corrector,
                            features,
                            raw_origins,
                            raw_directions,
                            current_ray_monitor,
                        )
                        predictions["current_personal_ray"] = current_predictions
                        stage_origins["current_personal_ray"] = current_origins
                context = metadata.get("context", {})
                intrinsics_available = bool(
                    isinstance(context, dict) and context.get("camera_intrinsics") is not None
                )
                anchors_available = len(lens_origins) >= 8 and len(center_origins) >= 8
                if (
                    training_raw_available
                    and raw_available
                    and intrinsics_available
                    and anchors_available
                ):
                    try:
                        extrinsics_metadata = metadata.get("camera_extrinsics", {})
                        measured_mount = bool(
                            isinstance(extrinsics_metadata, dict)
                            and extrinsics_metadata.get("position_source")
                            == "measured-monitor-mount"
                        )
                        recorded_intrinsics = (
                            context.get("camera_intrinsics") if isinstance(context, dict) else None
                        )
                        personal_face_scale_known = bool(
                            isinstance(recorded_intrinsics, dict)
                            and float(recorded_intrinsics.get("face_scale", 1.0)) != 1.0
                        )
                        estimate = estimate_camera_extrinsics(
                            training_samples,
                            lens_frames,
                            center_frames,
                            monitor,
                            camera_anchor_mm=(monitor.camera_offset_mm if measured_mount else None),
                            screen_anchor_samples=screen_anchor_samples,
                            personal_face_scale_known=personal_face_scale_known,
                        )
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        current_extrinsics = {"accepted": False, "reason": str(exc)}
                    else:
                        predictions["current_extrinsics_physical"] = _ray_predictions(
                            raw_origins, raw_directions, estimate.monitor
                        )
                        current_extrinsics = {
                            "accepted": True,
                            "camera_offset_mm": estimate.monitor.camera_offset_mm.tolist(),
                            "camera_rotation_deg": estimate.monitor.camera_rotation_deg.tolist(),
                            "origin_scale": estimate.monitor.camera_origin_scale,
                            "confidence": estimate.confidence,
                            "median_residual_mm": estimate.residual_median_mm,
                            "p95_residual_mm": estimate.residual_p95_mm,
                            "split_translation_mm": estimate.split_translation_mm,
                            "split_rotation_deg": estimate.split_rotation_deg,
                            "split_scale_relative": estimate.split_scale_relative,
                            "observation_count": estimate.observation_count,
                            "lens_observation_count": estimate.lens_observation_count,
                            "center_observation_count": estimate.center_observation_count,
                            "screen_anchor_observation_count": (
                                estimate.screen_anchor_observation_count
                            ),
                            "position_source": estimate.position_source,
                            "unconstrained_translation_mm": (
                                None
                                if estimate.unconstrained_translation_mm is None
                                else estimate.unconstrained_translation_mm.tolist()
                            ),
                            "anchor_disagreement_mm": estimate.anchor_disagreement_mm,
                        }
                elif refit_current:
                    missing = []
                    if not training_raw_available:
                        missing.append("training neural RAW")
                    if not raw_available:
                        missing.append("validation neural RAW")
                    if not intrinsics_available:
                        missing.append("camera intrinsics")
                    if not anchors_available:
                        missing.append("lens/center physical anchors")
                    current_extrinsics = {
                        "accepted": False,
                        "reason": "replay unavailable: " + ", ".join(missing),
                    }
            else:
                selected_current = None
                current_extrinsics = None
                current_personal_ray = {
                    "available": False,
                    "reason": (
                        "current refit disabled"
                        if not refit_current
                        else "insufficient recorded training coverage"
                    ),
                }
        elif "features" in archive.files:
            run_type = "benchmark"
            features = _features(archive, "features", metadata)
            targets = np.asarray(archive["targets"], dtype=np.float64)
            timestamps = np.asarray(
                archive["timestamps_unix"]
                if "timestamps_unix" in archive.files
                else np.full(len(features), np.nan),
                dtype=np.float64,
            )
            displayed_points = (
                np.asarray(archive["displayed_points"], dtype=np.float64)
                if "displayed_points" in archive.files
                else None
            )
            continuous_temporal_trace = _load_temporal_trace(archive, "")
            origins = np.asarray(archive["gaze_origins"], dtype=np.float64)
            directions = np.asarray(archive["gaze_directions"], dtype=np.float64)
            raw_origins = np.asarray(
                archive[
                    "neural_raw_gaze_origins"
                    if "neural_raw_gaze_origins" in archive.files
                    else "gaze_origins"
                ],
                dtype=np.float64,
            )
            raw_directions = np.asarray(
                archive[
                    "neural_raw_gaze_directions"
                    if "neural_raw_gaze_directions" in archive.files
                    else "gaze_directions"
                ],
                dtype=np.float64,
            )
            raw_available = "neural_raw_gaze_directions" in archive.files
            predictions = {}
            stage_origins = {}
            model_payload = metadata.get("model")
            if isinstance(model_payload, dict):
                model = calibration_model_from_dict(model_payload)
                predictions["stored_final"] = np.asarray(model.predict(features), dtype=np.float64)
            selected_current = None
            current_extrinsics = None
            current_personal_ray = {
                "available": False,
                "reason": "benchmark schema has no RAW selection/confirmation datasets",
            }
        else:
            raise ValueError("unsupported numeric run schema")
        fingerprint_arrays = {
            "features": features,
            "targets": targets,
            "origins": origins,
            "directions": directions,
            "raw_origins": raw_origins,
            "raw_directions": raw_directions,
        }
        if displayed_points is not None:
            if displayed_points.shape != (len(features), 2):
                raise ValueError("display trace shape does not match independent samples")
            fingerprint_arrays["displayed_points"] = displayed_points
        if timestamps.shape != (len(features),):
            raise ValueError("timestamp trace shape does not match independent samples")
        if np.any(np.isfinite(timestamps)):
            fingerprint_arrays["timestamps_unix"] = timestamps
        if continuous_temporal_trace is not None:
            for name, values in continuous_temporal_trace.items():
                fingerprint_arrays[f"continuous_temporal_{name}"] = values
        if run_type == "calibration":
            fingerprint_arrays.update(
                {
                    "training_features": training_features,
                    "training_targets": training_targets,
                    "training_weights": training_weights,
                    "training_origins": training_origins,
                    "training_directions": training_directions,
                    "lens_origins": lens_origins,
                    "lens_directions": lens_directions,
                }
            )
            if "training_geometry_motion_steps" in archive.files:
                fingerprint_arrays["training_geometry_motion_steps"] = np.asarray(
                    archive["training_geometry_motion_steps"]
                )
            head_pose_reprojection = _head_pose_reprojection_report(archive, metadata)
            automatic_intrinsics_replay = _automatic_intrinsics_replay(archive, metadata)
            evidence_key = "validation_head_pose_landmark_points_px"
            if evidence_key in archive.files:
                fingerprint_arrays["validation_head_pose_landmark_points_px"] = np.asarray(
                    archive[evidence_key], dtype=np.float64
                )
            for key in (
                "intrinsics_landmark_points_px",
                "intrinsics_frame_sizes_px",
                "intrinsics_initial_yaw_pitch_deg",
                "intrinsics_face_centers_normalized",
                "intrinsics_facial_rotation_matrices",
                "intrinsics_facial_rotation_present",
                "intrinsics_iris_diameter_px",
                "intrinsics_depth_mm",
            ):
                if key in archive.files:
                    fingerprint_arrays[key] = np.asarray(archive[key])
            for prefix in (
                "raw_selection",
                "raw_confirmation",
                "rejected_raw_confirmation",
            ):
                for suffix in (
                    "features",
                    "targets",
                    "regions",
                    "confidence",
                    "distance_mm",
                    "gaze_origins",
                    "gaze_directions",
                    "neural_raw_gaze_origins",
                    "neural_raw_gaze_directions",
                    "head_pose_rotation_vectors",
                    "head_pose_translation_vectors_mm",
                    "head_pose_evidence_present",
                ):
                    key = f"{prefix}_{suffix}"
                    if key in archive.files:
                        fingerprint_arrays[key] = np.asarray(archive[key])
        else:
            head_pose_reprojection = {
                "available": False,
                "reason": "benchmark schema has no solvePnP correspondences",
            }
            automatic_intrinsics_replay = {
                "available": False,
                "reason": "benchmark schema has no automatic-intrinsics observations",
            }
        fingerprint = _input_fingerprint(fingerprint_arrays)
    predictions["physical_corrected"] = _ray_predictions(origins, directions, monitor)
    stage_origins["physical_corrected"] = origins
    if raw_available:
        neural_monitor = replace(monitor, gaze_bias_rotation=np.eye(3, dtype=np.float64))
        predictions["neural_raw"] = _ray_predictions(raw_origins, raw_directions, neural_monitor)
        stage_origins["neural_raw"] = raw_origins
    if displayed_points is not None and np.any(np.all(np.isfinite(displayed_points), axis=1)):
        predictions["recorded_display"] = displayed_points
        stage_origins["recorded_display"] = origins
    temporal_reference = predictions.get("stored_final")
    temporal_filter = _temporal_trace_report(
        timestamps,
        targets,
        temporal_reference,
        displayed_points,
        origins,
        monitor,
        continuous_temporal_trace,
    )
    context = metadata.get("context", {})
    if isinstance(context, dict) and isinstance(context.get("temporal_filter"), dict):
        temporal_filter["config"] = context["temporal_filter"]
    return {
        "path": str(path),
        "dataset_fingerprint": fingerprint,
        "run_type": run_type,
        "created_at": metadata.get("created_at", metadata.get("recorded_at", "")),
        "status": metadata.get("status", "completed"),
        "failure_reason": metadata.get("failure_reason", ""),
        "camera_index": context.get("camera_index") if isinstance(context, dict) else None,
        "resolution": (
            [context.get("capture_width"), context.get("capture_height")]
            if isinstance(context, dict)
            else None
        ),
        "lens_fingerprint": (
            hashlib.sha256(
                json.dumps(
                    context.get("camera_intrinsics"), sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
            if isinstance(context, dict) and context.get("camera_intrinsics") is not None
            else None
        ),
        "raw_available": raw_available,
        "selected_current_screen_model": selected_current,
        # As-recorded provenance of the geometry actually used to produce this
        # run's numbers -- always available (it is written unconditionally by
        # run_store.py at capture time), unlike current_extrinsics_replay below
        # which is only populated when a fresh in-memory refit succeeds. This is
        # the field to read to know whether a rotation-observed automatic path
        # (camera_extrinsics.py, sources starting "measured-mount+" or exactly
        # "automatic-screen-facing-head-pose"/"automatic-five-anchor-head-pose"),
        # the DOF-incomplete XYZ-only fallback (auto_geometry.py, source
        # "automatic-xyz-only"), or the generic fallback-config constant
        # produced this run.
        "recorded_camera_geometry": metadata.get("camera_extrinsics"),
        "current_extrinsics_replay": current_extrinsics,
        "current_personal_ray_replay": current_personal_ray,
        "head_pose_reprojection": head_pose_reprojection,
        "automatic_intrinsics_replay": automatic_intrinsics_replay,
        "temporal_filter": temporal_filter,
        "independent_sample_count": len(features),
        "stages": _evaluate_stages(
            predictions,
            targets,
            origins,
            features,
            monitor,
            stage_origins,
        ),
    }


def build_report(paths: list[Path], *, refit_current: bool = True) -> dict[str, Any]:
    runs = [evaluate_recorded_run(path, refit_current=refit_current) for path in paths]
    coverage = {
        "run_count": len(runs),
        "calibration_runs": sum(run["run_type"] == "calibration" for run in runs),
        "benchmark_runs": sum(run["run_type"] == "benchmark" for run in runs),
        "failed_runs": sum(run.get("status") == "failed" for run in runs),
        "camera_indices": sorted(
            {run["camera_index"] for run in runs if run["camera_index"] is not None}
        ),
        "resolutions": sorted(
            {tuple(run["resolution"]) for run in runs if all(run.get("resolution") or [])}
        ),
        "lens_fingerprints": sorted(
            {run["lens_fingerprint"] for run in runs if run["lens_fingerprint"] is not None}
        ),
        "runs_with_separate_neural_raw": sum(bool(run["raw_available"]) for run in runs),
        "runs_with_head_pose_evidence": sum(
            bool(run["head_pose_reprojection"].get("available")) for run in runs
        ),
        "runs_with_automatic_intrinsics_evidence": sum(
            bool(run["automatic_intrinsics_replay"].get("available")) for run in runs
        ),
        "runs_with_personal_ray_replay": sum(
            bool(run["current_personal_ray_replay"].get("available")) for run in runs
        ),
        "runs_with_temporal_display_trace": sum(
            bool(run["temporal_filter"].get("available")) for run in runs
        ),
        "recorded_camera_geometry_source_counts": {
            source: count
            for source, count in sorted(
                Counter(
                    run["recorded_camera_geometry"]["source"]
                    for run in runs
                    if isinstance(run.get("recorded_camera_geometry"), dict)
                    and "source" in run["recorded_camera_geometry"]
                ).items()
            )
        },
    }
    return {"evaluation_version": EVALUATION_VERSION, "coverage": coverage, "runs": runs}


def compare_reports(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    policy: RegressionPolicy | None = None,
) -> dict[str, Any]:
    policy = RegressionPolicy() if policy is None else policy
    baseline_runs = {str(run["dataset_fingerprint"]): run for run in baseline.get("runs", [])}
    candidate_fingerprints = {str(run["dataset_fingerprint"]) for run in candidate.get("runs", [])}
    failures = []
    comparisons = []
    improvements = []
    for run in candidate.get("runs", []):
        fingerprint = str(run["dataset_fingerprint"])
        previous = baseline_runs.get(fingerprint)
        if previous is None:
            failures.append({"dataset": fingerprint, "reason": "dataset missing from baseline"})
            continue
        candidate_stage_name = (
            "current_inner_cv_refit"
            if "current_inner_cv_refit" in run["stages"]
            else "stored_final"
        )
        baseline_stage_name = (
            "current_inner_cv_refit"
            if "current_inner_cv_refit" in previous["stages"]
            else "stored_final"
        )
        checks = []

        def check(
            label: str,
            candidate_value: Any,
            baseline_value: Any,
            relative: float,
            absolute: float,
            *,
            target_checks: list[dict[str, Any]] = checks,
            dataset_fingerprint: str = fingerprint,
        ) -> None:
            try:
                candidate_value = float(candidate_value)
                baseline_value = float(baseline_value)
            except (TypeError, ValueError):
                return
            if not (math.isfinite(candidate_value) and math.isfinite(baseline_value)):
                return
            limit = baseline_value * (1.0 + relative) + absolute
            passed = candidate_value <= limit
            item = {
                "metric": label,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "limit": limit,
                "passed": passed,
            }
            target_checks.append(item)
            if not passed:
                failures.append({"dataset": dataset_fingerprint, **item})

        def check_stage(label: str, current: dict[str, Any], old: dict[str, Any]) -> None:
            current_overall = current["overall"]
            old_overall = old["overall"]
            check(
                f"{label}/median_px",
                current_overall["median_px"],
                old_overall["median_px"],
                policy.median_relative,
                policy.median_absolute_px,
            )
            check(
                f"{label}/p95_px",
                current_overall["p95_px"],
                old_overall["p95_px"],
                policy.p95_relative,
                policy.p95_absolute_px,
            )
            for key in ("center_px", "edges_px", "corners_px"):
                check(
                    f"{label}/{key}",
                    current_overall[key],
                    old_overall[key],
                    policy.regional_relative,
                    policy.regional_absolute_px,
                )
            check(
                f"{label}/stability_p90_px",
                current_overall.get("stability_p90_px"),
                old_overall.get("stability_p90_px"),
                policy.stability_relative,
                policy.stability_absolute_px,
            )
            for state, value in current["pose_drift_p95_px"].items():
                if state in old["pose_drift_p95_px"]:
                    check(
                        f"{label}/pose_drift/{state}",
                        value,
                        old["pose_drift_p95_px"][state],
                        policy.bucket_relative,
                        policy.bucket_absolute_px,
                    )
            for state, current_bucket_report in current["buckets"].items():
                old_bucket_report = old["buckets"].get(state)
                if old_bucket_report is None:
                    continue
                for bucket, current_metrics in current_bucket_report["buckets"].items():
                    old_metrics = old_bucket_report["buckets"].get(bucket)
                    if old_metrics is None or "p95_px" not in current_metrics:
                        continue
                    check(
                        f"{label}/bucket/{state}/{bucket}/p95_px",
                        current_metrics["p95_px"],
                        old_metrics["p95_px"],
                        policy.bucket_relative,
                        policy.bucket_absolute_px,
                    )

        check_stage(
            "final",
            run["stages"][candidate_stage_name],
            previous["stages"][baseline_stage_name],
        )
        candidate_final = run["stages"][candidate_stage_name]["overall"]
        baseline_final = previous["stages"][baseline_stage_name]["overall"]
        for metric in ("median_px", "p95_px"):
            old_value = float(baseline_final[metric])
            new_value = float(candidate_final[metric])
            required = max(
                policy.minimum_improvement_px,
                old_value * policy.minimum_improvement_relative,
            )
            if (
                math.isfinite(old_value)
                and math.isfinite(new_value)
                and old_value - new_value >= required
            ):
                improvements.append(
                    {
                        "dataset": fingerprint,
                        "metric": f"final/{metric}",
                        "baseline": old_value,
                        "candidate": new_value,
                        "improvement": old_value - new_value,
                    }
                )
        for stage_name in (
            "current_extrinsics_physical",
            "current_personal_ray",
            "stored_ray_replay",
            "physical_corrected",
            "neural_raw",
            "recorded_display",
        ):
            if stage_name in run["stages"] and stage_name in previous["stages"]:
                check_stage(stage_name, run["stages"][stage_name], previous["stages"][stage_name])
        comparisons.append({"dataset": fingerprint, "checks": checks})
    for fingerprint in baseline_runs.keys() - candidate_fingerprints:
        failures.append({"dataset": fingerprint, "reason": "baseline dataset was not evaluated"})
    passed = not failures
    return {
        "passed": passed,
        "eligible_for_promotion": passed and bool(improvements),
        "improvements": improvements,
        "failures": failures,
        "comparisons": comparisons,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)
