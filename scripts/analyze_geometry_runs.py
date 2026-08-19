from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eyetracker.calibration.auto_geometry import evaluate_auto_geometry
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.run_store import migrate_feature_matrix
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    observations_for_model,
)
from eyetracker.screen.geometry import MonitorGeometry


def _monitor(payload: dict[str, object]) -> MonitorGeometry:
    geometry = payload["geometry"]
    assert isinstance(geometry, dict)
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


def _saved_features(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    metadata = json.loads(str(data["metadata_json"]))
    names = metadata.get("feature_names")
    if not isinstance(names, list):
        raise TypeError("saved run is missing feature_names")
    return migrate_feature_matrix(data[key], [str(name) for name in names])


def _training_samples(data: np.lib.npyio.NpzFile) -> list[CalibrationSample]:
    indices = {name: FEATURE_NAMES.index(name) for name in FEATURE_NAMES}
    samples: list[CalibrationSample] = []
    raw_origins = (
        data["training_neural_raw_gaze_origins"]
        if "training_neural_raw_gaze_origins" in data.files
        else [None] * len(data["training_targets"])
    )
    raw_directions = (
        data["training_neural_raw_gaze_directions"]
        if "training_neural_raw_gaze_directions" in data.files
        else [None] * len(data["training_targets"])
    )
    for features, target, weight, origin, direction, raw_origin, raw_direction in zip(
        _saved_features(data, "training_features"),
        data["training_targets"],
        data["training_weights"],
        data["training_gaze_origins"],
        data["training_gaze_directions"],
        raw_origins,
        raw_directions,
        strict=True,
    ):
        samples.append(
            CalibrationSample(
                features=features,
                target_x=float(target[0]),
                target_y=float(target[1]),
                weight=float(weight),
                confidence=float(np.sqrt(max(weight, 0.0))),
                head_yaw=float(features[indices["head_yaw"]]),
                head_pitch=float(features[indices["head_pitch"]]),
                head_roll=float(features[indices["head_roll"]]),
                head_distance_mm=float(features[indices["head_z"]]),
                gaze_origin=origin,
                gaze_direction=direction,
                neural_raw_gaze_origin=(
                    None if raw_origin is None else np.asarray(raw_origin, dtype=np.float64)
                ),
                neural_raw_gaze_direction=(
                    None if raw_direction is None else np.asarray(raw_direction, dtype=np.float64)
                ),
            )
        )
    return samples


def _validation_samples(data: np.lib.npyio.NpzFile) -> list[GeometryValidationSample]:
    samples: list[GeometryValidationSample] = []
    raw_origins = (
        data["validation_neural_raw_gaze_origins"]
        if "validation_neural_raw_gaze_origins" in data.files
        else [None] * len(data["validation_targets"])
    )
    raw_directions = (
        data["validation_neural_raw_gaze_directions"]
        if "validation_neural_raw_gaze_directions" in data.files
        else [None] * len(data["validation_targets"])
    )
    for (
        features,
        target,
        region,
        confidence,
        distance,
        origin,
        direction,
        raw_origin,
        raw_direction,
    ) in zip(
        _saved_features(data, "validation_features"),
        data["validation_targets"],
        data["validation_regions"],
        data["validation_confidence"],
        data["validation_distance_mm"],
        data["validation_gaze_origins"],
        data["validation_gaze_directions"],
        raw_origins,
        raw_directions,
        strict=True,
    ):
        samples.append(
            GeometryValidationSample(
                target=CalibrationTarget(float(target[0]), float(target[1]), str(region)),
                features=features,
                gaze_origin=origin,
                gaze_direction=direction,
                confidence=float(confidence),
                distance_mm=float(distance),
                neural_raw_gaze_origin=(
                    None if raw_origin is None else np.asarray(raw_origin, dtype=np.float64)
                ),
                neural_raw_gaze_direction=(
                    None if raw_direction is None else np.asarray(raw_direction, dtype=np.float64)
                ),
            )
        )
    return samples


def analyze(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"]))
        monitor = _monitor(metadata)
        model = calibration_model_from_dict(metadata["model"])
        training = _training_samples(data)
        validation = _validation_samples(data)
    observations = observations_for_model(validation, model)
    evaluation = evaluate_auto_geometry(
        training,
        validation,
        observations,
        monitor,
        model,
    )
    return {
        "path": str(path),
        "selected_model": metadata.get("selected_model_name", ""),
        "initial_offset_mm": np.round(monitor.camera_offset_mm, 2).tolist(),
        "estimated_offset_mm": np.round(evaluation.estimate.offset_mm, 2).tolist(),
        "accepted": evaluation.accepted,
        "reason": evaluation.reason,
        "sample_count": evaluation.estimate.sample_count,
        "median_ray_residual_mm": round(evaluation.estimate.median_ray_residual_mm, 2),
        "condition_number": round(evaluation.estimate.condition_number, 2),
        "baseline_raw_median_px": round(evaluation.baseline_metrics.median_error_px, 2),
        "baseline_raw_p95_px": round(evaluation.baseline_metrics.p95_error_px, 2),
        "candidate_raw_median_px": round(evaluation.candidate_metrics.median_error_px, 2),
        "candidate_raw_p95_px": round(evaluation.candidate_metrics.p95_error_px, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit automatic camera geometry runs")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    results: list[dict[str, object]] = []
    for path in args.paths:
        try:
            results.append(analyze(path))
        except (KeyError, TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            results.append({"path": str(path), "error": str(exc)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
