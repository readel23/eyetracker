from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from analyze_geometry_runs import (
    _monitor,
    _saved_features,
    _training_samples,
    _validation_samples,
)

from eyetracker.calibration.comparison import MODEL_FACTORIES
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import (
    PoseCalibrationFrame,
    pose_metrics_for_model,
    should_accept_pose_refinement,
)
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import PHYSICAL_RAY_FACTORIES
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.target_audit import suspect_fixation_targets
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    calculate_validation_metrics,
)
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector


def _grouped(samples: list[GeometryValidationSample]) -> list[list[GeometryValidationSample]]:
    groups: list[list[GeometryValidationSample]] = []
    keys: list[tuple[float, float, str]] = []
    for sample in samples:
        key = (sample.target.x, sample.target.y, sample.target.region)
        if key not in keys:
            keys.append(key)
            groups.append([])
        groups[keys.index(key)].append(sample)
    return groups


def _observations(
    groups: list[list[GeometryValidationSample]], model, drop_first: int
) -> list[ValidationObservation]:
    observations: list[ValidationObservation] = []
    for group in groups:
        kept = group[drop_first:]
        if len(kept) < 3:
            continue
        values = np.asarray(
            [
                [*np.asarray(model.predict(sample.features), dtype=np.float64), sample.distance_mm]
                for sample in kept
            ],
            dtype=np.float64,
        )
        median = np.median(values, axis=0)
        observations.append(
            ValidationObservation(
                group[0].target,
                float(median[0]),
                float(median[1]),
                float(median[2]),
            )
        )
    return observations


def _metrics(model, groups, monitor, training, drop_first: int):
    return calculate_validation_metrics(_observations(groups, model, drop_first), monitor, training)


def _score(model, groups, monitor, training, drop_first: int) -> dict[str, float]:
    metrics = _metrics(model, groups, monitor, training, drop_first)
    return {
        "median": round(metrics.median_error_px, 2),
        "mean": round(metrics.mean_error_px, 2),
        "p95": round(metrics.p95_error_px, 2),
    }


def analyze(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"]))
        monitor = _monitor(metadata)
        training = _training_samples(data)
        validation = _validation_samples(data)
        pose_features = _saved_features(data, "pose_features")
        pose_steps = np.asarray(data["pose_steps"])
        pose_passes = (
            np.asarray(data["pose_passes"])
            if "pose_passes" in data.files
            else np.full(len(pose_steps), "", dtype="U16")
        )
        pose_targets = np.asarray(data["pose_targets"], dtype=np.float64)
        pose_has_rays = "pose_gaze_origins" in data.files and "pose_gaze_directions" in data.files
        if pose_has_rays:
            pose_origins = np.asarray(
                data[
                    "pose_raw_gaze_origins"
                    if "pose_raw_gaze_origins" in data.files
                    else "pose_gaze_origins"
                ],
                dtype=np.float64,
            )
            pose_directions = np.asarray(
                data[
                    "pose_raw_gaze_directions"
                    if "pose_raw_gaze_directions" in data.files
                    else "pose_gaze_directions"
                ],
                dtype=np.float64,
            )
        else:
            pose_origins = np.zeros((len(pose_features), 3), dtype=np.float64)
            pose_directions = np.tile(
                np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
                (len(pose_features), 1),
            )
    groups = _grouped(validation)
    features = np.asarray([sample.features for sample in training], dtype=np.float64)
    targets = np.asarray([[sample.target_x, sample.target_y] for sample in training])
    weights = np.asarray([sample.weight for sample in training], dtype=np.float64)

    # Failed RAW foundations intentionally have no downstream screen model:
    # residual calibration must not be fitted merely to make a bad physical ray
    # look acceptable.  They are still valuable replay data, so keep analysing
    # candidate screen maps instead of crashing on ``model: null``.
    stored_payload = metadata.get("model")
    stored = (
        calibration_model_from_dict(stored_payload)
        if isinstance(stored_payload, dict)
        else None
    )
    stored_observations = [] if stored is None else _observations(groups, stored, 0)
    drop_sweep = (
        {}
        if stored is None
        else {
            str(drop): _score(stored, groups, monitor, training, drop)
            for drop in range(min(9, min(len(group) - 2 for group in groups)))
        }
    )
    candidates: dict[str, object] = {}
    for name, factory in {**MODEL_FACTORIES, **PHYSICAL_RAY_FACTORIES}.items():
        try:
            model = factory()
            model.fit(features, targets, weights)
            candidates[name] = {
                "all": _score(model, groups, monitor, training, 0),
                "drop3": _score(model, groups, monitor, training, 3),
                "drop5": _score(model, groups, monitor, training, 5),
            }
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            candidates[name] = {"error": str(exc)}

    pose_result: dict[str, object] = {}
    if stored is not None and len(pose_features) >= 20:
        yaw_index = FEATURE_NAMES.index("head_yaw")
        pitch_index = FEATURE_NAMES.index("head_pitch")
        roll_index = FEATURE_NAMES.index("head_roll")
        distance_index = FEATURE_NAMES.index("head_z")
        frames = [
            PoseCalibrationFrame(
                str(step),
                CalibrationSample(
                    features=feature,
                    target_x=float(target[0]),
                    target_y=float(target[1]),
                    weight=1.0,
                    confidence=1.0,
                    head_yaw=float(feature[yaw_index]),
                    head_pitch=float(feature[pitch_index]),
                    head_roll=float(feature[roll_index]),
                    head_distance_mm=float(feature[distance_index]),
                    gaze_origin=origin,
                    gaze_direction=direction,
                ),
                str(pass_key),
                raw_gaze_origin=origin,
                raw_gaze_direction=direction,
            )
            for feature, step, pass_key, target, origin, direction in zip(
                pose_features,
                pose_steps,
                pose_passes,
                pose_targets,
                pose_origins,
                pose_directions,
                strict=True,
            )
        ]
        if any(frame.pass_key for frame in frames):
            training_pose_frames = [frame for frame in frames if frame.pass_key == "training"]
            selection_pose_frames = [frame for frame in frames if frame.pass_key == "selection"]
            confirmation_pose_frames = [
                frame for frame in frames if frame.pass_key == "confirmation"
            ]
        else:
            split = len(frames) // 2
            training_pose_frames = frames[:split]
            selection_pose_frames = frames[split:]
            confirmation_pose_frames = []
        target = CalibrationTarget(
            float(pose_targets[0, 0]), float(pose_targets[0, 1]), "pose-center"
        )
        try:
            ray_result = None
            if pose_has_rays:
                raw_training = PoseConsistentRayCorrector.center_error_metrics(
                    training_pose_frames, monitor
                )
                raw_selection = PoseConsistentRayCorrector.center_error_metrics(
                    selection_pose_frames, monitor
                )
                ray_gain_sweep = {}
                for gain in (1.0, 0.75, 0.50, 0.25):
                    forward_ray = PoseConsistentRayCorrector.fit_from_frames(
                        training_pose_frames, monitor, gain=gain
                    )
                    reverse_ray = PoseConsistentRayCorrector.fit_from_frames(
                        selection_pose_frames, monitor, gain=gain
                    )
                    corrected_selection = PoseConsistentRayCorrector.center_error_metrics(
                        selection_pose_frames, monitor, forward_ray
                    )
                    corrected_training = PoseConsistentRayCorrector.center_error_metrics(
                        training_pose_frames, monitor, reverse_ray
                    )
                    safe = all(
                        candidate[0] <= baseline[0] * 0.55
                        and candidate[1] <= baseline[1] * 0.65
                        and candidate[2] <= baseline[2] * 0.65
                        for baseline, candidate in (
                            (raw_selection, corrected_selection),
                            (raw_training, corrected_training),
                        )
                    )
                    ray_gain_sweep[str(gain)] = {
                        "train_to_selection": [
                            round(value, 2) for value in corrected_selection[:3]
                        ],
                        "selection_to_train": [round(value, 2) for value in corrected_training[:3]],
                        "accepted": safe,
                    }
                ray_result = {
                    "training_raw_median_p95_max": [round(value, 2) for value in raw_training[:3]],
                    "selection_raw_median_p95_max": [
                        round(value, 2) for value in raw_selection[:3]
                    ],
                    "gain_sweep": ray_gain_sweep,
                }
            # Saved profiles contain the accepted correction. Reconstruct the
            # model that actually entered the pose stage instead of fitting a
            # second correction on top of the stored one.
            pose_base = stored
            while hasattr(pose_base, "base_model"):
                if isinstance(pose_base, HeadPoseCompensatedCalibrationModel):
                    pose_base = pose_base.base_model
                    break
                pose_base = pose_base.base_model
            candidate = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                pose_base,
                training_pose_frames,
                np.asarray([target.x, target.y], dtype=np.float64),
            )
            baseline_errors, baseline_drifts = pose_metrics_for_model(
                selection_pose_frames, pose_base, target
            )
            candidate_errors, candidate_drifts = pose_metrics_for_model(
                selection_pose_frames, candidate, target
            )
            baseline_spatial = _metrics(pose_base, groups, monitor, training, 0)
            gain_sweep = {}
            for gain in (1.0, 0.75, 0.50, 0.375, 0.25, 0.125):
                scaled = candidate.scaled(gain)
                scaled_errors, scaled_drifts = pose_metrics_for_model(
                    selection_pose_frames, scaled, target
                )
                scaled_spatial = _metrics(scaled, groups, monitor, training, 0)
                gain_sweep[str(gain)] = {
                    "median": round(scaled_spatial.median_error_px, 2),
                    "p95": round(scaled_spatial.p95_error_px, 2),
                    "pose_max_error": round(max(scaled_errors.values()), 2),
                    "pose_max_drift": round(max(scaled_drifts.values()), 2),
                    "accepted": should_accept_pose_refinement(
                        baseline_spatial,
                        scaled_spatial,
                        baseline_errors,
                        baseline_drifts,
                        scaled_errors,
                        scaled_drifts,
                    ),
                }
            pose_result = {
                "baseline_max_error": round(max(baseline_errors.values()), 2),
                "candidate_max_error": round(max(candidate_errors.values()), 2),
                "baseline_max_drift": round(max(baseline_drifts.values()), 2),
                "candidate_max_drift": round(max(candidate_drifts.values()), 2),
                "gain_sweep": gain_sweep,
            }
            if ray_result is not None:
                pose_result["physical_ray"] = ray_result
            if confirmation_pose_frames:
                confirmation_errors, confirmation_drifts = pose_metrics_for_model(
                    confirmation_pose_frames, stored, target
                )
                pose_result["stored_confirmation_max_error"] = round(
                    max(confirmation_errors.values()), 2
                )
                pose_result["stored_confirmation_max_drift"] = round(
                    max(confirmation_drifts.values()), 2
                )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            pose_result = {"error": str(exc)}
    return {
        "path": str(path),
        "selected": metadata.get("selected_model_name", ""),
        "status": metadata.get("status", "unknown"),
        "failure_reason": metadata.get("failure_reason", ""),
        "stored_model_available": stored is not None,
        "training_samples": len(training),
        "training_targets": len(np.unique(np.round(targets, 3), axis=0)),
        "validation_group_sizes": [len(group) for group in groups],
        "suspect_fixations": [
            [round(target.x, 1), round(target.y, 1)]
            for target in suspect_fixation_targets(training, monitor)
        ],
        "stored_validation_points": [
            {
                "target": [round(item.target.x, 1), round(item.target.y, 1)],
                "region": item.target.region,
                "predicted": [round(item.predicted_x, 1), round(item.predicted_y, 1)],
                "delta": [
                    round(item.predicted_x - item.target.x, 1),
                    round(item.predicted_y - item.target.y, 1),
                ],
                "error": round(
                    float(
                        np.hypot(
                            item.predicted_x - item.target.x,
                            item.predicted_y - item.target.y,
                        )
                    ),
                    1,
                ),
            }
            for item in stored_observations
        ],
        "stored_drop_first_sweep": drop_sweep,
        "candidates": candidates,
        "pose_refit": pose_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit calibration accuracy by target/frame")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            [analyze(path) for path in args.paths],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
