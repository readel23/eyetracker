from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.dataset.replay import DatasetRecord, read_dataset
from eyetracker.gaze.benchmark_metrics import evaluate_gaze_model_predictions
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.projector import ScreenProjector
from eyetracker.vision.models import FaceObservation, HeadPose


def _model_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("model must use LABEL=PATH")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("model must use LABEL=PATH")
    return label, Path(path)


def _monitor_from_metadata(metadata: dict[str, object]) -> MonitorGeometry:
    geometry = metadata.get("monitor")
    if not isinstance(geometry, dict):
        raise TypeError("dataset metadata has no monitor geometry")
    return MonitorGeometry(
        pixel_width=int(geometry["pixel_width"]),
        pixel_height=int(geometry["pixel_height"]),
        physical_width_mm=float(geometry["physical_width_mm"]),
        physical_height_mm=float(geometry["physical_height_mm"]),
        camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
    )


def _gaze_configuration_from_metadata(
    metadata: dict[str, object], model_path: Path, device: str
) -> tuple[GazeConfig, CameraIntrinsics | None]:
    capture_context = metadata.get("capture_context")
    if not isinstance(capture_context, dict):
        capture_context = {}
    gaze_context = capture_context.get("gaze")
    gaze_values: dict[str, object] = {}
    if isinstance(gaze_context, dict):
        image_size = gaze_context.get("image_size")
        if isinstance(image_size, list) and len(image_size) == 2:
            gaze_values["image_size"] = (int(image_size[0]), int(image_size[1]))
        for name in ("normalized_focal_length", "normalized_distance_mm"):
            if name in gaze_context:
                gaze_values[name] = float(gaze_context[name])
    config = replace(GazeConfig(), model_path=model_path, device=device, **gaze_values)

    calibration_context = capture_context.get("calibration")
    if not isinstance(calibration_context, dict):
        return config, None
    raw_intrinsics = calibration_context.get("camera_intrinsics")
    if not isinstance(raw_intrinsics, dict):
        return config, None
    try:
        intrinsics = CameraIntrinsics(
            camera_index=int(calibration_context["camera_index"]),
            calibration_width=int(raw_intrinsics["calibration_width"]),
            calibration_height=int(raw_intrinsics["calibration_height"]),
            matrix=np.asarray(raw_intrinsics["matrix"], dtype=np.float64),
            distortion=np.asarray(raw_intrinsics["distortion"], dtype=np.float64),
            rms_error=0.0,
            image_count=1,
        )
    except (KeyError, TypeError, ValueError):
        return config, None
    return config, intrinsics


def _observations(
    record: DatasetRecord,
) -> tuple[np.ndarray, FaceObservation, HeadPose, np.ndarray] | None:
    frame = cv2.imread(str(record.frame_path))
    if frame is None:
        raise OSError(f"cannot read dataset frame {record.frame_path}")
    bundle = record.load_bundle()
    rotation = bundle.get("head_rotation_vector", np.asarray([]))
    translation = bundle.get("head_translation_vector", np.asarray([]))
    if rotation.size != 3 or translation.size != 3:
        return None
    face = FaceObservation(
        bundle["landmarks_normalized"], bundle["landmarks_pixels"], record.confidence
    )
    pose = HeadPose(
        yaw=record.head_yaw,
        pitch=record.head_pitch,
        roll=record.head_roll,
        tx=record.head_x,
        ty=record.head_y,
        tz=record.head_z,
        confidence=record.confidence,
        rotation_vector=rotation.reshape(3, 1),
        translation_vector=translation.reshape(3, 1),
    )
    return frame, face, pose, bundle["calibration_features"].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ETH-XGaze-compatible checkpoints on the exact same recorded frames"
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", action="append", type=_model_argument, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    metadata, records = read_dataset(args.dataset)
    if args.max_samples is not None:
        records = records[: args.max_samples]
    monitor = _monitor_from_metadata(metadata)
    projector = ScreenProjector([monitor])
    print(
        "model,recorded_samples,test_samples,calibration_model,raw_median_px,median_px,"
        "mean_px,p95_px,median_inference_ms,inference_fps,"
        "pose_samples,median_pose_drift_px,p95_pose_drift_px,yaw_range_deg,pitch_range_deg"
    )
    for label, model_path in args.model:
        gaze_config, camera_intrinsics = _gaze_configuration_from_metadata(
            metadata, model_path, args.device
        )
        estimator = ETHXGazeEstimator(gaze_config, camera_intrinsics)
        latencies: list[float] = []
        predictions: list[tuple[float, float]] = []
        features: list[np.ndarray] = []
        targets: list[tuple[float, float]] = []
        weights: list[float] = []
        head_yaw: list[float] = []
        head_pitch: list[float] = []
        for record in records:
            observations = _observations(record)
            if observations is None:
                continue
            frame, face, pose, feature_vector = observations
            prediction = estimator.predict(frame, face, None, None, pose)
            point = projector.project(prediction.ray)
            if math.isfinite(point.raw_x) and math.isfinite(point.raw_y):
                latencies.append(prediction.inference_ms)
                predictions.append((point.raw_x, point.raw_y))
                feature_vector[FEATURE_NAMES.index("gaze_yaw")] = prediction.yaw
                feature_vector[FEATURE_NAMES.index("gaze_pitch")] = prediction.pitch
                feature_vector[
                    FEATURE_NAMES.index("gaze_vector_x") : FEATURE_NAMES.index("gaze_vector_z") + 1
                ] = prediction.vector_3d
                feature_vector[FEATURE_NAMES.index("raw_screen_x_normalized")] = (
                    point.raw_x / monitor.pixel_width
                )
                feature_vector[FEATURE_NAMES.index("raw_screen_y_normalized")] = (
                    point.raw_y / monitor.pixel_height
                )
                features.append(feature_vector)
                targets.append((record.target_x, record.target_y))
                weights.append(max(record.confidence, 0.05) ** 2)
                head_yaw.append(record.head_yaw)
                head_pitch.append(record.head_pitch)
        estimator.close()
        if not predictions:
            print(f"{label},0,0,-,nan,nan,nan,nan,nan,nan,0,nan,nan,nan,nan")
            continue
        median_latency = float(np.median(latencies))
        evaluation = evaluate_gaze_model_predictions(
            np.asarray(features, dtype=np.float64),
            np.asarray(predictions, dtype=np.float64),
            np.asarray(targets, dtype=np.float64),
            np.asarray(weights, dtype=np.float64),
            np.asarray(head_yaw, dtype=np.float64),
            np.asarray(head_pitch, dtype=np.float64),
        )
        pose = evaluation.pose
        print(
            f"{label},{evaluation.recorded_samples},{evaluation.test_samples},"
            f"{evaluation.calibration_model},{evaluation.raw_median_error_px:.3f},"
            f"{evaluation.median_error_px:.3f},{evaluation.mean_error_px:.3f},"
            f"{evaluation.p95_error_px:.3f},{median_latency:.3f},"
            f"{1000.0 / median_latency:.3f},{pose.pose_samples},{pose.median_drift_px:.3f},"
            f"{pose.p95_drift_px:.3f},{pose.yaw_range_deg:.3f},{pose.pitch_range_deg:.3f}"
        )


if __name__ == "__main__":
    main()
