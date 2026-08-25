"""Score a gaze checkpoint on every metric that decides whether it ships.

Written before any fine-tuning exists, because "what counts as success" has
to be fixed in advance. A consistency objective can always buy steadiness by
sacrificing accuracy, and a table assembled afterwards would let whichever
number improved become the headline.

Metrics, and why each is here:

  jitter F         within-target wander of the shipped path, real image and
                   real pose -- the 0.643 deg the whole investigation is about
  jitter D         the same with the pose frozen, isolating image-borne noise
  sensitivity      degrees of gaze per pixel of crop translation, the
                   measured defect a consistency objective is meant to fix
  still / motion   held-out per-target medians through the replay that
                   reproduces a live session within 5% (Finding 35)
  train            in-sample, to expose a checkpoint that memorised
  bias             median per-target offset on the still pass

Only the network-dependent parts of each feature vector are recomputed --
gaze angles, gaze vector, raw screen point and appearance embedding -- while
the geometric features are taken from what the live pipeline stored. That
isolates the model's contribution and removes any reconstruction error from
the comparison.

Splits are by whole phase, never at random: `calibration` trains, `still`
selects, `motion` is never fitted on. Neighbouring frames of one fixation
are far too correlated for a random split to mean anything.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from check_noise_sources import build_crop, read_image, spread_of
from scipy.optimize import least_squares

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.models import FaceObservation, HeadPose

PHASES = ("calibration", "still", "motion")
GAZE_SLOTS = slice(0, 5)
RAW_SLOTS = slice(26, 28)
APPEARANCE_START = FEATURE_NAMES.index("appearance_000")
SENSITIVITY_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def monitor_from(geometry) -> MonitorGeometry:
    return MonitorGeometry(
        pixel_width=int(geometry["pixel_width"]),
        pixel_height=int(geometry["pixel_height"]),
        physical_width_mm=float(geometry["physical_width_mm"]),
        physical_height_mm=float(geometry["physical_height_mm"]),
        camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(geometry["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(geometry["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=float(geometry["camera_origin_scale"]),
        gaze_bias_rotation=np.asarray(geometry["gaze_bias_rotation"], dtype=np.float64),
    )


def load_estimator(intrinsics: CameraIntrinsics, checkpoint: Path | None) -> ETHXGazeEstimator:
    estimator = ETHXGazeEstimator(GazeConfig(), intrinsics)
    if checkpoint is None:
        return estimator
    import torch

    # Force the torch path and swap the weights in. The ONNX session is built
    # from the shipped file and cannot carry fine-tuned weights, so leaving it
    # active would silently evaluate the stock model.
    estimator._ort_session = None
    module = estimator._load_torch_model(Path(GazeConfig().model_path))
    module.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    module.eval()
    estimator.model = module
    return estimator


def load_rows(dataset: Path):
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[str, dict[tuple[float, float], list[dict]]] = {phase: {} for phase in PHASES}
    for row in rows:
        phase = row.get("phase") or "calibration"
        if phase not in grouped:
            continue
        key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
        grouped[phase].setdefault(key, []).append(row)
    return grouped


def frame_inputs(dataset: Path, row: dict):
    image = read_image(dataset / row["frame_path"])
    with np.load(dataset / row["features_path"]) as bundle:
        landmarks_pixels = np.asarray(bundle["landmarks_pixels"], dtype=np.float64)
        landmarks_normalized = np.asarray(bundle["landmarks_normalized"], dtype=np.float64)
        stored = np.asarray(bundle["calibration_features"], dtype=np.float64)
        rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3, 1)
        translation = np.asarray(bundle["head_translation_vector"], dtype=np.float64).reshape(3, 1)
    return image, landmarks_pixels, landmarks_normalized, stored, rotation, translation


def predict_frame(estimator, image, landmarks_pixels, landmarks_normalized, rotation, translation):
    matrix, _ = cv2.Rodrigues(rotation)
    yaw, pitch, roll = rotation_matrix_to_euler_degrees(matrix)
    pose = HeadPose(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        tx=float(translation[0, 0]),
        ty=float(translation[1, 0]),
        tz=float(translation[2, 0]),
        confidence=1.0,
        rotation_vector=rotation,
        translation_vector=translation,
    )
    face = FaceObservation(
        landmarks_normalized=landmarks_normalized,
        landmarks_pixels=landmarks_pixels,
        confidence=1.0,
    )
    return estimator.predict(image, face, None, None, pose)


def rotate_direction(direction, vector):
    """Rodrigues on a single direction, used for the stand-in personal corrector."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return direction
    axis = vector / angle
    return (
        direction * np.cos(angle)
        + np.cross(axis, direction) * np.sin(angle)
        + axis * float(np.dot(axis, direction)) * (1.0 - np.cos(angle))
    )


def rebuilt_features(stored, prediction, monitor, correction=None):
    """Stored geometry, with only the network-dependent slots replaced.

    `correction` stands in for the personal ray corrector. Without it the
    screen-point features would come from the raw neural ray while the stored
    ones came from the corrected one, which is a five-degree difference and
    would make every absolute number here incomparable with the replay.
    """
    features = stored.copy()
    vector = np.asarray(prediction.vector_3d, dtype=np.float64)
    ray = prediction.ray
    if correction is not None:
        vector = rotate_direction(vector, np.asarray(correction))
        ray = GazeRay(
            origin=np.asarray(ray.origin, dtype=np.float64),
            direction=rotate_direction(
                np.asarray(ray.direction, dtype=np.float64), np.asarray(correction)
            ),
        )
    # Angles are derived from the corrected vector rather than taken from the
    # prediction: the stored features came from the live pipeline *after* its
    # personal ray corrector, and that correction is several degrees -- 4.6 of
    # pitch on this user, the optical-to-visual axis offset. Copying the raw
    # network angles here would leave the rebuild disagreeing with everything
    # the screen model was ever fitted on.
    pitch_rad, yaw_rad = gaze_vector_to_angles(vector)
    features[0] = math.degrees(yaw_rad)
    features[1] = math.degrees(pitch_rad)
    features[2:5] = vector
    point = intersect_gaze_ray_with_monitor(ray, monitor)
    if np.isfinite(point.raw_x):
        features[RAW_SLOTS] = [
            point.raw_x / monitor.pixel_width,
            point.raw_y / monitor.pixel_height,
        ]
    embedding = prediction.appearance_embedding
    if embedding is not None:
        features[APPEARANCE_START:] = np.asarray(embedding, dtype=np.float64)
    return features


def fit_personal_correction(predictions, targets, monitor):
    """One rotation of the ray, fitted on the calibration pass, as production does."""

    def cost(vector):
        errors = []
        for prediction, target in zip(predictions, targets, strict=True):
            ray = GazeRay(
                origin=np.asarray(prediction.ray.origin, dtype=np.float64),
                direction=rotate_direction(
                    np.asarray(prediction.ray.direction, dtype=np.float64), vector
                ),
            )
            point = intersect_gaze_ray_with_monitor(ray, monitor)
            if np.isfinite(point.raw_x):
                errors.extend([point.raw_x - target[0], point.raw_y - target[1]])
            else:
                errors.extend([1000.0, 1000.0])
        return np.asarray(errors, dtype=np.float64)

    return least_squares(
        cost, np.zeros(3), loss="soft_l1", f_scale=60.0, x_scale=1e-3, diff_step=1e-3
    ).x


POSE_INDICES = [FEATURE_NAMES.index(name) for name in ("head_yaw", "head_pitch", "head_roll")]


def pose_basis(states):
    """Production's shipped basis_order=3 form: linear plus rotation products."""
    columns = [np.ones(len(states))]
    columns.extend(states[:, index] for index in range(states.shape[1]))
    columns.extend(
        states[:, first] * states[:, second] for first, second in ((0, 1), (0, 2), (1, 2))
    )
    return np.column_stack(columns)


def with_pose_correction(model, features, targets):
    """Score with the head-pose correction production also applies.

    Without it the moving figure came out at 282 px against the validated
    replay's 83, because the stand-in personal corrector here is one fixed
    rotation while production's is pose-dependent -- and that gap only opens
    when the head turns. A guard rail with a known three-fold inflation is a
    poor judge of a decision that turns on one percentage point.

    Fitted on half this pass's targets and scored on the other half,
    interleaved so both halves span the screen, exactly as the replay does.
    """
    raw = np.asarray([model.predict(feature) for feature in features], dtype=np.float64)
    usable = np.all(np.isfinite(raw), axis=1)
    features, targets, raw = features[usable], targets[usable], raw[usable]
    states = features[:, POSE_INDICES]
    states = states - np.median(states, axis=0)

    keys = sorted({(round(x, 1), round(y, 1)) for x, y in targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(x, 1), round(y, 1))] for x, y in targets])

    folds = []
    for holdout in (0, 1):
        train, test = side != holdout, side == holdout
        design = pose_basis(states[train])
        regularization = np.eye(design.shape[1]) * 0.08
        regularization[0, 0] = 0.0
        coefficients = np.linalg.solve(
            design.T @ design + regularization, design.T @ (targets[train] - raw[train])
        )
        corrected = raw[test] + pose_basis(states[test]) @ coefficients
        grouped: dict[tuple[float, float], list] = {}
        for point, target in zip(corrected, targets[test], strict=True):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(point)
        errors = [
            float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
            for key, points in grouped.items()
            if len(points) >= 3
        ]
        if errors:
            folds.append(float(np.median(errors)))
    return float(np.mean(folds)) if folds else float("nan")


def per_target_median(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors, biases = [], []
    for key, points in grouped.items():
        if len(points) < 3:
            continue
        centre = np.median(np.asarray(points), axis=0)
        errors.append(float(np.hypot(*(centre - np.asarray(key)))))
        biases.append(centre - np.asarray(key))
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.hypot(*np.median(np.asarray(biases), axis=0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--family", default="ray-appearance-20")
    parser.add_argument("--jitter-targets", type=int, default=16)
    parser.add_argument("--sensitivity-frames", type=int, default=16)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    metadata = json.loads((arguments.dataset / "metadata.json").read_text(encoding="utf-8"))
    stored_intrinsics = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=int(stored_intrinsics["calibration_width"]),
        calibration_height=int(stored_intrinsics["calibration_height"]),
        matrix=np.asarray(stored_intrinsics["matrix"], dtype=np.float64),
        distortion=np.asarray(stored_intrinsics["distortion"], dtype=np.float64),
        rms_error=0.0,
        image_count=1,
        face_scale=float(stored_intrinsics.get("face_scale", 1.0)),
    )
    monitor = monitor_from(metadata["monitor"])
    estimator = load_estimator(intrinsics, arguments.checkpoint)
    config = GazeConfig()
    grouped = load_rows(arguments.dataset)

    results: dict[str, float] = {}

    # Accuracy: rebuild features for every frame, fit on calibration, score
    # on the two held-out passes.
    raw: dict[str, tuple[list, list, list]] = {}
    for phase in PHASES:
        predictions, stored_features, targets_list = [], [], []
        for key, rows in grouped[phase].items():
            for row in rows:
                image, pixels, normalized, stored, rotation, translation = frame_inputs(
                    arguments.dataset, row
                )
                if image is None:
                    continue
                predictions.append(
                    predict_frame(estimator, image, pixels, normalized, rotation, translation)
                )
                stored_features.append(stored)
                targets_list.append(list(key))
        raw[phase] = (predictions, stored_features, targets_list)

    # Fitted once, on the training pass only, and reused for every pass.
    correction = fit_personal_correction(
        raw["calibration"][0], np.asarray(raw["calibration"][2], dtype=np.float64), monitor
    )
    phase_arrays = {
        phase: (
            np.asarray(
                [
                    rebuilt_features(stored, prediction, monitor, correction)
                    for prediction, stored in zip(predictions, stored_features, strict=True)
                ],
                dtype=np.float64,
            ),
            np.asarray(targets_list, dtype=np.float64),
        )
        for phase, (predictions, stored_features, targets_list) in raw.items()
    }

    model = stabilized_screen_factories()[arguments.family]()
    train_features, train_targets = phase_arrays["calibration"]
    model.fit(train_features, train_targets, np.ones(len(train_features)))
    results["train"], _ = per_target_median(model, train_features, train_targets)
    results["still"], results["bias"] = per_target_median(model, *phase_arrays["still"])
    results["motion"] = with_pose_correction(model, *phase_arrays["motion"])

    # Jitter, on the still pass, in the normalized frame.
    keys = sorted(grouped["still"])[: arguments.jitter_targets]
    spreads_f, spreads_d = [], []
    for key in keys:
        rows = grouped["still"][key][:20]
        images, rotations, translations = [], [], []
        for row in rows:
            image, _, _, _, rotation, translation = frame_inputs(arguments.dataset, row)
            if image is not None:
                images.append(image)
                rotations.append(rotation.reshape(3))
                translations.append(translation.reshape(3))
        if len(images) < 12:
            continue
        middle = len(images) // 2
        scaled = intrinsics.scaled(images[0].shape[1], images[0].shape[0])
        for case, spreads in (("F", spreads_f), ("D", spreads_d)):
            angles = []
            for index, image in enumerate(images):
                rotation = rotations[middle] if case == "D" else rotations[index]
                translation = translations[middle] if case == "D" else translations[index]
                crop = build_crop(
                    image, rotation, translation, config, scaled.matrix, intrinsics.face_scale
                )
                pitch, yaw, _ = estimator.infer_normalized_angles(crop)
                angles.append([np.degrees(pitch), np.degrees(yaw)])
            spreads.append(spread_of(np.asarray(angles, dtype=np.float64)))
    results["jitter_F"] = float(np.median(spreads_f)) if spreads_f else float("nan")
    results["jitter_D"] = float(np.median(spreads_d)) if spreads_d else float("nan")

    # Translation sensitivity: degrees of gaze per pixel of crop shift.
    still_rows = [row for rows in grouped["still"].values() for row in rows]
    generator = np.random.default_rng(20260824)
    picks = generator.choice(
        len(still_rows), size=min(arguments.sensitivity_frames, len(still_rows)), replace=False
    )
    slopes = []
    for index in picks:
        row = still_rows[int(index)]
        image, _, _, _, rotation, translation = frame_inputs(arguments.dataset, row)
        if image is None:
            continue
        scaled = intrinsics.scaled(image.shape[1], image.shape[0])
        crop = build_crop(
            image,
            rotation.reshape(3),
            translation.reshape(3),
            config,
            scaled.matrix,
            intrinsics.face_scale,
        )
        angles = []
        for step in SENSITIVITY_STEPS:
            height, width = crop.shape[:2]
            matrix = np.asarray([[1.0, 0.0, step], [0.0, 1.0, 0.0]], dtype=np.float64)
            shifted = cv2.warpAffine(
                crop,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            pitch, yaw, _ = estimator.infer_normalized_angles(shifted)
            angles.append([np.degrees(pitch), np.degrees(yaw)])
        axis = np.asarray(SENSITIVITY_STEPS, dtype=np.float64)
        design = np.column_stack([np.ones(len(axis)), axis - axis.mean()])
        solution, *_ = np.linalg.lstsq(design, np.asarray(angles), rcond=None)
        slopes.append(float(np.hypot(*solution[1])))
    results["sensitivity"] = float(np.median(slopes)) if slopes else float("nan")

    label = arguments.checkpoint.name if arguments.checkpoint else "stock"
    print(f"{arguments.dataset.name}   model {label}   family {arguments.family}")
    print(f"\n  {'metric':<24s}{'value':>10s}")
    for name, unit in (
        ("jitter_F", "deg"),
        ("jitter_D", "deg"),
        ("sensitivity", "deg/px"),
        ("train", "px"),
        ("still", "px"),
        ("motion", "px"),
        ("bias", "px"),
    ):
        print(f"  {name + ', ' + unit:<24s}{results[name]:10.3f}")
    if arguments.json:
        arguments.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n  written to {arguments.json}")


if __name__ == "__main__":
    main()
