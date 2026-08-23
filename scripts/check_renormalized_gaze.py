"""Does a personalized head pose actually produce better gaze?

`check_personal_face_model.py` found the six rigid solvePnP anchors do not
match this user: personalizing them halves mean reprojection error from 1.75
to 0.92 px and cuts its correlation with head yaw from +0.59 to +0.25. The
pose then moves by 4.05 degrees of yaw, of which 1.25 degrees is spread
rather than constant bias. At 52 px per degree on this monitor, 1.25 degrees
is about 65 px -- the size of the head-motion error.

That is suggestive, not proof. The pose feeds the ETH-XGaze normalization
warp, so changing it changes the crop the network sees, and the network's
response to a differently-warped crop cannot be predicted from geometry. The
only way to know is to re-normalize every recorded frame under both poses and
re-run the network, which is what this does, through the shipped estimator so
the path is production's own.

Scoring has to be fair to both. The personalized pose carries a 4 degree
constant yaw bias, which in the real pipeline the personal calibration would
absorb -- it is fitted after the pose. So each condition gets its own
correction fitted on half the run's targets and scored on the other half,
at three levels:

  raw           no correction, which mostly shows the constant bias
  const         one fitted rotation of the ray, what personal calibration does
  pixels-rich   the pose-linear screen correction with rotation products,
                the strongest form Finding 29 found

If the personalized pose wins at `const` and `pixels-rich`, the face model is
a real defect worth fixing in production, and it can be fitted from the pose
stage's own frames. If the two conditions land together, the pose is not the
head-motion error and this lead closes with the others.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from check_personal_face_model import DEFAULT_DATASET, load_dataset, personalize
from scipy.optimize import least_squares

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.factory import create_gaze_estimator
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_direction_to_monitor,
    camera_point_to_monitor,
)
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.models import FaceObservation, HeadPose

FORMS = ("raw", "const", "pixels-rich")


def monitor_from(geometry):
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


def read_image(path: Path):
    """imread cannot open non-ASCII paths on Windows; imdecode always can."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def rotate(directions, vectors):
    angles = np.linalg.norm(vectors, axis=1, keepdims=True)
    axes = vectors / np.where(angles < 1e-12, 1.0, angles)
    dot = np.sum(axes * directions, axis=1, keepdims=True)
    return (
        directions * np.cos(angles)
        + np.cross(axes, directions) * np.sin(angles)
        + axes * dot * (1.0 - np.cos(angles))
    )


def to_screen(origins, directions, monitor):
    points = []
    for origin, direction in zip(origins, directions, strict=True):
        point = intersect_gaze_ray_with_monitor(
            GazeRay(origin=origin, direction=direction), monitor
        )
        points.append([point.raw_x, point.raw_y] if np.isfinite(point.raw_x) else [np.nan, np.nan])
    return np.asarray(points, dtype=np.float64)


def in_monitor_frame(origins, directions, targets, monitor):
    """Predicted and ideal ray directions, both expressed in the monitor's frame.

    Comparing there rather than in camera coordinates avoids inverting the
    camera rotation and the gaze-bias rotation, either of which would be an
    easy place to introduce a silent sign error.
    """
    predicted, ideal = [], []
    for origin, direction, target in zip(origins, directions, targets, strict=True):
        origin_monitor = camera_point_to_monitor(origin, monitor)
        x_mm, y_mm = monitor.pixels_to_millimeters(float(target[0]), float(target[1]))
        ideal.append(np.asarray([x_mm, y_mm, 0.0]) - origin_monitor)
        predicted.append(camera_direction_to_monitor(direction, monitor))
    return np.asarray(predicted, dtype=np.float64), np.asarray(ideal, dtype=np.float64)


def angle_between(first, second):
    first = first / np.linalg.norm(first, axis=1, keepdims=True)
    second = second / np.linalg.norm(second, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(first * second, axis=1), -1.0, 1.0)))


def pixel_design(states):
    columns = [np.ones(len(states))]
    columns.extend(states[:, column] for column in range(states.shape[1]))
    columns.extend(
        states[:, first] * states[:, second] for first, second in ((0, 1), (0, 2), (1, 2))
    )
    return np.column_stack(columns)


def per_target_median(points, targets):
    grouped = {}
    for point, target in zip(points, targets, strict=True):
        if not np.all(np.isfinite(point)):
            continue
        grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(point)
    errors = [
        float(np.hypot(*(np.median(np.asarray(values), axis=0) - np.asarray(key))))
        for key, values in grouped.items()
        if len(values) >= 2
    ]
    return float(np.median(errors)) if errors else float("nan")


def score(form, origins, directions, states, targets, monitor, side):
    folds = []
    for holdout in (0, 1):
        train, test = side != holdout, side == holdout
        raw_train = to_screen(origins[train], directions[train], monitor)
        raw_test = to_screen(origins[test], directions[test], monitor)
        if form == "raw":
            folds.append(per_target_median(raw_test, targets[test]))
            continue
        if form == "pixels-rich":
            design = pixel_design(states[train])
            usable = np.all(np.isfinite(raw_train), axis=1)
            solution, *_ = np.linalg.lstsq(
                design[usable], targets[train][usable] - raw_train[usable], rcond=None
            )
            folds.append(
                per_target_median(raw_test + pixel_design(states[test]) @ solution, targets[test])
            )
            continue

        def cost(parameters, subset=train):
            moved = rotate(directions[subset], np.tile(parameters, (int(np.sum(subset)), 1)))
            points = to_screen(origins[subset], moved, monitor)
            return np.nan_to_num((points - targets[subset]).reshape(-1), nan=1000.0)

        result = least_squares(
            cost, np.zeros(3), loss="soft_l1", f_scale=60.0, x_scale=1e-3, diff_step=1e-3
        )
        moved = rotate(directions[test], np.tile(result.x, (int(np.sum(test)), 1)))
        folds.append(per_target_median(to_screen(origins[test], moved, monitor), targets[test]))
    return float(np.mean(folds))


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    metadata, camera_matrix, distortion, observations, _ = load_dataset(dataset)
    _, canonical_poses, personal_poses, keep = personalize(observations, camera_matrix, distortion)
    monitor = monitor_from(metadata["monitor"])

    intrinsics_meta = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=int(intrinsics_meta["calibration_width"]),
        calibration_height=int(intrinsics_meta["calibration_height"]),
        matrix=camera_matrix,
        distortion=np.asarray(intrinsics_meta["distortion"], dtype=np.float64),
        rms_error=0.0,
        image_count=1,
        source=str(intrinsics_meta.get("source", "automatic-face-pinhole")),
        confidence=float(intrinsics_meta.get("confidence", 0.0)),
        face_scale=float(intrinsics_meta.get("face_scale", 1.0)),
    )
    estimator = create_gaze_estimator(GazeConfig(), intrinsics)
    assert estimator is not None

    # The per-sample target lives in samples.csv, in the same order the
    # feature files are numbered; metadata's `targets` is only the target list.
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        sample_targets = np.asarray(
            [[float(row["target_x"]), float(row["target_y"])] for row in csv.DictReader(handle)],
            dtype=np.float64,
        )
    frames = [sorted((dataset / "frames").glob("*.jpg"))[index] for index in keep]
    targets = sample_targets[keep]

    print(f"{dataset.name}: re-inferring {len(frames)} frames under two poses")
    results = {}
    for name, poses in (("canonical", canonical_poses), ("personalized", personal_poses)):
        origins, directions, states = [], [], []
        for path, (rotation, translation) in zip(frames, poses, strict=True):
            image = read_image(path)
            matrix, _ = cv2.Rodrigues(rotation)
            yaw, pitch, roll = rotation_matrix_to_euler_degrees(matrix)
            head_pose = HeadPose(
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                tx=float(translation[0, 0]),
                ty=float(translation[1, 0]),
                tz=float(translation[2, 0]),
                confidence=1.0,
                rotation_vector=np.asarray(rotation, dtype=np.float64),
                translation_vector=np.asarray(translation, dtype=np.float64),
            )
            face = FaceObservation(
                landmarks_normalized=np.zeros((478, 3)),
                landmarks_pixels=np.zeros((478, 3)),
                confidence=1.0,
            )
            prediction = estimator.predict(image, face, None, None, head_pose)
            origins.append(np.asarray(prediction.ray.origin, dtype=np.float64))
            directions.append(np.asarray(prediction.ray.direction, dtype=np.float64))
            states.append([yaw, pitch, roll])
        results[name] = (
            np.asarray(origins),
            np.asarray(directions),
            np.asarray(states),
        )

    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in targets])

    print(f"\n  {'pose':<14s}" + "".join(f"{form:>14s}" for form in FORMS))
    table = {}
    for name, (origins, directions, states) in results.items():
        centred = states - np.median(states, axis=0)
        table[name] = [
            score(form, origins, directions, centred, targets, monitor, side) for form in FORMS
        ]
        print(f"  {name:<14s}" + "".join(f"{value:14.1f}" for value in table[name]))
    print(
        "\n  Held-out-target medians in pixels: each correction is fitted on"
        "\n  half the targets and scored on the other half, so the personalized"
        "\n  pose's constant yaw bias is absorbed exactly as calibration would."
    )

    # Twenty-five per-target medians from 143 frames is a weak statistic, and
    # comparing two of them across conditions throws away the fact that both
    # conditions saw the *same* frames. Angular error is per frame, so the
    # comparison can be paired: for each frame, the angle between the
    # predicted ray and the true eye-to-target ray, under each pose. Frame
    # difficulty then cancels, and the question becomes how often
    # personalizing helps rather than by how much on average.
    print("\n  paired per-frame angular error, degrees (constant rotation fitted per condition):")
    angular = {}
    for name, (origins, directions, _) in results.items():
        errors = []
        for holdout in (0, 1):
            train, test = side != holdout, side == holdout

            def cost(parameters, subset=train, origins=origins, directions=directions):
                moved = rotate(directions[subset], np.tile(parameters, (int(np.sum(subset)), 1)))
                points = to_screen(origins[subset], moved, monitor)
                return np.nan_to_num((points - targets[subset]).reshape(-1), nan=1000.0)

            fitted = least_squares(
                cost, np.zeros(3), loss="soft_l1", f_scale=60.0, x_scale=1e-3, diff_step=1e-3
            ).x
            moved = rotate(directions[test], np.tile(fitted, (int(np.sum(test)), 1)))
            predicted, ideal = in_monitor_frame(origins[test], moved, targets[test], monitor)
            errors.append((np.flatnonzero(test), angle_between(predicted, ideal)))
        order = np.concatenate([indices for indices, _ in errors])
        values = np.concatenate([value for _, value in errors])
        angular[name] = values[np.argsort(order)]

    difference = angular["canonical"] - angular["personalized"]
    finite = np.isfinite(difference)
    print(
        f"    canonical    {np.nanmedian(angular['canonical']):.3f}"
        f"    personalized {np.nanmedian(angular['personalized']):.3f}"
    )
    print(
        f"    personalizing helps on {100.0 * np.mean(difference[finite] > 0):.0f}% of "
        f"{int(np.sum(finite))} held-out frames, "
        f"median paired change {np.median(difference[finite]):+.3f} deg"
    )


if __name__ == "__main__":
    main()
