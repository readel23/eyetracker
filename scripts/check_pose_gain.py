"""Is the reported head rotation scaled wrong, and by how much?

Finding 33 was a failure that measured something valuable. Personalizing the
six rigid anchors shifted the pose by +2.17 deg on the right leg and -1.32
on the left -- opposite signs, so a *gain* on yaw rather than a bias, about
10-17% too much rotation. Live, that cost 77 -> 485 px on the pose stage and
turned 2.17 deg of pose error into roughly 9.4 deg of gaze error.

Two things follow. The pipeline is extraordinarily sensitive to this one
scalar, because head pose both builds the ETH-XGaze normalization warp and
de-normalizes the network's output, so a gain error compounds through both.
And the previous attempt was pointed the wrong way: it searched eleven
degrees of freedom against reprojection, which a gain error *minimizes* --
that is precisely how it got there.

So ask the one-parameter question against the right objective. Scale the
rotation about this session's neutral head pose by `gain`, re-normalize,
re-infer through the shipped estimator, and measure gaze error on held-out
targets. Reprojection is not consulted at any point.

`gain` 1.0 is what production does today. Below 1.0 says solvePnP already
reports more rotation than the pipeline wants, which is what the anchor
failure hints at -- adding more made it much worse. Above 1.0 says the
opposite. The band split by |yaw| is the discriminating part: a gain error
is invisible near frontal and grows with rotation, so a real optimum has to
show up in the outer band and not merely in the mean.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from check_personal_face_model import DEFAULT_DATASET, load_dataset, personalize
from check_renormalized_gaze import (
    angle_between,
    in_monitor_frame,
    monitor_from,
    read_image,
    rotate,
    to_screen,
)
from scipy.optimize import least_squares

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.factory import create_gaze_estimator
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.models import FaceObservation, HeadPose

GAINS = [float(value) for value in sys.argv[2:]] or [0.85, 0.90, 0.95, 1.00, 1.05, 1.10]


def scaled_pose(rotation, neutral_rotation, gain):
    """Scale rotation about the neutral head pose, leaving translation alone.

    Done on the *relative* rotation, because the constant part of head
    orientation is absorbed by personal calibration and only the excursion
    from neutral is what a gain acts on.
    """
    matrix, _ = cv2.Rodrigues(rotation)
    relative = neutral_rotation.T @ matrix
    vector, _ = cv2.Rodrigues(relative)
    scaled, _ = cv2.Rodrigues(vector * gain)
    result, _ = cv2.Rodrigues(neutral_rotation @ scaled)
    return result


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    metadata, camera_matrix, distortion, observations, _ = load_dataset(dataset)
    _, canonical_poses, _, keep = personalize(observations, camera_matrix, distortion)
    monitor = monitor_from(metadata["monitor"])

    intrinsics_meta = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    estimator = create_gaze_estimator(
        GazeConfig(),
        CameraIntrinsics(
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
        ),
    )
    assert estimator is not None

    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        sample_targets = np.asarray(
            [[float(row["target_x"]), float(row["target_y"])] for row in csv.DictReader(handle)],
            dtype=np.float64,
        )
    frames = [sorted((dataset / "frames").glob("*.jpg"))[index] for index in keep]
    targets = sample_targets[keep]
    images = [read_image(path) for path in frames]

    matrices = [cv2.Rodrigues(rotation)[0] for rotation, _ in canonical_poses]
    angles = np.asarray([rotation_matrix_to_euler_degrees(m) for m in matrices])
    neutral_index = int(np.argmin(np.linalg.norm(angles - np.median(angles, axis=0), axis=1)))
    neutral_rotation = matrices[neutral_index]
    yaw = np.abs(angles[:, 0] - np.median(angles[:, 0]))

    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in targets])

    print(f"{dataset.name}: {len(frames)} frames, sweeping {len(GAINS)} gains")
    print(f"  {'gain':>6s}{'all':>9s}{'|yaw|<8':>10s}{'|yaw|>8':>10s}{'vs 1.00':>10s}{'helps':>8s}")
    # 1.00 runs first so every other gain has a per-frame baseline to pair
    # against; without that the comparison would silently degrade to an
    # unpaired one for whichever gains happened to be swept before it.
    baseline = None
    ordered = [1.00, *(gain for gain in GAINS if gain != 1.00)]
    for gain in ordered:
        origins, directions = [], []
        for image, (rotation, translation) in zip(images, canonical_poses, strict=True):
            adjusted = scaled_pose(rotation, neutral_rotation, gain)
            matrix, _ = cv2.Rodrigues(adjusted)
            yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_euler_degrees(matrix)
            head_pose = HeadPose(
                yaw=yaw_deg,
                pitch=pitch_deg,
                roll=roll_deg,
                tx=float(translation[0, 0]),
                ty=float(translation[1, 0]),
                tz=float(translation[2, 0]),
                confidence=1.0,
                rotation_vector=np.asarray(adjusted, dtype=np.float64),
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
        origins = np.asarray(origins)
        directions = np.asarray(directions)

        errors = np.full(len(frames), np.nan)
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
            errors[test] = angle_between(predicted, ideal)

        inner, outer = yaw <= 8.0, yaw > 8.0
        if baseline is None and gain == 1.00:
            baseline = errors.copy()
        change = errors - baseline if baseline is not None else np.full(len(errors), np.nan)
        finite = np.isfinite(change)
        print(
            f"  {gain:6.2f}{np.nanmedian(errors):9.3f}{np.nanmedian(errors[inner]):10.3f}"
            f"{np.nanmedian(errors[outer]):10.3f}"
            f"{np.nanmedian(change) if finite.any() else np.nan:10.3f}"
            f"{100.0 * np.mean(change[finite] < 0) if finite.any() else np.nan:7.0f}%"
        )
    print(
        "\n  Held-out-target angular error in degrees, paired per frame against"
        "\n  gain 1.00. 'helps' is the share of frames that improved. A gain"
        "\n  error is invisible near frontal, so the |yaw|>8 column decides."
    )


if __name__ == "__main__":
    main()
