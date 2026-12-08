"""Is the wander the network mis-seeing, or the eye actually moving?

The decomposition put 0.608 of the 0.643 deg of wander in the image rather
than in the geometry, and the backbone embedding moves with it, so it is born
in the visual encoder. Two things change in that image between frames: sensor
texture, and the eye. Filtering the texture away barely helps -- a non-local
means denoiser cuts the wander only 15% over fourteen targets while shifting
the estimate by 0.41 deg in a way that varies target to target, so it adds
more error than it removes -- which points at the eye.

This asks the eye directly, using the stored landmarks rather than the
network. The iris centre is measured relative to that eye's own corners, so
the ratio is independent of head distance and of any overall face motion, and
what remains is eye-in-head. Two things then say whether the gaze wander is
real:

  conjugacy   do the left and right irises move together? Both eyes rotate
              as a pair when gaze moves, while landmark noise is independent
              per eye, so this separates signal from detector jitter without
              involving the network at all
  agreement   does the network's own output follow that iris motion?

Both high means the network is faithfully reporting a moving eye, and the
wander is fixational drift -- signal that a screen cursor should filter in
time, not error to be calibrated away. Both low means the network is
inventing motion the eye did not make.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from check_noise_sources import build_crop, read_image

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator

LEFT_IRIS = np.arange(468, 473)
RIGHT_IRIS = np.arange(473, 478)
LEFT_CORNERS = (33, 133)
RIGHT_CORNERS = (362, 263)


def eye_in_head(landmarks, iris_indices, corners):
    """Iris centre relative to that eye's corners, so scale and head motion drop out."""
    iris = landmarks[iris_indices, :2].mean(axis=0)
    first, second = landmarks[corners[0], :2], landmarks[corners[1], :2]
    midpoint = (first + second) / 2.0
    width = float(np.linalg.norm(second - first)) or 1.0
    return (iris - midpoint) / width


def correlate(first, second):
    if len(first) < 6 or np.std(first) < 1e-9 or np.std(second) < 1e-9:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--phase", default="still")
    parser.add_argument("--targets", type=int, default=14)
    parser.add_argument("--frames", type=int, default=20)
    arguments = parser.parse_args()

    metadata = json.loads((arguments.dataset / "metadata.json").read_text(encoding="utf-8"))
    stored = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=int(stored["calibration_width"]),
        calibration_height=int(stored["calibration_height"]),
        matrix=np.asarray(stored["matrix"], dtype=np.float64),
        distortion=np.asarray(stored["distortion"], dtype=np.float64),
        rms_error=0.0,
        image_count=1,
        face_scale=float(stored.get("face_scale", 1.0)),
    )
    config = GazeConfig()
    estimator = ETHXGazeEstimator(config, intrinsics)

    with (arguments.dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("phase") == arguments.phase]
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in rows:
        key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
        grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)[: arguments.targets]

    conjugacy, agreement_left, agreement_right = [], [], []
    iris_travel, gaze_travel = [], []
    for key in keys:
        selected = grouped[key][: arguments.frames]
        images, rotations, translations, lefts, rights = [], [], [], [], []
        for row in selected:
            image = read_image(arguments.dataset / row["frame_path"])
            with np.load(arguments.dataset / row["features_path"]) as bundle:
                landmarks = np.asarray(bundle["landmarks_pixels"], dtype=np.float64)
                rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3)
                translation = np.asarray(
                    bundle["head_translation_vector"], dtype=np.float64
                ).reshape(3)
            if image is None or landmarks.shape[0] < 478:
                continue
            images.append(image)
            rotations.append(rotation)
            translations.append(translation)
            lefts.append(eye_in_head(landmarks, LEFT_IRIS, LEFT_CORNERS))
            rights.append(eye_in_head(landmarks, RIGHT_IRIS, RIGHT_CORNERS))
        if len(images) < 12:
            continue

        middle = len(images) // 2
        scaled = intrinsics.scaled(images[0].shape[1], images[0].shape[0])
        angles = []
        for image in images:
            crop = build_crop(
                image,
                rotations[middle],
                translations[middle],
                config,
                scaled.matrix,
                intrinsics.face_scale,
            )
            pitch, yaw, _ = estimator.infer_normalized_angles(crop)
            angles.append([np.degrees(pitch), np.degrees(yaw)])

        values = np.asarray(angles, dtype=np.float64)
        left = np.asarray(lefts, dtype=np.float64)
        right = np.asarray(rights, dtype=np.float64)
        centre = lambda array: array - np.median(array, axis=0)
        left, right, values = centre(left), centre(right), centre(values)

        conjugacy.append(correlate(left[:, 0], right[:, 0]))
        agreement_left.append(correlate(left[:, 0], values[:, 1]))
        agreement_right.append(correlate(right[:, 0], values[:, 1]))
        # An eye rotation of one degree moves the iris by roughly 1/57 of an
        # eyeball radius; against a corner-to-corner width of about 2.2 radii
        # that is close to 0.008 of the ratio used here, which is what turns
        # the landmark units into a comparable angle.
        iris_travel.append(
            float(np.median(np.abs(left[:, 0] - np.median(left[:, 0]))) * 1.4826 / 0.008)
        )
        gaze_travel.append(
            float(np.median(np.abs(values[:, 1] - np.median(values[:, 1]))) * 1.4826)
        )

    print(f"{arguments.dataset.name}   phase {arguments.phase}   {len(conjugacy)} targets")
    print(f"\n  left iris vs right iris, horizontal   r = {np.nanmedian(conjugacy):+.2f}")
    print(f"  left iris vs network yaw               r = {np.nanmedian(agreement_left):+.2f}")
    print(f"  right iris vs network yaw              r = {np.nanmedian(agreement_right):+.2f}")
    print(
        f"\n  implied eye travel from landmarks   {np.median(iris_travel):.2f} deg"
        f"\n  network yaw travel                  {np.median(gaze_travel):.2f} deg"
    )
    print(
        "\n  High conjugacy means both eyes moved together, which landmark"
        "\n  noise cannot fake. High agreement means the network followed"
        "\n  them, and the wander is fixational eye motion rather than error."
    )


if __name__ == "__main__":
    main()
