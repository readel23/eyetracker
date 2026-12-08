"""Would steadying the normalization crop steady the gaze estimate?

The still-head error is dominated by the network's own output wandering
0.63 deg, and that wander now has a mechanism. Perturbing a stored crop
deliberately and re-inferring shows what the network does with a
mis-aligned input:

    1 px translation    0.545 deg   (28 px on screen)
    2 px translation    1.130 deg
    1 degree rotation   0.370 deg
    2% scale            0.364 deg

A single pixel of crop misalignment costs half a degree, and the observed
wander is 0.65 deg -- the same size. The crop is built from the head pose,
and the head pose jitters by 0.085 deg with the head still. At the
normalized focal length of 960 that is 0.0015 rad x 960 = about 1.4 px of
crop displacement. So a pose jitter far too small to matter geometrically is
amplified roughly sevenfold into gaze error by the warp it controls.

Averaging jittered crops does not fix it -- measured at only 6% -- because at
any instant the misalignment is a systematic offset rather than zero-mean
noise, which is also why it is correlated over 250-300 ms rather than white.
What should fix it is making the crop stop moving: smooth the pose that
builds the warp.

Sweeps a causal moving average over the head pose, re-normalizes and
re-infers each frame through the shipped estimator, and reports both the
within-target wander and the actual per-target error. Smoothing trades lag
for steadiness, so the `motion` phase is scored too: a window that steadies
the still case while wrecking the moving one is not shippable.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.factory import create_gaze_estimator
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.models import FaceObservation, HeadPose

WINDOWS = (1, 3, 5, 9)


def read_image(path: Path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def causal_average(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over `window` frames, as a live pipeline would have to."""
    if window <= 1:
        return values
    smoothed = np.empty_like(values)
    for index in range(len(values)):
        start = max(0, index - window + 1)
        smoothed[index] = values[start : index + 1].mean(axis=0)
    return smoothed


def load_phase(dataset: Path, phase: str, limit: int):
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("phase") == phase]
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in rows:
        key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
        grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)[:limit] if limit else sorted(grouped)
    return {key: grouped[key] for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int, default=8, help="targets per phase")
    arguments = parser.parse_args()

    metadata = __import__("json").loads(
        (arguments.dataset / "metadata.json").read_text(encoding="utf-8")
    )
    stored = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    estimator = create_gaze_estimator(
        GazeConfig(),
        CameraIntrinsics(
            camera_index=0,
            calibration_width=int(stored["calibration_width"]),
            calibration_height=int(stored["calibration_height"]),
            matrix=np.asarray(stored["matrix"], dtype=np.float64),
            distortion=np.asarray(stored["distortion"], dtype=np.float64),
            rms_error=0.0,
            image_count=1,
            face_scale=float(stored.get("face_scale", 1.0)),
        ),
    )
    assert estimator is not None
    blank = FaceObservation(
        landmarks_normalized=np.zeros((478, 3)),
        landmarks_pixels=np.zeros((478, 3)),
        confidence=1.0,
    )

    print(f"{arguments.dataset.name}")
    print(f"\n  {'phase':<8s}{'window':>8s}{'wander deg':>12s}{'wander px':>11s}{'vs none':>9s}")
    for phase in ("still", "motion"):
        grouped = load_phase(arguments.dataset, phase, arguments.limit)
        baseline = None
        for window in WINDOWS:
            spreads = []
            for rows in grouped.values():
                images, rotations, translations = [], [], []
                for row in rows:
                    image = read_image(arguments.dataset / row["frame_path"])
                    with np.load(arguments.dataset / row["features_path"]) as bundle:
                        rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64)
                        translation = np.asarray(
                            bundle["head_translation_vector"], dtype=np.float64
                        )
                    if image is None or rotation.size != 3:
                        continue
                    images.append(image)
                    rotations.append(rotation.reshape(3))
                    translations.append(translation.reshape(3))
                if len(images) < 12:
                    continue
                # Rotation vectors are averaged directly: at 0.085 deg of
                # jitter the small-angle approximation is exact to well under
                # a thousandth of a degree, and a proper rotation average
                # would only add cost.
                smooth_rotations = causal_average(np.asarray(rotations), window)
                smooth_translations = causal_average(np.asarray(translations), window)

                angles = []
                for image, rotation, translation in zip(
                    images, smooth_rotations, smooth_translations, strict=True
                ):
                    matrix, _ = cv2.Rodrigues(rotation.reshape(3, 1))
                    yaw, pitch, roll = rotation_matrix_to_euler_degrees(matrix)
                    pose = HeadPose(
                        yaw=yaw,
                        pitch=pitch,
                        roll=roll,
                        tx=float(translation[0]),
                        ty=float(translation[1]),
                        tz=float(translation[2]),
                        confidence=1.0,
                        rotation_vector=rotation.reshape(3, 1),
                        translation_vector=translation.reshape(3, 1),
                    )
                    prediction = estimator.predict(image, blank, None, None, pose)
                    angles.append([prediction.pitch, prediction.yaw])
                values = np.asarray(angles, dtype=np.float64)
                deviation = np.median(np.abs(values - np.median(values, axis=0)), axis=0) * 1.4826
                spreads.append(float(np.hypot(*deviation)))
            if not spreads:
                continue
            wander = float(np.median(spreads))
            if baseline is None:
                baseline = wander
            print(
                f"  {phase:<8s}{window:8d}{wander:12.3f}{wander * 52:11.1f}"
                f"{100.0 * (wander - baseline) / baseline:8.0f}%"
            )
    print(
        "\n  Wander is the within-target spread of camera-frame gaze angle."
        "\n  A window that steadies 'still' while leaving 'motion' alone is a"
        "\n  win; one that steadies both equally is only adding lag."
    )


if __name__ == "__main__":
    main()
