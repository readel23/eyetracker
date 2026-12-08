"""Is the network's response to crop alignment a smooth slope or rough ground?

A 1 px shift costs 0.545 deg, which is steep. But steep and rough are
different things and they call for opposite responses.

A smooth slope means a sub-pixel misalignment produces a *bias*, which
calibration absorbs, and symmetric test-time augmentation averages the slope
back to its centre and gains nothing -- consistent with the 6% measured for a
five-crop jitter at +-1 px. Rough ground means the network is genuinely
unstable to inputs a human would call identical, and averaging a fine
symmetric grid would smooth a function that has no business being jagged.

Samples the response on a fine grid and separates the two. `slope` is what a
plane fitted through the neighbourhood explains; `roughness` is what is left
over -- the part that is not a consistent direction and that averaging could
therefore remove. Scale and rotation get the same treatment on their own
axes.

Roughness well below the wander says alignment is not where the remaining
network noise lives, and no amount of TTA will find it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from check_noise_sources import build_crop, read_image

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator

STEPS = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
SCALES = (0.995, 0.9975, 1.0, 1.0025, 1.005)
ROTATIONS = (-0.5, -0.25, 0.0, 0.25, 0.5)


def warped(crop, dx=0.0, dy=0.0, angle=0.0, scale=1.0):
    height, width = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    return cv2.warpAffine(
        crop,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--frames", type=int, default=10)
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
        rows = [row for row in csv.DictReader(handle) if row.get("phase") == "still"]
    generator = np.random.default_rng(20260824)
    picks = generator.choice(len(rows), size=min(arguments.frames, len(rows)), replace=False)

    translation_slope, translation_rough = [], []
    scale_slope, scale_rough = [], []
    rotation_slope, rotation_rough = [], []
    for index in picks:
        row = rows[int(index)]
        image = read_image(arguments.dataset / row["frame_path"])
        with np.load(arguments.dataset / row["features_path"]) as bundle:
            rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3)
            translation = np.asarray(bundle["head_translation_vector"], dtype=np.float64).reshape(3)
        if image is None:
            continue
        scaled = intrinsics.scaled(image.shape[1], image.shape[0])
        crop = build_crop(
            image, rotation, translation, config, scaled.matrix, intrinsics.face_scale
        )

        def measure(variants, transform, crop=crop):
            angles = []
            for value in variants:
                pitch, yaw, _ = estimator.infer_normalized_angles(transform(crop, value))
                angles.append([np.degrees(pitch), np.degrees(yaw)])
            return np.asarray(angles, dtype=np.float64)

        # A plane through the neighbourhood is the "consistent direction"
        # part; whatever it fails to explain is roughness, and only roughness
        # can be averaged away.
        grid = [(dx, dy) for dy in STEPS for dx in STEPS]
        values = measure(grid, lambda crop, offset: warped(crop, dx=offset[0], dy=offset[1]))
        design = np.column_stack(
            [np.ones(len(grid)), [dx for dx, _ in grid], [dy for _, dy in grid]]
        )
        solution, *_ = np.linalg.lstsq(design, values, rcond=None)
        residual = values - design @ solution
        translation_slope.append(float(np.hypot(*np.hypot(solution[1], solution[2]))))
        translation_rough.append(float(np.hypot(*residual.std(axis=0))))

        for variants, transform, slopes, roughs, unit in (
            (
                SCALES,
                lambda crop, value: warped(crop, scale=value),
                scale_slope,
                scale_rough,
                0.005,
            ),
            (
                ROTATIONS,
                lambda crop, value: warped(crop, angle=value),
                rotation_slope,
                rotation_rough,
                0.5,
            ),
        ):
            values = measure(variants, transform)
            axis = np.asarray(variants, dtype=np.float64)
            axis = axis - axis.mean()
            design = np.column_stack([np.ones(len(axis)), axis])
            solution, *_ = np.linalg.lstsq(design, values, rcond=None)
            residual = values - design @ solution
            slopes.append(float(np.hypot(*solution[1]) * unit))
            roughs.append(float(np.hypot(*residual.std(axis=0))))

    print(f"{arguments.dataset.name}   {len(translation_slope)} frames")
    print(f"\n  {'axis':<22s}{'slope':>10s}{'roughness':>12s}")
    print(
        f"  {'translation, per px':<22s}{np.median(translation_slope):10.3f}"
        f"{np.median(translation_rough):12.3f}"
    )
    print(f"  {'scale, per 0.5%':<22s}{np.median(scale_slope):10.3f}{np.median(scale_rough):12.3f}")
    print(
        f"  {'rotation, per 0.5 deg':<22s}{np.median(rotation_slope):10.3f}"
        f"{np.median(rotation_rough):12.3f}"
    )
    print(
        "\n  Both columns are degrees of gaze. 'slope' is the consistent"
        "\n  direction, which calibration absorbs and averaging cannot remove."
        "\n  'roughness' is the part averaging could remove -- compare it"
        "\n  against the 0.63 deg of wander being chased."
    )


if __name__ == "__main__":
    main()
