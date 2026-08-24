"""Is the image-borne wander sensor texture, or the eye genuinely moving?

The decomposition in `check_noise_sources.py` is unambiguous: freezing the
head pose and varying only the image leaves 0.608 of the 0.643 deg of
wander, and the backbone embedding wanders in the same proportion. So it is
born in the visual encoder, from the image, before the regression head.

Two very different things change in that image between frames. The sensor
adds photon and read noise, which is high-frequency texture a mild blur or a
denoiser removes almost entirely. And the eye moves -- fixational drift,
tremor and microsaccades run 0.2-0.5 deg over a second, which is the right
size for what is left, and which no filter can remove because it is signal.

Runs the frozen-pose case with the crop filtered before inference. A
treatment that cuts the wander is a free production win. Nothing helping is
itself the answer: the wander is then the eye, and the honest response is to
filter it in time rather than to keep chasing the estimator.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from check_noise_sources import FILTERS, build_crop, filtered, read_image, spread_of

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--phase", default="still")
    parser.add_argument("--targets", type=int, default=6)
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

    spreads: dict[str, list[float]] = {name: [] for name in FILTERS}
    offsets: dict[str, list[float]] = {name: [] for name in FILTERS}
    for key in keys:
        selected = grouped[key][: arguments.frames]
        images, rotations, translations = [], [], []
        for row in selected:
            image = read_image(arguments.dataset / row["frame_path"])
            with np.load(arguments.dataset / row["features_path"]) as bundle:
                rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3)
                translation = np.asarray(
                    bundle["head_translation_vector"], dtype=np.float64
                ).reshape(3)
            if image is not None:
                images.append(image)
                rotations.append(rotation)
                translations.append(translation)
        if len(images) < 12:
            continue
        middle = len(images) // 2
        scaled = intrinsics.scaled(images[0].shape[1], images[0].shape[0])
        crops = [
            build_crop(
                image,
                rotations[middle],
                translations[middle],
                config,
                scaled.matrix,
                intrinsics.face_scale,
            )
            for image in images
        ]
        reference = None
        for name in FILTERS:
            angles = []
            for crop in crops:
                pitch, yaw, _ = estimator.infer_normalized_angles(filtered(crop, name))
                angles.append([np.degrees(pitch), np.degrees(yaw)])
            values = np.asarray(angles, dtype=np.float64)
            spreads[name].append(spread_of(values))
            centre = np.median(values, axis=0)
            if reference is None:
                reference = centre
            offsets[name].append(float(np.hypot(*(centre - reference))))

    print(f"{arguments.dataset.name}   phase {arguments.phase}   {len(keys)} targets, frozen pose")
    print(f"\n  {'filter':<10s}{'wander deg':>12s}{'px':>7s}{'vs none':>9s}{'bias shift':>12s}")
    baseline = float(np.median(spreads["none"])) if spreads["none"] else float("nan")
    for name in FILTERS:
        if not spreads[name]:
            continue
        value = float(np.median(spreads[name]))
        print(
            f"  {name:<10s}{value:12.3f}{value * 52:7.1f}"
            f"{100.0 * (value - baseline) / baseline:8.0f}%"
            f"{float(np.median(offsets[name])):11.3f}d"
        )
    print(
        "\n  'bias shift' is how far the filter moves the estimate's centre,"
        "\n  in degrees: a treatment that steadies the estimate by biasing it"
        "\n  has bought nothing."
    )


if __name__ == "__main__":
    main()
