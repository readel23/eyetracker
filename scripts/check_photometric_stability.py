"""Does the network's output wander because the crop's brightness wanders?

The still-head error decomposes into 27.5 px of apparent per-target bias over
a 9 px noise floor -- except the "bias" is not stable: split a target's 1.2 s
window in half and the two cloud centres sit 29 px apart. So it is not bias
at all, it is a slowly wandering estimate, and attributing the wander shows
where it comes from:

    screen point        35.9 px
    neural gaze angle   0.630 deg  (32.8 px)
    head pose angle     0.085 deg  (4.4 px)

Essentially all of it is the network, not the geometry -- the pose is seven
times steadier. Finding 9 established the wander is temporally correlated
over 250-300 ms and hypothesised camera exposure hunting, and averaging
consecutive frames hit a 12.5% ceiling because correlated noise does not
average away.

If exposure hunting is the driver, the crop's own brightness is drifting and
the fix is photometric rather than temporal. Production normalizes with
fixed ImageNet statistics, so a crop that gets brighter reaches the network
brighter.

Feeds the *stored* normalized crops straight to the shipped model, so the
warp is production's own and nothing is re-derived, and compares variants
that differ only in photometry:

  stock       what production feeds today
  per-crop    each crop standardized by its own mean and standard deviation
  clahe       contrast-limited equalization of luminance, which also
              suppresses local shading changes
  gray        luminance only, as a check on whether colour drift matters

Reported as within-target spread of the network's own output angles, which
isolates the question from every downstream stage.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.config import GazeConfig
from eyetracker.gaze.factory import create_gaze_estimator

VARIANTS = ("stock", "per-crop", "clahe", "gray")


def read_image(path: Path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def transform(image, variant):
    if variant == "stock":
        return image
    if variant == "per-crop":
        values = image.astype(np.float32)
        mean = float(values.mean())
        deviation = float(values.std()) or 1.0
        # Re-centre on mid-grey with a fixed contrast, so the network still
        # sees the range its fixed ImageNet statistics expect.
        scaled = (values - mean) / deviation * 48.0 + 128.0
        return np.clip(scaled, 0, 255).astype(np.uint8)
    if variant == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--phase", default="still")
    parser.add_argument("--limit", type=int, default=0, help="targets to use, 0 for all")
    arguments = parser.parse_args()

    with (arguments.dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("phase") == arguments.phase]
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in rows:
        if row["face_path"]:
            key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
            grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)
    if arguments.limit:
        keys = keys[: arguments.limit]

    estimator = create_gaze_estimator(GazeConfig(), None)
    assert estimator is not None

    print(f"{arguments.dataset.name}   phase {arguments.phase}   {len(keys)} targets")
    brightness_spread = []
    spreads: dict[str, list[float]] = {variant: [] for variant in VARIANTS}
    for key in keys:
        crops = [read_image(arguments.dataset / row["face_path"]) for row in grouped[key]]
        crops = [crop for crop in crops if crop is not None]
        if len(crops) < 12:
            continue
        levels = np.asarray([float(crop.mean()) for crop in crops])
        brightness_spread.append(float(np.percentile(levels, 95) - np.percentile(levels, 5)))
        for variant in VARIANTS:
            angles = []
            for crop in crops:
                pitch, yaw, _ = estimator.infer_normalized_angles(transform(crop, variant))
                angles.append([np.degrees(pitch), np.degrees(yaw)])
            values = np.asarray(angles, dtype=np.float64)
            deviation = np.median(np.abs(values - np.median(values, axis=0)), axis=0) * 1.4826
            spreads[variant].append(float(np.hypot(*deviation)))

    print(
        f"\n  crop brightness 5-95 spread within a target: {np.median(brightness_spread):.1f}/255"
    )
    print(f"\n  {'variant':<12s}{'wander deg':>12s}{'px at 52/deg':>14s}{'vs stock':>10s}")
    stock = float(np.median(spreads["stock"])) if spreads["stock"] else float("nan")
    for variant in VARIANTS:
        if not spreads[variant]:
            continue
        value = float(np.median(spreads[variant]))
        print(
            f"  {variant:<12s}{value:12.3f}{value * 52:14.1f}"
            f"{100.0 * (value - stock) / stock:9.0f}%"
        )
    print(
        "\n  Within-target spread of the network's own output angles, on the"
        "\n  stored normalized crops, so nothing downstream of inference and"
        "\n  nothing about the warp differs between the rows."
    )


if __name__ == "__main__":
    main()
