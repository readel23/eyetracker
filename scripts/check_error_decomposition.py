"""Is the remaining still-head error bias or noise, and is 10 px reachable?

The two have opposite fixes and the reported median cannot tell them apart.

If a target's error is *bias* -- the gaze lands consistently 30 px to its
left -- then averaging more frames changes nothing and only a better mapping
helps. If it is *noise* -- the per-frame estimates scatter widely and their
median happens to sit off-centre -- then the fix is more frames, a longer
dwell, or steadier fixation, and no amount of modelling will do it.

Splits each target's error into:

  bias        distance from the target to the centre of that target's cloud
  scatter     per-frame spread within the cloud, as a robust sigma
  median SE   how far the cloud's median can wander on this many frames,
              which is the floor a per-target median cannot go below

A run whose bias dominates has room for a better model. A run whose median
standard error is already comparable to the accuracy goal cannot reach that
goal at this dwell length no matter what the model does, and the honest move
is to change the capture rather than keep fitting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays

from eyetracker.calibration.ray_model import stabilized_screen_factories

PHASES = ("still", "motion")


def decompose(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)

    biases, scatters, errors, counts = [], [], [], []
    for key, points in grouped.items():
        cloud = np.asarray(points, dtype=np.float64)
        if len(cloud) < 5:
            continue
        centre = np.median(cloud, axis=0)
        target = np.asarray(key, dtype=np.float64)
        # Robust sigma per axis, combined as a radial spread. Median absolute
        # deviation rather than a standard deviation, because a blink or a
        # lost frame would otherwise dominate.
        deviation = np.median(np.abs(cloud - centre), axis=0) * 1.4826
        biases.append(float(np.hypot(*(centre - target))))
        scatters.append(float(np.hypot(*deviation)))
        errors.append(float(np.hypot(*(centre - target))))
        counts.append(len(cloud))
    return (
        np.asarray(biases),
        np.asarray(scatters),
        np.asarray(errors),
        np.asarray(counts, dtype=np.float64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--family", default="ray-affine")
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    features, targets, _ = phases["calibration"]
    model = stabilized_screen_factories()[arguments.family]()
    model.fit(features, targets, np.ones(len(features)))

    print(f"{arguments.dataset.name}   family {arguments.family}")
    print(
        f"\n  {'pass':<10s}{'targets':>9s}{'frames/t':>10s}{'bias':>8s}"
        f"{'scatter':>9s}{'median SE':>11s}"
    )
    for phase in PHASES:
        biases, scatters, _, counts = decompose(model, *phases[phase][:2])
        if not len(biases):
            continue
        # 1.2533 is the median's efficiency penalty against the mean for
        # normal data: the median of n samples has standard error
        # 1.2533 * sigma / sqrt(n).
        standard_error = float(np.median(1.2533 * scatters / np.sqrt(counts)))
        print(
            f"  {phase:<10s}{len(biases):9d}{np.median(counts):10.0f}"
            f"{np.median(biases):8.1f}{np.median(scatters):9.1f}{standard_error:11.1f}"
        )
    print(
        "\n  'bias' is how far each target's cloud centre sits from the target,"
        "\n  and is what a better model could remove. 'median SE' is how far"
        "\n  that centre wanders by chance at this many frames, and is the"
        "\n  floor no model can go below at this dwell length."
    )


if __name__ == "__main__":
    main()
