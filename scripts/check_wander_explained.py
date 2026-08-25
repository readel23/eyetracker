"""How much of the network's wander is explained by things we can measure?

Finding 41 put only about 14% of the within-fixation variance down to real
eye motion, using a single correlation between one iris and the network's
yaw. That number decides how large the fine-tuning prize is, and a single
correlation is a thin basis for it -- it uses one eye, one axis, and treats
the head as if it were perfectly still.

This asks the same question properly. Inside each fixation, where the true
gaze is constant by construction, regress the network's own reported angles
on everything measurable about the frame:

  iris      both irises, both axes, each relative to its own eye corners so
            head distance and face position drop out
  head      yaw, pitch and roll, which absorb the geometric contribution
            statistically instead of freezing it
  both      the two together

R-squared is then the share of the wander that measurable quantities account
for, and one minus it is what a consistency objective would have to remove
from the encoder. Reported per fixation and pooled, on stored features, so no
inference runs and nothing competes with a training job.

If `both` explains most of the wander, the network is largely reporting real
eye motion faithfully and the prize is small. If it explains little, the
wander is genuinely invented and worth training away.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays

from eyetracker.calibration.features import FEATURE_NAMES

IRIS = [
    FEATURE_NAMES.index(name)
    for name in ("left_iris_x", "left_iris_y", "right_iris_x", "right_iris_y")
]
HEAD = [FEATURE_NAMES.index(name) for name in ("head_yaw", "head_pitch", "head_roll")]
GAZE = [FEATURE_NAMES.index(name) for name in ("gaze_yaw", "gaze_pitch")]


def explained_share(inputs, outputs):
    """Adjusted R-squared of a least-squares fit, pooled over both gaze axes.

    Both sides are already centred within the fixation, so no intercept is
    fitted: the question is how much of the *movement* is accounted for.

    The adjustment is not cosmetic here. A fixation holds about 27 frames and
    the widest variant has seven predictors, so pure noise would score about
    0.26 unadjusted. Reporting the raw figure would repeat the mistake of
    reading capacity as explanation.
    """
    if len(inputs) < 12:
        return float("nan")
    solution, *_ = np.linalg.lstsq(inputs, outputs, rcond=None)
    residual = outputs - inputs @ solution
    total = float(np.sum(outputs**2))
    if total <= 0.0:
        return float("nan")
    raw = 1.0 - float(np.sum(residual**2)) / total
    samples, predictors = len(inputs), inputs.shape[1]
    if samples - predictors <= 1:
        return float("nan")
    return 1.0 - (1.0 - raw) * (samples - 1) / (samples - predictors - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--phase", default="still")
    arguments = parser.parse_args()

    features, targets, _ = load_phase_arrays(arguments.dataset)[arguments.phase]
    groups: dict[tuple[float, float], list[int]] = {}
    for index, target in enumerate(targets):
        groups.setdefault((round(target[0], 1), round(target[1], 1)), []).append(index)

    # Both eyes rotate together when gaze moves, while a landmark detector's
    # error is independent per eye. So the half-sum of the two irises carries
    # real motion and their difference carries mostly detector noise --
    # vergence barely changes at a fixed screen distance. Splitting the iris
    # inputs that way separates signal the network is right to follow from
    # noise it should ignore, which one combined regression cannot do.
    variants = {
        "iris": IRIS,
        "head": HEAD,
        "iris+head": IRIS + HEAD,
        "iris common": None,
        "iris difference": None,
    }
    shares: dict[str, list[float]] = {name: [] for name in variants}
    wander = []
    for indices in groups.values():
        if len(indices) < 12:
            continue
        block = features[indices]
        gaze = block[:, GAZE]
        gaze = gaze - gaze.mean(axis=0)
        wander.append(float(np.hypot(*(np.std(gaze, axis=0)))))
        left = block[:, IRIS[:2]]
        right = block[:, IRIS[2:]]
        derived = {
            "iris common": (left + right) / 2.0,
            "iris difference": left - right,
        }
        for name, columns in variants.items():
            values = derived[name] if columns is None else block[:, columns]
            values = values - values.mean(axis=0)
            shares[name].append(explained_share(values, gaze))

    print(f"{arguments.dataset.name}   phase {arguments.phase}   {len(wander)} fixations")
    print(f"\n  measured wander of reported gaze: {np.median(wander):.3f} deg")
    print(f"\n  {'explained by':<14s}{'inputs':>8s}{'adj R2':>8s}{'residual deg':>14s}")
    for name, columns in variants.items():
        share = float(np.median(shares[name]))
        residual = float(np.median(wander)) * float(np.sqrt(max(0.0, 1.0 - share)))
        count = 2 if columns is None else len(columns)
        print(f"  {name:<16s}{count:6d}{share:8.2f}{residual:14.3f}")
    print(
        "\n  'residual' is what would be left if the explained part were"
        "\n  perfectly removed. It is the ceiling on what training the encoder"
        "\n  could win, and the floor is whatever of it is real eye motion."
    )


if __name__ == "__main__":
    main()
