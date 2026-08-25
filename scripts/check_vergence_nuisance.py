"""Subtract the part of the wander that both eyes disagree about.

Within a fixation the gaze is constant, and the two irises move together when
it does move -- they correlate at 0.93. Their *difference* is another matter:
at a fixed screen distance vergence barely changes, so a frame where the left
iris says one thing and the right says another is reporting detector error,
not eye movement.

Regressing the network's within-fixation wander on that difference explains
an adjusted 29% of it. That is noise the network is following, it is
measurable, and unlike the encoder's unexplained remainder it can be removed
without touching the model.

The correction is fitted on *within-fixation centred* data, which is what
makes this different from the embedding projection that failed earlier. That
projection was free to absorb between-target structure and did, taking
accuracy with it. Centring inside each fixation first removes every
between-target direction from the fit by construction, so the correction can
only ever adjust movement the ground truth says did not happen.

At prediction time there is no fixation to centre against, so the session's
median iris difference stands in as the reference -- a per-person, per-camera
baseline measured once on the calibration pass.

Reported against the uncorrected model on the same held-out passes: jitter
should fall, and accuracy must not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories

LEFT = [FEATURE_NAMES.index(name) for name in ("left_iris_x", "left_iris_y")]
RIGHT = [FEATURE_NAMES.index(name) for name in ("right_iris_x", "right_iris_y")]
# What the ray families actually read. Correcting the gaze angles or the
# direction vector changed nothing at all, twice: those five features carry no
# weight of their own, and the gaze that reaches the mapping is the physical
# ray's intersection with the screen.
RAW = [FEATURE_NAMES.index(name) for name in ("raw_screen_x_normalized", "raw_screen_y_normalized")]
GAINS = (0.0, 0.5, 1.0, 1.5)


def fixation_groups(targets):
    groups: dict[tuple[float, float], list[int]] = {}
    for index, target in enumerate(targets):
        groups.setdefault((round(target[0], 1), round(target[1], 1)), []).append(index)
    return groups


def fit_nuisance(features, targets):
    """Map from inter-eye disagreement to the gaze wander it accompanies."""
    rows, outputs = [], []
    for indices in fixation_groups(targets).values():
        if len(indices) < 12:
            continue
        block = features[indices]
        difference = block[:, LEFT] - block[:, RIGHT]
        point = block[:, RAW]
        rows.append(difference - difference.mean(axis=0))
        outputs.append(point - point.mean(axis=0))
    if not rows:
        return np.zeros((2, 2)), np.zeros(2)
    stacked = np.vstack(rows)
    solution, *_ = np.linalg.lstsq(stacked, np.vstack(outputs), rcond=None)
    baseline = np.median(features[:, LEFT] - features[:, RIGHT], axis=0)
    return solution, baseline


def corrected(features, solution, baseline, gain):
    """Subtract the inter-eye component from the ray's screen intersection."""
    out = features.copy()
    if gain == 0.0:
        return out
    difference = (features[:, LEFT] - features[:, RIGHT]) - baseline
    out[:, RAW] = features[:, RAW] - gain * (difference @ solution)
    return out


def summarize(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors, spreads = [], []
    for key, points in grouped.items():
        values = np.asarray(points, dtype=np.float64)
        if len(values) < 8:
            continue
        centre = np.median(values, axis=0)
        errors.append(float(np.hypot(*(centre - np.asarray(key)))))
        deviation = np.median(np.abs(values - centre), axis=0) * 1.4826
        spreads.append(float(np.hypot(*deviation)))
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.median(spreads))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--family", default="ray-appearance-20")
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    train_features, train_targets, _ = phases["calibration"]
    solution, baseline = fit_nuisance(train_features, train_targets)

    print(f"{arguments.dataset.name}   family {arguments.family}")
    print(
        f"\n  {'gain':>6s}{'still err':>11s}{'still jitter':>14s}"
        f"{'motion err':>12s}{'motion jitter':>15s}"
    )
    for gain in GAINS:
        model = stabilized_screen_factories()[arguments.family]()
        fitted = corrected(train_features, solution, baseline, gain)
        try:
            model.fit(fitted, train_targets, np.ones(len(fitted)))
        except (ValueError, np.linalg.LinAlgError):
            continue
        still = summarize(
            model, corrected(phases["still"][0], solution, baseline, gain), phases["still"][1]
        )
        motion = summarize(
            model, corrected(phases["motion"][0], solution, baseline, gain), phases["motion"][1]
        )
        print(f"  {gain:6.1f}{still[0]:11.1f}{still[1]:14.1f}{motion[0]:12.1f}{motion[1]:15.1f}")
    print(
        "\n  gain 0 is the shipped model. The correction is fitted only on"
        "\n  movement the ground truth says did not happen, so a gain that"
        "\n  lowers jitter without raising error is free steadiness."
    )


if __name__ == "__main__":
    main()
