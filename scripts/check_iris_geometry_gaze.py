"""Is a gaze estimate built from iris geometry steadier than the network's?

Every family shares the same 36 px of within-fixation jitter, so the jitter
is in the ray rather than in the mapping, and no choice of screen model
touches it. The ray comes from the encoder, and the encoder is where Findings
40-43 traced the wander to.

But the encoder is not the only gaze sensor in the pipeline. MediaPipe
locates five iris landmarks per eye, and the iris is a circle of known size
on a sphere of known radius -- the same physical fact that made iris diameter
a usable distance estimate for this project. Where the iris sits relative to
its own eye corners is an eye-in-head angle measured by a detector rather
than inferred from texture, and within a fixation that signal was measured
wandering 0.19 deg against the network's 0.35.

If that holds up as a full screen estimate, the two sensors have
complementary faults -- the network accurate but restless, the geometry
steady but coarse -- and a fusion could take the absolute position from one
and the fast variation from the other.

Fits three predictors on the same calibration pass and scores all of them on
the same held-out passes:

  network      the shipped feature vector, appearance included
  geometry     head pose and iris/eyelid landmarks only, no network output
  both         geometry plus the network's two gaze angles

Accuracy and within-fixation jitter are reported side by side, because the
whole point is that they may not rank the same way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays

from eyetracker.calibration.features import FEATURE_NAMES

GEOMETRY_NAMES = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "head_x",
    "head_y",
    "head_z",
    "face_center_x_normalized",
    "face_center_y_normalized",
    "face_scale_normalized",
    "left_iris_x",
    "left_iris_y",
    "right_iris_x",
    "right_iris_y",
    "left_iris_lid_y",
    "right_iris_lid_y",
)
GAZE_NAMES = ("gaze_yaw", "gaze_pitch")
GEOMETRY = [FEATURE_NAMES.index(name) for name in GEOMETRY_NAMES]
GAZE = [FEATURE_NAMES.index(name) for name in GAZE_NAMES]
RIDGE_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4)


def design(values):
    """Linear only.

    A first attempt added squares and pairwise products and it exploded --
    27 px on the training pass and 2082 px on held-out targets. Nominally
    there are 691 frames, but they are 25 fixations, so the effective sample
    size is 25 and anything past a linear fit is inventing structure.
    """
    return np.column_stack([np.ones(len(values)), *(values[:, i] for i in range(values.shape[1]))])


def fit_ridge(values, targets, strength):
    matrix = design(values)
    regularization = np.eye(matrix.shape[1]) * strength
    regularization[0, 0] = 0.0
    return np.linalg.solve(matrix.T @ matrix + regularization, matrix.T @ targets)


def choose_ridge(values, targets, strengths):
    """Leave-a-target-out inside the training pass, never touching held-out data.

    Folds are whole fixations. Splitting frames at random would put
    neighbours of one fixation on both sides and pick a strength far too
    small, which is the same self-deception a random train/test split invites.
    """
    keys = sorted({(round(x, 1), round(y, 1)) for x, y in targets})
    assignment = {key: index % 5 for index, key in enumerate(keys)}
    folds = np.asarray([assignment[(round(x, 1), round(y, 1))] for x, y in targets])
    best, best_error = strengths[0], float("inf")
    for strength in strengths:
        errors = []
        for fold in range(5):
            train, test = folds != fold, folds == fold
            if train.sum() < 40 or test.sum() < 8:
                continue
            coefficients = fit_ridge(values[train], targets[train], strength)
            predicted = design(values[test]) @ coefficients
            errors.append(float(np.median(np.hypot(*(predicted - targets[test]).T))))
        if errors and float(np.mean(errors)) < best_error:
            best, best_error = strength, float(np.mean(errors))
    return best, best_error


def score(coefficients, values, targets, mean, scale):
    predictions = design((values - mean) / scale) @ coefficients
    grouped: dict[tuple[float, float], list] = {}
    for prediction, target in zip(predictions, targets, strict=True):
        grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors, spreads = [], []
    for key, points in grouped.items():
        values_here = np.asarray(points, dtype=np.float64)
        if len(values_here) < 8:
            continue
        centre = np.median(values_here, axis=0)
        errors.append(float(np.hypot(*(centre - np.asarray(key)))))
        deviation = np.median(np.abs(values_here - centre), axis=0) * 1.4826
        spreads.append(float(np.hypot(*deviation)))
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.median(spreads))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    train_features, train_targets, _ = phases["calibration"]

    variants = {
        "geometry": GEOMETRY,
        "geometry+gaze": GEOMETRY + GAZE,
        "gaze only": GAZE,
    }
    print(f"{arguments.dataset.name}   fitted on {len(train_features)} calibration frames")
    print(
        f"\n  {'predictor':<16s}{'inputs':>8s}{'train':>8s}"
        f"{'still err':>11s}{'still jitter':>14s}{'motion err':>12s}"
    )
    for name, indices in variants.items():
        values = train_features[:, indices]
        mean = values.mean(axis=0)
        scale = np.where(values.std(axis=0) < 1e-9, 1.0, values.std(axis=0))
        strength, cross_error = choose_ridge((values - mean) / scale, train_targets, RIDGE_GRID)
        coefficients = fit_ridge((values - mean) / scale, train_targets, strength)
        train_error, _ = score(coefficients, values, train_targets, mean, scale)
        still_error, still_jitter = score(
            coefficients, phases["still"][0][:, indices], phases["still"][1], mean, scale
        )
        motion_error, _ = score(
            coefficients, phases["motion"][0][:, indices], phases["motion"][1], mean, scale
        )
        print(
            f"  {name:<16s}{len(indices):7d}{strength:8.0f}{cross_error:7.0f}{train_error:8.1f}"
            f"{still_error:11.1f}{still_jitter:14.1f}{motion_error:12.1f}"
        )
    print(
        "\n  'geometry' never sees the network at all. If its jitter is well"
        "\n  below the 36 px every shipped family produces, the steadier signal"
        "\n  is already in the feature vector and only needs weighting."
    )


if __name__ == "__main__":
    main()
