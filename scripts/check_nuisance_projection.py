"""Cut the wander out of the embedding, without retraining anything.

Within one fixation the user is looking at one dot, so the ground-truth gaze
is constant across that target's frames by construction. Every direction the
512-dimensional embedding moves in during those frames is therefore
*nuisance* by definition -- it cannot be gaze, because gaze did not change.

That gives the nuisance subspace for free. Pool the within-fixation variation
across every calibration target, take its principal directions, and project
them out of the embedding before the screen model ever sees it. Between-target
signal lives in whatever directions are left.

This is the within-class scatter of linear discriminant analysis, used
subtractively. It needs no fine-tuning, no new capture and no change to the
encoder, and unlike a filter it removes the noise *before* the mapping rather
than smearing it afterwards -- which matters because Finding 9 measured that
the noise is correlated over 250-300 ms and does not average away.

The risk is the obvious one and the reason both columns are reported: gaze
and nuisance may share directions, in which case projecting kills signal too
and accuracy collapses while jitter looks wonderful. A component count that
lowers jitter *and* holds accuracy is the only interesting outcome.

The subspace is fitted on the calibration pass alone and applied unchanged to
the held-out passes, so nothing here is scored on data that shaped it.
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

APPEARANCE = FEATURE_NAMES.index("appearance_000")
COMPONENTS = (0, 1, 2, 4, 8, 16, 32)


def nuisance_directions(features, targets, count):
    """Principal directions of within-fixation embedding movement."""
    if count <= 0:
        return np.zeros((0, features.shape[1] - APPEARANCE))
    embeddings = features[:, APPEARANCE:]
    centred = []
    groups: dict[tuple[float, float], list[int]] = {}
    for index, target in enumerate(targets):
        groups.setdefault((round(target[0], 1), round(target[1], 1)), []).append(index)
    for indices in groups.values():
        if len(indices) < 8:
            continue
        block = embeddings[indices]
        centred.append(block - block.mean(axis=0))
    if not centred:
        return np.zeros((0, embeddings.shape[1]))
    scatter = np.vstack(centred)
    # Right singular vectors of the within-fixation scatter are its principal
    # directions; the data is already centred per fixation, so no further
    # centring is wanted here.
    _, _, right = np.linalg.svd(scatter, full_matrices=False)
    return right[:count]


def projected(features, directions):
    if directions.shape[0] == 0:
        return features
    out = features.copy()
    embeddings = out[:, APPEARANCE:]
    out[:, APPEARANCE:] = embeddings - (embeddings @ directions.T) @ directions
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

    print(f"{arguments.dataset.name}   family {arguments.family}")
    print(
        f"\n  {'removed':>8s}{'train':>8s}{'still err':>11s}{'still jitter':>14s}"
        f"{'motion err':>12s}{'motion jitter':>15s}"
    )
    for count in COMPONENTS:
        directions = nuisance_directions(train_features, train_targets, count)
        model = stabilized_screen_factories()[arguments.family]()
        fitted = projected(train_features, directions)
        try:
            model.fit(fitted, train_targets, np.ones(len(fitted)))
        except (ValueError, np.linalg.LinAlgError):
            continue
        train_error, _ = summarize(model, fitted, train_targets)
        still_error, still_jitter = summarize(
            model, projected(phases["still"][0], directions), phases["still"][1]
        )
        motion_error, motion_jitter = summarize(
            model, projected(phases["motion"][0], directions), phases["motion"][1]
        )
        print(
            f"  {count:8d}{train_error:8.1f}{still_error:11.1f}{still_jitter:14.1f}"
            f"{motion_error:12.1f}{motion_jitter:15.1f}"
        )
    print(
        "\n  'removed' is how many within-fixation directions were projected"
        "\n  out of the 512-dimensional embedding. Zero is the shipped model."
        "\n  Jitter falling while error holds is the only outcome worth having."
    )


if __name__ == "__main__":
    main()
