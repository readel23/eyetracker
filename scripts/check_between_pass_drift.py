"""How much of the still-head error is drift between passes, not mapping error?

The replay leaves 27.5 px of still-head bias over a 9 px noise floor, and
`check_calibration_density.py` showed it does not fall with more calibration
targets -- flat from about 20 onward. So it is not a sampling problem. That
leaves two very different causes with very different fixes.

Either the mapping genuinely misreads those screen positions, which needs a
better model, or everything shifted between the pass that trained it and the
pass that scored it, which needs re-centering and no modelling at all. The
passes are a minute or so apart and the user resettles between them, and
production already ships a re-centering step -- the live benchmark reports
its model as "ray-appearance-20 + recentered" -- which this replay does not
apply, so the replay may be charging the model for drift.

Compares three corrections fitted on the scored pass itself:

  none        the raw held-out score
  offset      one constant XY shift for the whole pass, which is what drift
              looks like, at 2 parameters
  affine      a full 2x3 fit, which additionally absorbs scale and rotation
              and is a ceiling on what any whole-pass adjustment could do

`offset` closing most of the gap means the error is drift. `offset` doing
little while `affine` does a lot means the mapping is misscaled rather than
displaced. Neither doing much means the error is genuinely per-target, and
only a better mapping can reach it.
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


def target_clouds(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    keys, centres = [], []
    for key, points in grouped.items():
        if len(points) >= 5:
            keys.append(key)
            centres.append(np.median(np.asarray(points), axis=0))
    return np.asarray(keys, dtype=np.float64), np.asarray(centres, dtype=np.float64)


def scored(keys, centres, form):
    """Median error after a whole-pass adjustment, fitted on half the targets.

    Fitted on a half and scored on the other half even though the adjustment
    has only two or six parameters: an in-sample offset would always look
    better simply by centring the residual, which is the mistake this script
    exists to avoid making.
    """
    order = np.argsort(keys[:, 0] * 1e5 + keys[:, 1])
    side = np.zeros(len(keys), dtype=int)
    side[order[1::2]] = 1
    folds = []
    for holdout in (0, 1):
        train, test = side != holdout, side == holdout
        if train.sum() < 4 or test.sum() < 2:
            continue
        if form == "none":
            moved = centres[test]
        elif form == "offset":
            shift = np.median(keys[train] - centres[train], axis=0)
            moved = centres[test] + shift
        else:
            design = np.column_stack([centres[train], np.ones(int(train.sum()))])
            solution, *_ = np.linalg.lstsq(design, keys[train], rcond=None)
            moved = np.column_stack([centres[test], np.ones(int(test.sum()))]) @ solution
        folds.append(float(np.median(np.hypot(*(moved - keys[test]).T))))
    return float(np.mean(folds)) if folds else float("nan")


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
        f"\n  {'pass':<10s}{'none':>8s}{'offset':>9s}{'affine':>9s}{'shift x':>10s}{'shift y':>9s}"
    )
    for phase in PHASES:
        keys, centres = target_clouds(model, *phases[phase][:2])
        if not len(keys):
            continue
        shift = np.median(keys - centres, axis=0)
        print(
            f"  {phase:<10s}{scored(keys, centres, 'none'):8.1f}"
            f"{scored(keys, centres, 'offset'):9.1f}{scored(keys, centres, 'affine'):9.1f}"
            f"{shift[0]:10.1f}{shift[1]:9.1f}"
        )
    print(
        "\n  Every column is scored on targets its adjustment never saw."
        "\n  'shift x/y' is the whole-pass displacement in pixels, which is"
        "\n  what drift between the training pass and this one looks like."
    )


if __name__ == "__main__":
    main()
