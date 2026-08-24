"""Which screen model generalizes best, judged by a replay that matches live?

The replay splits the still-head error into two parts that had always been
tangled together. On the training grid the fitted model scores 15 px; on a
different grid with the head equally still it scores 29. That 14 px is pure
generalization loss of the screen mapping, and it is separable from the
head-motion problem stacked on top of it (29 -> 83).

Halving the still-head error therefore does not need a better head model at
all -- it needs a screen model that transfers between grids. Every family
the project ships can now be asked that question directly, on held-out
targets, with a judge that has been shown to land within 5% of a live
session (docs/RESEARCH_LOG.md, Finding 35).

`train` is in-sample and only diagnoses overfitting: a family with a low
`train` and a high `still` is memorising target positions. `still` is the
number the accuracy goal is about, and `motion` says whether a family that
transfers better also survives head rotation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays, per_target_median, scored_with_pose_correction

from eyetracker.calibration.ray_model import stabilized_screen_factories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    features, targets, _ = phases["calibration"]
    weights = np.ones(len(features))

    print(f"{arguments.dataset.name}   fitted on {len(features)} calibration frames")
    print(
        f"\n  {'family':<20s}{'train':>8s}{'still':>8s}{'still+p':>9s}"
        f"{'motion':>9s}{'motion+p':>10s}{'ratio':>8s}"
    )
    rows = []
    for name, factory in sorted(stabilized_screen_factories().items()):
        model = factory()
        try:
            model.fit(features, targets, weights)
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"  {name:<20s}  failed to fit: {exc}")
            continue
        train, _ = per_target_median(model, features, targets)
        still, _ = per_target_median(model, *phases["still"][:2])
        motion, _ = per_target_median(model, *phases["motion"][:2])
        still_pose = scored_with_pose_correction(model, *phases["still"][:2])
        motion_pose = scored_with_pose_correction(model, *phases["motion"][:2])
        rows.append((name, still_pose, motion_pose))
        print(
            f"  {name:<20s}{train:8.1f}{still:8.1f}{still_pose:9.1f}"
            f"{motion:9.1f}{motion_pose:10.1f}{motion_pose / max(still_pose, 1e-9):8.2f}"
        )

    if rows:
        best_still = min(rows, key=lambda row: row[1])
        best_motion = min(rows, key=lambda row: row[2])
        print(
            f"\n  best still  {best_still[0]} at {best_still[1]:.1f} px"
            f"\n  best moving {best_motion[0]} at {best_motion[2]:.1f} px"
        )
    print(
        "\n  '+p' columns include the head-pose correction. 'train' is"
        "\n  in-sample: a family far below its 'still' score is memorising"
        "\n  target positions rather than learning the mapping."
    )


if __name__ == "__main__":
    main()
