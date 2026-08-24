"""Which screen model gives the steadiest point, not just the most accurate one?

Every family comparison so far has scored accuracy -- the per-target median.
None has scored *stability*, the within-fixation spread of the point itself,
even though that is what the user sees as a jittering cursor and what
Findings 40-43 identified as the dominant remaining error.

The question is sharp because the families differ in what they read. The
appearance families lean on 512 embedding dimensions produced by the encoder,
and the encoder is exactly where the wander was traced to. The geometric ones
read iris and eye-corner landmarks, which are located by a detector rather
than inferred from texture -- and the landmark-derived eye-in-head signal was
measured wandering 0.19 deg within a fixation against the network's 0.35.

If a geometric family holds the point noticeably steadier at similar
accuracy, that is worth having on its own, and it also says the steadier
signal is already in the feature vector waiting to be weighted differently.

Both columns come from the same fit on the same pass, scored on held-out
targets, so nothing here depends on the network being re-run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays, per_target_median

from eyetracker.calibration.ray_model import stabilized_screen_factories


def within_target_spread(model, features, targets):
    """Robust radial spread of the predicted point inside each fixation."""
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    spreads = []
    for points in grouped.values():
        if len(points) < 8:
            continue
        values = np.asarray(points, dtype=np.float64)
        deviation = np.median(np.abs(values - np.median(values, axis=0)), axis=0) * 1.4826
        spreads.append(float(np.hypot(*deviation)))
    return float(np.median(spreads)) if spreads else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    features, targets, _ = phases["calibration"]
    weights = np.ones(len(features))

    print(f"{arguments.dataset.name}   fitted on {len(features)} calibration frames")
    print(
        f"\n  {'family':<20s}{'still err':>11s}{'still jitter':>14s}"
        f"{'motion err':>12s}{'motion jitter':>15s}"
    )
    for name, factory in sorted(stabilized_screen_factories().items()):
        model = factory()
        try:
            model.fit(features, targets, weights)
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"  {name:<20s}  failed to fit: {exc}")
            continue
        still_error, _ = per_target_median(model, *phases["still"][:2])
        motion_error, _ = per_target_median(model, *phases["motion"][:2])
        print(
            f"  {name:<20s}{still_error:11.1f}{within_target_spread(model, *phases['still'][:2]):14.1f}"
            f"{motion_error:12.1f}{within_target_spread(model, *phases['motion'][:2]):15.1f}"
        )
    print(
        "\n  'err' is the held-out per-target median in pixels, the accuracy"
        "\n  every earlier comparison used. 'jitter' is the spread of the point"
        "\n  inside a fixation, which is what a user watches move and what no"
        "\n  earlier family comparison measured."
    )


if __name__ == "__main__":
    main()
