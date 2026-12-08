"""Would more calibration targets remove the still-head bias?

The replay puts still-head error at 27.5 px of bias over a 9 px median-noise
floor, so most of it is systematic and a better mapping could in principle
take it away. The cheapest lever on a systematic mapping error is more places
to fit it from -- and it is a product decision, because targets cost the
user's time, so it is worth knowing whether 25 is already enough.

Fits the screen model on a growing subset of the calibration pass's targets
and scores each fit on the whole `still` pass, which is a different grid.
Targets are added in an interleaved order so every subset spans the screen
rather than clustering in one corner.

A curve still falling at 25 targets says a denser calibration pays. A curve
flat from 12 onward says the error is not a sampling problem, the mapping
family itself cannot represent whatever is left, and adding targets would
cost the user time for nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from replay_dataset import load_phase_arrays, per_target_median

from eyetracker.calibration.ray_model import stabilized_screen_factories


def interleaved_targets(targets):
    """Target keys ordered so any prefix covers the screen, not one corner."""
    keys = sorted({(round(x, 1), round(y, 1)) for x, y in targets})
    centre = np.mean(np.asarray(keys), axis=0)
    # Farthest-point ordering: each next target is the one furthest from
    # everything already chosen, which keeps every prefix well spread.
    remaining = list(keys)
    start = min(remaining, key=lambda key: float(np.hypot(*(np.asarray(key) - centre))))
    ordered = [start]
    remaining.remove(start)
    while remaining:
        chosen = max(
            remaining,
            key=lambda key: min(
                float(np.hypot(*(np.asarray(key) - np.asarray(taken)))) for taken in ordered
            ),
        )
        ordered.append(chosen)
        remaining.remove(chosen)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--family", default="ray-affine")
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    features, targets, _ = phases["calibration"]
    ordered = interleaved_targets(targets)
    keys = np.asarray([(round(x, 1), round(y, 1)) for x, y in targets])

    factories = stabilized_screen_factories()
    families = [arguments.family] if arguments.family != "all" else sorted(factories)

    print(f"{arguments.dataset.name}   {len(ordered)} calibration targets available")
    for family in families:
        print(f"\n  {family}")
        print(f"    {'targets':>9s}{'frames':>8s}{'still':>8s}{'motion':>9s}")
        for count in (4, 6, 9, 12, 16, 20, len(ordered)):
            if count > len(ordered):
                continue
            chosen = {tuple(key) for key in ordered[:count]}
            mask = np.asarray([tuple(key) in chosen for key in keys])
            if int(mask.sum()) < 40:
                continue
            model = factories[family]()
            try:
                model.fit(features[mask], targets[mask], np.ones(int(mask.sum())))
            except (ValueError, np.linalg.LinAlgError):
                continue
            still, _ = per_target_median(model, *phases["still"][:2])
            motion, _ = per_target_median(model, *phases["motion"][:2])
            print(f"    {count:9d}{int(mask.sum()):8d}{still:8.1f}{motion:9.1f}")
    print(
        "\n  Both columns are scored on a different grid from the one fitted."
        "\n  A curve still falling at the right-hand end means more calibration"
        "\n  targets would pay; a flat one means the family, not the sampling,"
        "\n  is the limit."
    )


if __name__ == "__main__":
    main()
