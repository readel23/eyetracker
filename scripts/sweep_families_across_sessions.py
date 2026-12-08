"""Does the appearance family really lose, across every recorded session?

Finding 37 found `ray-appearance-20` -- the family production shrinks its
choice toward -- worst under head motion on the new phased dataset: 83.2 px
against ray-affine's 68.0, and 192 against 133 before the pose correction.
That is one session, and flipping a default on one session is exactly the
mistake Finding 33 made.

The shrinkage default itself rests on twelve sessions, where
`ray-appearance-20` was the true best in six. But that comparison was judged
by a benchmark later shown to carry a +-40% repeat-run band (Finding 23), and
it did not separate still runs from moving ones -- which matters, because
the whole claim is that appearance features fail specifically when the head
turns.

So re-run that comparison with what is known now. For every recorded session
the numeric run store holds the training data and both benchmark runs, and
the benchmark's own metadata says which was the still standard grid and
which the shifted confirmation the head followed. Each family is fitted on
the session's training data and scored on both, per-target, with the head
motion of each run reported so the two conditions are never pooled.

No re-inference is needed: the stored features are what the live pipeline
computed. This asks only which mapping generalizes from them.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
YAW = FEATURE_NAMES.index("head_yaw")
MOVING_YAW_DEG = 6.0


def stamp(name: str, prefix: str):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def per_target_median(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    return float(np.median(errors)) if errors else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default="calibration-20260801")
    arguments = parser.parse_args()

    benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
    factories = stabilized_screen_factories()
    still: dict[str, list[float]] = defaultdict(list)
    moving: dict[str, list[float]] = defaultdict(list)
    sessions = 0

    for path in sorted(RUNS.glob("calibration-*.npz")):
        if path.name < arguments.since:
            continue
        try:
            with np.load(path, allow_pickle=True) as archive:
                if "training_features" not in archive.files:
                    continue
                features = np.asarray(archive["training_features"], np.float64)
                targets = np.asarray(archive["training_targets"], np.float64)
                weights = np.asarray(archive["training_weights"], np.float64)
        except (OSError, ValueError):
            continue
        if len(features) < 200:
            continue

        started = stamp(path.name, "calibration-")
        runs = []
        for moment, candidate in benchmarks:
            if not 0 <= (moment - started).total_seconds() <= 900:
                continue
            try:
                with np.load(candidate, allow_pickle=True) as archive:
                    if "features" not in archive.files:
                        continue
                    runs.append(
                        (
                            np.asarray(archive["features"], np.float64),
                            np.asarray(archive["targets"], np.float64),
                        )
                    )
            except (OSError, ValueError):
                continue
        if not runs:
            continue

        sessions += 1
        for name, factory in factories.items():
            model = factory()
            try:
                model.fit(features, targets, weights)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for run_features, run_targets in runs:
                spread = float(
                    np.percentile(run_features[:, YAW], 95) - np.percentile(run_features[:, YAW], 5)
                )
                score = per_target_median(model, run_features, run_targets)
                if not np.isfinite(score):
                    continue
                # Classified by what the head actually did, not by the run's
                # label: the confirmation run is only a head-motion test
                # because the user follows the targets, and that is a habit
                # rather than a guarantee.
                (moving if spread >= MOVING_YAW_DEG else still)[name].append(score)

    print(f"{sessions} sessions with at least one benchmark run")
    print(f"\n  {'family':<20s}{'still n':>9s}{'still':>8s}{'moving n':>10s}{'moving':>8s}")
    for name in sorted(factories):
        still_values, moving_values = still[name], moving[name]
        print(
            f"  {name:<20s}{len(still_values):9d}"
            f"{np.median(still_values) if still_values else float('nan'):8.1f}"
            f"{len(moving_values):10d}"
            f"{np.median(moving_values) if moving_values else float('nan'):8.1f}"
        )
    print(
        f"\n  Runs are split by measured head yaw, moving at >= {MOVING_YAW_DEG:.0f} deg of"
        "\n  5-95 spread. Every family is fitted on the same training data and"
        "\n  scored per target on runs it never saw."
    )


if __name__ == "__main__":
    main()
