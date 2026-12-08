"""How many numbers would continuous self-calibration actually have to learn?

Self-calibration from natural use -- clicks as weak ground truth, drift
detected and corrected on the fly -- lives or dies on one measurement: what
kind of thing goes wrong between sessions.

If yesterday's mapping fails today mostly by a constant displacement, the
online job is two parameters. Clicks give a noisy but unbiased sample of
where the user was looking, and a robust running estimate of a 2-vector
converges in a handful of them. If instead the whole mapping has to be
relearned, self-calibration needs a spread of screen positions and enough of
them to fit a full model, which is the thing a calibration already is.

For every ordered pair of sessions this fits the screen model on the earlier
session's training data and scores it on the later session's benchmark runs,
against four repairs of growing capacity:

  none     the stale mapping, applied as-is
  offset   one XY shift, the two numbers clicks could supply
  affine   a full 2x3, absorbing scale and rotation drift as well
  native   the later session's own model, the ceiling

Every repair is fitted on half the later run's targets and scored on the
other half, interleaved so both halves span the screen -- an in-sample offset
would always look good simply by centring the residual.

Runs are split by measured head yaw rather than by label, because a stale
mapping might survive a still head and fail a moving one, and those are
different products.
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
REPAIRS = ("none", "offset", "affine", "native")


def stamp(name: str, prefix: str):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def target_centres(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    keys, centres = [], []
    for key, points in grouped.items():
        if len(points) >= 3:
            keys.append(key)
            centres.append(np.median(np.asarray(points), axis=0))
    return np.asarray(keys, dtype=np.float64), np.asarray(centres, dtype=np.float64)


def repaired_error(keys, centres, form):
    if len(keys) < 8:
        return float("nan")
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
            moved = centres[test] + np.median(keys[train] - centres[train], axis=0)
        else:
            design = np.column_stack([centres[train], np.ones(int(train.sum()))])
            solution, *_ = np.linalg.lstsq(design, keys[train], rcond=None)
            moved = np.column_stack([centres[test], np.ones(int(test.sum()))]) @ solution
        folds.append(float(np.median(np.hypot(*(moved - keys[test]).T))))
    return float(np.mean(folds)) if folds else float("nan")


def load_session(path: Path):
    try:
        with np.load(path, allow_pickle=True) as archive:
            if "training_features" not in archive.files:
                return None
            features = np.asarray(archive["training_features"], np.float64)
            targets = np.asarray(archive["training_targets"], np.float64)
            weights = np.asarray(archive["training_weights"], np.float64)
    except (OSError, ValueError):
        return None
    return (features, targets, weights) if len(features) >= 200 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default="calibration-20260810")
    parser.add_argument("--family", default="ray-appearance-20")
    arguments = parser.parse_args()

    benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
    sessions = []
    for path in sorted(RUNS.glob("calibration-*.npz")):
        if path.name < arguments.since:
            continue
        loaded = load_session(path)
        if loaded is None:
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
        if runs:
            sessions.append((path.name, started, loaded, runs))

    factory = stabilized_screen_factories()[arguments.family]
    fitted = {}
    for name, _, (features, targets, weights), _ in sessions:
        model = factory()
        try:
            model.fit(features, targets, weights)
        except (ValueError, np.linalg.LinAlgError):
            continue
        fitted[name] = model

    results: dict[str, dict[str, list[float]]] = {
        condition: defaultdict(list) for condition in ("still", "moving")
    }
    pairs = 0
    for source_name, source_started, _, _ in sessions:
        if source_name not in fitted:
            continue
        for target_name, target_started, _, runs in sessions:
            if target_name == source_name or target_started <= source_started:
                continue
            pairs += 1
            for run_features, run_targets in runs:
                spread = float(
                    np.percentile(run_features[:, YAW], 95) - np.percentile(run_features[:, YAW], 5)
                )
                condition = "moving" if spread >= MOVING_YAW_DEG else "still"
                for form in REPAIRS:
                    model = fitted[target_name] if form == "native" else fitted[source_name]
                    if model is None:
                        continue
                    keys, centres = target_centres(model, run_features, run_targets)
                    value = repaired_error(keys, centres, "none" if form == "native" else form)
                    if np.isfinite(value):
                        results[condition][form].append(value)

    print(f"{len(sessions)} sessions, {pairs} ordered pairs, family {arguments.family}")
    print(f"\n  {'condition':<10s}{'n':>6s}" + "".join(f"{form:>10s}" for form in REPAIRS))
    for condition in ("still", "moving"):
        counts = len(results[condition]["none"])
        if not counts:
            continue
        print(
            f"  {condition:<10s}{counts:6d}"
            + "".join(
                f"{np.median(results[condition][form]):10.1f}"
                if results[condition][form]
                else f"{'-':>10s}"
                for form in REPAIRS
            )
        )
    print(
        "\n  Median held-out per-target error in pixels. 'none' is yesterday's"
        "\n  mapping used today; 'native' is today's own. If 'offset' closes"
        "\n  most of the distance between them, continuous self-calibration is"
        "\n  a two-parameter problem that clicks can feed."
    )


if __name__ == "__main__":
    main()
