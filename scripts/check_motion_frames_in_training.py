"""Does the screen model survive head motion if it is trained on some?

Finding 37 measured the shipped appearance family overfitting: best in-sample
score of any candidate, worst held-out score under head motion. Finding 58
suggested why. That family is fitted on the 25-point pass, where the head is
deliberately still, so head pose is nearly constant across every training frame
and the model has no way to learn that its inputs move with the head as well as
with the eye. It is not overfitting head motion; it has never seen any.

If that is right, the fix costs nothing, because the frames already exist. Every
calibration records a centre-fixation stage in which the gaze is pinned to one
known point and the head is driven through all six degrees of freedom. Those
frames carry exactly the missing information: this is what the features do when
only the head moves.

This fits the production families two ways on real sessions --

  grid        the 25-point pass alone, which is what ships
  grid+motion the same plus the centre-fixation frames, labelled with the
              centre target they were actually looking at

-- and scores both on that session's own 25-point benchmark runs, which are a
separate recording made minutes later and are split by whether the head moved.

The centre-fixation frames all carry one target, so adding them unweighted
would drag the mapping toward the middle of the screen. Their total weight is
therefore set as a multiple of what one grid target contributes, and the
multiple is swept rather than chosen, because that trade is the whole question:
too little teaches nothing, too much turns the model into a centre detector.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCHMARKS = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
YAW = FEATURE_NAMES.index("head_yaw")
MOVING_YAW_DEG = 6.0
BENCHMARK_WINDOW_S = 1800


def stamp(name: str, prefix: str) -> datetime:
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def load_session(path: Path) -> dict | None:
    with np.load(path, allow_pickle=True) as data:
        if "training_features" not in data.files or "pose_features" not in data.files:
            return None
        grid_features = np.asarray(data["training_features"], dtype=np.float64)
        grid_targets = np.asarray(data["training_targets"], dtype=np.float64)
        grid_weights = np.asarray(data["training_weights"], dtype=np.float64)
        pose_features = np.asarray(data["pose_features"], dtype=np.float64)
        pose_targets = np.asarray(data["pose_targets"], dtype=np.float64)
    if len(grid_features) < 200 or len(pose_features) < 200:
        return None
    if len(np.unique(pose_targets, axis=0)) != 1:
        return None  # the stage only teaches anything while its target is fixed
    finite = np.isfinite(grid_features).all(axis=1) & np.isfinite(grid_targets).all(axis=1)
    pose_finite = np.isfinite(pose_features).all(axis=1)
    if finite.sum() < 200 or pose_finite.sum() < 200:
        return None
    return {
        "name": path.name,
        "started": stamp(path.name, "calibration-"),
        "grid_features": grid_features[finite],
        "grid_targets": grid_targets[finite],
        "grid_weights": grid_weights[finite],
        "pose_features": pose_features[pose_finite],
        "pose_targets": np.repeat(pose_targets[:1], pose_finite.sum(), axis=0),
        "targets_seen": len(np.unique(np.round(grid_targets[finite], 1), axis=0)),
    }


def load_benchmarks(session: dict) -> list[dict]:
    runs = []
    for path in sorted(BENCHMARKS.glob("benchmark-*.npz")):
        moment = stamp(path.name, "benchmark-")
        if not 0 <= (moment - session["started"]).total_seconds() <= BENCHMARK_WINDOW_S:
            continue
        with np.load(path, allow_pickle=True) as data:
            if "features" not in data.files or "targets" not in data.files:
                continue
            features = np.asarray(data["features"], dtype=np.float64)
            targets = np.asarray(data["targets"], dtype=np.float64)
        finite = np.isfinite(features).all(axis=1) & np.isfinite(targets).all(axis=1)
        if finite.sum() < 100:
            continue
        features, targets = features[finite], targets[finite]
        spread = float(np.percentile(features[:, YAW], 95) - np.percentile(features[:, YAW], 5))
        runs.append(
            {
                "name": path.name[len("benchmark-") : len("benchmark-") + 13],
                "features": features,
                "targets": targets,
                "moving": spread >= MOVING_YAW_DEG,
                "yaw_spread": spread,
            }
        )
    return runs


def score(model, features: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Per-target error, so a target with more frames does not count for more."""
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
    if len(errors) < 8:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.percentile(errors, 95))


def fit(factory, features, targets, weights):
    model = factory()
    try:
        model.fit(features, targets, weights)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--family", default="ray-appearance-20")
    parser.add_argument(
        "--shares",
        type=float,
        nargs="*",
        default=[0.5, 1.0, 2.0, 4.0],
        help="weight of the centre-fixation frames, in units of one grid target",
    )
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    factories = stabilized_screen_factories()
    if arguments.family not in factories:
        print(f"unknown family; available: {', '.join(sorted(factories))}")
        return 1
    factory = factories[arguments.family]

    sessions: list[tuple[dict, list[dict]]] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            session = load_session(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if session is None:
            continue
        runs = load_benchmarks(session)
        if runs:
            sessions.append((session, runs))

    if len(sessions) < 4:
        print(f"only {len(sessions)} sessions have a benchmark recorded after them")
        return 1

    labels = ["grid"] + [f"grid+motion x{share:g}" for share in arguments.shares]
    print(
        f"{len(sessions)} sessions, family {arguments.family}, "
        f"{sum(len(r) for _, r in sessions)} benchmark runs\n"
    )
    print(f"{'session':14s} {'run':14s} {'moving':>7s} " + " ".join(f"{a:>13s}" for a in labels))

    rows: list[dict] = []
    for session, runs in sessions:
        grid_weight = float(session["grid_weights"].sum()) / max(session["targets_seen"], 1)
        models = {
            "grid": fit(
                factory, session["grid_features"], session["grid_targets"], session["grid_weights"]
            )
        }
        for share in arguments.shares:
            pose_weights = np.full(
                len(session["pose_features"]), grid_weight * share / len(session["pose_features"])
            )
            models[f"grid+motion x{share:g}"] = fit(
                factory,
                np.vstack([session["grid_features"], session["pose_features"]]),
                np.vstack([session["grid_targets"], session["pose_targets"]]),
                np.concatenate([session["grid_weights"], pose_weights]),
            )
        if any(model is None for model in models.values()):
            continue
        for run in runs:
            scores = {
                label: score(model, run["features"], run["targets"])
                for label, model in models.items()
            }
            if any(not np.isfinite(value[0]) for value in scores.values()):
                continue
            rows.append(
                {
                    "session": session["name"][len("calibration-") : len("calibration-") + 13],
                    "run": run["name"],
                    "moving": run["moving"],
                    "scores": scores,
                }
            )
            print(
                f"{rows[-1]['session']:14s} {run['name']:14s} {run['moving']!s:>7s} "
                + " ".join(f"{scores[a][0]:6.1f}/{scores[a][1]:6.1f}" for a in labels)
            )

    if len(rows) < 6:
        print(f"only {len(rows)} scored benchmark runs")
        return 1

    print("\npooled, pixels of per-target error on the benchmark")
    print(f"{'group':12s} {'runs':>5s} " + " ".join(f"{a:>15s}" for a in labels))
    summary: dict[str, dict] = {}
    for group, subset in (
        ("all", rows),
        ("moving head", [r for r in rows if r["moving"]]),
        ("still head", [r for r in rows if not r["moving"]]),
    ):
        if len(subset) < 3:
            continue
        summary[group] = {}
        cells = []
        for label in labels:
            median = float(np.median([r["scores"][label][0] for r in subset]))
            p95 = float(np.median([r["scores"][label][1] for r in subset]))
            better = sum(1 for r in subset if r["scores"][label][0] < r["scores"]["grid"][0])
            summary[group][label] = {"median_px": median, "p95_px": p95, "better_than_grid": better}
            cells.append(f"{median:7.1f}/{p95:7.1f}")
        print(f"{group:12s} {len(subset):5d} " + " ".join(cells))

    print("\nchange against the shipped grid-only training, median / P95")
    for group in summary:
        base = summary[group]["grid"]
        print(f"  {group}")
        for label in labels[1:]:
            values = summary[group][label]
            print(
                f"    {label:18s} {1 - values['median_px'] / base['median_px']:+6.0%} "
                f"{1 - values['p95_px'] / base['p95_px']:+6.0%}   "
                f"{values['better_than_grid']}/{summary[group][label] and len([r for r in rows if (r['moving'] if group == 'moving head' else (not r['moving'] if group == 'still head' else True))])} runs better"
            )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "family": arguments.family,
                    "shares": arguments.shares,
                    "runs": rows,
                    "summary": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
