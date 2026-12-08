"""How much of the head-motion error can *any* pose function remove?

`check_holdout_power.py` established two things at once. The held-out-target
procedure is not underpowered -- injecting a pose-linear error of 5, 10, 20
or 40 px/deg and asking it to repair the damage returns the same 66 px every
time, so it removes pose-linear structure of any size. And on the real,
un-injected data it improves the held-out median from 105 px to that same
66 px. The number does not move because 66 px is a floor: it is what remains
after everything pose-linear has been taken out.

The shipped correction already reaches 61 px on those targets. So production
is at the floor of its own model class, and the long run of refutations --
deadzone, weighting, saturation, following-condition fitting -- were all
attempts to do better within a class that had nothing left to give.

The question worth asking now is whether a richer function of head pose has
anything left. Same procedure, same targets, four nested classes:

  linear      one slope per axis
  piecewise   production's form, a separate slope either side of neutral
  interact    piecewise plus the three rotation-by-rotation products, which
              is what basis_order=3 added
  quadratic   interact plus a squared term per axis

A floor that falls as the class grows means there is curvature left to
capture and production should carry it. A floor that stays flat, or rises
from overfitting, means the residual is not a function of head pose at all
and the remaining error lives upstream of the screen mapping.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.pose_model import _REGULARIZATION_STRENGTH_ORDER_1
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]
PAIRS = ((0, 1), (0, 2), (1, 2))
FAMILIES = ("none", "linear", "piecewise", "interact", "quadratic")


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def basis(states, family):
    columns = [np.ones(len(states))]
    if family == "linear":
        columns.extend(states[:, column] for column in range(states.shape[1]))
    elif family in ("piecewise", "interact", "quadratic"):
        for column in range(states.shape[1]):
            values = states[:, column]
            columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    if family in ("interact", "quadratic"):
        columns.extend(states[:, first] * states[:, second] for first, second in PAIRS)
    if family == "quadratic":
        columns.extend(states[:, column] ** 2 for column in range(states.shape[1]))
    return np.column_stack(columns)


def fit(states, residual, family):
    design = basis(states, family)
    regularization = np.eye(design.shape[1]) * _REGULARIZATION_STRENGTH_ORDER_1
    regularization[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + regularization, design.T @ residual)


def per_target_median(predictions, targets):
    grouped = {}
    for prediction, target in zip(predictions, targets, strict=True):
        grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    return float(np.median(errors)) if errors else float("nan")


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
table = {variant: {family: [] for family in FAMILIES} for variant in ("standard", "confirmation")}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "training_features" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["training_features"], np.float64)
        targets = np.asarray(archive["training_targets"], np.float64)
        weights = np.asarray(archive["training_weights"], np.float64)

    started = stamp(path.name, "calibration-")
    runs = {}
    for match in sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            variant = json.loads(str(archive["metadata_json"])).get("target_variant", "?")
            runs[variant] = (
                np.asarray(archive["features"], np.float64),
                np.asarray(archive["targets"], np.float64),
            )
    if "confirmation" not in runs or "standard" not in runs:
        continue

    family_name = meta.get("selected_model_name")
    if family_name not in stabilized_screen_factories():
        family_name = "ray-appearance-20"
    base = stabilized_screen_factories()[family_name]()
    base.fit(features, targets, weights)

    print(f"\n{path.name}   family {family_name}")
    print(f"  {'run':<14s}" + "".join(f"{name:>12s}" for name in FAMILIES))
    for variant in ("standard", "confirmation"):
        run_features, run_targets = runs[variant]
        raw = np.asarray([base.predict(f) for f in run_features], np.float64)
        finite = np.all(np.isfinite(raw), axis=1)
        raw, run_features, run_targets = raw[finite], run_features[finite], run_targets[finite]
        states = run_features[:, INDICES]
        states = states - np.median(states, axis=0)

        keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in run_targets})
        half = {key: index % 2 for index, key in enumerate(keys)}
        side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in run_targets])

        scores = {}
        for family in FAMILIES:
            folds = []
            for holdout in (0, 1):
                train, test = side != holdout, side == holdout
                if family == "none":
                    folds.append(per_target_median(raw[test], run_targets[test]))
                    continue
                coefficients = fit(states[train], run_targets[train] - raw[train], family)
                corrected = raw[test] + basis(states[test], family) @ coefficients
                folds.append(per_target_median(corrected, run_targets[test]))
            scores[family] = float(np.mean(folds))
            table[variant][family].append(scores[family])
        print(f"  {variant:<14s}" + "".join(f"{scores[name]:12.1f}" for name in FAMILIES))

print(f"\nmedians over {len(table['confirmation']['none'])} sessions")
print(f"  {'run':<14s}" + "".join(f"{name:>12s}" for name in FAMILIES))
for variant in ("standard", "confirmation"):
    print(
        f"  {variant:<14s}"
        + "".join(f"{np.median(table[variant][name]):12.1f}" for name in FAMILIES)
    )
print(
    "\nAll figures are held-out-target medians in pixels: the correction never"
    "\nsaw the targets it is scored on. 'none' is the base model alone."
)
