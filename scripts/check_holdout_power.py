"""Can the held-out-target test detect an effect that is definitely there?

A long chain of conclusions now rests on one procedure: fit a correction on
half the head-following run's targets, score it on the other half, and
reject it if the held-out score does not improve. That procedure has
rejected target position, products of position and pose, eye-in-head, and a
correction fitted on the following condition itself. Finding 23 also showed
these per-target medians carry a +-40% repeat-run band.

So the procedure has never been shown to say yes to anything. A test that
only ever says no is indistinguishable from a test with no power, and if
that is what it is, every one of those refutations is uninformative rather
than negative.

This calibrates it. A synthetic pose-dependent error of known size is added
to the head-following frames -- a pure linear yaw and pitch tilt in screen
pixels, exactly the form the correction can represent -- and the same
fit-on-half, score-on-the-other-half procedure is asked to remove it. The
injected error is applied to the predictions, so ground truth is unchanged
and the recovery is the only thing being measured.

Sweeping the injected magnitude gives the detection floor: the smallest
pose-dependent error this benchmark can actually see. If that floor sits
above the effects being chased, the honest conclusion is that the question
cannot be answered with 25 targets, and more targets is the prerequisite for
any further correction work.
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
# px per degree of yaw into x and pitch into y. The measured disagreement
# between stage and use sits around 10-15, so the sweep brackets it.
MAGNITUDES = [float(value) for value in sys.argv[1:]] or [0.0, 5.0, 10.0, 20.0, 40.0]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def basis(states):
    columns = [np.ones(len(states))]
    for column in range(states.shape[1]):
        values = states[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    return np.column_stack(columns)


def fit_pose_only(states, residual):
    design = basis(states)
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
table = {magnitude: {"damaged": [], "repaired": []} for magnitude in MAGNITUDES}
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
    following = None
    for match in sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            if json.loads(str(archive["metadata_json"])).get("target_variant") != "confirmation":
                continue
            following = (
                np.asarray(archive["features"], np.float64),
                np.asarray(archive["targets"], np.float64),
            )
    if following is None:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(features, targets, weights)

    follow_features, follow_targets = following
    raw = np.asarray([base.predict(f) for f in follow_features], np.float64)
    finite = np.all(np.isfinite(raw), axis=1)
    run_features = follow_features[finite]
    run_targets = follow_targets[finite]
    raw = raw[finite]
    states = run_features[:, INDICES]
    states = states - np.median(states, axis=0)

    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in run_targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in run_targets])

    print(f"\n{path.name}   family {family}")
    print(f"  {'injected':>10s}{'damaged':>10s}{'repaired':>10s}{'recovered':>12s}")
    for magnitude in MAGNITUDES:
        injected = np.column_stack([magnitude * states[:, 0], magnitude * states[:, 1]])
        damaged_points = raw + injected

        damaged, repaired = [], []
        for holdout in (0, 1):
            train, test = side != holdout, side == holdout
            coefficients = fit_pose_only(states[train], run_targets[train] - damaged_points[train])
            corrected = damaged_points[test] + basis(states[test]) @ coefficients
            damaged.append(per_target_median(damaged_points[test], run_targets[test]))
            repaired.append(per_target_median(corrected, run_targets[test]))
        damaged_score = float(np.mean(damaged))
        repaired_score = float(np.mean(repaired))
        table[magnitude]["damaged"].append(damaged_score)
        table[magnitude]["repaired"].append(repaired_score)
        recovered = 100.0 * (damaged_score - repaired_score) / max(damaged_score, 1e-9)
        print(f"  {magnitude:10.1f}{damaged_score:10.1f}{repaired_score:10.1f}{recovered:11.0f}%")

print(f"\nmedians over {len(table[MAGNITUDES[0]]['damaged'])} sessions")
print(f"{'injected px/deg':>17s}{'damaged':>10s}{'repaired':>10s}{'recovered':>12s}")
for magnitude in MAGNITUDES:
    damaged_score = float(np.median(table[magnitude]["damaged"]))
    repaired_score = float(np.median(table[magnitude]["repaired"]))
    recovered = 100.0 * (damaged_score - repaired_score) / max(damaged_score, 1e-9)
    print(f"{magnitude:17.1f}{damaged_score:10.1f}{repaired_score:10.1f}{recovered:11.0f}%")
print(
    "\nThe zero row is the control: with nothing injected, any apparent"
    "\nimprovement is the procedure fitting noise. The smallest magnitude that"
    "\nis clearly recovered above that row is this benchmark's detection floor."
)
