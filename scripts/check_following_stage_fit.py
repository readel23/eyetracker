"""Would a pose stage that lets gaze travel with the head measure better?

`check_stage_vs_use_slopes.py` found the centre-held pose stage reads about
half the yaw response and essentially none of the pitch response that the
head-following condition actually exhibits -- pitch into horizontal error
measured at -0.4/-0.5/+2.0 px/deg by the stage against -15.4/-13.2/-7.6 in
use. Saturation, deadzone and fit weighting are all already refuted, so the
remaining suspect is the condition: the stage pins gaze to one target while
the head turns, and ordinary use turns head and gaze together.

The obvious objection is that in a head-following run head pose and target
position are nearly collinear, so a pose fit there might really be learning
a target-position field. Finding 25 answers that: the raw ray is flat across
eccentricity bands on still runs and grows only on moving ones, so there is
no static field to learn. And in deployment the two are correlated the same
way, because people look where they turn their head.

Fits a pose-only correction on half the head-following run's targets and
scores it on the other half, interleaved so both halves span the screen.
Compares against the shipped stage-fitted correction on those same held-out
targets, and against both on the still run, which is the safety gate: a
correction learned from moving frames must not damage the still case.

No per-target intercept is removed -- only a single global one -- because a
per-target offset would absorb exactly the effect being measured.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS
from eyetracker.calibration.pose_model import (
    _REGULARIZATION_STRENGTH_ORDER_1,
    HeadPoseCompensatedCalibrationModel,
)
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def basis(states):
    """Production's piecewise-linear split, plus a column for the global bias."""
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
summary = {"shipped": [], "following": [], "still_shipped": [], "still_following": []}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "pose_features" not in archive.files or len(archive["pose_features"]) == 0:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["training_features"], np.float64)
        targets = np.asarray(archive["training_targets"], np.float64)
        weights = np.asarray(archive["training_weights"], np.float64)
        pose_features = np.asarray(archive["pose_features"], np.float64)
        pose_steps = np.asarray(archive["pose_steps"])
        pose_targets = np.asarray(archive["pose_targets"], np.float64)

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

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(features, targets, weights)

    # The shipped correction, fitted the way production fits it today.
    keep = [i for i, step in enumerate(pose_steps) if str(step) in POSE_DIRECTION_KEYS]
    frames = [
        SimpleNamespace(
            step_key=str(pose_steps[i]),
            sample=SimpleNamespace(features=pose_features[i]),
        )
        for i in keep
    ]
    centre = CalibrationTarget(
        float(np.median(pose_targets[:, 0])), float(np.median(pose_targets[:, 1])), "pose-center"
    )
    order = 3 if "tilt-left" in {frame.step_key for frame in frames} else 1
    shipped = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([centre.x, centre.y], np.float64), basis_order=order
    )

    follow_features, follow_targets = runs["confirmation"]
    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in follow_targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in follow_targets])

    print(f"\n{path.name}   family {family}, basis order {order}")
    fold_rows = {"shipped": [], "following": []}
    neutral = np.zeros(len(INDICES))
    coefficients = None
    for holdout in (0, 1):
        train, test = side != holdout, side == holdout
        predictions = np.asarray([base.predict(f) for f in follow_features[train]], np.float64)
        finite = np.all(np.isfinite(predictions), axis=1)
        states = follow_features[train][finite][:, INDICES]
        neutral = np.median(states, axis=0)
        coefficients = fit_pose_only(
            states - neutral, follow_targets[train][finite] - predictions[finite]
        )

        raw = np.asarray([base.predict(f) for f in follow_features[test]], np.float64)
        ok = np.all(np.isfinite(raw), axis=1)
        corrected = raw[ok] + basis(follow_features[test][ok][:, INDICES] - neutral) @ coefficients
        shipped_points = np.asarray(
            [shipped.predict(f) for f in follow_features[test][ok]], np.float64
        )
        fold_rows["following"].append(per_target_median(corrected, follow_targets[test][ok]))
        fold_rows["shipped"].append(per_target_median(shipped_points, follow_targets[test][ok]))

    still_features, still_targets = runs["standard"]
    raw = np.asarray([base.predict(f) for f in still_features], np.float64)
    ok = np.all(np.isfinite(raw), axis=1)
    still_following = raw[ok] + basis(still_features[ok][:, INDICES] - neutral) @ coefficients
    still_shipped = np.asarray([shipped.predict(f) for f in still_features[ok]], np.float64)

    following_score = float(np.mean(fold_rows["following"]))
    shipped_score = float(np.mean(fold_rows["shipped"]))
    still_following_score = per_target_median(still_following, still_targets[ok])
    still_shipped_score = per_target_median(still_shipped, still_targets[ok])
    summary["shipped"].append(shipped_score)
    summary["following"].append(following_score)
    summary["still_shipped"].append(still_shipped_score)
    summary["still_following"].append(still_following_score)
    print(
        f"  held-out moving targets   shipped {shipped_score:6.1f} px"
        f"   following-fitted {following_score:6.1f} px"
    )
    print(
        f"  still run (safety gate)   shipped {still_shipped_score:6.1f} px"
        f"   following-fitted {still_following_score:6.1f} px"
    )

print(f"\nmedians over {len(summary['shipped'])} sessions")
print(f"{'run':>26s}{'shipped':>10s}{'following-fitted':>19s}")
print(
    f"{'held-out moving targets':>26s}{np.median(summary['shipped']):10.1f}"
    f"{np.median(summary['following']):19.1f}"
)
print(
    f"{'still run':>26s}{np.median(summary['still_shipped']):10.1f}"
    f"{np.median(summary['still_following']):19.1f}"
)
