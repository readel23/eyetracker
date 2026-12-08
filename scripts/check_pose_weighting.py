"""Is the correction's slope set by angles the user never actually uses?

One term is under-applied consistently across sessions: head pitch into
horizontal error, wanted at -13.4/-13.8/-8.9 px/deg while the shipped
correction supplies -1.0/-3.0/+0.2. The deadzone was the obvious suspect
and sweeping it made things worse, so the remaining candidate is the
*distribution* the slope is fitted from.

The pose stage deliberately swings each axis to its extreme -- the pitch
legs reach 13-15 degrees -- while ordinary use covers 4-9. Every accepted
leg frame sits past that leg's acceptance deadband, so the small-angle band
is represented only by the centre leg at zero. If the true response
saturates, a slope fitted from the extremes under-predicts it near neutral,
which is exactly where the user lives.

Refits the correction's coefficients with the frames re-weighted toward the
small-angle band and scores the result on both benchmark runs. `emphasis`
is a Gaussian width in standardized state units, where 1.0 is a leg's full
excursion; smaller leans harder on frames near neutral.

Result: rejected. The benchmark barely moves and the held-out worst leg
degrades badly at the stronger settings, so production keeps flat weights.
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import (
    _REGULARIZATION_STRENGTH_ORDER_1,
    HeadPoseCompensatedCalibrationModel,
    _rotation_pairs,
)
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
STATE_NAMES = (
    "head_yaw",
    "head_pitch",
    "face_center_x_normalized",
    "face_center_y_normalized",
    "head_z",
    "head_roll",
)
WIDTHS = [float(value) for value in sys.argv[1:]] or [math.inf, 1.0, 0.6, 0.4]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def design_for(states, pairs):
    columns = []
    for column in range(states.shape[1]):
        values = states[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    columns.extend(states[:, first] * states[:, second] for first, second in pairs)
    return np.column_stack(columns)


def reweighted(fitted, frames, target, emphasis):
    """Refit `fitted`'s coefficients with a small-angle emphasis on the weights."""
    indices = [FEATURE_NAMES.index(name) for name in STATE_NAMES[: fitted.neutral_pose.size]]
    grouped = {}
    for frame in frames:
        features = np.asarray(frame.sample.features, dtype=np.float64)
        prediction = np.asarray(fitted.base_model.predict(features), dtype=np.float64)
        if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
            continue
        grouped.setdefault(str(frame.step_key), []).append(
            (features[indices], np.asarray([target.x, target.y]) - prediction)
        )
    if "center" not in grouped:
        return fitted
    centre = np.median([residual for _, residual in grouped["center"]], axis=0)
    states, residuals, weights = [], [], []
    for items in grouped.values():
        for state, residual in items:
            raw = (state - fitted.neutral_pose) / fitted.pose_scale
            states.append(np.sign(raw) * np.maximum(np.abs(raw) - fitted.pose_deadzone, 0.0))
            residuals.append(residual - centre)
            weights.append(1.0 / len(items))
    states = np.asarray(states)
    residuals = np.asarray(residuals)
    weights = np.asarray(weights)
    if math.isfinite(emphasis) and emphasis > 0.0:
        weights = weights * np.exp(
            -0.5 * (np.linalg.norm(states, axis=1) / emphasis) ** 2
        )
    weights *= len(weights) / max(float(np.sum(weights)), 1e-9)
    pairs = (
        _rotation_pairs(states.shape[1])
        if fitted.coefficients.shape[0] == 1 + 2 * states.shape[1] + 3
        else ()
    )
    design = design_for(states, pairs)
    regularization = np.eye(design.shape[1]) * _REGULARIZATION_STRENGTH_ORDER_1
    coefficients = np.linalg.solve(
        design.T @ (weights[:, None] * design) + regularization,
        design.T @ (weights[:, None] * residuals),
    )
    model = fitted.scaled(1.0)
    model.coefficients = np.vstack([np.zeros((1, 2)), coefficients])
    return model


def per_target(model, features, targets):
    grouped = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    return float(np.median(errors)) if errors else math.nan


rows = {width: {"standard": [], "confirmation": [], "held_out": []} for width in WIDTHS}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "pose_features" not in archive.files or len(archive["pose_features"]) == 0:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        data = {
            key: np.asarray(archive[key])
            for key in (
                "training_features",
                "training_targets",
                "training_weights",
                "pose_features",
                "pose_steps",
                "pose_passes",
                "pose_targets",
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(
        p
        for t, p in [(stamp(q.name, "benchmark-"), q) for q in BENCH.glob("benchmark-*.npz")]
        if 0 <= (t - started).total_seconds() <= 900
    )
    runs = []
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            run_meta = json.loads(str(archive["metadata_json"]))
            runs.append(
                (
                    run_meta.get("target_variant", "?"),
                    np.asarray(archive["features"], np.float64),
                    np.asarray(archive["targets"], np.float64),
                )
            )
    if len(runs) < 2:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    steps, passes = data["pose_steps"], data["pose_passes"]

    def frames(want=None, steps=steps, passes=passes, data=data):
        return [
            SimpleNamespace(
                step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
            )
            for i in range(len(steps))
            if str(steps[i]) in POSE_DIRECTION_KEYS and (want is None or passes[i] == want)
        ]

    every, train, hold = frames(), frames("training"), frames("selection")
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    tgt = np.asarray([target.x, target.y], np.float64)
    order = 3 if "tilt-left" in {frame.step_key for frame in every} else 1
    fits = {
        name: HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, fitted_on, tgt, basis_order=order
        )
        for name, fitted_on in (("full", every), ("forward", train), ("reverse", hold))
    }
    print(f"\n{path.name}   family {family}, basis order {order}")
    for width in WIDTHS:
        models = {
            "full": reweighted(fits["full"], every, target, width),
            "forward": reweighted(fits["forward"], train, target, width),
            "reverse": reweighted(fits["reverse"], hold, target, width),
        }
        forward_errors, _ = pose_metrics_for_model(hold, models["forward"], target)
        reverse_errors, _ = pose_metrics_for_model(train, models["reverse"], target)
        held_out = max(
            max(value for key, value in errors.items() if key in LEGS)
            for errors in (forward_errors, reverse_errors)
        )
        scores = {variant: per_target(models["full"], f, t) for variant, f, t in runs}
        rows[width]["standard"].append(scores.get("standard", math.nan))
        rows[width]["confirmation"].append(scores.get("confirmation", math.nan))
        rows[width]["held_out"].append(held_out)
        label = "none" if math.isinf(width) else f"{width:.2f}"
        print(
            f"  emphasis {label:<6s} held-out worst {held_out:5.0f} px"
            f"   still {scores.get('standard', math.nan):6.1f} px"
            f"   moving {scores.get('confirmation', math.nan):6.1f} px"
        )

print(f"\nmedians over {len(rows[WIDTHS[0]]['standard'])} sessions")
print(f"{'emphasis':>10s}{'held-out':>11s}{'still':>9s}{'moving':>9s}")
for width in WIDTHS:
    label = "none" if math.isinf(width) else f"{width:.2f}"
    print(
        f"{label:>10s}{np.median(rows[width]['held_out']):11.0f}"
        f"{np.nanmedian(rows[width]['standard']):9.1f}"
        f"{np.nanmedian(rows[width]['confirmation']):9.1f}"
    )
