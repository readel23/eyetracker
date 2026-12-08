"""Which basis class should the shipped pose correction actually use?

`check_correction_floor.py` fitted four nested classes on the benchmark's own
frames with target holdout, and the simplest won by a wide margin on both
runs: plain linear 51 px against piecewise 66 and rotation-interaction 66 on
the head-following run, 32 against 38 and 47 on the still run. Linear was
best in all three sessions on the moving run.

That matters because production ships the two losers -- the piecewise split
either side of a deadzone, plus the rotation interactions added earlier
today at basis_order=3. The interaction gain measured at the time (84 -> 60
px on one session) sat well inside the +-40% repeat-run band of Finding 23,
so it was probably never real.

But that comparison fitted on benchmark frames, and production fits on the
pose stage's frames, at one held target, with stage-balanced robust IRLS.
The classes could rank differently there. This reproduces the production fit
exactly -- same grouping, neutral, scale, deadzone, centre subtraction,
weights and IRLS -- and varies only the basis, then scores each on both
benchmark runs and on the cross-pass held-out legs.

  linear      one slope per axis, no deadzone
  piecewise   production's basis_order=1
  interact    production's basis_order=3, currently shipped

`held-out` is the worst leg error under the bidirectional cross-pass split,
which is the guard production already applies before accepting a refinement.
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
CLASSES = ("linear", "piecewise", "interact")


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def build_basis(states, kind):
    columns = []
    if kind == "linear":
        columns.extend(states[:, column] for column in range(states.shape[1]))
        return np.column_stack(columns)
    for column in range(states.shape[1]):
        values = states[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    if kind == "interact":
        columns.extend(
            states[:, first] * states[:, second]
            for first, second in _rotation_pairs(states.shape[1])
        )
    return np.column_stack(columns)


def refit(fitted, frames, target, kind):
    """Production's own fit with only the basis (and its deadzone) swapped."""
    size = fitted.neutral_pose.size
    indices = [FEATURE_NAMES.index(name) for name in STATE_NAMES[:size]]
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
        return None
    centre = np.median([residual for _, residual in grouped["center"]], axis=0)
    poses, residuals, weights = [], [], []
    for items in grouped.values():
        for pose, residual in items:
            poses.append(pose)
            residuals.append(residual - centre)
            weights.append(1.0 / len(items))
    # Linear drops the deadzone with the split: a symmetric deadband is the
    # same kind of hand-set nonlinearity the held-out test just rejected.
    deadzone = np.zeros(size) if kind == "linear" else fitted.pose_deadzone
    raw = (np.asarray(poses) - fitted.neutral_pose) / fitted.pose_scale
    states = np.sign(raw) * np.maximum(np.abs(raw) - deadzone, 0.0)
    residuals = np.asarray(residuals, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights *= len(weights) / np.sum(weights)

    design = build_basis(states, kind)
    regularization = np.eye(design.shape[1]) * _REGULARIZATION_STRENGTH_ORDER_1
    slopes = np.zeros((design.shape[1], 2))
    for _ in range(8):
        norm = np.linalg.norm(residuals - design @ slopes, axis=1)
        median_norm = float(np.median(norm))
        robust_scale = max(float(np.median(np.abs(norm - median_norm))) * 1.4826, 5.0)
        robust = np.minimum(1.0, (2.5 * robust_scale) / np.maximum(norm, 1e-9))
        effective = weights * robust
        slopes = np.linalg.solve(
            design.T @ (effective[:, None] * design) + regularization,
            design.T @ (effective[:, None] * residuals),
        )

    model = fitted.scaled(1.0)
    model.pose_deadzone = deadzone
    model.coefficients = np.vstack([np.zeros((1, 2)), slopes])
    model.pose_lower = np.percentile(states, 2.0, axis=0) - 0.20
    model.pose_upper = np.percentile(states, 98.0, axis=0) + 0.20
    model.__dict__["_basis_kind"] = kind
    return model


def predict_with(model, features, kind):
    """Score without relying on production's shape-inferred basis dispatch."""
    values = np.atleast_2d(np.asarray(features, dtype=np.float64))
    size = model.neutral_pose.size
    indices = [FEATURE_NAMES.index(name) for name in STATE_NAMES[:size]]
    poses = values[:, indices]
    raw = (poses - model.neutral_pose) / model.pose_scale
    states = np.clip(
        np.sign(raw) * np.maximum(np.abs(raw) - model.pose_deadzone, 0.0),
        model.pose_lower,
        model.pose_upper,
    )
    base = np.asarray(model.base_model.predict(values), dtype=np.float64)
    return base + build_basis(states, kind) @ model.coefficients[1:]


def per_target_median(predictions, targets):
    grouped = {}
    for prediction, target in zip(predictions, targets, strict=True):
        if not np.all(np.isfinite(prediction)):
            continue
        grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    return float(np.median(errors)) if errors else float("nan")


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
table = {kind: {"standard": [], "confirmation": [], "held_out": []} for kind in CLASSES}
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
    if "tilt-left" not in {frame.step_key for frame in every}:
        continue
    seed = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, every, np.asarray([target.x, target.y], np.float64), basis_order=3
    )

    print(f"\n{path.name}   family {family}")
    print(f"  {'class':<12s}{'held-out':>10s}{'still':>9s}{'moving':>9s}{'ratio':>8s}")
    for kind in CLASSES:
        models = {
            name: refit(seed, subset, target, kind)
            for name, subset in (("full", every), ("forward", train), ("reverse", hold))
        }
        if any(model is None for model in models.values()):
            continue
        scored = {}
        for name, subset in (("forward", hold), ("reverse", train)):
            wrapped = SimpleNamespace(
                predict=lambda f, m=models[name], k=kind: predict_with(m, f, k)[0]
            )
            errors, _ = pose_metrics_for_model(subset, wrapped, target)
            scored[name] = max(value for key, value in errors.items() if key in LEGS)
        held_out = max(scored.values())

        results = {}
        for variant in ("standard", "confirmation"):
            run_features, run_targets = runs[variant]
            results[variant] = per_target_median(
                predict_with(models["full"], run_features, kind), run_targets
            )
        table[kind]["held_out"].append(held_out)
        table[kind]["standard"].append(results["standard"])
        table[kind]["confirmation"].append(results["confirmation"])
        print(
            f"  {kind:<12s}{held_out:10.0f}{results['standard']:9.1f}"
            f"{results['confirmation']:9.1f}"
            f"{results['confirmation'] / max(results['standard'], 1e-9):8.2f}"
        )

print(f"\nmedians over {len(table['linear']['standard'])} sessions")
print(f"  {'class':<12s}{'held-out':>10s}{'still':>9s}{'moving':>9s}{'ratio':>8s}")
for kind in CLASSES:
    if not table[kind]["standard"]:
        continue
    still = float(np.nanmedian(table[kind]["standard"]))
    moving = float(np.nanmedian(table[kind]["confirmation"]))
    print(
        f"  {kind:<12s}{np.median(table[kind]['held_out']):10.0f}"
        f"{still:9.1f}{moving:9.1f}{moving / max(still, 1e-9):8.2f}"
    )
