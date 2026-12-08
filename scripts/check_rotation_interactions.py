"""Does the correction need rotation-by-rotation interaction terms?

With yaw solved (held-out 59/37 px on the latest session, from 362/256
uncorrected) the residual during real head-following is dominated by roll:
regressing the shipped model's residual on the head state, roll carries
+12.9 px/deg in x and +16.3 px/deg in y over the 10.9 degrees the run
covered -- the largest single term, ahead of pitch.

One structural reason it could survive: the tilt legs deliberately refuse a
tilt taken while the head also turns (|yaw| over 12 deg), so the roll
coefficient is fitted from *isolated* roll. During natural head-following
roll and yaw arrive together. A purely additive basis cannot express that.

`basis_order=2` already exists and adds every pairwise product plus squares.
It was measured worse than order 1 earlier (81 px against 68 px on the
head-following benchmark), but that was with five states, no roll leg, and
a third of the frames per leg. This re-tests it, plus a restricted variant
that adds only the rotation-by-rotation products, on the sessions that
actually have a roll leg.
"""

import json
import math
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
# State order inside the six-state model; the rotation states are yaw,
# pitch and roll, which sit at 0, 1 and 5.
ROTATION_STATES = (0, 1, 5)


class InteractionPoseModel(HeadPoseCompensatedCalibrationModel):
    """Piecewise-linear basis plus a chosen set of state products."""

    def __init__(self, *args, pairs=(), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pairs = tuple(pairs)

    def predict(self, features):
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        base = np.asarray(self.base_model.predict(values), dtype=np.float64)
        indices = _state_indices(self.neutral_pose.size)
        poses = values[:, indices]
        standardized = np.clip(
            np.sign((poses - self.neutral_pose) / self.pose_scale)
            * np.maximum(
                np.abs((poses - self.neutral_pose) / self.pose_scale) - self.pose_deadzone, 0.0
            ),
            self.pose_lower,
            self.pose_upper,
        )
        design = _design(standardized, self.pairs)
        corrected = base + design @ self.coefficients
        result = np.clip(corrected, [0.0, 0.0], [1e6, 1e6])
        return result[0] if single else result


def _state_indices(size):
    names = ["head_yaw", "head_pitch"]
    if size >= 4:
        names += ["face_center_x_normalized", "face_center_y_normalized"]
    if size >= 5:
        names += ["head_z"]
    if size >= 6:
        names += ["head_roll"]
    return [FEATURE_NAMES.index(name) for name in names]


def _design(standardized, pairs):
    columns = []
    for column in range(standardized.shape[1]):
        values = standardized[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    for first, second in pairs:
        columns.append(standardized[:, first] * standardized[:, second])
    return np.column_stack(columns)


def refit(fitted, frames, target, pairs):
    """Refit `fitted`'s coefficients with extra product columns."""
    indices = _state_indices(fitted.neutral_pose.size)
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
    weights *= len(weights) / np.sum(weights)
    design = _design(states, pairs)
    regularization = np.eye(design.shape[1]) * 0.08
    coefficients = np.linalg.solve(
        design.T @ (weights[:, None] * design) + regularization,
        design.T @ (weights[:, None] * residuals),
    )
    model = InteractionPoseModel(
        fitted.base_model,
        fitted.neutral_pose.copy(),
        fitted.pose_scale.copy(),
        fitted.pose_lower.copy(),
        fitted.pose_upper.copy(),
        fitted.coefficients.copy(),
        fitted.pose_deadzone.copy(),
        pairs=pairs,
    )
    model.coefficients = coefficients
    return model


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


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


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            continue
        meta = json.loads(str(a["metadata_json"]))
        data = {
            key: np.asarray(a[key])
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
    steps, passes = data["pose_steps"], data["pose_passes"]
    if "tilt-left" not in {str(step) for step in steps}:
        continue
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    runs = []
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as a:
            if "features" not in a.files:
                continue
            run_meta = json.loads(str(a["metadata_json"]))
            runs.append(
                (
                    run_meta.get("target_variant", "?"),
                    np.asarray(a["features"], np.float64),
                    np.asarray(a["targets"], np.float64),
                )
            )

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    tgt = np.asarray([target.x, target.y], np.float64)

    def frames(want=None, steps=steps, passes=passes, data=data):
        return [
            SimpleNamespace(
                step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
            )
            for i in range(len(steps))
            if str(steps[i]) in POSE_DIRECTION_KEYS and (want is None or passes[i] == want)
        ]

    every, train, hold = frames(), frames("training"), frames("selection")
    additive = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, every, tgt, basis_order=1)
    size = additive.neutral_pose.size
    variants = {
        "additive": (),
        "rotation pairs": tuple(
            pair for pair in combinations(ROTATION_STATES, 2) if max(pair) < size
        ),
        "all pairs": tuple(combinations(range(size), 2)),
    }
    print(f"\n{path.name}   family {family}, {size} states")
    print(f"  {'basis':<16s}{'held-out worst':>16s}{'still':>9s}{'moving':>9s}")
    for name, pairs in variants.items():
        forward = refit(
            HeadPoseCompensatedCalibrationModel.fit_from_frames(base, train, tgt, basis_order=1),
            train,
            target,
            pairs,
        )
        reverse = refit(
            HeadPoseCompensatedCalibrationModel.fit_from_frames(base, hold, tgt, basis_order=1),
            hold,
            target,
            pairs,
        )
        combined = refit(additive, every, target, pairs)
        if forward is None or reverse is None or combined is None:
            continue
        forward_errors, _ = pose_metrics_for_model(hold, forward, target)
        reverse_errors, _ = pose_metrics_for_model(train, reverse, target)
        worst = max(
            max(value for key, value in errors.items() if key in LEGS)
            for errors in (forward_errors, reverse_errors)
        )
        scores = {variant: per_target(combined, f, t) for variant, f, t in runs}
        print(
            f"  {name:<16s}{worst:16.0f}{scores.get('standard', math.nan):9.1f}"
            f"{scores.get('confirmation', math.nan):9.1f}"
        )
