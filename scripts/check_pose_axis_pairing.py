"""Can a physically paired basis close the pose correction's held-out gap?

The correction fits ten piecewise-linear coefficients per output axis from
about ten legs' worth of independent information, so it is saturated:
in-sample it removes almost the whole leak, held out it removes about half.
Ridge strength does not fix it (scripts/check_pose_generalization.py --
0.08 and 4.0 are equally unhelpful), which points at the parameter count
rather than the shrinkage.

Most of those parameters are cross-axis terms with no physical motivation:
head yaw moving the *vertical* prediction, vertical head position moving the
*horizontal* one. This scores a paired basis that keeps only the terms that
correspond to a real mechanism -- yaw and horizontal head position drive x,
pitch and vertical head position drive y, depth drives both -- against the
current unrestricted one, on the held-out pass.
"""

import json
import sys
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
FAMILY = "ray-appearance-20"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
STATE_NAMES = (
    "head_yaw",
    "head_pitch",
    "face_center_x_normalized",
    "face_center_y_normalized",
    "head_z",
)
# Which screen axis each head-motion state can physically drive.
DRIVES_X = (True, False, True, False, True)
DRIVES_Y = (False, True, False, True, True)


class PairedPoseModel(HeadPoseCompensatedCalibrationModel):
    """Same model, refitted with the cross-axis terms removed."""

    @classmethod
    def from_unrestricted(cls, fitted, frames, target):
        model = cls(
            fitted.base_model,
            fitted.neutral_pose.copy(),
            fitted.pose_scale.copy(),
            fitted.pose_lower.copy(),
            fitted.pose_upper.copy(),
            fitted.coefficients.copy(),
            fitted.pose_deadzone.copy(),
        )
        states, residuals, weights = _observations(fitted, frames, target)
        design = _basis(fitted, states)
        allowed = np.repeat(
            np.asarray([DRIVES_X[: fitted.neutral_pose.size], DRIVES_Y[: fitted.neutral_pose.size]]),
            2,
            axis=1,
        )
        coefficients = np.zeros((design.shape[1], 2), dtype=np.float64)
        for axis in range(2):
            columns = np.flatnonzero(allowed[axis])
            if not columns.size:
                continue
            sub = design[:, columns]
            regularization = np.eye(sub.shape[1]) * 0.08
            solved = np.linalg.solve(
                sub.T @ (weights[:, None] * sub) + regularization,
                sub.T @ (weights * residuals[:, axis]),
            )
            coefficients[columns, axis] = solved
        model.coefficients = np.vstack([np.zeros((1, 2)), coefficients])
        return model


def _basis(fitted, states):
    standardized = np.sign(states) * np.maximum(np.abs(states) - fitted.pose_deadzone, 0.0)
    columns = []
    for column in range(standardized.shape[1]):
        values = standardized[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    return np.column_stack(columns)


def _observations(fitted, frames, target):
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
    centre = np.median([residual for _, residual in grouped.get("center", [])], axis=0)
    states, residuals, weights = [], [], []
    for key, items in grouped.items():
        for state, residual in items:
            states.append((state - fitted.neutral_pose) / fitted.pose_scale)
            residuals.append(residual - centre)
            weights.append(1.0 / len(items))
    weights = np.asarray(weights, dtype=np.float64)
    weights *= len(weights) / np.sum(weights)
    return np.asarray(states), np.asarray(residuals), weights


def frames_for(features, steps, passes, want_pass):
    return [
        SimpleNamespace(step_key=str(steps[i]), sample=SimpleNamespace(features=features[i]))
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS and passes[i] == want_pass
    ]


def worst(first, second):
    return {
        key: max(v for v in (first.get(key), second.get(key)) if v is not None)
        for key in set(first) | set(second)
    }


sessions = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            continue
        json.loads(str(a["metadata_json"]))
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
    train = frames_for(data["pose_features"], steps, passes, "training")
    hold = frames_for(data["pose_features"], steps, passes, "selection")
    if len(train) < 20 or len(hold) < 20:
        continue
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    sessions.append((path.name, base, train, hold, target))

results = {"uncorrected": [], "unrestricted": [], "paired": []}
for _, base, train, hold, target in sessions:
    tgt = np.asarray([target.x, target.y], np.float64)
    results["uncorrected"].append(
        worst(
            pose_metrics_for_model(train, base, target)[0],
            pose_metrics_for_model(hold, base, target)[0],
        )
    )
    fits = {}
    for name, fit_frames, score_frames in (
        ("forward", train, hold),
        ("reverse", hold, train),
    ):
        model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, fit_frames, tgt, basis_order=1
        )
        fits[name] = (model, PairedPoseModel.from_unrestricted(model, fit_frames, target), score_frames)
    for variant, index in (("unrestricted", 0), ("paired", 1)):
        results[variant].append(
            worst(
                pose_metrics_for_model(fits["forward"][2], fits["forward"][index], target)[0],
                pose_metrics_for_model(fits["reverse"][2], fits["reverse"][index], target)[0],
            )
        )

order = ("center", *LEGS)
print(f"{len(sessions)} sessions; held-out medians over sessions, px\n")
print(f"{'variant':<14s}" + "".join(f"{leg[:9]:>10s}" for leg in order) + f"{'worst':>8s}")
for name, entries in results.items():
    values = {leg: [e[leg] for e in entries if leg in e] for leg in order}
    cells = "".join(
        f"{np.median(values[leg]):10.0f}" if values[leg] else f"{'.':>10s}" for leg in order
    )
    motion = [np.median(values[leg]) for leg in LEGS if values[leg]]
    print(f"{name:<14s}{cells}{max(motion):8.0f}")
