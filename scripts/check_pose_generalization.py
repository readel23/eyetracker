"""How well does the head-motion correction generalize, per axis?

`check_axis_coverage.py` showed the gap: fitted on all the motion frames
the correction removes almost everything (454 -> 61 px on the worst leg),
but a correction fitted on one pass and scored on the other leaves far more
(454 -> 328 px). Ten piecewise-linear coefficients per output axis are
being fitted from about ten legs' worth of genuinely independent
information, so the fit is saturated.

This is the harness for improving that. Every candidate is scored the only
honest way -- fitted on one pass, evaluated per leg on the other, both
directions, worst-cased -- and the summary reports the per-axis held-out
error next to the uncorrected baseline, so an axis that is merely being
moved onto its neighbour is visible.

Usage: check_pose_generalization.py [alpha ...]
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration import pose_model
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = "ray-appearance-20"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
ALPHAS = [float(value) for value in sys.argv[1:]] or [0.08, 0.25, 0.60, 1.50, 4.00]


def load(path):
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            return None
        json.loads(str(a["metadata_json"]))
        return {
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


def frames(features, steps, passes, want_pass):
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
    data = load(path)
    if data is None:
        continue
    steps, passes = data["pose_steps"], data["pose_passes"]
    train = frames(data["pose_features"], steps, passes, "training")
    hold = frames(data["pose_features"], steps, passes, "selection")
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
print(f"{len(sessions)} sessions with a usable pose stage\n")

baseline = {leg: [] for leg in (*LEGS, "center")}
for _, base, train, hold, target in sessions:
    errors = worst(
        pose_metrics_for_model(train, base, target)[0],
        pose_metrics_for_model(hold, base, target)[0],
    )
    for leg, values in baseline.items():
        if leg in errors:
            values.append(errors[leg])

rows = {"uncorrected": {leg: float(np.median(v)) for leg, v in baseline.items() if v}}
for alpha in ALPHAS:
    original = pose_model._REGULARIZATION_STRENGTH_ORDER_1
    pose_model._REGULARIZATION_STRENGTH_ORDER_1 = alpha
    per_leg = {leg: [] for leg in (*LEGS, "center")}
    try:
        for _, base, train, hold, target in sessions:
            tgt = np.asarray([target.x, target.y], np.float64)
            try:
                forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                    base, train, tgt, basis_order=1
                )
                reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                    base, hold, tgt, basis_order=1
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            errors = worst(
                pose_metrics_for_model(hold, forward, target)[0],
                pose_metrics_for_model(train, reverse, target)[0],
            )
            for leg, values in per_leg.items():
                if leg in errors:
                    values.append(errors[leg])
    finally:
        pose_model._REGULARIZATION_STRENGTH_ORDER_1 = original
    rows[f"alpha {alpha:g}"] = {leg: float(np.median(v)) for leg, v in per_leg.items() if v}

order = ("center", *LEGS)
print(f"{'variant':<14s}" + "".join(f"{leg[:9]:>10s}" for leg in order) + f"{'worst':>8s}")
for name, values in rows.items():
    cells = "".join(f"{values.get(leg, float('nan')):10.0f}" for leg in order)
    motion = [values[leg] for leg in LEGS if leg in values]
    print(f"{name:<14s}{cells}{max(motion) if motion else float('nan'):8.0f}")
print("\nheld-out medians over sessions, px. 'worst' excludes the centre leg.")
