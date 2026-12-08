"""Should a head-motion axis with nothing to correct be left alone?

The whole correction is gated on the *largest* measured leak, so once any
one axis is worth correcting every axis gets a fitted coefficient --
including axes whose uncorrected leak was already small. The per-axis audit
shows that costing real accuracy: on the latest session `shift-down` went
12 px uncorrected to 51 px held-out, and `near` 17 px to 36 px. Those
coefficients are fitting noise and then applying it.

This scores a per-axis version of the same minimum-leak bar the whole
correction already uses: a state whose own leg pair shows less than the
threshold keeps a zero coefficient, so it cannot inject anything.

Usage: check_per_axis_gating.py [threshold_mm ...]
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.screen.geometry import MonitorGeometry

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = "ray-appearance-20"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
# Each modelled state and the leg pair that measures it, in state order.
STATE_LEGS = (
    ("head_yaw", ("left", "right")),
    ("head_pitch", ("up", "down")),
    ("face_center_x_normalized", ("shift-left", "shift-right")),
    ("face_center_y_normalized", ("shift-up", "shift-down")),
    ("head_z", ("near", "far")),
    ("head_roll", ("tilt-left", "tilt-right")),
)
THRESHOLDS = [float(value) for value in sys.argv[1:]] or [0.0, 10.0, 15.0, 20.0, 30.0]


def frames_for(features, steps, passes, want):
    return [
        SimpleNamespace(step_key=str(steps[i]), sample=SimpleNamespace(features=features[i]))
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS and passes[i] == want
    ]


def worst(first, second):
    return {
        key: max(v for v in (first.get(key), second.get(key)) if v is not None)
        for key in set(first) | set(second)
    }


def gate_states(model, baseline_errors, threshold_mm, millimetres_per_pixel):
    """Zero the basis columns of any state whose own legs saw little leak."""
    gated = model.scaled(1.0)
    coefficients = gated.coefficients.copy()
    silenced = []
    for index, (name, legs) in enumerate(STATE_LEGS[: model.neutral_pose.size]):
        measured = [baseline_errors[leg] for leg in legs if leg in baseline_errors]
        if not measured:
            continue
        if max(measured) * millimetres_per_pixel < threshold_mm:
            coefficients[1 + 2 * index : 3 + 2 * index, :] = 0.0
            silenced.append(name)
    gated.coefficients = coefficients
    return gated, silenced


sessions = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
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
    train = frames_for(data["pose_features"], steps, passes, "training")
    hold = frames_for(data["pose_features"], steps, passes, "selection")
    if len(train) < 20 or len(hold) < 20:
        continue
    g = meta["geometry"]
    monitor = MonitorGeometry(
        pixel_width=g["pixel_width"],
        pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"],
        physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], np.float64),
    )
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    sessions.append(
        (
            path.name,
            base,
            train,
            hold,
            target,
            (monitor.mm_per_pixel_x + monitor.mm_per_pixel_y) / 2.0,
        )
    )

print(f"{len(sessions)} sessions; held-out worst leg, median over sessions\n")
print(f"{'per-axis bar':>14s}{'worst leg px':>14s}{'centre px':>11s}   states silenced")
for threshold in THRESHOLDS:
    worst_legs, centres, silenced_counts = [], [], []
    for _, base, train, hold, target, millimetres_per_pixel in sessions:
        tgt = np.asarray([target.x, target.y], np.float64)
        baseline = worst(
            pose_metrics_for_model(train, base, target)[0],
            pose_metrics_for_model(hold, base, target)[0],
        )
        try:
            forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                base, train, tgt, basis_order=1
            )
            reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                base, hold, tgt, basis_order=1
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        forward, silenced = gate_states(forward, baseline, threshold, millimetres_per_pixel)
        reverse, _ = gate_states(reverse, baseline, threshold, millimetres_per_pixel)
        silenced_counts.append(len(silenced))
        errors = worst(
            pose_metrics_for_model(hold, forward, target)[0],
            pose_metrics_for_model(train, reverse, target)[0],
        )
        motion = [errors[leg] for leg in LEGS if leg in errors]
        if motion:
            worst_legs.append(max(motion))
        if "center" in errors:
            centres.append(errors["center"])
    print(
        f"{threshold:11.0f} mm{np.median(worst_legs):14.0f}{np.median(centres):11.0f}"
        f"   {np.mean(silenced_counts):.1f} of {len(STATE_LEGS)} on average"
    )
