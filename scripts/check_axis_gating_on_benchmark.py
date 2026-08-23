"""Does silencing the quiet axes help where it actually counts?

The per-axis audit keeps showing the correction *adding* error on axes that
had little to correct. On the 10:05 session, held out: `shift-down` went
26 px uncorrected to 87 px corrected, `shift-up` 13 to 36, `up` 67 to 84.
Those coefficients are fitting noise and then applying it, while the axes
that matter (`down`, `tilt-left`) stay large.

An earlier attempt scored this against the worst held-out leg and found no
effect (`check_per_axis_gating.py`) -- of course: the worst leg is always
an axis with a real leak, which is never silenced. The question is what it
does to the benchmark the user reads, so this scores it there, on both the
still-head and the head-following run.

Usage: check_axis_gating_on_benchmark.py [threshold_mm ...]
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.screen.geometry import MonitorGeometry

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
# Each modelled state and the leg pair that measures it, in state order.
STATE_LEGS = (
    ("head_yaw", ("left", "right")),
    ("head_pitch", ("up", "down")),
    ("face_center_x_normalized", ("shift-left", "shift-right")),
    ("face_center_y_normalized", ("shift-up", "shift-down")),
    ("head_z", ("near", "far")),
    ("head_roll", ("tilt-left", "tilt-right")),
)
THRESHOLDS = [float(value) for value in sys.argv[1:]] or [0.0, 8.0, 12.0, 16.0, 24.0]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def monitor_from(meta):
    g = meta["geometry"]
    return MonitorGeometry(
        pixel_width=g["pixel_width"],
        pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"],
        physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], np.float64),
    )


def gate_states(model, baseline_errors, threshold_mm, millimetres_per_pixel):
    gated = model.scaled(1.0)
    coefficients = gated.coefficients.copy()
    silenced = []
    for index, (name, legs) in enumerate(STATE_LEGS[: model.neutral_pose.size]):
        measured = [baseline_errors[leg] for leg in legs if leg in baseline_errors]
        if measured and max(measured) * millimetres_per_pixel < threshold_mm:
            coefficients[1 + 2 * index : 3 + 2 * index, :] = 0.0
            silenced.append(name)
    gated.coefficients = coefficients
    return gated, silenced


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
rows = {threshold: {"standard": [], "confirmation": [], "silenced": []} for threshold in THRESHOLDS}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823":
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
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    if len(matches) < 2:
        continue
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

    monitor = monitor_from(meta)
    millimetres_per_pixel = (monitor.mm_per_pixel_x + monitor.mm_per_pixel_y) / 2.0
    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    steps, passes = data["pose_steps"], data["pose_passes"]
    frames = [
        SimpleNamespace(
            step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
        )
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS
    ]
    base = stabilized_screen_factories()[family]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    baseline, _ = pose_metrics_for_model(frames, base, target)
    full = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([target.x, target.y], np.float64), basis_order=1
    )
    print(f"\n{path.name}   family {family}")
    for threshold in THRESHOLDS:
        model, silenced = gate_states(full, baseline, threshold, millimetres_per_pixel)
        scores = {variant: per_target(model, f, t) for variant, f, t in runs}
        rows[threshold]["standard"].append(scores.get("standard", math.nan))
        rows[threshold]["confirmation"].append(scores.get("confirmation", math.nan))
        rows[threshold]["silenced"].append(len(silenced))
        print(
            f"  bar {threshold:5.0f} mm   still {scores.get('standard', math.nan):6.1f} px"
            f"   moving {scores.get('confirmation', math.nan):6.1f} px"
            f"   silenced {', '.join(name.split('_')[-1] for name in silenced) or '-'}"
        )

print(f"\nmedians over {len(rows[THRESHOLDS[0]]['standard'])} sessions")
print(f"{'per-axis bar':>14s}{'still px':>11s}{'moving px':>12s}{'ratio':>8s}{'silenced':>11s}")
for threshold in THRESHOLDS:
    still = np.nanmedian(rows[threshold]["standard"])
    moving = np.nanmedian(rows[threshold]["confirmation"])
    print(
        f"{threshold:11.0f} mm{still:11.1f}{moving:12.1f}{moving / still:8.2f}"
        f"{np.mean(rows[threshold]['silenced']):11.1f}"
    )
