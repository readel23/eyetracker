"""Is the correction's deadzone switching it off exactly where use happens?

Comparing what the shipped correction applies per degree against what a fit
on the benchmark residual still asks for, one term is consistently
under-applied across all three sessions: head pitch into horizontal error,
wanted at -13.4/-13.8/-8.9 px/deg while the correction supplies -1.0/-3.0/
+0.2.

The deadzone is the suspect. It subtracts a fixed 2.0-2.5 degrees from every
state before the basis sees it, sized against a pose stage that deliberately
swings +-13 degrees. Ordinary use does not: the head-following runs cover
only 4.5 to 8.8 degrees of pitch, so most of their frames sit inside the
deadzone and receive no pitch correction at all, while yaw at 16-24 degrees
is barely touched by it.

Sweeps a multiplier on the deadzone and scores each setting on both
benchmark runs of every session that has a roll leg.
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

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")
FACTORS = [float(value) for value in sys.argv[1:]] or [1.0, 0.5, 0.25, 0.0]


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


rows = {factor: {"standard": [], "confirmation": [], "held_out": []} for factor in FACTORS}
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
    print(f"\n{path.name}   family {family}, basis order {order}")
    for factor in FACTORS:
        models = {}
        for name, fitted_on in (("full", every), ("forward", train), ("reverse", hold)):
            model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                base, fitted_on, tgt, basis_order=order
            )
            model.pose_deadzone = model.pose_deadzone * factor
            models[name] = model
        forward_errors, _ = pose_metrics_for_model(hold, models["forward"], target)
        reverse_errors, _ = pose_metrics_for_model(train, models["reverse"], target)
        held_out = max(
            max(value for key, value in errors.items() if key in LEGS)
            for errors in (forward_errors, reverse_errors)
        )
        scores = {variant: per_target(models["full"], f, t) for variant, f, t in runs}
        rows[factor]["standard"].append(scores.get("standard", math.nan))
        rows[factor]["confirmation"].append(scores.get("confirmation", math.nan))
        rows[factor]["held_out"].append(held_out)
        print(
            f"  deadzone x{factor:<5.2f} held-out worst {held_out:5.0f} px"
            f"   still {scores.get('standard', math.nan):6.1f} px"
            f"   moving {scores.get('confirmation', math.nan):6.1f} px"
        )

print(f"\nmedians over {len(rows[FACTORS[0]]['standard'])} sessions")
print(f"{'deadzone':>10s}{'held-out':>11s}{'still':>9s}{'moving':>9s}{'ratio':>8s}")
for factor in FACTORS:
    still = np.nanmedian(rows[factor]["standard"])
    moving = np.nanmedian(rows[factor]["confirmation"])
    print(
        f"{factor:10.2f}{np.median(rows[factor]['held_out']):11.0f}"
        f"{still:9.1f}{moving:9.1f}{moving / still:8.2f}"
    )
