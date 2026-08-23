"""Does the pose stage measure the same slopes the benchmark needs?

Held-out-target testing has now ruled out every richer correction form:
adding target position, its products with head pose, or the eye-in-head
angle all score *worse* on targets the fit never saw than plain head pose
does. So the correct form is pose-only -- and yet a pose-only correction
fitted on the benchmark's own frames still beats the shipped one there by
10-33%, which means the shipped coefficients are not the ones the benchmark
wants.

Prints both, in pixels per degree: what the shipped correction applies per
unit of each head state, and what a fit on the benchmark's own residual
says it should have applied. A state where the two disagree in magnitude is
one the centre-held pose stage is mis-measuring; a state where they agree is
one where the remaining error is not pose-driven at all.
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
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll", "head_z")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def slopes(design_states, values):
    design = np.column_stack([np.ones(len(design_states)), design_states])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coefficients[1:]


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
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
                "pose_targets",
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    confirmation = None
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            run_meta = json.loads(str(archive["metadata_json"]))
            if run_meta.get("target_variant") != "confirmation":
                continue
            confirmation = (
                np.asarray(archive["features"], np.float64),
                np.asarray(archive["targets"], np.float64),
            )
    if confirmation is None:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    steps = data["pose_steps"]
    frames = [
        SimpleNamespace(
            step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
        )
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS
    ]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    order = 3 if "tilt-left" in {frame.step_key for frame in frames} else 1
    model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, frames, np.asarray([target.x, target.y], np.float64), basis_order=order
    )

    features, targets = confirmation
    applied = np.asarray(
        [model.predict(f) - base.predict(f) for f in features], dtype=np.float64
    )
    residual = np.asarray([model.predict(f) for f in features], np.float64) - targets
    states = features[:, INDICES] - np.median(features[:, INDICES], axis=0)
    applied_slopes = slopes(states, applied)
    wanted_slopes = slopes(states, -residual)

    print(f"\n{path.name}   family {family}, basis order {order}")
    print(f"  {'state':<12s}{'range':>8s}{'applied dx/dy':>22s}{'still wanted dx/dy':>24s}")
    for index, name in enumerate(STATES):
        spread = float(np.percentile(states[:, index], 95) - np.percentile(states[:, index], 5))
        print(
            f"  {name:<12s}{spread:8.1f}"
            f"{applied_slopes[index, 0]:11.2f}{applied_slopes[index, 1]:11.2f}"
            f"{wanted_slopes[index, 0]:12.2f}{wanted_slopes[index, 1]:12.2f}"
        )
print(
    "\n'applied' is what the shipped correction actually adds per unit."
    "\n'still wanted' is the slope a fit on the benchmark residual asks for on top."
)
