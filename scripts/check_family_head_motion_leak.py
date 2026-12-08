"""Does the screen mapper family itself add head-pose leakage?

`ray-appearance-*` compresses the 512-value ResNet representation and adds
it to the physical raw-ray cue. That representation encodes head pose as
well as gaze, so the mapper has the means to re-learn a pose-dependent
mapping -- which would partly undo any upstream ray stabilization and add
error whenever the head is not where it was during the 25-point pass.

Selection today weights only static holdout accuracy (plus a shrinkage
prior toward `ray-appearance-20`). This measures each family on both axes
at once: the static holdout it is selected on, and the head-motion metrics
from the pose stage that selection never looks at.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def spatial(model, features, targets):
    errors = []
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            errors.append(float(np.hypot(*(prediction - target))))
    return float(np.median(errors)) if errors else float("nan")


def head_motion(model, train_frames, hold_frames, target):
    train_error, _ = pose_metrics_for_model(train_frames, model, target)
    hold_error, _ = pose_metrics_for_model(hold_frames, model, target)
    return max([*train_error.values(), *hold_error.values()])


families = list(stabilized_screen_factories())
static_rows = {name: [] for name in families}
motion_rows = {name: [] for name in families}
corrected_rows = {name: [] for name in families}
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
                "validation_features",
                "validation_targets",
                "pose_features",
                "pose_steps",
                "pose_passes",
                "pose_targets",
            )
        }
    steps, passes = data["pose_steps"], data["pose_passes"]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    frames = {
        want: [
            SimpleNamespace(
                step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
            )
            for i in range(len(steps))
            if passes[i] == want
        ]
        for want in ("training", "selection")
    }
    if len(frames["training"]) < 25 or len(frames["selection"]) < 25:
        continue
    print(f"\n{path.name}")
    for name, factory in stabilized_screen_factories().items():
        model = factory()
        try:
            model.fit(data["training_features"], data["training_targets"], data["training_weights"])
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        static = spatial(model, data["validation_features"], data["validation_targets"])
        motion = head_motion(model, frames["training"], frames["selection"], target)
        try:
            corrected_model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                model,
                frames["selection"],
                np.asarray([target.x, target.y], np.float64),
                basis_order=1,
            )
            corrected = head_motion(
                corrected_model, frames["training"], frames["selection"], target
            )
        except (ValueError, np.linalg.LinAlgError):
            corrected = float("nan")
        static_rows[name].append(static)
        motion_rows[name].append(motion)
        corrected_rows[name].append(corrected)
        print(
            f"  {name:<22s} static {static:5.1f} px"
            f"   head-motion {motion:5.0f} px   after pose fix {corrected:5.0f} px"
        )

print("\nmedians over sessions")
print(f"  {'family':<22s}{'static':>9s}{'head-motion':>13s}{'after pose fix':>16s}")
for name in families:
    if not static_rows[name]:
        continue
    print(
        f"  {name:<22s}{np.median(static_rows[name]):9.1f}"
        f"{np.median(motion_rows[name]):13.0f}{np.nanmedian(corrected_rows[name]):16.0f}"
    )
