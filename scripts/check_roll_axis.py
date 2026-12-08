"""Is head roll a real error axis, and is it currently observable at all?

Roll is the one head-motion axis with no dedicated leg in the pose
protocol. `PoseConsistentRayCorrector` carries it in its state vector
anyway, and `HeadPoseCompensatedCalibrationModel` does not carry it at all,
so on the screen side it is neither corrected nor reported -- the safety
gates never see a roll number.

Whether that matters depends on two measurements this makes:

  * how much roll the user actually produces, in the manoeuvre legs and in
    ordinary use (the benchmark runs);
  * how much screen error moves with roll once yaw and pitch are held --
    which the manoeuvre legs cannot answer, because roll there is a
    by-product of turning the head and is ~0.9 correlated with yaw, but the
    benchmark runs can, since head-following rolls and yaws in a different
    mixture.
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
YAW, PITCH, ROLL = (FEATURE_NAMES.index(n) for n in ("head_yaw", "head_pitch", "head_roll"))
FAMILY = "ray-appearance-20"


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def partial_slope(design, values):
    """Least-squares slope of the last design column, others partialled out."""
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return float(coefficients[-1])


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
roll_slopes_x, roll_slopes_y, yaw_slopes_x = [], [], []
print(f"{'run':<44s}{'roll 5-95':>11s}{'yaw 5-95':>10s}{'d err/d roll px/deg':>22s}")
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
                "pose_targets",
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    if not matches:
        continue

    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    steps = data["pose_steps"]
    frames = [
        SimpleNamespace(step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i]))
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS
    ]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    try:
        model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, frames, np.asarray([target.x, target.y], np.float64), basis_order=1
        )
    except (ValueError, np.linalg.LinAlgError):
        model = base

    pose_roll = data["pose_features"][:, ROLL]
    pose_yaw = data["pose_features"][:, YAW]
    print(
        f"{path.name:<44s}"
        f"{np.percentile(pose_roll, 95) - np.percentile(pose_roll, 5):11.1f}"
        f"{np.percentile(pose_yaw, 95) - np.percentile(pose_yaw, 5):10.1f}"
        f"{'  (pose legs, roll/yaw corr ' + f'{np.corrcoef(pose_roll, pose_yaw)[0, 1]:+.2f})':>22s}"
    )

    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as a:
            if "features" not in a.files:
                continue
            meta = json.loads(str(a["metadata_json"]))
            features = np.asarray(a["features"], np.float64)
            targets = np.asarray(a["targets"], np.float64)
        predictions = np.asarray([model.predict(f) for f in features], np.float64)
        error = predictions - targets
        roll = features[:, ROLL] - np.median(features[:, ROLL])
        yaw = features[:, YAW] - np.median(features[:, YAW])
        pitch = features[:, PITCH] - np.median(features[:, PITCH])
        if np.ptp(roll) < 2.0:
            continue
        design = np.column_stack([np.ones_like(roll), yaw, pitch, targets[:, 0], targets[:, 1], roll])
        slope_x = partial_slope(design, error[:, 0])
        slope_y = partial_slope(design, error[:, 1])
        roll_slopes_x.append(slope_x)
        roll_slopes_y.append(slope_y)
        yaw_design = np.column_stack(
            [np.ones_like(roll), roll, pitch, targets[:, 0], targets[:, 1], yaw]
        )
        yaw_slopes_x.append(partial_slope(yaw_design, error[:, 0]))
        print(
            f"  {meta.get('target_variant', '?'):<41s}"
            f"{np.percentile(roll, 95) - np.percentile(roll, 5):11.1f}"
            f"{np.percentile(yaw, 95) - np.percentile(yaw, 5):10.1f}"
            f"        x {slope_x:+6.1f}  y {slope_y:+6.1f}"
        )

print("\npartial slopes with yaw, pitch and target position held (px per degree)")
print(f"  d error_x / d roll : median {np.median(roll_slopes_x):+6.1f}  n={len(roll_slopes_x)}")
print(f"  d error_y / d roll : median {np.median(roll_slopes_y):+6.1f}")
print(f"  d error_x / d yaw  : median {np.median(yaw_slopes_x):+6.1f}   (for scale)")
