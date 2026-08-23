"""Per-axis audit of the head-motion correction.

Answers two things the live report cannot:

  * which head-motion axes are measured, modelled and validated, and which
    are present in the capture only by accident;
  * per axis, how much of the leak the correction removes *in sample*
    against how much survives to the opposite pass, since the live report
    only shows the worst-cased held-out number and that hides which axis is
    failing to generalize.

Also prints the correlation between the correction's own state variables
across the motion frames, because the manoeuvre legs are not orthogonal:
turning the head rolls and translates it too, so an axis can look corrected
while its coefficient is really riding on a neighbouring one.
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
STATE_NAMES = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "face_center_x_normalized",
    "face_center_y_normalized",
    "head_z",
)
STATE_INDICES = [FEATURE_NAMES.index(name) for name in STATE_NAMES]
ROTATION_LEGS = ("left", "right", "up", "down", "tilt-left", "tilt-right")
LEGS = [key for key in POSE_DIRECTION_KEYS if key != "center"]
FAMILY = "ray-appearance-20"


def load(path):
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            return None
        return json.loads(str(a["metadata_json"])), {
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


def frames(features, steps, passes, want_pass=None):
    return [
        SimpleNamespace(step_key=str(steps[i]), sample=SimpleNamespace(features=features[i]))
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS and (want_pass is None or passes[i] == want_pass)
    ]


def worst(first, second):
    return {
        key: max(v for v in (first.get(key), second.get(key)) if v is not None)
        for key in set(first) | set(second)
    }


for path in sorted(RUNS.glob("calibration-*.npz")):
    if len(sys.argv) > 1 and sys.argv[1] not in path.name:
        continue
    if len(sys.argv) == 1 and path.name < "calibration-20260823":
        continue
    loaded = load(path)
    if loaded is None:
        continue
    _, data = loaded
    steps, passes = data["pose_steps"], data["pose_passes"]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    every = frames(data["pose_features"], steps, passes)
    train = frames(data["pose_features"], steps, passes, "training")
    hold = frames(data["pose_features"], steps, passes, "selection")
    if len(train) < 20 or len(hold) < 20:
        continue

    tgt = np.asarray([target.x, target.y], np.float64)
    corrected = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, every, tgt, basis_order=1)
    forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, train, tgt, basis_order=1)
    reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, hold, tgt, basis_order=1)

    modelled = ["head_yaw", "head_pitch"]
    if corrected.neutral_pose.size >= 4:
        modelled += ["face_center_x_normalized", "face_center_y_normalized"]
    if corrected.neutral_pose.size >= 5:
        modelled += ["head_z"]
    if corrected.neutral_pose.size >= 6:
        modelled += ["head_roll"]
    missing = [name for name in STATE_NAMES if name not in modelled]

    before, _ = pose_metrics_for_model(every, base, target)
    in_sample, _ = pose_metrics_for_model(every, corrected, target)
    held_out = worst(
        pose_metrics_for_model(hold, forward, target)[0],
        pose_metrics_for_model(train, reverse, target)[0],
    )

    states = np.asarray([f.sample.features[STATE_INDICES] for f in every], np.float64)
    centre = np.asarray([f.step_key == "center" for f in every])
    neutral = np.median(states[centre], axis=0)

    print(f"\n{path.name}")
    print(f"  modelled states: {', '.join(modelled)}")
    print(f"  never modelled:  {', '.join(missing) or 'none'}")
    print(
        f"  {'leg':<13s}{'n':>4s}{'excursion':>26s}"
        f"{'before':>9s}{'in-sample':>11s}{'held-out':>10s}"
    )
    for leg in (*LEGS, "center"):
        mask = np.asarray([f.step_key == leg for f in every])
        if mask.sum() < 3:
            continue
        delta = np.median(states[mask], axis=0) - neutral
        if leg in ROTATION_LEGS:
            summary = f"yaw{delta[0]:+6.1f} pitch{delta[1]:+6.1f} roll{delta[2]:+6.1f}"
        elif leg == "center":
            summary = ""
        else:
            summary = f"faceX{delta[3]:+7.3f} faceY{delta[4]:+7.3f} z{delta[5]:+5.0f}"
        print(
            f"  {leg:<13s}{mask.sum():4d}{summary:>26s}"
            f"{before.get(leg, float('nan')):9.0f}"
            f"{in_sample.get(leg, float('nan')):11.0f}{held_out.get(leg, float('nan')):10.0f}"
        )

    print("\n  correlation between head-motion states across all motion frames")
    correlation = np.corrcoef((states - neutral).T)
    print("            " + "".join(f"{name[:9]:>10s}" for name in STATE_NAMES))
    for row, name in enumerate(STATE_NAMES):
        print(f"  {name[:10]:<10s}" + "".join(f"{correlation[row, col]:10.2f}" for col in range(6)))
