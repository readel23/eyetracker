"""Is the head-motion leak itself stable within one session?

The correction removes almost the whole leak in sample and about half of it
on the opposite pass. Two very different things could produce that: the fit
is overfitting a stable target, or the target itself moves between the two
passes. Ridge strength and a physically paired basis both failed to close
the gap, which points at the second.

Each manoeuvre leg is measured twice in a session -- once in the training
pass, once in the selection pass, minutes apart. This prints the
uncorrected leg error from each pass side by side. If the two disagree by
about as much as the correction's held-out residual, the residual is not
the correction failing to generalize; it is the leg not repeating, and no
correction fitted from one pass can do better on the other.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS, pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = "ray-appearance-20"
LEGS = tuple(key for key in POSE_DIRECTION_KEYS if key != "center")


def frames_for(features, steps, passes, want):
    return [
        SimpleNamespace(step_key=str(steps[i]), sample=SimpleNamespace(features=features[i]))
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS and passes[i] == want
    ]


disagreement, residual = {leg: [] for leg in LEGS}, {leg: [] for leg in LEGS}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            continue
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
    tgt = np.asarray([target.x, target.y], np.float64)

    train_points = {}
    hold_points = {}
    for frames, store in ((train, train_points), (hold, hold_points)):
        grouped = {}
        for frame in frames:
            prediction = np.asarray(base.predict(frame.sample.features), dtype=np.float64)
            if np.all(np.isfinite(prediction)):
                grouped.setdefault(frame.step_key, []).append(prediction)
        for key, points in grouped.items():
            if len(points) >= 2:
                store[key] = np.median(np.asarray(points), axis=0)

    forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, train, tgt, basis_order=1)
    reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, hold, tgt, basis_order=1)
    forward_errors, _ = pose_metrics_for_model(hold, forward, target)
    reverse_errors, _ = pose_metrics_for_model(train, reverse, target)
    for leg in LEGS:
        if leg in train_points and leg in hold_points:
            disagreement[leg].append(float(np.hypot(*(train_points[leg] - hold_points[leg]))))
        values = [v for v in (forward_errors.get(leg), reverse_errors.get(leg)) if v is not None]
        if values:
            residual[leg].append(max(values))

print("medians over sessions, px\n")
print(f"{'leg':<14s}{'pass-to-pass disagreement':>27s}{'held-out residual':>20s}")
for leg in LEGS:
    if not disagreement[leg] or not residual[leg]:
        continue
    print(f"{leg:<14s}{np.median(disagreement[leg]):27.0f}{np.median(residual[leg]):20.0f}")
print(
    "\nleft column: how far apart the same leg lands in the two passes with no"
    "\ncorrection at all. right column: what the correction still leaves on the"
    "\npass it was not fitted on."
)
