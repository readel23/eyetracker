"""HeadPoseCompensatedCalibrationModel.predict() clips the standardized pose
state to [pose_lower, pose_upper] (pose_model.py:269-277), which were set
from the 2nd/98th percentile of the GUIDED pose-benchmark motion (+/-0.20
margin) at fit time. If real usage (or even the pose-benchmark's own
extreme-yaw steps) pushes standardized yaw beyond that range, the
correction SATURATES exactly where the leak is largest -- a saturation
bug, not an underfitting problem, and a very different (and easier) fix.

For each session: extract the model's own pose_lower/pose_upper bounds for
the yaw column, then check what fraction of real pose-benchmark frames
(the same ones used in check_pose_leak_stage.py) have a standardized yaw
that falls OUTSIDE those bounds -- i.e. gets clipped -- broken out by the
|yaw|>10deg bucket where the residual was largest.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\readel\PROGRAMMING\claude\eyetracker")

import cv2
import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel

_HEAD_YAW = FEATURE_NAMES.index("head_yaw")

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def find_pose_model(model):
    current = model
    for _ in range(8):
        if isinstance(current, HeadPoseCompensatedCalibrationModel):
            return current
        current = getattr(current, "base_model", None)
        if current is None:
            return None
    return None


n_sessions = 0
n_no_pose_stage = 0
rows = []  # (session, standardized_yaw, clipped_bool, real_yaw_deg)

for path in sorted(RUNS.glob("calibration-*.npz")):
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_targets", "pose_features",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        model_dict = metadata.get("model")
        if model_dict is None:
            continue
        try:
            model = calibration_model_from_dict(model_dict)
        except Exception:
            continue
        pose_stage = find_pose_model(model)
        if pose_stage is None:
            n_no_pose_stage += 1
            continue

        targets = np.asarray(a["pose_targets"], dtype=np.float64)
        features = np.asarray(a["pose_features"], dtype=np.float64)
        rot = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)

    n_sessions += 1
    yaw_lower = float(pose_stage.pose_lower[0])
    yaw_upper = float(pose_stage.pose_upper[0])
    yaw_neutral = float(pose_stage.neutral_pose[0])
    yaw_scale = float(pose_stage.pose_scale[0])
    yaw_deadzone = float(pose_stage.pose_deadzone[0])

    session_clipped_extreme = 0
    session_total_extreme = 0
    for i in range(len(targets)):
        if not present[i]:
            continue
        R, _ = cv2.Rodrigues(rot[i])
        yaw_deg = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
        if abs(yaw_deg) > 45:
            continue
        raw_state = (features[i, _HEAD_YAW] - yaw_neutral) / yaw_scale
        standardized = np.sign(raw_state) * max(abs(raw_state) - yaw_deadzone, 0.0)
        clipped = standardized < yaw_lower or standardized > yaw_upper
        rows.append((path.name, standardized, clipped, yaw_deg))
        if abs(yaw_deg) > 10:
            session_total_extreme += 1
            if clipped:
                session_clipped_extreme += 1

    if session_total_extreme > 0:
        print(
            f"{path.name}: yaw bounds=[{yaw_lower:+.2f},{yaw_upper:+.2f}] (standardized)  "
            f"|yaw|>10deg frames clipped: {session_clipped_extreme}/{session_total_extreme} "
            f"({100*session_clipped_extreme/session_total_extreme:.0f}%)"
        )

print(f"\nsessions with a pose-compensation stage: {n_sessions}  (no pose stage: {n_no_pose_stage})")

rows_arr = rows
by_bucket = {"|yaw|<=10": [0, 0], "|yaw|>10": [0, 0]}
for _, standardized, clipped, yaw_deg in rows_arr:
    bucket = "|yaw|>10" if abs(yaw_deg) > 10 else "|yaw|<=10"
    by_bucket[bucket][0] += 1
    by_bucket[bucket][1] += int(clipped)

print("\noverall clip rate by true yaw bucket:")
for bucket, (total, clipped) in by_bucket.items():
    if total:
        print(f"  {bucket}: {clipped}/{total} clipped ({100*clipped/total:.1f}%)")
