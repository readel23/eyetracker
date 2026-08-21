"""Is the systematic lateral-parallax drift (14/14 sessions negative,
median -1.19 px/mm) an independent 3D-geometry error, or is it the
already-established yaw leakage in disguise?

People rarely translate their head purely: shifting left/right is usually
accompanied by some head rotation. Since the RAW neural output has a very
large, well-established yaw dependence (~16-19 px/deg, 21/21 sessions),
even a small yaw component coupled to the shift would masquerade as a
translation error.

Decisive test: multiple regression of RAW error_x on BOTH head X position
and head yaw. If the head-X coefficient collapses toward zero once yaw is
controlled for, the "translation parallax error" is really yaw leakage,
and no geometry change would fix it. If head-X keeps a large independent
coefficient, it is a genuine, separate geometry defect.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def monitor_from(metadata):
    g = metadata.get("geometry")
    return MonitorGeometry(
        pixel_width=g["pixel_width"], pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"], physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], dtype=np.float64),
    )


print(f"{'session':44s} {'corr(x,yaw)':>12s} {'b_x alone':>10s} {'b_x|yaw':>9s} {'b_yaw':>8s}")
simple, joint = [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_translation_vectors_mm",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        if metadata.get("geometry") is None:
            continue
        monitor = monitor_from(metadata)
        steps = np.asarray([str(s) for s in a["pose_steps"]])
        mask = np.isin(steps, ("center", "shift-left", "shift-right"))
        if mask.sum() < 25:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[mask]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[mask]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[mask]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[mask]
        rot = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)[mask]
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)[mask]

    hx, yaw, err = [], [], []
    for i in range(len(targets)):
        if not present[i]:
            continue
        p = intersect_gaze_ray_with_monitor(
            GazeRay(origin=origins[i], direction=directions[i]), monitor
        )
        if not np.all(np.isfinite([p.raw_x, p.raw_y])):
            continue
        R, _ = cv2.Rodrigues(rot[i])
        hx.append(head_t[i, 0])
        yaw.append(float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))))
        err.append(p.raw_x - targets[i, 0])
    if len(hx) < 25 or (max(hx) - min(hx)) < 20:
        continue
    hx = np.asarray(hx)
    yaw = np.asarray(yaw)
    err = np.asarray(err)

    b_simple = float(np.polyfit(hx, err, 1)[0])
    design = np.column_stack([hx, yaw, np.ones(len(hx))])
    coeffs, *_ = np.linalg.lstsq(design, err, rcond=None)
    b_x, b_yaw = float(coeffs[0]), float(coeffs[1])
    correlation = float(np.corrcoef(hx, yaw)[0, 1])
    simple.append(b_simple)
    joint.append(b_x)
    print(f"{path.name:44s} {correlation:+12.3f} {b_simple:+10.2f} {b_x:+9.2f} {b_yaw:+8.2f}")

simple = np.asarray(simple)
joint = np.asarray(joint)
print()
print(f"{len(simple)} sessions")
print(f"head-X coefficient, yaw NOT controlled : median {np.median(simple):+.2f} px/mm  ({sum(simple<0)}/{len(simple)} negative)")
print(f"head-X coefficient, yaw controlled     : median {np.median(joint):+.2f} px/mm  ({sum(joint<0)}/{len(joint)} negative)")
print(f"median |reduction| once yaw is included: {100*(1-abs(np.median(joint))/abs(np.median(simple))):.0f}%")
