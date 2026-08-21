"""Is the Z-axis (depth) error slope actually the already-known Y-axis
translation defect, riding through the strong distance<->head_y coupling
found during near/far motion (r=0.55-0.99, check_depth_defect_mechanism.py
follow-up), or is there a genuine, separate distance-specific component?

Same discipline as the X-axis-vs-yaw confound check: multiple regression
of RAW error_y on BOTH distance and head_y simultaneously. If the distance
coefficient collapses toward zero once head_y is controlled for, "the
depth defect" is really the Y-axis defect in disguise. If it survives
independently, it is a genuine second effect.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


print(f"{'session':44s} {'b_dist alone':>13s} {'b_dist|head_y':>14s} {'b_head_y':>9s}")
simple, joint = [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_translation_vectors_mm",
            "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        if metadata.get("geometry") is None:
            continue
        monitor = monitor_from(metadata)
        steps = np.asarray([str(s) for s in a["pose_steps"]])
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        sel = np.isin(steps, ("center", "near", "far")) & present
        if sel.sum() < 15:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[sel]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[sel]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[sel]

    dist, head_y, err_y = [], [], []
    for i in range(len(targets)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if not np.all(np.isfinite([p.raw_x, p.raw_y])):
            continue
        dist.append(float(np.linalg.norm(origins[i])))
        head_y.append(head_t[i, 1])
        err_y.append(p.raw_y - targets[i, 1])
    if len(dist) < 15 or (max(dist) - min(dist)) < 15:
        continue

    dist_arr, head_y_arr, err_arr = np.asarray(dist), np.asarray(head_y), np.asarray(err_y)
    b_simple = float(np.polyfit(dist_arr, err_arr, 1)[0])

    design = np.column_stack([dist_arr, head_y_arr, np.ones(len(dist_arr))])
    coeffs, *_ = np.linalg.lstsq(design, err_arr, rcond=None)
    b_dist, b_head_y = float(coeffs[0]), float(coeffs[1])

    simple.append(b_simple)
    joint.append(b_dist)
    print(f"{path.name:44s} {b_simple:13.3f} {b_dist:14.3f} {b_head_y:9.3f}")

simple, joint = np.asarray(simple), np.asarray(joint)
print(f"\n{len(simple)} sessions")
print(f"distance coefficient, head_y NOT controlled: median {np.median(simple):+.3f} px/mm  ({sum(simple>0)}/{len(simple)} positive)")
print(f"distance coefficient, head_y controlled    : median {np.median(joint):+.3f} px/mm  ({sum(joint>0)}/{len(joint)} positive)")
print(f"relative change: {100*(1-abs(np.median(joint))/abs(np.median(simple))):.0f}%")
