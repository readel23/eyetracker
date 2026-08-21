"""Is the RAW neural-output yaw-dependence slope (+15.94 px/deg pooled,
check_pose_leak_stage.py) STABLE across sessions -- like the lens-distortion
pattern (24/25 same sign) -- or does it vary per-user/session like
face-width_scale did (needed per-session fitting)?

This determines whether a population-level pooled prior for the pose
correction's slope is scientifically sound (stable pattern -> safe to
pool, more statistical power than the sparse 5-point guided protocol can
give alone) or would repeat the Stage 2 mistake (unstable, user-specific
quantity forced into a shared model).

Uses the SAME pose-benchmark protocol data as check_pose_leak_stage.py
(fixed centre target, deliberately varied head pose) so this is not
confounded by natural target-position/head-pose correlation during
ordinary calibration -- per-session slope only, no pooling across users'
astigmatism in this measurement itself.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\readel\PROGRAMMING\claude\eyetracker")

import cv2
import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def monitor_from(metadata):
    g = metadata.get("geometry")
    if g is None:
        return None
    return MonitorGeometry(
        pixel_width=g["pixel_width"], pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"], physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], dtype=np.float64),
    )


def raw_screen_err_x(origin, direction, target, monitor):
    ray = GazeRay(origin=origin, direction=direction)
    p = intersect_gaze_ray_with_monitor(ray, monitor)
    if not np.all(np.isfinite([p.raw_x, p.raw_y])):
        return None
    return p.raw_x - target[0]


slopes = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260813":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_raw_gaze_directions", "pose_targets",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
            "pose_raw_gaze_origins",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        if monitor is None:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)
        rot = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        r_o = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)
        r_d = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)

    yaws, errs = [], []
    for i in range(len(targets)):
        if not present[i]:
            continue
        R, _ = cv2.Rodrigues(rot[i])
        yaw = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
        if abs(yaw) > 45:
            continue
        err = raw_screen_err_x(r_o[i], r_d[i], targets[i], monitor)
        if err is not None:
            yaws.append(yaw)
            errs.append(err)

    if len(yaws) < 30 or (max(yaws) - min(yaws)) < 10:
        continue
    slope, intercept = np.polyfit(yaws, errs, 1)
    corr = np.corrcoef(yaws, errs)[0, 1]
    slopes.append((path.name, slope, corr, len(yaws), max(yaws) - min(yaws)))
    print(f"{path.name}: n={len(yaws):4d}  yaw range={max(yaws)-min(yaws):5.1f}deg  "
          f"slope={slope:+7.2f} px/deg  corr={corr:+.3f}")

vals = [s[1] for s in slopes]
print(f"\n{len(slopes)} sessions.")
print(f"slope: median={np.median(vals):+.2f}  mean={np.mean(vals):+.2f}  "
      f"std={np.std(vals):.2f}  range=[{min(vals):+.2f},{max(vals):+.2f}]")
print(f"sign consistency: {sum(1 for v in vals if v > 0)} positive, {sum(1 for v in vals if v < 0)} negative")
print(f"relative spread (std/|median|): {100*np.std(vals)/abs(np.median(vals)):.1f}%")
