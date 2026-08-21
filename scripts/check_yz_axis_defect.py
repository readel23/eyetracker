"""Does the same class of defect exist on the Y (vertical) or Z (depth)
axes, using the identical methodology that found and fixed the X-axis one?

For Y: shift-up/shift-down steps hold gaze fixed while translating
vertically. Geometry requires the normalized-frame PITCH to stay invariant
(same argument as yaw for X); check the actual response.

For Z: near/far steps hold gaze fixed while translating in depth. Depth
changes distance but not angle in the same way -- there is no equivalent
"beta" from a depth change alone at fixed x/y, so this checks the parallax
slope directly (px of screen drift per mm of depth change) rather than
assuming the same correction form applies.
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


print("=== Y axis (vertical shift) ===")
print(f"{'session':44s} {'d(gamma_pitch)/dy req':>22s} {'actual':>9s} {'RAW screen slope':>17s}")
y_reqs, y_acts, y_screen = [], [], []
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
        sel = np.isin(steps, ("center", "shift-up", "shift-down")) & present
        if sel.sum() < 20:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[sel]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[sel]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[sel]

    hy, req_pitch, act_pitch, screen_err = [], [], [], []
    for i in range(len(targets)):
        # normalized-frame pitch proxy using origin (validated for x; same
        # small-offset argument applies to y).
        beta_pitch_req = np.degrees(np.arctan2(-origins[i, 1], origins[i, 2]))
        act = directions[i] / max(np.linalg.norm(directions[i]), 1e-9)
        act_pitch_val = np.degrees(np.arcsin(np.clip(-act[1], -1, 1)))
        hy.append(head_t[i, 1])
        req_pitch.append(beta_pitch_req)
        act_pitch.append(act_pitch_val)
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if np.all(np.isfinite([p.raw_x, p.raw_y])):
            screen_err.append((head_t[i, 1], p.raw_y - targets[i, 1]))
    if len(hy) < 20 or (max(hy) - min(hy)) < 15:
        continue
    d_req = float(np.polyfit(hy, req_pitch, 1)[0])
    d_act = float(np.polyfit(hy, act_pitch, 1)[0])
    y_reqs.append(d_req)
    y_acts.append(d_act)
    slope = float("nan")
    if len(screen_err) >= 15:
        sy = [s[0] for s in screen_err]
        se = [s[1] for s in screen_err]
        if max(sy) - min(sy) >= 15:
            slope = float(np.polyfit(sy, se, 1)[0])
            y_screen.append(slope)
    print(f"{path.name:44s} {d_req:22.4f} {d_act:9.4f} {slope:17.3f}")

print(f"\nY axis: {len(y_reqs)} sessions")
print(f"required d(beta_pitch)/dy: median {np.median(y_reqs):+.4f} deg/mm")
print(f"actual   d(pitch)/dy     : median {np.median(y_acts):+.4f} deg/mm")
if y_screen:
    print(f"RAW screen-y slope: median {np.median(y_screen):+.3f} px/mm  "
          f"({sum(1 for s in y_screen if s<0)}/{len(y_screen)} negative)")

print("\n=== Z axis (depth: near/far) ===")
print(f"{'session':44s} {'RAW screen err vs depth':>24s}")
z_slopes = []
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

    hz, err_x, err_y = [], [], []
    for i in range(len(targets)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if np.all(np.isfinite([p.raw_x, p.raw_y])):
            hz.append(head_t[i, 2])
            err_x.append(p.raw_x - targets[i, 0])
            err_y.append(p.raw_y - targets[i, 1])
    if len(hz) < 15 or (max(hz) - min(hz)) < 15:
        continue
    slope_mag = float(np.hypot(np.polyfit(hz, err_x, 1)[0], np.polyfit(hz, err_y, 1)[0]))
    z_slopes.append(slope_mag)
    print(f"{path.name:44s} {slope_mag:24.3f}")

if z_slopes:
    print(f"\nZ axis: {len(z_slopes)} sessions, |screen error| slope vs depth: "
          f"median {np.median(z_slopes):.3f} px/mm")
