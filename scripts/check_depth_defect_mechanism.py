"""Isolate the Z-axis (depth) defect properly: per-session slope
regression, matching the discipline that found and fixed the X-axis
defect, instead of the earlier pooled-across-sessions comparison (which
was too confounded by each session's own baseline bias to be conclusive).

Honest limitation up front: every recorded session's working distance is
650-850mm, always above GazeConfig.normalized_distance_mm=600mm. So in
this data, depth and |depth-600| are perfectly collinear (one is an affine
transform of the other) -- this cannot distinguish "error tied specifically
to the 600mm normalization reference" from "some other monotonic
distance-dependent artifact". Treated here as an empirical, physically
unexplained-but-measurable bias, not a proven mechanism.

For each session: regress RAW screen error_x and error_y separately
against eye distance (norm of the ray origin) across the center/near/far
pose-benchmark steps, and check whether the slope is consistent in sign
and magnitude across sessions -- the same bar the X-axis finding had to
clear before being treated as real.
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


print(f"{'session':44s} {'n':>4s} {'dist_range':>11s} {'slope_x':>9s} {'slope_y':>9s} {'slope_r':>9s}")
slopes_x, slopes_y, slopes_r = [], [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_evidence_present",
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

    dist, err_x, err_y = [], [], []
    for i in range(len(targets)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if not np.all(np.isfinite([p.raw_x, p.raw_y])):
            continue
        dist.append(float(np.linalg.norm(origins[i])))
        err_x.append(p.raw_x - targets[i, 0])
        err_y.append(p.raw_y - targets[i, 1])
    if len(dist) < 15 or (max(dist) - min(dist)) < 15:
        continue

    sx = float(np.polyfit(dist, err_x, 1)[0])
    sy = float(np.polyfit(dist, err_y, 1)[0])
    sr = float(np.hypot(sx, sy))
    slopes_x.append(sx)
    slopes_y.append(sy)
    slopes_r.append(sr)
    print(f"{path.name:44s} {len(dist):4d} [{min(dist):5.0f},{max(dist):5.0f}] {sx:+9.3f} {sy:+9.3f} {sr:9.3f}")

slopes_x, slopes_y, slopes_r = np.asarray(slopes_x), np.asarray(slopes_y), np.asarray(slopes_r)
print(f"\n{len(slopes_x)} sessions")
print(
    f"error_x vs distance: median {np.median(slopes_x):+.3f} px/mm  "
    f"({sum(slopes_x > 0)} positive / {sum(slopes_x < 0)} negative)"
)
print(
    f"error_y vs distance: median {np.median(slopes_y):+.3f} px/mm  "
    f"({sum(slopes_y > 0)} positive / {sum(slopes_y < 0)} negative)"
)
print(f"|error| vs distance: median {np.median(slopes_r):.3f} px/mm  std {np.std(slopes_r):.3f}")
print("\nAt 700mm working distance and a 750mm normal-focal reference, 1 px/mm here corresponds")
print("to noticeable screen drift across the ~25-30mm typical near/far excursion.")
