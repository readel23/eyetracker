"""Is the RAW ray's response to head rotation odd (linear) or even (V-shaped)?

`check_raw_ray_head_motion_leak.py` showed that on most recorded sessions
tilting up and tilting down both push the RAW screen intersection the same
way vertically. If that is real, a linear head-pose correction can only
ever remove half of it, which would bound how far the (now re-enabled)
correction can go.

Regressing on angle plus the head translation that accompanies a real turn
is not usable here: head yaw and lateral head translation are nearly
collinear during a turn (the eyes swing sideways as the head rotates), so
the linear/quadratic split is unidentifiable. This instead bins frames by
measured head angle and prints the median RAW drift per bin, which assumes
no functional form at all. An odd response changes sign across the bins; an
even one does not.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
HEAD_YAW = FEATURE_NAMES.index("head_yaw")
HEAD_PITCH = FEATURE_NAMES.index("head_pitch")
BIN_EDGES = np.asarray([-30.0, -9.0, -5.0, -2.0, 2.0, 5.0, 9.0, 30.0])


def monitor_from(meta):
    g = meta["geometry"]
    return MonitorGeometry(
        pixel_width=g["pixel_width"],
        pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"],
        physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], np.float64),
    )


def binned(angle, value):
    out = []
    for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True):
        mask = (angle >= low) & (angle < high)
        out.append(float(np.median(value[mask])) if mask.sum() >= 3 else np.nan)
    return out


pitch_rows, yaw_rows = [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_raw_gaze_directions" not in a.files or len(a["pose_features"]) == 0:
            continue
        meta = json.loads(str(a["metadata_json"]))
        steps = np.asarray(a["pose_steps"])
        features = np.asarray(a["pose_features"], np.float64)
        origins = np.asarray(a["pose_raw_gaze_origins"], np.float64)
        directions = np.asarray(a["pose_raw_gaze_directions"], np.float64)

    monitor = monitor_from(meta)
    points = np.asarray(
        [
            (lambda p: (p.raw_x, p.raw_y) if np.isfinite(p.raw_x) else (np.nan, np.nan))(
                intersect_gaze_ray_with_monitor(GazeRay(origin=o, direction=d), monitor)
            )
            for o, d in zip(origins, directions, strict=True)
        ],
        dtype=np.float64,
    )
    centre = (steps == "center") & np.all(np.isfinite(points), axis=1)
    if centre.sum() < 5:
        continue
    centre_point = np.median(points[centre], axis=0)
    neutral_yaw = float(np.median(features[centre, HEAD_YAW]))
    neutral_pitch = float(np.median(features[centre, HEAD_PITCH]))

    pitch_mask = np.isin(steps, ("center", "up", "down")) & np.all(np.isfinite(points), axis=1)
    yaw_mask = np.isin(steps, ("center", "left", "right")) & np.all(np.isfinite(points), axis=1)
    pitch_rows.append(
        binned(features[pitch_mask, HEAD_PITCH] - neutral_pitch, points[pitch_mask, 1] - centre_point[1])
    )
    yaw_rows.append(
        binned(features[yaw_mask, HEAD_YAW] - neutral_yaw, points[yaw_mask, 0] - centre_point[0])
    )
    print(f"{path.name}")
    print("  pitch bin  " + " ".join(f"{v:+7.0f}" if np.isfinite(v) else "      ." for v in pitch_rows[-1]))
    print("  yaw   bin  " + " ".join(f"{v:+7.0f}" if np.isfinite(v) else "      ." for v in yaw_rows[-1]))

labels = [f"[{low:+.0f},{high:+.0f})" for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)]
print("\nbin                " + " ".join(f"{label:>9s}" for label in labels))
for name, rows in (("pitch -> dy px", pitch_rows), ("yaw   -> dx px", yaw_rows)):
    medians = np.nanmedian(np.asarray(rows, dtype=np.float64), axis=0)
    print(f"{name:<18s}" + " ".join(f"{value:+9.0f}" for value in medians))
