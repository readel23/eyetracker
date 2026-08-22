"""How much of the head-motion error exists before any personal model?

The pose stage holds one centre target while the head deliberately turns
and translates. Intersecting the *neural* RAW ray with the monitor for
each leg separates two very different explanations of the 300-500 px
head-turn errors measured after calibration:

  * the neural ray itself swings with the head (a normalization/appearance
    defect nothing downstream can undo without a learned correction), or
  * the neural ray is stable and the personal screen model introduces the
    swing (a fitting defect).

Prints per-leg RAW intersection medians relative to the leg's own centre,
alongside the measured head excursion, so the leak has physical units
(px per degree of head rotation, px per mm of head translation).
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
ROTATION_LEGS = ("left", "right", "up", "down")
TRANSLATION_LEGS = ("shift-left", "shift-right", "shift-up", "shift-down")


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


def raw_points(origins, directions, monitor):
    points = []
    for origin, direction in zip(origins, directions, strict=True):
        point = intersect_gaze_ray_with_monitor(GazeRay(origin=origin, direction=direction), monitor)
        points.append(
            (point.raw_x, point.raw_y) if np.isfinite(point.raw_x) else (np.nan, np.nan)
        )
    return np.asarray(points, dtype=np.float64)


rotation_slopes_x, rotation_slopes_y = [], []
pitch_slopes_x, pitch_slopes_y = [], []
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
        translations = np.asarray(a["pose_head_pose_translation_vectors_mm"], np.float64)

    monitor = monitor_from(meta)
    points = raw_points(origins, directions, monitor)
    centre_mask = steps == "center"
    if centre_mask.sum() < 5:
        continue
    centre_point = np.nanmedian(points[centre_mask], axis=0)
    centre_yaw = float(np.median(features[centre_mask, HEAD_YAW]))
    centre_pitch = float(np.median(features[centre_mask, HEAD_PITCH]))
    centre_translation = np.median(translations[centre_mask], axis=0)

    print(f"\n{path.name}")
    print("  leg           d_head            RAW drift px      px per unit")
    for leg in ROTATION_LEGS:
        mask = steps == leg
        if mask.sum() < 3:
            continue
        drift = np.nanmedian(points[mask], axis=0) - centre_point
        d_yaw = float(np.median(features[mask, HEAD_YAW])) - centre_yaw
        d_pitch = float(np.median(features[mask, HEAD_PITCH])) - centre_pitch
        driver = d_yaw if leg in ("left", "right") else d_pitch
        if abs(driver) < 1.0:
            continue
        print(
            f"  {leg:<12s} yaw{d_yaw:+6.1f} pitch{d_pitch:+6.1f}"
            f"   dx{drift[0]:+7.0f} dy{drift[1]:+7.0f}"
            f"   {drift[0] / driver:+7.1f} / {drift[1] / driver:+7.1f} px/deg"
        )
        if leg in ("left", "right"):
            rotation_slopes_x.append(drift[0] / driver)
            rotation_slopes_y.append(drift[1] / driver)
        else:
            pitch_slopes_x.append(drift[0] / driver)
            pitch_slopes_y.append(drift[1] / driver)
    for leg in TRANSLATION_LEGS:
        mask = steps == leg
        if mask.sum() < 3:
            continue
        drift = np.nanmedian(points[mask], axis=0) - centre_point
        delta = np.median(translations[mask], axis=0) - centre_translation
        driver = delta[0] if "left" in leg or "right" in leg else delta[1]
        if abs(driver) < 5.0:
            continue
        print(
            f"  {leg:<12s} dXYZ{delta[0]:+5.0f}/{delta[1]:+5.0f}/{delta[2]:+5.0f}"
            f"  dx{drift[0]:+7.0f} dy{drift[1]:+7.0f}"
            f"   {drift[0] / driver:+7.2f} / {drift[1] / driver:+7.2f} px/mm"
        )

print("\npooled RAW head-rotation leak")
print(
    f"  yaw legs   : x {np.median(rotation_slopes_x):+7.1f} px/deg"
    f"   y {np.median(rotation_slopes_y):+7.1f} px/deg   n={len(rotation_slopes_x)}"
)
print(
    f"  pitch legs : x {np.median(pitch_slopes_x):+7.1f} px/deg"
    f"   y {np.median(pitch_slopes_y):+7.1f} px/deg   n={len(pitch_slopes_x)}"
)
