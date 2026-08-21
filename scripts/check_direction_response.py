"""Root-cause the lateral-parallax over-compensation.

Established so far: translating the head sideways while fixating a fixed
target makes the RAW predicted point drift OPPOSITE to the head, ~-1.2 to
-1.5 px per mm, in 14/14 sessions; it is not the yaw leakage (survives
controlling for yaw) and no physically plausible camera-placement change
zeroes it.

Two remaining candidates, which this separates directly:

  (a) GEOMETRY places the eye wrong -- then the REQUIRED direction change
      (computed purely from where geometry thinks the eye is, aimed at the
      known target) would be wrong, while the model's actual reported
      direction change is right.

  (b) The MODEL over-rotates -- the neural gaze direction changes more
      than the geometry requires when the head translates.

For every frame in the lateral-translation steps, computes:
  required_yaw = yaw of the vector from the geometry-placed eye origin to
                 the known fixed target on the screen
  actual_yaw   = yaw of the RAW neural direction
both in monitor coordinates, then regresses each against head X. The RATIO
of the two slopes says which side is wrong: a correct system has
d(actual)/d(headX) == d(required)/d(headX).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_direction_to_monitor,
    camera_point_to_monitor,
)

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


print(f"{'session':44s} {'d_required':>11s} {'d_actual':>10s} {'ratio':>7s}")
ratios = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_translation_vectors_mm",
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

    hx, required_yaw, actual_yaw = [], [], []
    for i in range(len(targets)):
        origin_screen = camera_point_to_monitor(origins[i], monitor)
        direction_screen = camera_direction_to_monitor(directions[i], monitor)
        if not (np.all(np.isfinite(origin_screen)) and np.all(np.isfinite(direction_screen))):
            continue
        # Known fixed target in monitor millimetres, screen plane z = 0.
        tx_mm = (targets[i, 0] - monitor.pixel_width / 2.0) * monitor.mm_per_pixel_x
        ty_mm = -(targets[i, 1] - monitor.pixel_height / 2.0) * monitor.mm_per_pixel_y
        to_target = np.asarray([tx_mm, ty_mm, 0.0]) - origin_screen
        hx.append(head_t[i, 0])
        required_yaw.append(float(np.degrees(np.arctan2(to_target[0], -to_target[2]))))
        actual_yaw.append(
            float(np.degrees(np.arctan2(direction_screen[0], -direction_screen[2])))
        )
    if len(hx) < 25 or (max(hx) - min(hx)) < 20:
        continue
    d_required = float(np.polyfit(hx, required_yaw, 1)[0])
    d_actual = float(np.polyfit(hx, actual_yaw, 1)[0])
    if abs(d_required) < 1e-6:
        continue
    ratio = d_actual / d_required
    ratios.append(ratio)
    print(f"{path.name:44s} {d_required:+11.4f} {d_actual:+10.4f} {ratio:+7.2f}")

ratios = np.asarray(ratios)
print()
print(f"{len(ratios)} sessions.  deg of yaw change per mm of head X.")
print(f"ratio actual/required: median {np.median(ratios):+.2f}  mean {np.mean(ratios):+.2f}  std {np.std(ratios):.2f}")
print()
print("ratio == 1.00 -> the neural direction tracks geometry exactly (correct)")
print("ratio  > 1.00 -> the model OVER-rotates: point drifts opposite the head")
print("ratio  < 1.00 -> the model UNDER-rotates: point follows the head")
