"""Do the shipped yaw correction (gain=-0.30) and pitch correction
(gain=+0.27) compose well together on real data, not just in the small
synthetic composition test?

Applies both corrections together (matching the production
`_correct_face_angle_response`'s sequential yaw-then-pitch rotation) and
reports, per session: the X-axis lateral-parallax slope, the Y-axis
beta_pitch slope, and the overall RAW screen error -- comparing off vs
both-on. Neither slope should regress relative to its own single-axis
result, and RAW error should not increase materially.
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
YAW_GAIN = -0.30
PITCH_GAIN = 0.27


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


def apply_correction(origin, direction, yaw_gain, pitch_gain):
    beta_yaw = np.arctan2(origin[:, 0], origin[:, 2])
    angle_y = yaw_gain * beta_yaw
    cos_y, sin_y = np.cos(angle_y), np.sin(angle_y)
    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    x2, z2 = cos_y * x + sin_y * z, -sin_y * x + cos_y * z

    beta_pitch = np.arctan2(-origin[:, 1], origin[:, 2])
    angle_p = pitch_gain * beta_pitch
    cos_p, sin_p = np.cos(angle_p), np.sin(angle_p)
    y3, z3 = cos_p * y - sin_p * z2, sin_p * y + cos_p * z2
    return np.column_stack([x2, y3, z3])


print(f"{'session':44s} {'x-slope off':>11s} {'->both':>7s} {'y-slope off':>11s} {'->both':>7s} {'RAW off':>8s} {'->both':>7s}")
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
        sel = np.isin(steps, ("center", "shift-left", "shift-right", "near", "far", "shift-up", "shift-down")) & present
        if sel.sum() < 30:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[sel]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[sel]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[sel]
        step_sel = steps[sel]

    def evaluate(
        directions_variant,
        targets=targets,
        origins=origins,
        monitor=monitor,
        head_t=head_t,
        step_sel=step_sel,
    ):
        hx, ex, bp, ey, all_err = [], [], [], [], []
        for i in range(len(targets)):
            p = intersect_gaze_ray_with_monitor(
                GazeRay(origin=origins[i], direction=directions_variant[i]), monitor
            )
            if not np.all(np.isfinite([p.raw_x, p.raw_y])):
                continue
            all_err.append(float(np.hypot(p.raw_x - targets[i, 0], p.raw_y - targets[i, 1])))
            if step_sel[i] in ("center", "shift-left", "shift-right"):
                hx.append(head_t[i, 0])
                ex.append(p.raw_x - targets[i, 0])
            if step_sel[i] in ("center", "near", "far", "shift-up", "shift-down"):
                bp.append(float(np.degrees(np.arctan2(-origins[i, 1], origins[i, 2]))))
                ey.append(p.raw_y - targets[i, 1])
        x_slope = (
            float(np.polyfit(hx, ex, 1)[0]) if len(hx) >= 15 and max(hx) - min(hx) >= 15 else float("nan")
        )
        y_slope = (
            float(np.polyfit(bp, ey, 1)[0]) if len(bp) >= 15 and max(bp) - min(bp) >= 0.5 else float("nan")
        )
        raw_err = float(np.median(all_err)) if all_err else float("nan")
        return x_slope, y_slope, raw_err

    xo, yo, ro = evaluate(directions)
    directions_both = apply_correction(origins, directions, YAW_GAIN, PITCH_GAIN)
    xb, yb, rb = evaluate(directions_both)
    print(f"{path.name:44s} {xo:11.2f} {xb:7.2f} {yo:11.2f} {yb:7.2f} {ro:8.1f} {rb:7.1f}")
