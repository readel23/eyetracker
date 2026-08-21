"""Empirically test a pitch-axis correction analogous to the shipped
yaw-axis one, now that beta_pitch = atan2(-origin_y, origin_z) has been
shown to unify the vertical/depth error into one clean relationship
(check_beta_pitch_unification.py: 14/14 sessions same sign, pooled R2=0.91,
leave-one-out std only 2.3% of the coefficient).

Mirrors test_face_angle_correction.py's methodology exactly: sweep a gain
on real recorded data, judge it on both the targeted parallax slope AND
the RAW screen error (must not get worse), rather than trusting the linear
coefficient's magnitude directly (attenuation/scale issues bit the very
first attempt at the yaw fix).
"""

from __future__ import annotations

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


def rotate_about_x(vectors: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    """Rotate camera-frame vectors around the X axis, i.e. adjust pitch."""
    cos_a, sin_a = np.cos(angles_rad), np.sin(angles_rad)
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    return np.column_stack([x, cos_a * y - sin_a * z, sin_a * y + cos_a * z])


def load(path):
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            return None
        metadata = json.loads(str(a["metadata_json"]))
        if metadata.get("geometry") is None:
            return None
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        return (
            monitor_from(metadata),
            np.asarray([str(s) for s in a["pose_steps"]])[present],
            np.asarray(a["pose_targets"], dtype=np.float64)[present],
            np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[present],
            np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[present],
        )


def evaluate(monitor, targets, origins, directions, steps, gain):
    beta_pitch = np.arctan2(-origins[:, 1], origins[:, 2])
    corrected = rotate_about_x(directions, gain * beta_pitch)
    lateral = np.isin(steps, ("center", "near", "far", "shift-up", "shift-down"))
    bp, ey, errors = [], [], []
    for i in range(len(targets)):
        point = intersect_gaze_ray_with_monitor(
            GazeRay(origin=origins[i], direction=corrected[i]), monitor
        )
        if not np.all(np.isfinite([point.raw_x, point.raw_y])):
            continue
        errors.append(float(np.hypot(point.raw_x - targets[i, 0], point.raw_y - targets[i, 1])))
        if lateral[i]:
            bp.append(float(np.degrees(beta_pitch[i])))
            ey.append(point.raw_y - targets[i, 1])
    slope = (
        float(np.polyfit(bp, ey, 1)[0])
        if len(bp) >= 20 and (max(bp) - min(bp)) >= 1.0
        else float("nan")
    )
    return slope, (float(np.median(errors)) if errors else float("nan"))


def main() -> None:
    sessions = []
    for path in sorted(RUNS.glob("calibration-*.npz")):
        if path.name < "calibration-20260819":
            continue
        loaded = load(path)
        if loaded is None:
            continue
        monitor, steps, targets, origins, directions = loaded
        if len(targets) < 40:
            continue
        sessions.append((path.name, monitor, steps, targets, origins, directions))

    print(f"{len(sessions)} sessions\n")
    candidates = np.arange(-0.02, 0.50, 0.01)
    baseline_slopes, baseline_errors = [], []
    for name, monitor, steps, targets, origins, directions in sessions:
        slope, error = evaluate(monitor, targets, origins, directions, steps, 0.0)
        baseline_slopes.append(slope)
        baseline_errors.append(error)

    print(f"{'gain':>7s} {'median |slope|':>15s} {'median RAW err':>16s} {'sessions improved':>18s}")
    best = None
    for gain in candidates:
        slopes, errors = [], []
        for name, monitor, steps, targets, origins, directions in sessions:
            slope, error = evaluate(monitor, targets, origins, directions, steps, float(gain))
            slopes.append(slope)
            errors.append(error)
        improved = sum(
            1
            for s, b in zip(slopes, baseline_slopes)
            if np.isfinite(s) and np.isfinite(b) and abs(s) < abs(b)
        )
        median_slope = float(np.nanmedian(np.abs(slopes)))
        median_error = float(np.nanmedian(errors))
        marker = ""
        if best is None or median_slope < best[1]:
            best = (float(gain), median_slope, median_error)
            marker = "  <- best so far"
        print(f"{gain:+7.3f} {median_slope:15.3f} {median_error:16.1f} {improved:14d}/{len(sessions)}{marker}")

    print(f"\nbaseline (gain=0): median |slope| {float(np.nanmedian(np.abs(baseline_slopes))):.3f} px/deg, "
          f"median RAW error {float(np.nanmedian(baseline_errors)):.1f} px")
    print(f"best gain = {best[0]:+.3f}: median |slope| {best[1]:.3f} px/deg, median RAW error {best[2]:.1f} px")


if __name__ == "__main__":
    main()
