"""Empirically test the candidate fix for the lateral-translation
over-response, before writing any production code.

Derivation. Writing camera-frame gaze yaw as alpha, the normalizing-frame
yaw (direction from camera to face centre, pure geometry) as beta, and the
CNN's own normalized-frame output as gamma:

    alpha = gamma + beta

The measured defect is that d(gamma)/d(beta) is too negative by a roughly
constant amount c (docs/RESEARCH_LOG.md 2026-08-21). Correcting gamma by
-c*beta therefore corrects alpha by exactly the same term:

    alpha_corrected = alpha_measured + c * beta

beta is an absolute angle in camera coordinates, known exactly from head
pose, so this needs no per-session anchor -- that is the property that
makes a population-level constant defensible here.

This script sweeps c on real recorded data and reports, per session:
  * the lateral-parallax slope (the defect being targeted; ideal 0)
  * the resulting RAW screen error (must not get worse)
so the fix can be judged on both, not just on the metric it optimizes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.face_model import FACE_CENTER_MODEL_MM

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


def rotate_about_y(vectors: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    cos = np.cos(angles_rad)
    sin = np.sin(angles_rad)
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    return np.column_stack([cos * x + sin * z, y, -sin * x + cos * z])


def load(path):
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_translation_vectors_mm",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            return None
        metadata = json.loads(str(a["metadata_json"]))
        if metadata.get("geometry") is None:
            return None
        intr = metadata.get("context", {}).get("camera_intrinsics")
        face_scale = float(intr["face_scale"]) if intr and "face_scale" in intr else 1.0
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        return (
            monitor_from(metadata),
            face_scale,
            np.asarray([str(s) for s in a["pose_steps"]])[present],
            np.asarray(a["pose_targets"], dtype=np.float64)[present],
            np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[present],
            np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[present],
            np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[present],
            np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)[present],
        )


def face_beta(head_t, head_r, face_scale):
    """Yaw of the camera->face-centre direction: pure geometry, no model."""
    betas = np.empty(len(head_t), dtype=np.float64)
    for i in range(len(head_t)):
        rotation, _ = cv2.Rodrigues(head_r[i])
        centre = head_t[i] + rotation @ (FACE_CENTER_MODEL_MM * face_scale)
        betas[i] = np.arctan2(centre[0], centre[2])
    return betas


def evaluate(monitor, targets, origins, directions, head_t, steps, betas, c):
    corrected = rotate_about_y(directions, c * betas)
    lateral = np.isin(steps, ("center", "shift-left", "shift-right"))
    hx, ex, errors = [], [], []
    for i in range(len(targets)):
        point = intersect_gaze_ray_with_monitor(
            GazeRay(origin=origins[i], direction=corrected[i]), monitor
        )
        if not np.all(np.isfinite([point.raw_x, point.raw_y])):
            continue
        errors.append(float(np.hypot(point.raw_x - targets[i, 0], point.raw_y - targets[i, 1])))
        if lateral[i]:
            hx.append(head_t[i, 0])
            ex.append(point.raw_x - targets[i, 0])
    slope = (
        float(np.polyfit(hx, ex, 1)[0])
        if len(hx) >= 20 and (max(hx) - min(hx)) >= 20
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
        monitor, face_scale, steps, targets, origins, directions, head_t, head_r = loaded
        if len(targets) < 40:
            continue
        sessions.append(
            (path.name, monitor, steps, targets, origins, directions, head_t,
             face_beta(head_t, head_r, face_scale))
        )

    print(f"{len(sessions)} sessions\n")
    candidates = np.arange(-1.20, 0.35, 0.05)
    print(f"{'c':>6s} {'median |slope|':>15s} {'median RAW err':>16s} {'sessions improved':>18s}")
    baseline_slopes, baseline_errors = [], []
    for name, monitor, steps, targets, origins, directions, head_t, betas in sessions:
        slope, error = evaluate(monitor, targets, origins, directions, head_t, steps, betas, 0.0)
        baseline_slopes.append(slope)
        baseline_errors.append(error)

    best = None
    for c in candidates:
        slopes, errors = [], []
        for name, monitor, steps, targets, origins, directions, head_t, betas in sessions:
            slope, error = evaluate(
                monitor, targets, origins, directions, head_t, steps, betas, float(c)
            )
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
            best = (float(c), median_slope, median_error)
            marker = "  <- best so far"
        print(f"{c:+6.2f} {median_slope:15.3f} {median_error:16.1f} {improved:14d}/{len(sessions)}{marker}")

    print(f"\nbaseline (c=0): median |slope| {float(np.nanmedian(np.abs(baseline_slopes))):.3f} px/mm, "
          f"median RAW error {float(np.nanmedian(baseline_errors)):.1f} px")
    print(f"best c = {best[0]:+.2f}: median |slope| {best[1]:.3f} px/mm, median RAW error {best[2]:.1f} px")

    print(f"\nper-session detail at c = {best[0]:+.2f}:")
    print(f"{'session':44s} {'slope 0->c':>20s} {'RAW err 0->c':>20s}")
    for (name, monitor, steps, targets, origins, directions, head_t, betas), b_slope, b_error in zip(
        sessions, baseline_slopes, baseline_errors
    ):
        slope, error = evaluate(
            monitor, targets, origins, directions, head_t, steps, betas, best[0]
        )
        print(f"{name:44s} {b_slope:+8.2f} -> {slope:+7.2f} {b_error:9.1f} -> {error:7.1f}")


if __name__ == "__main__":
    main()
