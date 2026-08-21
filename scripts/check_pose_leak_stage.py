"""WHERE does the yaw-dominant pose leakage enter the pipeline?

Two candidate stages, never cleanly separated before:
  (a) the RAW ETH-XGaze angular output is itself head-pose dependent (a
      known weakness of appearance-based gaze estimators -- the normalized
      crop cannot fully cancel pose), in which case no amount of geometry/
      face-shape/distortion correction can help, and the only fix is a
      pose-conditioned correction fit on data that actually spans pose;
  (b) the leakage is introduced downstream (geometry, normalization,
      ray correction), in which case fixing that stage is the right lever.

Both previously-rejected candidate fixes (personalized face shape, lens
distortion) implicitly assumed (b). This script tests (a) vs (b) directly.

The pose-benchmark phase is ideal for this: the user fixates ONE known
target (screen centre) while deliberately rotating the head through
labelled steps, so any error that varies with head yaw at a fixed gaze
target is pose leakage by construction.

IMPORTANT methodology note (see docs/RESEARCH_LOG.md, 2026-08-20 entry
"methodology bug found and fixed"): the "corrected/final" side MUST use
the deserialized model's own `.predict(features)`, not ray-plane
intersection of the stored `pose_gaze_direction`/`pose_gaze_origin`
fields -- those are only the RAY-SPACE-corrected ray (after
PersonalGazeRayCorrector/PoseConsistentRayCorrector but BEFORE the
screen-space model stack: ScreenBiasCalibrationModel,
HeadPoseCompensatedCalibrationModel -- the stage specifically built to
remove head-pose leakage --, EyeOpennessCompensatedCalibrationModel,
MouthExpressionCompensatedCalibrationModel, OnlineResidualLayer,
adaptive.py). Using ray intersection instead of model.predict() silently
skips all of those stages and inflates the apparent residual leakage.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict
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


def raw_screen_err(origin, direction, target, monitor):
    ray = GazeRay(origin=origin, direction=direction)
    p = intersect_gaze_ray_with_monitor(ray, monitor)
    if not np.all(np.isfinite([p.raw_x, p.raw_y])):
        return None
    return p.raw_x - target[0], p.raw_y - target[1]


raw_rows, final_rows = [], []
n_sessions = 0
n_model_load_failed = 0

for path in sorted(RUNS.glob("calibration-*.npz")):
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_raw_gaze_directions", "pose_targets", "pose_features",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
            "pose_raw_gaze_origins",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        model_dict = metadata.get("model")
        if monitor is None or model_dict is None:
            continue
        try:
            model = calibration_model_from_dict(model_dict)
        except Exception:
            n_model_load_failed += 1
            continue

        targets = np.asarray(a["pose_targets"], dtype=np.float64)
        features = np.asarray(a["pose_features"], dtype=np.float64)
        rot = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        r_o = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)
        r_d = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)

    n_sessions += 1
    for i in range(len(targets)):
        if not present[i]:
            continue
        R, _ = cv2.Rodrigues(rot[i])
        yaw = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
        if abs(yaw) > 45:
            continue

        er = raw_screen_err(r_o[i], r_d[i], targets[i], monitor)
        if er is not None:
            raw_rows.append((yaw, er[0]))

        prediction = np.asarray(model.predict(features[i]), dtype=np.float64)
        if prediction.shape == (2,) and np.all(np.isfinite(prediction)):
            final_rows.append((yaw, float(prediction[0] - targets[i, 0])))

print(f"sessions used: {n_sessions}  (model deserialize failures: {n_model_load_failed})")
print(f"pooled: raw n={len(raw_rows)}  true-final n={len(final_rows)}\n")

for name, rows in (
    ("RAW (neural output)", raw_rows),
    ("TRUE FINAL (full model.predict, all screen-space stages)", final_rows),
):
    arr = np.asarray(rows)
    if len(arr) < 20:
        continue
    yaw, ex = arr[:, 0], arr[:, 1]
    corr = np.corrcoef(yaw, ex)[0, 1]
    slope = np.polyfit(yaw, ex, 1)[0]
    print(f"{name}:")
    print(f"  correlation(yaw, error_x) = {corr:+.3f}   slope = {slope:+.2f} px per deg of yaw")
    for lo, hi in ((-45, -10), (-10, -3), (-3, 3), (3, 10), (10, 45)):
        m = (yaw >= lo) & (yaw < hi)
        if m.sum() >= 10:
            print(f"    yaw [{lo:+3d},{hi:+3d}) n={m.sum():5d}  median error_x = {np.median(ex[m]):+8.1f} px")
    print()
