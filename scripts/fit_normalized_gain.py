"""Characterize the appearance model's over-response IN ITS OWN normalized
frame, so a correction can be designed on the right quantity.

Reconstructs, for every recorded pose-benchmark frame, the exact
normalizing rotation the estimator used at capture time
(compute_normalizing_rotation of the face centre, same face_scale), then
expresses BOTH the model's actual gaze and the geometry-required gaze in
that normalized frame. This is the frame the CNN actually predicts in, so
it is where a model-level defect should be modelled.

Critical design question this answers: is the defect multiplicative about
zero (gamma_actual ~ k * gamma_required, one gain fixes it globally) or
does it need an offset/anchor? Fitting both forms and comparing residuals
decides it, instead of assuming.

Also checks whether one gain explains ALL pose steps (rotations as well as
translations) or only the translation ones -- if a single gain explains
everything, the correction is a genuine model property; if it only fits
translation, it is narrower than claimed.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.gaze.geometry import compute_normalizing_rotation
from eyetracker.screen.geometry import MonitorGeometry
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


def monitor_to_camera_point(point_monitor, monitor):
    """Inverse of camera_point_to_monitor (scale then rotate then offset)."""
    from eyetracker.screen.geometry import euler_degrees_to_matrix

    rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    return rotation.T @ (np.asarray(point_monitor) - monitor.camera_offset_mm) / (
        monitor.camera_origin_scale
    )


rows_all = []
per_session = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_raw_gaze_origins",
            "pose_raw_gaze_directions", "pose_head_pose_translation_vectors_mm",
            "pose_head_pose_rotation_vectors", "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        if metadata.get("geometry") is None:
            continue
        intr = metadata.get("context", {}).get("camera_intrinsics")
        face_scale = float(intr["face_scale"]) if intr and "face_scale" in intr else 1.0
        monitor = monitor_from(metadata)
        steps = np.asarray([str(s) for s in a["pose_steps"]])
        targets = np.asarray(a["pose_targets"], dtype=np.float64)
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)
        head_r = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)

    session_rows = []
    for i in range(len(targets)):
        if not present[i]:
            continue
        head_rotation, _ = cv2.Rodrigues(head_r[i])
        face_center = head_t[i] + head_rotation @ (FACE_CENTER_MODEL_MM * face_scale)
        try:
            r_norm = compute_normalizing_rotation(face_center, head_rotation)
        except (ValueError, np.linalg.LinAlgError):
            continue
        # Geometry-required direction, in CAMERA coordinates: from the eye
        # origin the estimator reported, to the known fixed screen target.
        tx_mm = (targets[i, 0] - monitor.pixel_width / 2.0) * monitor.mm_per_pixel_x
        ty_mm = -(targets[i, 1] - monitor.pixel_height / 2.0) * monitor.mm_per_pixel_y
        target_cam = monitor_to_camera_point(np.asarray([tx_mm, ty_mm, 0.0]), monitor)
        required_cam = target_cam - origins[i]
        n = np.linalg.norm(required_cam)
        if n < 1e-6:
            continue
        required_cam = required_cam / n
        actual_cam = directions[i] / max(np.linalg.norm(directions[i]), 1e-9)
        # Into the normalized frame the CNN predicts in.
        g_required = r_norm @ required_cam
        g_actual = r_norm @ actual_cam
        yaw_req = float(np.degrees(np.arctan2(g_required[0], -g_required[2])))
        yaw_act = float(np.degrees(np.arctan2(g_actual[0], -g_actual[2])))
        pitch_req = float(np.degrees(np.arcsin(np.clip(g_required[1], -1, 1))))
        pitch_act = float(np.degrees(np.arcsin(np.clip(g_actual[1], -1, 1))))
        session_rows.append((yaw_req, yaw_act, pitch_req, pitch_act, str(steps[i])))

    if len(session_rows) < 40:
        continue
    per_session.append((path.name, session_rows))
    rows_all.extend(session_rows)

print(f"{len(per_session)} sessions, {len(rows_all)} pooled frames\n")

arr = np.asarray([[r[0], r[1], r[2], r[3]] for r in rows_all], dtype=np.float64)
yaw_req, yaw_act, pitch_req, pitch_act = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

print("=== Model A: pure gain about zero  (gamma_act = k * gamma_req) ===")
k_yaw = float(np.sum(yaw_req * yaw_act) / np.sum(yaw_req**2))
k_pitch = float(np.sum(pitch_req * pitch_act) / np.sum(pitch_req**2))
res_a_yaw = yaw_act - k_yaw * yaw_req
res_a_pitch = pitch_act - k_pitch * pitch_req
print(f"  yaw   gain {k_yaw:.4f}   residual std {res_a_yaw.std():.3f} deg")
print(f"  pitch gain {k_pitch:.4f}   residual std {res_a_pitch.std():.3f} deg")

print("\n=== Model B: gain + offset  (gamma_act = k * gamma_req + b) ===")
ky, by = np.polyfit(yaw_req, yaw_act, 1)
kp, bp = np.polyfit(pitch_req, pitch_act, 1)
res_b_yaw = yaw_act - (ky * yaw_req + by)
res_b_pitch = pitch_act - (kp * pitch_req + bp)
print(f"  yaw   gain {ky:.4f} offset {by:+.3f} deg   residual std {res_b_yaw.std():.3f} deg")
print(f"  pitch gain {kp:.4f} offset {bp:+.3f} deg   residual std {res_b_pitch.std():.3f} deg")

print("\n=== Per-session gain stability (Model B gain) ===")
gains_y, gains_p = [], []
for name, rows in per_session:
    s = np.asarray([[r[0], r[1], r[2], r[3]] for r in rows], dtype=np.float64)
    gy = float(np.polyfit(s[:, 0], s[:, 1], 1)[0])
    gp = float(np.polyfit(s[:, 2], s[:, 3], 1)[0])
    gains_y.append(gy)
    gains_p.append(gp)
    print(f"  {name:44s} yaw {gy:.3f}  pitch {gp:.3f}")
print(f"\n  yaw   gain across sessions: median {np.median(gains_y):.3f}  std {np.std(gains_y):.3f}  ({sum(1 for g in gains_y if g>1)}/{len(gains_y)} above 1)")
print(f"  pitch gain across sessions: median {np.median(gains_p):.3f}  std {np.std(gains_p):.3f}  ({sum(1 for g in gains_p if g>1)}/{len(gains_p)} above 1)")

print("\n=== Does one gain explain rotation steps as well as translation? ===")
for group, keys in (
    ("translation", ("center", "shift-left", "shift-right")),
    ("rotation", ("center", "left", "right", "up", "down")),
    ("depth", ("center", "near", "far")),
):
    sel = [r for r in rows_all if r[4] in keys]
    if len(sel) < 50:
        continue
    s = np.asarray([[r[0], r[1], r[2], r[3]] for r in sel], dtype=np.float64)
    gy = float(np.polyfit(s[:, 0], s[:, 1], 1)[0])
    gp = float(np.polyfit(s[:, 2], s[:, 3], 1)[0])
    print(f"  {group:12s} n={len(sel):5d}  yaw gain {gy:.3f}   pitch gain {gp:.3f}")
