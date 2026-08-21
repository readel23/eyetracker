"""Does beta_pitch = atan2(-origin_y, origin_z) -- the direct pitch analog
of the beta_yaw already used for the shipped X-axis fix -- unify the
vertical/depth error into a single, clean relationship, the same way
beta_yaw did for lateral translation?

Motivation: `check_depth_vs_heady_confound.py` and
`check_pooled_depth_heady_separation.py` found the vertical error depends
on BOTH head_y and distance, with a pooled (cross-session, per-session-
intercept) regression giving stable independent coefficients
(distance +0.873, head_y +0.631 px/mm). But a linear model in
(head_y, distance) separately is an approximation -- the geometrically
exact quantity combining them the way the eye's own position vector does
is the ANGLE atan2(-origin_y, origin_z), exactly mirroring how beta_yaw
already captures head_x and depth together for the shipped fix.

If beta_pitch explains the same variance as the two-term linear model with
a single coefficient, it is both a better physical description and a
directly implementable correction of the same form already shipped for
yaw.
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


sessions = []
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
        sel = np.isin(steps, ("center", "near", "far", "shift-up", "shift-down")) & present
        if sel.sum() < 20:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[sel]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[sel]

    beta_pitch, err_y = [], []
    for i in range(len(targets)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if not np.all(np.isfinite([p.raw_x, p.raw_y])):
            continue
        beta_pitch.append(np.degrees(np.arctan2(-origins[i, 1], origins[i, 2])))
        err_y.append(p.raw_y - targets[i, 1])
    if len(beta_pitch) < 20 or (max(beta_pitch) - min(beta_pitch)) < 0.5:
        continue
    sessions.append((path.name, np.asarray(beta_pitch), np.asarray(err_y)))

print(f"{len(sessions)} sessions\n")
print(f"{'session':44s} {'slope (px/deg)':>15s} {'R2':>6s}")
slopes = []
for name, beta, err in sessions:
    slope, intercept = np.polyfit(beta, err, 1)
    pred = slope * beta + intercept
    ss_res = np.sum((err - pred) ** 2)
    ss_tot = np.sum((err - err.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    slopes.append(float(slope))
    print(f"{name:44s} {slope:15.2f} {r2:6.3f}")

slopes = np.asarray(slopes)
print(f"\nper-session beta_pitch slope: median {np.median(slopes):+.2f} px/deg  "
      f"({sum(slopes > 0)}/{len(slopes)} positive)")

# Pooled, per-session-intercept regression using beta_pitch as the single
# predictor -- directly comparable to the two-predictor pooled regression.
n_sessions = len(sessions)
rows, targets_vec = [], []
for session_index, (name, beta, err) in enumerate(sessions):
    dummy = np.zeros((len(beta), n_sessions))
    dummy[:, session_index] = 1.0
    rows.append(np.column_stack([beta, dummy]))
    targets_vec.append(err)
design = np.concatenate(rows, axis=0)
target = np.concatenate(targets_vec)
coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
b_beta = float(coeffs[0])
fitted = design @ coeffs
resid = target - fitted
n, p = design.shape
sigma2 = float(np.sum(resid**2) / max(n - p, 1))
cov = sigma2 * np.linalg.pinv(design.T @ design)
se_beta = float(np.sqrt(cov[0, 0]))
ss_tot = np.sum((target - target.mean()) ** 2)
r2_pooled = 1.0 - np.sum(resid**2) / ss_tot

print(f"\npooled (per-session intercept) beta_pitch coefficient: "
      f"{b_beta:+.2f} +/- {se_beta:.2f} px/deg (t={b_beta/se_beta:+.1f}), R2={r2_pooled:.3f}")
print("compare to the two-predictor pooled model's R2 to see whether one angle")
print("captures the same relationship as separate distance+head_y terms.")

# Leave-one-out stability check, matching the two-predictor version.
loo = []
for skip in range(n_sessions):
    rows_loo = [r for i, r in enumerate(rows) if i != skip]
    targets_loo = [t for i, t in enumerate(targets_vec) if i != skip]
    design_loo = np.concatenate([np.delete(r, skip + 1, axis=1) for r in rows_loo], axis=0)
    target_loo = np.concatenate(targets_loo)
    c, *_ = np.linalg.lstsq(design_loo, target_loo, rcond=None)
    loo.append(float(c[0]))
loo = np.asarray(loo)
print(f"leave-one-session-out range: [{loo.min():+.2f}, {loo.max():+.2f}]  std {loo.std():.2f}")
