"""Last attempt to separate the depth-specific and Y-specific components
of the combined vertical/depth error offline, before concluding it needs
new live data (see the retraction in docs/RESEARCH_LOG.md).

Within any single session, distance and head_y are too collinear (both
protocols show |corr| > 0.5 in most sessions) to separate. But the SIGN
and STRENGTH of that collinearity varies across sessions (one session
showed near-zero correlation during shift-up/down; most show strongly
negative). Pooling every session's near/far AND shift-up/down frames into
one regression, with a per-session intercept to absorb each session's own
baseline bias (already known to vary a lot, unrelated to this question),
uses that cross-session variation in confound structure to attempt
identification that no single session provides alone.

If this still cannot separate the two terms cleanly (large standard
errors, coefficients that swing with which sessions are included), that
is itself the answer: this genuinely needs deliberately decorrelated
live capture, not more offline analysis of what already exists.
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
        sel = np.isin(steps, ("center", "near", "far", "shift-up", "shift-down")) & present
        if sel.sum() < 20:
            continue
        targets = np.asarray(a["pose_targets"], dtype=np.float64)[sel]
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        directions = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)[sel]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[sel]

    dist, head_y, err_y = [], [], []
    for i in range(len(targets)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origins[i], direction=directions[i]), monitor)
        if not np.all(np.isfinite([p.raw_x, p.raw_y])):
            continue
        dist.append(float(np.linalg.norm(origins[i])))
        head_y.append(head_t[i, 1])
        err_y.append(p.raw_y - targets[i, 1])
    if len(dist) < 20:
        continue
    sessions.append((path.name, np.asarray(dist), np.asarray(head_y), np.asarray(err_y)))

print(f"{len(sessions)} sessions, {sum(len(s[1]) for s in sessions)} pooled frames\n")

# Per-session intercept (dummy variable per session) + shared distance and
# head_y slopes across the whole pool.
n_sessions = len(sessions)
rows = []
targets_vec = []
for session_index, (name, dist, head_y, err_y) in enumerate(sessions):
    dummy = np.zeros((len(dist), n_sessions))
    dummy[:, session_index] = 1.0
    block = np.column_stack([dist, head_y, dummy])
    rows.append(block)
    targets_vec.append(err_y)

design = np.concatenate(rows, axis=0)
target = np.concatenate(targets_vec)
coeffs, residuals, rank, singular_values = np.linalg.lstsq(design, target, rcond=None)
b_dist, b_head_y = float(coeffs[0]), float(coeffs[1])

fitted = design @ coeffs
resid = target - fitted
n, p = design.shape
sigma2 = float(np.sum(resid**2) / max(n - p, 1))
cov = sigma2 * np.linalg.pinv(design.T @ design)
se_dist = float(np.sqrt(cov[0, 0]))
se_head_y = float(np.sqrt(cov[1, 1]))

print("Pooled regression (per-session intercept, shared slopes):")
print(f"  distance coefficient: {b_dist:+.3f} +/- {se_dist:.3f} px/mm  (t = {b_dist/se_dist:+.2f})")
print(f"  head_y   coefficient: {b_head_y:+.3f} +/- {se_head_y:.3f} px/mm  (t = {b_head_y/se_head_y:+.2f})")
print(f"  design condition number: {singular_values[0]/singular_values[-1]:.1f}  "
      f"(very high = still not well separated)")

# Sensitivity: drop one session at a time and see how much the estimate moves.
print("\nLeave-one-session-out sensitivity of the distance coefficient:")
loo = []
for skip in range(n_sessions):
    rows_loo = [r for i, r in enumerate(rows) if i != skip]
    targets_loo = [t for i, t in enumerate(targets_vec) if i != skip]
    design_loo = np.concatenate([np.delete(r, skip + 2, axis=1) for r in rows_loo], axis=0)
    target_loo = np.concatenate(targets_loo)
    c, *_ = np.linalg.lstsq(design_loo, target_loo, rcond=None)
    loo.append(float(c[0]))
loo = np.asarray(loo)
print(f"  range [{loo.min():+.3f}, {loo.max():+.3f}]  std {loo.std():.3f}  "
      f"(compare to the pooled estimate {b_dist:+.3f} -- a stable estimate should not swing much)")
