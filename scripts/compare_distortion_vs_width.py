"""Decisive test: is the pooled 'radial residual' / directional-asymmetry
pattern found when pose-solving real intrinsics-capture landmarks against
their own accepted (zero-distortion) matrix genuine lens distortion, or is
it just the rigid-subset width mismatch found by face_shape_refinement.py
(width_scale ~0.97-0.98, tight and stable across sessions) showing up in a
different diagnostic? See docs/RESEARCH_LOG.md, 2026-08-20 entry
"investigated lens distortion as a new lead..." for the full writeup.

A prior pass pose-solved against the CANONICAL (isotropic face_scale only,
no separate width axis) rigid/full model. If the real cause is a
width-specific shape error, correcting width_scale per session (as
face_shape_refinement.fit_rigid_shape_scales already fits) should shrink or
remove the radial-sign-flip and the X-outward/Y-inward asymmetry. If the
pattern survives width correction essentially unchanged, that would argue
for a genuinely separate cause (real lens distortion or principal-point
offset), not a shape-fit artifact. Result: width correction shrinks every
metric 3-9x across 20 real sessions -- this is not independent distortion.

Uses only the 6 rigid points (temple/cheek/nose/forehead), matching what
face_shape_refinement.py actually fits width_scale against -- eye/mouth
points move non-rigidly and would not respond correctly to a shape scale
correction.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.calibration.face_shape_refinement import (
    _RIGID_MODEL_MM,
    _RIGID_POSITIONS,
    _scaled_rigid_model,
    fit_rigid_shape_scales,
)

RUNS_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
PHASES = (
    "training", "validation", "pose", "foundation_camera",
    "foundation_center", "raw_selection", "raw_confirmation",
)


def _load_session_landmarks(path: Path):
    with np.load(path, allow_pickle=False) as a:
        frames = []
        metadata = json.loads(str(a["metadata_json"]))
        intr = metadata.get("context", {}).get("camera_intrinsics")
        if intr is None:
            return None
        matrix = np.asarray(intr["matrix"], dtype=np.float64)
        distortion = np.asarray(intr["distortion"], dtype=np.float64)
        image_size = metadata.get("context", {}).get("frame_size_px")
        for phase in PHASES:
            key = f"{phase}_head_pose_landmark_points_px"
            if key not in a.files:
                continue
            pts = np.asarray(a[key], dtype=np.float64)
            for i in range(len(pts)):
                frames.append(pts[i])
    return frames, matrix, distortion, image_size


def _residual_pattern(frames, matrix, distortion, width_scale, depth_scale, cx, cy):
    model = _scaled_rigid_model(width_scale, depth_scale)
    radii = []
    radial_comp = []
    quad = {"left": [], "right": [], "top": [], "bottom": []}
    for full_points in frames:
        image_points = full_points[_RIGID_POSITIONS]
        ok, rvec, tvec = cv2.solvePnP(
            model, image_points, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            continue
        projected, _ = cv2.projectPoints(model, rvec, tvec, matrix, distortion)
        projected = projected.reshape(-1, 2)
        residual = projected - image_points
        for i in range(len(model)):
            px, py = image_points[i]
            radial_vec = np.asarray([px - cx, py - cy])
            radius = float(np.linalg.norm(radial_vec))
            if radius < 1.0:
                continue
            radial_unit = radial_vec / radius
            radial_comp.append(float(np.dot(residual[i], radial_unit)))
            radii.append(radius)
            if px < cx - 20:
                quad["left"].append(residual[i, 0])
            elif px > cx + 20:
                quad["right"].append(residual[i, 0])
            if py < cy - 20:
                quad["top"].append(residual[i, 1])
            elif py > cy + 20:
                quad["bottom"].append(residual[i, 1])
    radii = np.asarray(radii)
    radial_comp = np.asarray(radial_comp)
    corr = np.corrcoef(radii, radial_comp)[0, 1] if len(radii) > 5 else float("nan")
    return corr, {k: (np.mean(v) if v else float("nan")) for k, v in quad.items()}, len(radii)


results = []
for path in sorted(RUNS_DIR.glob("calibration-*.npz")):
    loaded = _load_session_landmarks(path)
    if loaded is None:
        continue
    frames, matrix, distortion, image_size = loaded
    if len(frames) < 200:
        continue
    if image_size:
        cx, cy = image_size[0] / 2.0, image_size[1] / 2.0
    else:
        cx, cy = matrix[0, 2], matrix[1, 2]

    try:
        fit = fit_rigid_shape_scales(frames, matrix, distortion, fit_depth=False)
    except ValueError:
        continue

    corr_canon, quad_canon, n = _residual_pattern(frames, matrix, distortion, 1.0, 1.0, cx, cy)
    corr_fit, quad_fit, _ = _residual_pattern(
        frames, matrix, distortion, fit.width_scale, 1.0, cx, cy
    )
    results.append((path.name, fit.width_scale, corr_canon, corr_fit, quad_canon, quad_fit, n))
    print(f"{path.name}: width_scale={fit.width_scale:.3f} n={n}")
    print(f"  radial corr   canonical={corr_canon:+.3f}  width-fit={corr_fit:+.3f}")
    print(
        f"  canonical L/R/T/B = {quad_canon['left']:+.3f}/{quad_canon['right']:+.3f}/"
        f"{quad_canon['top']:+.3f}/{quad_canon['bottom']:+.3f}"
    )
    print(
        f"  width-fit L/R/T/B = {quad_fit['left']:+.3f}/{quad_fit['right']:+.3f}/"
        f"{quad_fit['top']:+.3f}/{quad_fit['bottom']:+.3f}"
    )

if results:
    canon_corrs = [r[2] for r in results if not np.isnan(r[2])]
    fit_corrs = [r[3] for r in results if not np.isnan(r[3])]
    print(f"\n{len(results)} sessions.")
    print(
        f"mean |radial corr|: canonical={np.mean(np.abs(canon_corrs)):.3f}  "
        f"width-fit={np.mean(np.abs(fit_corrs)):.3f}"
    )
    lr_canon = np.mean([abs(r[4]["left"]) + abs(r[4]["right"]) for r in results])
    lr_fit = np.mean([abs(r[5]["left"]) + abs(r[5]["right"]) for r in results])
    tb_canon = np.mean([abs(r[4]["top"]) + abs(r[4]["bottom"]) for r in results])
    tb_fit = np.mean([abs(r[5]["top"]) + abs(r[5]["bottom"]) for r in results])
    print(f"mean |left|+|right|: canonical={lr_canon:.3f}  width-fit={lr_fit:.3f}")
    print(f"mean |top|+|bottom|: canonical={tb_canon:.3f}  width-fit={tb_fit:.3f}")
