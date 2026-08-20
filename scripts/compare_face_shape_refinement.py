"""Compare the canonical rigid-subset model against the personalized
width/depth-scale fit (face_shape_refinement.py) on real recorded sessions.

This can only test what recorded landmark data supports directly: fitted
scale values, reprojection RMS before/after, whether the *reprojection
error itself* correlates with yaw/pitch (a proxy for "this addresses part
of the pose-leakage mechanism"), and cross-session consistency of the
fitted scales. It cannot replay the effect on actual gaze predictions --
that needs the neural network re-run on re-warped image crops, which needs
raw images this project deliberately does not record. A live pose-benchmark
comparison is still required before any integration decision.

Usage:
    python scripts/compare_face_shape_refinement.py
"""

from __future__ import annotations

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
    "training",
    "validation",
    "pose",
    "foundation_camera",
    "foundation_center",
    "raw_selection",
    "raw_confirmation",
)


def _load_session_landmarks(path: Path):
    with np.load(path, allow_pickle=False) as a:
        frames = []
        yaws = []
        pitches = []
        matrix = None
        distortion = None
        metadata = json.loads(str(a["metadata_json"]))
        intr = metadata.get("context", {}).get("camera_intrinsics")
        if intr is None:
            return None
        matrix = np.asarray(intr["matrix"], dtype=np.float64)
        distortion = np.asarray(intr["distortion"], dtype=np.float64)
        for phase in PHASES:
            key = f"{phase}_head_pose_landmark_points_px"
            if key not in a.files:
                continue
            pts = np.asarray(a[key], dtype=np.float64)
            for i in range(len(pts)):
                frames.append(pts[i])
    return frames, matrix, distortion


def _reprojection_errors_and_pose(frames, matrix, distortion, width_scale, depth_scale):
    model = _scaled_rigid_model(width_scale, depth_scale)
    errors = []
    yaws = []
    pitches = []
    for full_points in frames:
        image_points = full_points[_RIGID_POSITIONS]
        ok, rvec, tvec = cv2.solvePnP(
            model, image_points, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            continue
        rot, _ = cv2.Rodrigues(rvec)
        yaw = np.degrees(np.arctan2(rot[0, 2], rot[2, 2]))
        pitch = np.degrees(np.arcsin(np.clip(-rot[1, 2], -1.0, 1.0)))
        projected, _ = cv2.projectPoints(model, rvec, tvec, matrix, distortion)
        err = np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)
        errors.append(float(np.mean(err)))
        yaws.append(yaw)
        pitches.append(pitch)
    return np.asarray(errors), np.asarray(yaws), np.asarray(pitches)


def main() -> None:
    results = []
    for path in sorted(RUNS_DIR.glob("calibration-*.npz")):
        loaded = _load_session_landmarks(path)
        if loaded is None:
            continue
        frames, matrix, distortion = loaded
        if len(frames) < 200:
            continue
        try:
            fit = fit_rigid_shape_scales(frames, matrix, distortion, fit_depth=False)
        except ValueError:
            continue

        canonical_errors, canonical_yaws, _ = _reprojection_errors_and_pose(
            frames, matrix, distortion, 1.0, 1.0
        )
        fitted_errors, fitted_yaws, _ = _reprojection_errors_and_pose(
            frames, matrix, distortion, fit.width_scale, fit.depth_scale
        )
        canonical_corr = float(np.corrcoef(np.abs(canonical_yaws), canonical_errors)[0, 1])
        fitted_corr = float(np.corrcoef(np.abs(fitted_yaws), fitted_errors)[0, 1])

        results.append((path.name, fit, canonical_corr, fitted_corr))
        print(
            f"{path.name}: n={fit.used_frame_count} width={fit.width_scale:.3f} "
            f"depth={fit.depth_scale:.3f} rms {fit.rigid_rms_before_px:.2f}->"
            f"{fit.rigid_rms_after_px:.2f}px  |err|~|yaw| corr {canonical_corr:.2f}->"
            f"{fitted_corr:.2f}"
        )

    if len(results) >= 2:
        widths = [r[1].width_scale for r in results]
        depths = [r[1].depth_scale for r in results]
        print(f"\n{len(results)} sessions compared.")
        print(f"width_scale: range {min(widths):.3f}-{max(widths):.3f}")
        print(f"depth_scale: range {min(depths):.3f}-{max(depths):.3f}")


if __name__ == "__main__":
    main()
