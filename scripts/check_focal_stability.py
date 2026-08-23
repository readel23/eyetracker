"""Is the per-session focal length measuring the lens, or re-measuring noise?

The automatic face-pinhole solver runs fresh every calibration and returned
1374, 1567 and 1783 px on three sessions of the same fixed camera within
two days -- a 30% spread. The reported eye distance tracks it almost
exactly (639, 732, 837 mm), because focal length scales the entire metric
geometry: the solvePnP translation, the 3D ray origin, and the ETH-XGaze
normalization warp all move with it.

A lens does not change. So either the per-session estimate is noisy, in
which case pooling across sessions is a strict improvement, or something
real varies and pooling would be wrong.

The test: refit each session's own observations, then reproject those same
observations with the pooled median focal length from *other* sessions. If
the pooled value fits a session's data about as well as the session's own
fit does, the spread is estimation noise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    _fit_pinhole,
    _pose_diagnostics,
    personal_face_scale,
)

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def load(path):
    with np.load(path, allow_pickle=False) as a:
        if "intrinsics_landmark_points_px" not in a.files:
            return None
        points = np.asarray(a["intrinsics_landmark_points_px"], np.float64)
        if len(points) < 12:
            return None
        sizes = np.asarray(a["intrinsics_frame_sizes_px"])
        angles = np.asarray(a["intrinsics_initial_yaw_pitch_deg"], np.float64)
        centres = np.asarray(a["intrinsics_face_centers_normalized"], np.float64)
        iris = (
            np.asarray(a["intrinsics_iris_diameter_px"], np.float64)
            if "intrinsics_iris_diameter_px" in a.files
            else np.full(len(points), np.nan)
        )
        depth = (
            np.asarray(a["intrinsics_depth_mm"], np.float64)
            if "intrinsics_depth_mm" in a.files
            else np.full(len(points), np.nan)
        )
    return [
        IntrinsicsObservation(
            points[i],
            (int(sizes[i][0]), int(sizes[i][1])),
            float(angles[i][0]),
            float(angles[i][1]),
            centres[i],
            None,
            float(iris[i]),
            float(depth[i]),
        )
        for i in range(len(points))
    ], (int(sizes[0][0]), int(sizes[0][1]))


sessions = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    loaded = load(path)
    if loaded is None:
        continue
    observations, image_size = loaded
    scale = personal_face_scale(observations) or 1.0
    fit = _fit_pinhole(observations, image_size, scale)
    sessions.append((path.name, observations, image_size, scale, fit))

focals = np.asarray([float(fit.matrix[0, 0]) for *_, fit in sessions])
ratios = np.asarray([float(fit.matrix[0, 0] / fit.matrix[1, 1]) for *_, fit in sessions])
print(f"{len(sessions)} sessions of the same camera")
print(
    f"  own-fit fx: median {np.median(focals):6.0f} px, range "
    f"{focals.min():.0f}-{focals.max():.0f} ({np.ptp(focals) / np.median(focals):.0%} spread)"
)
print(f"  fx/fy     : median {np.median(ratios):.3f}, range {ratios.min():.3f}-{ratios.max():.3f}")

print(f"\n{'session':<42s}{'own fx':>8s}{'pooled fx':>11s}{'own rms':>9s}{'pooled rms':>12s}")
own_scores, pooled_scores = [], []
for index, (name, observations, image_size, scale, fit) in enumerate(sessions):
    others = [item for position, item in enumerate(sessions) if position != index]
    pooled = np.median([f.matrix[0, 0] for *_, f in others])
    pooled_ratio = np.median([f.matrix[0, 0] / f.matrix[1, 1] for *_, f in others])
    matrix = fit.matrix.copy()
    matrix[0, 0] = pooled
    matrix[1, 1] = pooled / pooled_ratio
    own_rms, _ = _pose_diagnostics(observations, fit.matrix, scale)
    pooled_rms, _ = _pose_diagnostics(observations, matrix, scale)
    own_scores.append(float(np.median(own_rms)))
    pooled_scores.append(float(np.median(pooled_rms)))
    print(
        f"{name:<42s}{float(fit.matrix[0, 0]):8.0f}{pooled:11.0f}"
        f"{own_scores[-1]:9.2f}{pooled_scores[-1]:12.2f}"
    )

own = np.asarray(own_scores)
pooled = np.asarray(pooled_scores)
print(
    f"\nheld-out pose reprojection, median over sessions:"
    f" own fit {np.median(own):.2f} px, pooled {np.median(pooled):.2f} px"
    f" ({np.median(pooled / own) - 1.0:+.1%})"
)
print(
    "A pooled value that fits each session about as well as its own estimate"
    "\nmeans the session-to-session spread is noise, and pooling removes it"
    "\nfor free."
)
