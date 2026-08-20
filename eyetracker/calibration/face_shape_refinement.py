"""Experimental personalized face-shape refinement for live head-pose
tracking (head_pose.py's RIGID_POINT_POSITIONS solve).

Motivation: the rigid nose/forehead/temple/cheek subset used for every live
solvePnP call assumes the canonical MediaPipe face model's proportions.
personal_face_scale (automatic_intrinsics.py) measures a scale correction
but only for the eye-corner region, and applying it to the rigid subset was
already tried and measured to make live distance worse (docs/RESEARCH_LOG.md,
"Stop extrapolating eye-corner face_scale onto the nose/forehead/temple/
cheek pose solve"). This module asks a narrower, better-conditioned
question instead: are this user's rigid-point proportions -- specifically
head *width* (temple-to-temple, cheek-to-cheek) and *depth* (how far back
the temples/cheeks sit relative to the nose tip) -- different enough from
canonical to matter, using much more data than a single intrinsics capture
to constrain the answer.

Deliberately only 2 free shape parameters (width_scale, depth_scale),
learned from the *whole session's* recorded landmarks (typically 1000+
frames across calibration/pose-benchmark/validation, not just the ~36-frame
intrinsics capture) via profile/nested optimization: for any candidate
(width_scale, depth_scale), every frame's own pose is solved directly with
cv2.solvePnP (fast, closed-form-ish, not a free optimization parameter), and
the 2 shape parameters are the only thing scipy.optimize.least_squares
actually searches over. This keeps the free-parameter count far below the
observation count -- the opposite of the two-region intrinsics-fit variant
that was tried and rejected in intrinsics_bundle_adjustment.py for
overfitting with comparable parameters-to-data ratio.

fx/fy/cx/cy and the eye-corner face_scale are both treated as fixed, already
-measured inputs, not re-fit here -- this module answers one narrow
question (rigid-subset shape) at a time, not everything at once.

Deliberately NOT integrated into head_pose.py. See
scripts/compare_face_shape_refinement.py for the real-data comparison this
needs before any such integration is considered, per the same physical-
consistency-over-RMS discipline used for the (rejected) intrinsics bundle
adjustment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

_RIGID_POSITIONS = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
_RIGID_MODEL_MM = SolvePnPHeadPoseEstimator.MODEL_POINTS[_RIGID_POSITIONS]
# Physically plausible range for an adult head's width/depth relative to
# the canonical model -- matches automatic_intrinsics._PLAUSIBLE_SCALE_RANGE,
# the existing bound for the analogous (eye-region) scale measurement.
_SCALE_BOUNDS = (0.75, 1.35)


@dataclass(frozen=True, slots=True)
class RigidShapeFit:
    width_scale: float
    depth_scale: float
    rigid_rms_before_px: float
    rigid_rms_after_px: float
    used_frame_count: int
    converged: bool


def _scaled_rigid_model(width_scale: float, depth_scale: float) -> NDArray[np.float64]:
    return _RIGID_MODEL_MM * np.asarray([width_scale, 1.0, depth_scale])


def _solve_frame_pose(
    model_points: NDArray[np.float64],
    image_points: NDArray[np.float64],
    matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    ok, rvec, tvec = cv2.solvePnP(
        model_points,
        image_points,
        matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    return rvec, tvec


def _residuals(
    params: NDArray[np.float64],
    image_points_list: list[NDArray[np.float64]],
    matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
    fixed_depth_scale: float | None,
) -> NDArray[np.float64]:
    if fixed_depth_scale is None:
        width_scale, depth_scale = params
    else:
        width_scale = params[0]
        depth_scale = fixed_depth_scale
    model_points = _scaled_rigid_model(width_scale, depth_scale)
    all_residuals = []
    for image_points in image_points_list:
        solved = _solve_frame_pose(model_points, image_points, matrix, distortion)
        if solved is None:
            all_residuals.append(np.zeros(len(_RIGID_POSITIONS) * 2))
            continue
        rvec, tvec = solved
        projected, _ = cv2.projectPoints(model_points, rvec, tvec, matrix, distortion)
        all_residuals.append((projected.reshape(-1, 2) - image_points).reshape(-1))
    return np.concatenate(all_residuals)


def fit_rigid_shape_scales(
    landmark_points_px: list[NDArray[np.float64]],
    matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
    *,
    fit_depth: bool = True,
) -> RigidShapeFit:
    """Fit width_scale (and, unless `fit_depth=False`, depth_scale) from
    every frame's own full 11-point landmarks (only the rigid subset's
    positions are used in the residual).

    `landmark_points_px` should span as much of the session as available
    (calibration + pose-benchmark + validation), not just the dedicated
    intrinsics capture -- see module docstring for why that matters for
    keeping this well-conditioned with only 1-2 free shape parameters.

    `fit_depth=False` holds depth_scale at 1.0 and fits width_scale alone.
    Real-session comparison (scripts/compare_face_shape_refinement.py)
    found depth_scale swinging 0.804-1.114 across 20 sessions (~28% spread)
    against width_scale's tight 0.962-1.017 (~5.5%) -- the same scale/
    distance degeneracy already documented for focal length (a uniform
    scale error is absorbed into each view's fitted translation.z) evidently
    also affects the Z-axis-only case without genuine, deliberate near/far
    diversity in the fitting data, which most of a session's combined
    training/pose/validation frames do not provide (unlike the dedicated
    intrinsics capture, which now requires it). Width, being an X-axis
    quantity mostly decoupled from that particular degeneracy, was stable
    without needing engineered depth diversity.
    """
    if len(landmark_points_px) < 50:
        raise ValueError(
            "face-shape refinement needs substantially more than the ~36-frame "
            "intrinsics capture to stay well-conditioned with per-frame poses "
            "solved independently; got too few frames"
        )
    image_points_list = [
        np.asarray(points, dtype=np.float64)[_RIGID_POSITIONS] for points in landmark_points_px
    ]

    baseline_model = _scaled_rigid_model(1.0, 1.0)
    baseline_errors = []
    for image_points in image_points_list:
        solved = _solve_frame_pose(baseline_model, image_points, matrix, distortion)
        if solved is None:
            continue
        rvec, tvec = solved
        projected, _ = cv2.projectPoints(baseline_model, rvec, tvec, matrix, distortion)
        baseline_errors.append(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1))
    rigid_rms_before = float(np.sqrt(np.mean(np.concatenate(baseline_errors) ** 2)))

    fixed_depth_scale = None if fit_depth else 1.0
    x0 = np.asarray([1.0, 1.0]) if fit_depth else np.asarray([1.0])
    bounds = (
        ([_SCALE_BOUNDS[0]] * 2, [_SCALE_BOUNDS[1]] * 2)
        if fit_depth
        else ([_SCALE_BOUNDS[0]], [_SCALE_BOUNDS[1]])
    )
    result = least_squares(
        _residuals,
        x0=x0,
        args=(image_points_list, matrix, distortion, fixed_depth_scale),
        bounds=bounds,
        loss="soft_l1",
        f_scale=3.0,
    )
    fitted_width = float(result.x[0])
    fitted_depth = float(result.x[1]) if fit_depth else 1.0

    fitted_model = _scaled_rigid_model(fitted_width, fitted_depth)
    fitted_errors = []
    for image_points in image_points_list:
        solved = _solve_frame_pose(fitted_model, image_points, matrix, distortion)
        if solved is None:
            continue
        rvec, tvec = solved
        projected, _ = cv2.projectPoints(fitted_model, rvec, tvec, matrix, distortion)
        fitted_errors.append(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1))
    rigid_rms_after = float(np.sqrt(np.mean(np.concatenate(fitted_errors) ** 2)))

    return RigidShapeFit(
        width_scale=fitted_width,
        depth_scale=fitted_depth,
        rigid_rms_before_px=rigid_rms_before,
        rigid_rms_after_px=rigid_rms_after,
        used_frame_count=len(image_points_list),
        converged=bool(result.success),
    )
