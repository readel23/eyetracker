"""Experimental joint (bundle-adjustment) intrinsics fit.

`automatic_intrinsics.py`'s existing solver fits focal length from
`cv2.calibrateCameraExtended` on multi-view landmarks, then *separately*
measures personal_face_scale from an eye-corner/iris pixel ratio and applies
it as a fixed pre-processing scale on the object points before the fit. The
two quantities never see each other's uncertainty.

Motivation for a joint fit instead: four same-day sessions recorded
2026-08-20, all with the >=60mm near/far depth coverage
AutomaticIntrinsicsSession now requires, still showed fx swinging
1475.5-1640.3px (~11%) with comparable fit quality (RMS 3.8-4.4px) and
comparable depth spread (63-70mm) -- see docs/RESEARCH_LOG.md. Adequate
depth data did not fix run-to-run focal-length stability, which argues the
degeneracy is in how the existing solver separates focal length from
distance and object scale, not in a lack of depth diversity per se.

This module fits fx, fy, face_scale and every frame's own pose jointly in
one nonlinear least-squares problem, with iris diameter entering as a soft
physical prior (weighted by its ~3.5% population uncertainty) rather than a
fixed pre-processing ratio -- so a frame whose landmarks disagree with its
iris measurement can pull the joint solution rather than one silently
overriding the other.

Deliberately NOT integrated into the live pipeline. This is an offline
comparison tool: see scripts/compare_intrinsics_ba.py, which runs both
solvers against every recorded session and reports the physical-consistency
metrics (tape-measured distance, cross-session face_scale stability, gaze
accuracy) the user asked to judge by -- not reprojection RMS, which a joint
fit with more free parameters can trivially shrink without being more
correct. Do not wire this into automatic_intrinsics.py's callers unless
that comparison shows a real, measured improvement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    _intrinsics_model_points,
    _rigid_model_points,
    personal_face_scale,
)
from eyetracker.vision.face_model import IRIS_DIAMETER_MM
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

# Same anatomical reference used by personal_face_scale() to anchor the
# scale measurement: the midpoint of the two eye-corner pairs, offset by
# +/- half the iris diameter along the model's local X axis. Kept in sync
# with automatic_intrinsics._EYE_CORNER_PAIRS by construction (both index
# positions 3-6 of the same MODEL_POINTS ordering).
_EYE_CORNER_ROWS = (3, 4, 5, 6)
# Iris diameter is not a fixed constant: population studies put the horizontal
# visible-iris diameter at 11.7mm +/- ~0.4mm (~3.5% relative SD). Treating it
# as a hard constraint would let one noisy iris measurement silently distort
# the whole joint fit; weighting its residual by this uncertainty lets the
# optimizer down-weight it exactly as much as the physical measurement
# itself is uncertain, the way any other soft prior in a bundle adjustment
# is handled.
_IRIS_RELATIVE_UNCERTAINTY = 0.035


# personal_face_scale measures ONLY the eye-corner/iris region
# (_EYE_CORNER_ROWS). eyetracker/vision/head_pose.py applying that same
# scale to the whole 11-point model, including RIGID_POINT_POSITIONS (nose,
# forehead, temples, cheeks), was measured on a real session
# (docs/RESEARCH_LOG.md, "Stop extrapolating eye-corner face_scale onto the
# nose/forehead/temple/cheek pose solve") to take a solved LIVE-TRACKING
# distance from +0.1% of a tape measurement to -12/-19% off, and was
# reverted there. Tried the same non-uniform scaling here (rigid rows
# canonical, eye region scaled) on the theory that a joint bundle-adjustment
# fit would have the same problem -- it made real-session results
# measurably *worse*, not better: distance error widened from -5.9/-14.2%
# (uniform, i.e. what is used below) to -33/-39% across the same five
# sessions, and the rigid-subset reprojection RMS simultaneously *improved*
# (2.1-3.1px vs 2.6-3.3px) -- a textbook sign of the optimizer exploiting
# the extra degree of freedom to fit noise rather than converging to a more
# correct answer, exactly what the user's own evaluation criteria (judge by
# physical consistency, not reprojection RMS) exists to catch. The two
# contexts are not equivalent: in head_pose.py, fx/fy are already fixed by a
# separate prior fit, so a wrong non-uniform-scale assumption can only bias
# the pose it is solving for. Here, fx/fy/face_scale/every frame's pose are
# all free simultaneously, and a wrong two-region assumption about *where*
# scale applies gives the optimizer a new way to trade views against each
# other that a uniform scale does not. Left uniform; see
# docs/RESEARCH_LOG.md for the full comparison.
def _scaled_model_points(face_scale: float) -> NDArray[np.float64]:
    return _intrinsics_model_points() * face_scale


@dataclass(frozen=True, slots=True)
class BundleAdjustmentResult:
    matrix: NDArray[np.float64]
    face_scale: float
    rvecs: NDArray[np.float64]  # (N, 3)
    tvecs: NDArray[np.float64]  # (N, 3)
    used_indices: NDArray[np.intp]  # index into the input `observations` list
    rigid_rms_px: float
    rigid_p95_px: float
    iris_residual_rms: float  # dimensionless (residual / uncertainty), NaN if no iris evidence
    iris_observation_count: int
    reprojection_rms_px: float  # all 11 points, for comparison with the old solver's own rms
    converged: bool
    cost: float
    iterations: int


def _iris_endpoints_model(face_scale: float) -> NDArray[np.float64]:
    """Position scales with the face (it's part of the user's own skull
    geometry); the diameter itself does not. Iris diameter is the fixed
    anatomical yardstick face_scale is measured against in the first place
    (personal_face_scale()'s docstring) -- scaling it by face_scale here
    would make the "ruler" grow with the thing it measures, cancel out of
    the residual, and silently destroy the entire reason this constraint
    exists. Verified against test_bundle_adjustment_recovers_known_focal_
    length_and_face_scale_with_real_depth, which failed loudly (recovered
    1.26 instead of the true 1.10) until this was fixed.
    """
    model = SolvePnPHeadPoseEstimator.MODEL_POINTS
    centre = (
        np.asarray(
            [
                0.0,
                float(model[list(_EYE_CORNER_ROWS), 1].mean()),
                float(model[list(_EYE_CORNER_ROWS), 2].mean()),
            ]
        )
        * face_scale
    )
    half_iris = IRIS_DIAMETER_MM / 2.0
    return np.asarray([centre + [half_iris, 0.0, 0.0], centre - [half_iris, 0.0, 0.0]])


def _residuals(
    params: NDArray[np.float64],
    image_points: NDArray[np.float64],  # (N, 11, 2)
    iris_px: NDArray[np.float64],  # (N,), NaN where absent
    cx: float,
    cy: float,
    n: int,
) -> NDArray[np.float64]:
    fx, fy, face_scale = params[0], params[1], params[2]
    poses = params[3:].reshape(n, 6)
    model_points = _scaled_model_points(face_scale)
    matrix = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    residuals = np.empty((n, 11 * 2 + 1), dtype=np.float64)
    iris_endpoints = _iris_endpoints_model(face_scale)
    for i in range(n):
        rvec = poses[i, :3].reshape(3, 1)
        tvec = poses[i, 3:].reshape(3, 1)
        projected, _ = cv2.projectPoints(model_points, rvec, tvec, matrix, np.zeros(5))
        residuals[i, :22] = (projected.reshape(11, 2) - image_points[i]).reshape(-1)
        if math.isfinite(iris_px[i]):
            iris_2d, _ = cv2.projectPoints(iris_endpoints, rvec, tvec, matrix, np.zeros(5))
            iris_2d = iris_2d.reshape(2, 2)
            predicted = float(np.linalg.norm(iris_2d[0] - iris_2d[1]))
            uncertainty = max(_IRIS_RELATIVE_UNCERTAINTY * iris_px[i], 1e-6)
            residuals[i, 22] = (predicted - iris_px[i]) / uncertainty
        else:
            residuals[i, 22] = 0.0
    return residuals.reshape(-1)


def fit_intrinsics_bundle_adjustment(
    observations: list[IntrinsicsObservation],
    image_size: tuple[int, int],
    *,
    max_nfev: int = 200,
) -> BundleAdjustmentResult:
    """Joint least-squares fit of fx, fy, face_scale, and every frame's pose.

    Raises ValueError if there are too few observations or none carry usable
    iris evidence (the whole point of this solver is the joint iris
    constraint; without it, it degenerates to a slower re-implementation of
    the existing solver and should not be used in its place).
    """
    width, height = image_size
    usable = [
        (index, item)
        for index, item in enumerate(observations)
        if np.all(np.isfinite(item.landmark_points_px))
    ]
    if len(usable) < 20:
        raise ValueError("bundle adjustment needs at least 20 usable observations")
    used_indices = np.asarray([index for index, _ in usable], dtype=np.intp)
    items = [item for _, item in usable]
    n = len(items)

    scale = personal_face_scale(items)
    if scale is None:
        raise ValueError(
            "bundle adjustment requires iris evidence (personal_face_scale returned None); "
            "the joint iris constraint is this solver's entire reason to exist"
        )

    # Warm start from the existing solver: same object-point scale, same
    # CALIB_FIX_PRINCIPAL_POINT/no-distortion assumptions (see
    # automatic_intrinsics._fit_pinhole for the reasoning behind both,
    # re-derived here rather than imported since this stays a fully separate
    # code path per the experimental-only intent above).
    object_points = [_scaled_model_points(scale).astype(np.float32) for _ in items]
    image_points_list = [np.asarray(item.landmark_points_px, dtype=np.float32) for item in items]
    focal_guess = float(max(width, height))
    initial_matrix = np.asarray(
        [[focal_guess, 0.0, width / 2.0], [0.0, focal_guess, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    _, warm_matrix, _, warm_rvecs, warm_tvecs, *_ = cv2.calibrateCameraExtended(
        object_points, image_points_list, image_size, initial_matrix, np.zeros(5), flags=flags
    )

    cx, cy = width / 2.0, height / 2.0
    x0 = np.empty(3 + 6 * n, dtype=np.float64)
    x0[0] = warm_matrix[0, 0]
    x0[1] = warm_matrix[1, 1]
    x0[2] = scale
    for i in range(n):
        x0[3 + 6 * i : 3 + 6 * i + 3] = warm_rvecs[i].reshape(-1)
        x0[3 + 6 * i + 3 : 3 + 6 * i + 6] = warm_tvecs[i].reshape(-1)

    image_points_arr = np.asarray(
        [np.asarray(item.landmark_points_px, dtype=np.float64) for item in items]
    )
    iris_px = np.asarray(
        [item.iris_diameter_px if item.iris_diameter_px > 0 else math.nan for item in items],
        dtype=np.float64,
    )
    if not np.any(np.isfinite(iris_px)):
        raise ValueError("bundle adjustment requires at least one observation with iris evidence")

    # Unconstrained TRF found a real runaway solution on synthetic data
    # (fx -> 3.4e10) from a good warm start, for a face_scale/fx combination
    # only slightly different from one that converged cleanly -- bundle
    # adjustment without physical bounds is a known way to reach a
    # degenerate optimum where an extreme focal length and an extreme scale
    # or pose cancel out in the residual. Bounds matching the plausibility
    # checks automatic_intrinsics.py already applies post-hoc
    # (implausible-focal-length / _PLAUSIBLE_SCALE_RANGE) keep the search in
    # the physically sane region throughout instead of only checking after.
    focal_bound = (0.3 * max(width, height), 5.0 * max(width, height))
    lower = np.full(3 + 6 * n, -np.inf)
    upper = np.full(3 + 6 * n, np.inf)
    lower[0], upper[0] = focal_bound
    lower[1], upper[1] = focal_bound
    lower[2], upper[2] = 0.5, 2.0  # face_scale
    for i in range(n):
        # tz only: a runaway focal length pairs with a runaway distance, not
        # with rotation or lateral position, so only tz needs a physical
        # floor/ceiling here.
        lower[3 + 6 * i + 5] = 50.0
        upper[3 + 6 * i + 5] = 5000.0

    result = least_squares(
        _residuals,
        x0,
        args=(image_points_arr, iris_px, cx, cy, n),
        loss="soft_l1",
        f_scale=3.0,  # ~typical single-point reprojection residual, px
        max_nfev=max_nfev,
        method="trf",
        bounds=(lower, upper),
    )

    fx, fy, face_scale = result.x[0], result.x[1], result.x[2]
    poses = result.x[3:].reshape(n, 6)
    matrix = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    rigid_model = _rigid_model_points() * face_scale
    rigid_positions = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
    rigid_errors = []
    for i in range(n):
        rvec = poses[i, :3].reshape(3, 1)
        tvec = poses[i, 3:].reshape(3, 1)
        projected, _ = cv2.projectPoints(rigid_model, rvec, tvec, matrix, np.zeros(5))
        diff = projected.reshape(-1, 2) - image_points_arr[i, rigid_positions]
        rigid_errors.append(np.linalg.norm(diff, axis=1))
    rigid_errors = np.concatenate(rigid_errors)

    raw_residuals = _residuals(result.x, image_points_arr, iris_px, cx, cy, n).reshape(n, 23)
    reprojection_rms = float(np.sqrt(np.mean(raw_residuals[:, :22] ** 2)))
    iris_mask = np.isfinite(iris_px)
    iris_residual_rms = (
        float(np.sqrt(np.mean(raw_residuals[iris_mask, 22] ** 2))) if iris_mask.any() else math.nan
    )

    return BundleAdjustmentResult(
        matrix=matrix,
        face_scale=float(face_scale),
        rvecs=poses[:, :3].copy(),
        tvecs=poses[:, 3:].copy(),
        used_indices=used_indices,
        rigid_rms_px=float(np.sqrt(np.mean(rigid_errors**2))),
        rigid_p95_px=float(np.percentile(rigid_errors, 95)),
        iris_residual_rms=iris_residual_rms,
        iris_observation_count=int(iris_mask.sum()),
        reprojection_rms_px=reprojection_rms,
        converged=bool(result.success),
        cost=float(result.cost),
        iterations=int(result.nfev),
    )
