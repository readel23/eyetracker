"""Fit this user's rigid head-pose anchors instead of assuming a canonical face.

`SolvePnPHeadPoseEstimator` solves head pose against six rigid points taken
from MediaPipe's canonical metric mesh: nose tip, forehead, two temples and
two cheeks. That mesh is an average face, and nobody's skull is the average.
solvePnP does not report the mismatch -- it absorbs it into the pose, biasing
rotation by an amount that changes as the head turns.

That bias matters twice over. The pose orients the gaze ray, and it also
builds the ETH-XGaze normalization warp, so a wrong pose hands the network a
crop rotated and scaled wrong. Measured on this project's own recordings,
personalizing the anchors halves mean reprojection error (1.75 -> 0.92 px on
an image dataset; 1.62 -> 0.81, 1.41 -> 0.91 and 1.24 -> 0.74 across three
sessions of pose-stage frames) and moves the pose by 0.8-2.0 degrees of
rotation-dependent yaw. At 52 px per degree on a 27-inch 2K panel at 700 mm
that brackets the whole head-motion error, and re-inferring the recorded
frames under both poses improved gaze on 64% of held-out frames
(docs/RESEARCH_LOG.md, Findings 30 and 31).

It also explains why no correction ever fixed this. A pose error that moves
with the landmark configuration -- expression, lighting, detector noise -- is
not a function of the pose *value*, so nothing fitted on measured head pose
can remove it. The pose has to be made right.

The fit alternates two steps that each have a closed form: solve every
frame's pose against the current anchors, then take one Gauss-Newton step on
the anchors against the current poses. Shape and pose are separable only
because the frames span real rotation -- at a single pose any anchor error
can be re-absorbed as a pose error -- which is why `MINIMUM_*_SPREAD_DEG`
below are requirements rather than preferences.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

# Below this the anchors are not identifiable: shape and pose trade off
# freely, and the fit will happily explain rotation with geometry.
MINIMUM_FRAMES = 120
MINIMUM_YAW_SPREAD_DEG = 12.0
MINIMUM_PITCH_SPREAD_DEG = 8.0
# The four temple and cheek anchors landed 1.5-2.1 mm from canonical with
# 0.8-1.0 mm of scatter between independent sessions, and the least stable,
# the nose tip, at 3.4 mm. A solution that moves an anchor much further than
# that is not measuring a face; it is absorbing a landmark or intrinsics
# failure, so the whole fit is refused rather than partially trusted.
MAXIMUM_DISPLACEMENT_MM = 12.0
DEFAULT_ROUNDS = 12
# Measured on a live session and switched off. Two back-to-back
# calibrations, the second running on anchors fitted by the first, moved the
# pose stage's worst head-direction error from 77 px to 485 px -- a right
# turn alone went 97 -> 488 px -- and the head-movement refinement went from
# passing bidirectional validation to failing it outright. Reprojection
# improved exactly as predicted (1.49 -> 0.90 px) while gaze got far worse,
# which is the same trap the earlier width/depth-scale attempt fell into and
# which this log warned about: the temple and cheek landmarks track a
# silhouette that slides across the skull as the head turns, so a rigid
# anchor fitted to them buys reprojection by absorbing a viewing-angle
# effect into geometry, and the pose pays for it. Reprojection is not a
# proxy for pose accuracy.
#
# The fit still runs and is still reported, because the measurement itself is
# sound and worth keeping visible. It is simply not published to head-pose
# solving. See docs/RESEARCH_LOG.md, Finding 33.
APPLY_MEASURED_FACE_MODEL = False
_RIGID = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
CANONICAL_ANCHORS = SolvePnPHeadPoseEstimator.MODEL_POINTS[_RIGID]


@dataclass(frozen=True, slots=True)
class PersonalizedAnchors:
    """Fitted rigid anchors, with the evidence for accepting them."""

    model_points: NDArray[np.float64]
    reprojection_before_px: float
    reprojection_after_px: float
    frame_count: int
    yaw_spread_deg: float
    pitch_spread_deg: float

    @property
    def displacement_mm(self) -> NDArray[np.float64]:
        return np.linalg.norm(self.model_points - CANONICAL_ANCHORS, axis=1)

    @property
    def improvement_ratio(self) -> float:
        if self.reprojection_before_px <= 0.0:
            return 1.0
        return self.reprojection_after_px / self.reprojection_before_px


def _solve_pose(
    model_points: NDArray[np.float64],
    image_points: NDArray[np.float64],
    camera_matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    success, rotation, translation = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        np.zeros((3, 1), dtype=np.float64),
        np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None
    rotation, translation = cv2.solvePnPRefineLM(
        model_points, image_points, camera_matrix, distortion, rotation, translation
    )
    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        return None
    if float(translation[2, 0]) <= 1.0:
        return None
    return rotation, translation


def _reprojection_px(
    model_points: NDArray[np.float64],
    poses: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    observations: list[NDArray[np.float64]],
    camera_matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
) -> float:
    errors: list[float] = []
    for (rotation, translation), points in zip(poses, observations, strict=True):
        projected, _ = cv2.projectPoints(
            model_points, rotation, translation, camera_matrix, distortion
        )
        errors.append(float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - points, axis=1))))
    return float(np.mean(errors)) if errors else float("nan")


def _gauss_newton_step(
    model_points: NDArray[np.float64],
    poses: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    observations: list[NDArray[np.float64]],
    camera_matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """One step per anchor, pooled over every frame that sees it."""
    focal_x, focal_y = float(camera_matrix[0, 0]), float(camera_matrix[1, 1])
    centre_x, centre_y = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
    updated = model_points.copy()
    for index in range(len(model_points)):
        normal = np.zeros((3, 3), dtype=np.float64)
        gradient = np.zeros(3, dtype=np.float64)
        for (rotation, translation), points in zip(poses, observations, strict=True):
            matrix, _ = cv2.Rodrigues(rotation)
            camera_point = matrix @ model_points[index] + translation.reshape(3)
            depth = float(camera_point[2])
            if depth <= 1.0:
                continue
            projected = np.asarray(
                [
                    focal_x * camera_point[0] / depth + centre_x,
                    focal_y * camera_point[1] / depth + centre_y,
                ],
                dtype=np.float64,
            )
            jacobian = (
                np.asarray(
                    [
                        [focal_x / depth, 0.0, -focal_x * camera_point[0] / depth**2],
                        [0.0, focal_y / depth, -focal_y * camera_point[1] / depth**2],
                    ],
                    dtype=np.float64,
                )
                @ matrix
            )
            normal += jacobian.T @ jacobian
            gradient += jacobian.T @ (points[index] - projected)
        updated[index] = model_points[index] + np.linalg.solve(normal + np.eye(3) * 1e-6, gradient)
    return updated


def _pin_gauge(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Remove the rigid motion and scale that anchors and poses share.

    Without this the solve wanders: any rotation applied to every anchor can
    be undone by rotating every pose, so the residual never notices. Aligning
    back onto the canonical mesh each round fixes those seven directions and
    leaves shape -- the only part that is actually observable -- free.
    """
    source = points - points.mean(axis=0)
    target = CANONICAL_ANCHORS - CANONICAL_ANCHORS.mean(axis=0)
    left, singular, right = np.linalg.svd(source.T @ target)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    denominator = float(np.sum(source**2))
    if denominator <= 0.0:
        return points
    scale = float(np.sum(singular)) / denominator
    return (source @ rotation) * scale + CANONICAL_ANCHORS.mean(axis=0)


def personalize_rigid_anchors(
    landmark_points_px: NDArray[np.float64],
    camera_matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
    *,
    rounds: int = DEFAULT_ROUNDS,
) -> PersonalizedAnchors | None:
    """Fit the six rigid anchors to one person, or return None if unidentifiable.

    `landmark_points_px` is the stored head-pose evidence, shaped
    (frames, 11, 2) in the same landmark order as
    `SolvePnPHeadPoseEstimator.LANDMARK_INDICES`.
    """
    points = np.asarray(landmark_points_px, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES), 2):
        raise ValueError("landmark evidence must be shaped (frames, 11, 2)")
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1, 1)

    observations = [row[_RIGID] for row in points if np.all(np.isfinite(row))]
    if len(observations) < MINIMUM_FRAMES:
        return None

    solved = [
        _solve_pose(CANONICAL_ANCHORS, frame, camera_matrix, distortion) for frame in observations
    ]
    keep = [index for index, pose in enumerate(solved) if pose is not None]
    if len(keep) < MINIMUM_FRAMES:
        return None
    observations = [observations[index] for index in keep]
    poses = [solved[index] for index in keep]

    angles = np.asarray(
        [cv2.RQDecomp3x3(cv2.Rodrigues(rotation)[0])[0] for rotation, _ in poses], dtype=np.float64
    )
    yaw_spread = float(np.percentile(angles[:, 1], 95) - np.percentile(angles[:, 1], 5))
    pitch_spread = float(np.percentile(angles[:, 0], 95) - np.percentile(angles[:, 0], 5))
    if yaw_spread < MINIMUM_YAW_SPREAD_DEG or pitch_spread < MINIMUM_PITCH_SPREAD_DEG:
        return None

    before = _reprojection_px(CANONICAL_ANCHORS, poses, observations, camera_matrix, distortion)
    anchors = CANONICAL_ANCHORS.copy()
    for _ in range(max(1, rounds)):
        anchors = _pin_gauge(_gauss_newton_step(anchors, poses, observations, camera_matrix))
        if not np.all(np.isfinite(anchors)):
            return None
        refreshed = [
            _solve_pose(anchors, frame, camera_matrix, distortion) for frame in observations
        ]
        if any(pose is None for pose in refreshed):
            return None
        poses = refreshed

    after = _reprojection_px(anchors, poses, observations, camera_matrix, distortion)
    if not np.isfinite(after) or after >= before:
        return None
    if float(np.max(np.linalg.norm(anchors - CANONICAL_ANCHORS, axis=1))) > MAXIMUM_DISPLACEMENT_MM:
        return None
    return PersonalizedAnchors(
        model_points=anchors,
        reprojection_before_px=before,
        reprojection_after_px=after,
        frame_count=len(observations),
        yaw_spread_deg=yaw_spread,
        pitch_spread_deg=pitch_spread,
    )
