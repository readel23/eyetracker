"""Is the head pose itself wrong, because the face model is not this face?

Findings 26 and 29 closed the pose *correction*: two model families in two
different spaces stop at the same held-out floor, so nothing further can be
squeezed out of head pose as a predictor of screen error. But both of those
correct the network's output. The pose also builds the network's *input* --
the ETH-XGaze normalization warp is constructed from it, so a wrong pose
hands the network a crop that is rotated and scaled wrong, and the resulting
error is not something an output-space correction can undo.

The pose comes from solvePnP against six rigid anchors of MediaPipe's
canonical face: nose tip, forehead, two temples, two cheeks
(`SolvePnPHeadPoseEstimator`). That mesh is not this user's skull. A
mismatched model does not fail loudly -- solvePnP absorbs it into the pose,
biasing rotation in a way that grows with rotation, which is exactly the
signature the head-following runs show.

This asks the recorded dataset three questions:

  reproduce   does re-solving from the stored landmarks reproduce the pose
              stored with the frame, so the offline path is trustworthy
  structure   does reprojection error grow with head rotation, which is what
              a wrong model looks like
  personal    does personalizing the six anchors reduce it, and by how much
              does the pose then move

Personalization alternates two steps that each have a closed form: solve
every frame's pose against the current anchors, then Gauss-Newton the anchors
against the current poses. The joint problem has a seven-parameter gauge
freedom -- the anchors and the poses can absorb any rigid motion and scale
between them -- so after each anchor update the anchors are Procrustes-aligned
back onto the canonical model, with scale, which pins the gauge without
constraining shape.

`personalize` is importable, because the question this raises -- whether the
moved pose actually produces better gaze -- needs re-normalizing and
re-inferring the recorded frames (`check_renormalized_gaze.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "datasets" / "session_20260823_101118"
RIGID = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
LANDMARKS = SolvePnPHeadPoseEstimator.LANDMARK_INDICES[RIGID]
CANONICAL = SolvePnPHeadPoseEstimator.MODEL_POINTS[RIGID]
ROUNDS = 12


def solve_pose(model_points, image_points, camera_matrix, distortion):
    success, rotation, translation = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        np.zeros((3, 1)),
        np.asarray([[0.0], [0.0], [600.0]]),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None
    rotation, translation = cv2.solvePnPRefineLM(
        model_points, image_points, camera_matrix, distortion, rotation, translation
    )
    return rotation, translation


def reprojection(model_points, poses, observations, camera_matrix, distortion):
    errors = []
    for (rotation, translation), points in zip(poses, observations, strict=True):
        projected, _ = cv2.projectPoints(
            model_points, rotation, translation, camera_matrix, distortion
        )
        errors.append(np.linalg.norm(projected.reshape(-1, 2) - points, axis=1))
    return np.asarray(errors)


def update_anchors(model_points, poses, observations, camera_matrix):
    """One Gauss-Newton step per anchor, pooled over every frame."""
    focal_x, focal_y = camera_matrix[0, 0], camera_matrix[1, 1]
    centre_x, centre_y = camera_matrix[0, 2], camera_matrix[1, 2]
    updated = model_points.copy()
    for index in range(len(model_points)):
        normal = np.zeros((3, 3))
        gradient = np.zeros(3)
        for (rotation, translation), points in zip(poses, observations, strict=True):
            matrix, _ = cv2.Rodrigues(rotation)
            camera_point = matrix @ model_points[index] + translation.reshape(3)
            depth = camera_point[2]
            if depth <= 1.0:
                continue
            projected = np.asarray(
                [
                    focal_x * camera_point[0] / depth + centre_x,
                    focal_y * camera_point[1] / depth + centre_y,
                ]
            )
            jacobian_point = np.asarray(
                [
                    [focal_x / depth, 0.0, -focal_x * camera_point[0] / depth**2],
                    [0.0, focal_y / depth, -focal_y * camera_point[1] / depth**2],
                ]
            )
            jacobian = jacobian_point @ matrix
            residual = points[index] - projected
            normal += jacobian.T @ jacobian
            gradient += jacobian.T @ residual
        updated[index] = model_points[index] + np.linalg.solve(normal + np.eye(3) * 1e-6, gradient)
    return updated


def procrustes_to(points, reference):
    """Pin the 7-dof gauge: rigid motion plus scale back onto the canonical mesh."""
    source = points - points.mean(axis=0)
    target = reference - reference.mean(axis=0)
    u, singular, vt = np.linalg.svd(source.T @ target)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = float(np.sum(singular)) / float(np.sum(source**2))
    return (source @ rotation) * scale + reference.mean(axis=0)


def euler_of(poses):
    return np.asarray(
        [rotation_matrix_to_euler_degrees(cv2.Rodrigues(rotation)[0]) for rotation, _ in poses]
    )


def load_dataset(dataset: Path):
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    intrinsics = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    camera_matrix = np.asarray(intrinsics["matrix"], dtype=np.float64)
    distortion = np.asarray(intrinsics["distortion"], dtype=np.float64).reshape(-1, 1)
    observations, stored = [], []
    for path in sorted((dataset / "features").glob("*.npz")):
        with np.load(path, allow_pickle=True) as archive:
            observations.append(
                np.asarray(archive["landmarks_pixels"], dtype=np.float64)[LANDMARKS, :2]
            )
            stored.append(np.asarray(archive["head_rotation_vector"], dtype=np.float64))
    return metadata, camera_matrix, distortion, observations, stored


def personalize(observations, camera_matrix, distortion, rounds=ROUNDS):
    """Return `(anchors, canonical_poses, personal_poses, keep)` for usable frames."""
    solved = [solve_pose(CANONICAL, points, camera_matrix, distortion) for points in observations]
    keep = [index for index, pose in enumerate(solved) if pose is not None]
    observations = [observations[index] for index in keep]
    canonical_poses = [solved[index] for index in keep]

    anchors = CANONICAL.copy()
    poses = list(canonical_poses)
    for _ in range(rounds):
        anchors = procrustes_to(
            update_anchors(anchors, poses, observations, camera_matrix), CANONICAL
        )
        poses = [
            solve_pose(anchors, points, camera_matrix, distortion) or pose
            for points, pose in zip(observations, poses, strict=True)
        ]
    return anchors, canonical_poses, poses, keep


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    _, camera_matrix, distortion, observations, stored = load_dataset(dataset)
    print(f"{dataset.name}: {len(observations)} frames")

    anchors, canonical_poses, poses, keep = personalize(observations, camera_matrix, distortion)
    observations = [observations[index] for index in keep]
    stored = [stored[index] for index in keep]

    angles = euler_of(canonical_poses)
    stored_angles = np.asarray(
        [rotation_matrix_to_euler_degrees(cv2.Rodrigues(rotation)[0]) for rotation in stored]
    )
    difference = np.linalg.norm(angles - stored_angles, axis=1)
    print(
        f"  reproduces the stored pose to {np.median(difference):.2f} deg median, "
        f"{np.percentile(difference, 95):.2f} deg at p95"
    )

    yaw = np.abs(angles[:, 0] - np.median(angles[:, 0]))
    errors = reprojection(CANONICAL, canonical_poses, observations, camera_matrix, distortion)
    print(
        f"  canonical model: {errors.mean():.2f} px mean reprojection, "
        f"correlation with |yaw| {np.corrcoef(yaw, errors.mean(axis=1))[0, 1]:+.2f}"
    )
    personal_errors = reprojection(anchors, poses, observations, camera_matrix, distortion)
    print(
        f"  personalized  : {personal_errors.mean():.2f} px mean reprojection, "
        f"correlation with |yaw| {np.corrcoef(yaw, personal_errors.mean(axis=1))[0, 1]:+.2f}"
    )

    print("\n  anchor displacement from canonical, mm:")
    for index, name in enumerate(LANDMARKS):
        offset = anchors[index] - CANONICAL[index]
        print(
            f"    landmark {name:>4d}   {offset[0]:+7.2f} {offset[1]:+7.2f} {offset[2]:+7.2f}"
            f"   |{np.linalg.norm(offset):5.2f}|"
        )

    # A constant part of this shift is harmless: the personal calibration is
    # fitted after the pose and absorbs any fixed angular bias. Only the part
    # that varies with head rotation can be responsible for the head-motion
    # error, so the spread and the slope against yaw are what matter here.
    shift = euler_of(poses) - angles
    print("\n  pose shift caused by personalizing, degrees:")
    for index, axis in enumerate(("yaw", "pitch", "roll")):
        values = shift[:, index]
        spread = float(np.percentile(values, 95) - np.percentile(values, 5))
        slope = float(np.polyfit(angles[:, 0], values, 1)[0])
        print(
            f"    {axis:<6s} median {np.median(values):+6.2f}"
            f"   5-95 spread {spread:5.2f}"
            f"   per deg of yaw {slope:+6.3f}"
            f"   correlation with |yaw| {np.corrcoef(yaw, values)[0, 1]:+.2f}"
        )
    print(
        "\n  A fixed bias is absorbed by the personal calibration. The spread"
        "\n  and the per-degree slope are the only part that could explain the"
        "\n  head-motion error, so they are what this turns on."
    )


if __name__ == "__main__":
    main()
