from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.interfaces import HeadPoseEstimator
from eyetracker.vision.models import FaceObservation, HeadPose, VisionResult

_MEDIAPIPE_TO_OPENCV = np.diag(np.asarray([1.0, -1.0, -1.0], dtype=np.float64))


@dataclass(frozen=True, slots=True)
class HeadPoseEvidence:
    """Numeric inputs and output of one solvePnP estimate.

    This deliberately excludes the camera image. Persisting the exact rigid
    landmark correspondences makes intrinsics, distance and coordinate-system
    regressions reproducible without retaining biometric imagery.
    """

    landmark_points_px: np.ndarray
    frame_size_px: tuple[int, int]
    rotation_vector: np.ndarray
    translation_vector_mm: np.ndarray
    confidence: float


def head_pose_evidence_from_result(result: VisionResult) -> HeadPoseEvidence | None:
    """Capture the exact numeric solvePnP evidence carried by a vision result."""
    if result.face is None:
        return None
    rotation = result.head_pose.rotation_vector
    translation = result.head_pose.translation_vector
    height, width = result.source_bgr.shape[:2]
    if (
        width <= 0
        or height <= 0
        or rotation is None
        or translation is None
        or result.face.landmarks_pixels.shape[0]
        <= int(SolvePnPHeadPoseEstimator.LANDMARK_INDICES.max())
    ):
        return None
    points = np.asarray(
        result.face.landmarks_pixels[SolvePnPHeadPoseEstimator.LANDMARK_INDICES, :2],
        dtype=np.float64,
    )
    rotation_vector = np.asarray(rotation, dtype=np.float64).reshape(-1)
    translation_vector = np.asarray(translation, dtype=np.float64).reshape(-1)
    if (
        points.shape != (len(SolvePnPHeadPoseEstimator.LANDMARK_INDICES), 2)
        or rotation_vector.shape != (3,)
        or translation_vector.shape != (3,)
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(rotation_vector))
        or not np.all(np.isfinite(translation_vector))
    ):
        return None
    return HeadPoseEvidence(
        points.copy(),
        (int(width), int(height)),
        rotation_vector.copy(),
        translation_vector.copy(),
        float(result.head_pose.confidence),
    )


def rotation_from_facial_transformation(
    transformation: np.ndarray | None,
) -> np.ndarray | None:
    """Convert MediaPipe's canonical-face pose rotation to OpenCV axes.

    MediaPipe's metric face space uses X right, Y up and a camera looking down
    negative Z. OpenCV uses X right, Y down and positive Z away from the lens.
    Both the canonical and runtime bases therefore receive the same axis flip.
    SVD removes the tiny scale/shear component sometimes present in the
    returned rigid transform.
    """
    if transformation is None:
        return None
    matrix = np.asarray(transformation, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None
    try:
        left, _, right = np.linalg.svd(matrix[:3, :3])
    except np.linalg.LinAlgError:
        return None
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    converted = _MEDIAPIPE_TO_OPENCV @ rotation @ _MEDIAPIPE_TO_OPENCV
    return converted if np.all(np.isfinite(converted)) else None


def _rotation_difference_degrees(left: np.ndarray, right: np.ndarray) -> float:
    relative = left.T @ right
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


class SolvePnPHeadPoseEstimator(HeadPoseEstimator):
    # Rigid forehead, eye-socket, temple and cheek landmarks. Lips are
    # intentionally excluded because speaking used to move the solvePnP pose.
    LANDMARK_INDICES = np.asarray([1, 10, 152, 33, 263, 133, 362, 127, 356, 234, 454])
    # Millimeter subset of MediaPipe's canonical 468-point metric face model,
    # expressed relative to landmark 1 in OpenCV camera axes.
    # Its axes match OpenCV camera coordinates: X right, Y down, Z forward.
    # Mixing this with the common legacy six-point model (Y up, Z toward the
    # camera) produces an apparently valid solvePnP solution rotated ~180 deg.
    MODEL_POINTS = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, -93.88643, 29.94069],
            [0.0, 82.76513, 32.11112],
            [-44.45859, -37.90856, 43.02182],
            [44.45859, -37.90856, 43.02182],
            [-18.56432, -37.12110, 37.17700],
            [18.56432, -37.12110, 37.17700],
            [-77.43095, -34.91864, 94.80771],
            [77.43095, -34.91864, 94.80771],
            [-76.64182, -17.99997, 99.11471],
            [76.64182, -17.99997, 99.11471],
        ],
        dtype=np.float64,
    )
    # Fit metric pose only to skull-stable anchors. Chin and eye-contour
    # points remain in HeadPoseEvidence for diagnostics, but must not pull the
    # rigid transform during blinks or because a person's proportions differ
    # from the canonical mesh. Automatic intrinsics shares this exact subset.
    RIGID_POINT_POSITIONS = np.asarray([0, 1, 7, 8, 9, 10], dtype=np.int64)
    MIN_RIGID_INLIERS = 5

    def __init__(self, intrinsics: CameraIntrinsics | None = None) -> None:
        self.intrinsics = intrinsics
        # This user's own rigid anchors, when they have been measured. The
        # canonical mesh is an average face, and solvePnP absorbs the
        # difference into the pose rather than reporting it -- see
        # vision/face_personalization.py. None means the canonical mesh.
        self.personal_model_points: np.ndarray | None = None

    @property
    def rigid_model_points(self) -> np.ndarray:
        if self.personal_model_points is not None:
            return self.personal_model_points
        return self.MODEL_POINTS[self.RIGID_POINT_POSITIONS]

    def estimate(self, face: FaceObservation, image_size: tuple[int, int]) -> HeadPose:
        width, height = image_size
        if face.landmarks_pixels.shape[0] <= int(self.LANDMARK_INDICES.max()):
            return HeadPose()
        evidence_points = face.landmarks_pixels[self.LANDMARK_INDICES, :2].astype(np.float64)
        # personal_face_scale (calibration.automatic_intrinsics) is measured
        # entirely from the eye-corner/iris pair -- LANDMARK_INDICES positions
        # 3-6, none of which are in RIGID_POINT_POSITIONS. Applying it here
        # was measured on a real session (docs/RESEARCH_LOG.md,
        # "acceptance gate was still calibrated..." entry's follow-up) to
        # assume the eye region's deviation from the canonical model transfers
        # to the nose/forehead/temple/cheek anchors solved below, which it
        # does not for this user: unscaled, this solve's distance matched a
        # tape measurement to +0.1%; scaled by the eye-derived factor, it was
        # -12 to -19% off. Left unscaled until a scale measured from these
        # specific rigid points, not the eye corners, exists.
        model_points = self.rigid_model_points
        image_points = evidence_points[self.RIGID_POINT_POSITIONS]
        if self.intrinsics is None:
            focal_length = float(max(width, height))
            camera_matrix = np.asarray(
                [
                    [focal_length, 0.0, width / 2.0],
                    [0.0, focal_length, height / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            distortion = np.zeros((4, 1), dtype=np.float64)
        else:
            scaled = self.intrinsics.scaled(width, height)
            camera_matrix = scaled.matrix
            distortion = scaled.distortion
        # Six-point iterative PnP can converge to the mirrored solution even
        # when reprojection error is small. Seed the physically expected pose:
        # an upright head roughly 600 mm in front of the camera.
        rotation_guess = np.zeros((3, 1), dtype=np.float64)
        translation_guess = np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64)
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
            model_points,
            image_points,
            camera_matrix,
            distortion,
            rotation_guess,
            translation_guess,
            useExtrinsicGuess=True,
            iterationsCount=100,
            reprojectionError=8.0,
            confidence=0.995,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success or inliers is None or len(inliers) < self.MIN_RIGID_INLIERS:
            return HeadPose()
        inlier_indices = inliers.reshape(-1)
        rotation_vector, translation_vector = cv2.solvePnPRefineLM(
            model_points[inlier_indices],
            image_points[inlier_indices],
            camera_matrix,
            distortion,
            rotation_vector,
            translation_vector,
        )
        if not np.all(np.isfinite(rotation_vector)) or not np.all(np.isfinite(translation_vector)):
            return HeadPose()
        if float(translation_vector[2, 0]) <= 1.0:
            return HeadPose()
        reprojected, _ = cv2.projectPoints(
            model_points,
            rotation_vector,
            translation_vector,
            camera_matrix,
            distortion,
        )
        reprojection_error = float(
            np.sqrt(np.mean(np.sum((reprojected.reshape(-1, 2) - image_points) ** 2, axis=1)))
        )
        fit_confidence = math.exp(-((reprojection_error / 16.0) ** 2))
        pnp_rotation, _ = cv2.Rodrigues(rotation_vector)
        facial_rotation = rotation_from_facial_transformation(face.transformation_matrix)
        # MediaPipe rotation remains a diagnostic consistency signal only.
        # Replacing R while keeping solvePnP's t creates a non-physical pose;
        # ETH-XGaze normalization and the 3D eye origin must use one R,t pair.
        rotation_matrix = pnp_rotation
        transform_agreement = (
            1.0
            if facial_rotation is None
            else math.exp(
                -((_rotation_difference_degrees(pnp_rotation, facial_rotation) / 35.0) ** 2)
            )
        )
        yaw, pitch, roll = rotation_matrix_to_euler_degrees(rotation_matrix)
        return HeadPose(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            tx=float(translation_vector[0, 0]),
            ty=float(translation_vector[1, 0]),
            tz=float(translation_vector[2, 0]),
            confidence=float(
                np.clip(
                    face.confidence
                    * fit_confidence
                    * transform_agreement
                    * (len(inlier_indices) / len(model_points)),
                    0.0,
                    1.0,
                )
            ),
            rotation_vector=rotation_vector,
            translation_vector=translation_vector,
        )
