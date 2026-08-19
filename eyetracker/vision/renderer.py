from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.gaze.models import GazePrediction
from eyetracker.vision.models import EyeObservation, FaceObservation, HeadPose

LANDMARK_COLOR = (109, 231, 190)
LEFT_EYE_COLOR = (255, 191, 105)
RIGHT_EYE_COLOR = (122, 162, 255)
GAZE_COLOR = (68, 255, 255)


def _draw_eye_box(
    image: NDArray[np.uint8], eye: EyeObservation | None, color: tuple[int, int, int]
) -> None:
    if eye is None:
        return
    x1, y1, x2, y2 = eye.bounding_box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)


def _camera_parameters(
    image_size: tuple[int, int], intrinsics: CameraIntrinsics | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    width, height = image_size
    if intrinsics is not None:
        scaled = intrinsics.scaled(width, height)
        return scaled.matrix, scaled.distortion
    focal = float(max(width, height))
    matrix = np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return matrix, np.zeros(4, dtype=np.float64)


def _draw_pose_axes(
    image: NDArray[np.uint8],
    face: FaceObservation,
    pose: HeadPose,
    intrinsics: CameraIntrinsics | None,
) -> None:
    if pose.rotation_vector is None or pose.translation_vector is None:
        return
    height, width = image.shape[:2]
    camera, distortion = _camera_parameters((width, height), intrinsics)
    axes = np.asarray([[0, 0, 0], [45, 0, 0], [0, 45, 0], [0, 0, 45]], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        axes, pose.rotation_vector, pose.translation_vector, camera, distortion
    )
    origin, x_axis, y_axis, z_axis = projected.reshape(-1, 2).astype(int)
    cv2.line(image, tuple(origin), tuple(x_axis), (80, 80, 255), 3, cv2.LINE_AA)
    cv2.line(image, tuple(origin), tuple(y_axis), (90, 230, 120), 3, cv2.LINE_AA)
    cv2.line(image, tuple(origin), tuple(z_axis), (255, 180, 80), 3, cv2.LINE_AA)


def _project_camera_point(
    point: NDArray[np.float64],
    image_size: tuple[int, int],
    intrinsics: CameraIntrinsics | None,
) -> tuple[int, int] | None:
    width, height = image_size
    z = point[2]
    if z <= 1e-6:
        return None
    camera, distortion = _camera_parameters((width, height), intrinsics)
    projected, _ = cv2.projectPoints(
        point.reshape(1, 3), np.zeros(3), np.zeros(3), camera, distortion
    )
    projected_x, projected_y = projected.reshape(2)
    return round(float(projected_x)), round(float(projected_y))


def _draw_gaze_vector(
    image: NDArray[np.uint8],
    gaze: GazePrediction | None,
    intrinsics: CameraIntrinsics | None,
) -> None:
    if gaze is None:
        return
    height, width = image.shape[:2]
    start = _project_camera_point(gaze.ray.origin, (width, height), intrinsics)
    end_3d = gaze.ray.origin + gaze.ray.direction * 140.0
    end = _project_camera_point(end_3d, (width, height), intrinsics)
    if start is None or end is None:
        return
    cv2.arrowedLine(image, start, end, GAZE_COLOR, 4, cv2.LINE_AA, tipLength=0.18)
    cv2.putText(
        image,
        "GAZE",
        (start[0] + 8, start[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        GAZE_COLOR,
        2,
        cv2.LINE_AA,
    )


def render_debug_frame(
    image_bgr: NDArray[np.uint8],
    face: FaceObservation | None,
    pose: HeadPose,
    left_eye: EyeObservation | None,
    right_eye: EyeObservation | None,
    gaze: GazePrediction | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> NDArray[np.uint8]:
    output = image_bgr.copy()
    if face is None:
        cv2.putText(
            output,
            "FACE NOT FOUND",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (80, 80, 255),
            2,
            cv2.LINE_AA,
        )
        return output
    for x, y in face.landmarks_pixels[:, :2].astype(int):
        if 0 <= x < output.shape[1] and 0 <= y < output.shape[0]:
            cv2.circle(output, (x, y), 1, LANDMARK_COLOR, -1, cv2.LINE_AA)
    _draw_eye_box(output, left_eye, LEFT_EYE_COLOR)
    _draw_eye_box(output, right_eye, RIGHT_EYE_COLOR)
    _draw_pose_axes(output, face, pose, intrinsics)
    _draw_gaze_vector(output, gaze, intrinsics)
    return output
