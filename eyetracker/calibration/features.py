from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from eyetracker.gaze.models import GazePrediction
from eyetracker.screen.geometry import MonitorGeometry, ScreenPoint
from eyetracker.vision.models import EyeObservation, FaceObservation, HeadPose

APPEARANCE_EMBEDDING_SIZE = 512
APPEARANCE_FEATURE_NAMES = tuple(
    f"appearance_{index:03d}" for index in range(APPEARANCE_EMBEDDING_SIZE)
)

FEATURE_NAMES = (
    "gaze_yaw",
    "gaze_pitch",
    "gaze_vector_x",
    "gaze_vector_y",
    "gaze_vector_z",
    "head_yaw",
    "head_pitch",
    "head_roll",
    "head_x",
    "head_y",
    "head_z",
    "face_center_x_normalized",
    "face_center_y_normalized",
    "face_scale_normalized",
    "left_iris_x",
    "left_iris_y",
    "right_iris_x",
    "right_iris_y",
    "left_iris_lid_y",
    "right_iris_lid_y",
    "left_eye_openness",
    "right_eye_openness",
    "left_eye_confidence",
    "right_eye_confidence",
    "mouth_openness",
    "mouth_width_normalized",
    "raw_screen_x_normalized",
    "raw_screen_y_normalized",
    *APPEARANCE_FEATURE_NAMES,
)
LEGACY_FEATURE_NAMES_V3 = (
    "gaze_yaw",
    "gaze_pitch",
    "gaze_vector_x",
    "gaze_vector_y",
    "gaze_vector_z",
    "head_yaw",
    "head_pitch",
    "head_roll",
    "head_x",
    "head_y",
    "head_z",
    "left_iris_x",
    "left_iris_y",
    "right_iris_x",
    "right_iris_y",
    "left_eye_confidence",
    "right_eye_confidence",
    "raw_screen_x_normalized",
    "raw_screen_y_normalized",
)

# Physical translation and ray/plane projection are useful diagnostics, but
# they are not identifiable from an uncalibrated/cropped virtual camera. The
# personal screen mapper uses only content-observable features so a wrong FOV
# cannot dominate the correction model.
MODEL_FEATURE_NAMES = (
    "gaze_yaw",
    "gaze_pitch",
    "left_iris_x",
    "right_iris_x",
    "left_iris_lid_y",
    "right_iris_lid_y",
)
MODEL_FEATURE_INDICES = np.asarray(
    [FEATURE_NAMES.index(name) for name in MODEL_FEATURE_NAMES], dtype=np.int64
)


def select_model_features(values: NDArray[np.float64]) -> NDArray[np.float64]:
    features = np.asarray(values, dtype=np.float64)
    if features.shape[-1] == len(MODEL_FEATURE_NAMES):
        return features
    if features.shape[-1] == len(LEGACY_FEATURE_NAMES_V3):
        expanded = np.zeros((*features.shape[:-1], len(FEATURE_NAMES)), dtype=np.float64)
        for legacy_index, name in enumerate(LEGACY_FEATURE_NAMES_V3):
            expanded[..., FEATURE_NAMES.index(name)] = features[..., legacy_index]
        return expanded[..., MODEL_FEATURE_INDICES]
    if features.shape[-1] != len(FEATURE_NAMES):
        raise ValueError("calibration feature count is invalid")
    return features[..., MODEL_FEATURE_INDICES]


LEFT_IRIS = np.arange(468, 473)
RIGHT_IRIS = np.arange(473, 478)
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_EYE_LID_PAIRS = ((159, 145), (158, 153), (160, 144))
RIGHT_EYE_LID_PAIRS = ((386, 374), (385, 380), (387, 373))
MOUTH_CORNERS = (61, 291)
INNER_LIPS = (13, 14)


def _eye_geometry(
    face: FaceObservation,
    iris_indices: NDArray[np.int64],
    corner_indices: tuple[int, int],
    lid_pairs: tuple[tuple[int, int], ...],
) -> tuple[float, float, float, float]:
    # Pixel coordinates are essential here: normalized X and Y use different
    # denominators on widescreen video and would distort the local eye basis.
    landmarks = face.landmarks_pixels
    maximum_index = max(
        int(iris_indices.max()),
        *corner_indices,
        *(index for pair in lid_pairs for index in pair),
    )
    if landmarks.shape[0] <= maximum_index:
        return 0.5, 0.0, 0.0, 0.0
    iris = landmarks[iris_indices, :2].mean(axis=0)
    outer = landmarks[corner_indices[0], :2]
    inner = landmarks[corner_indices[1], :2]
    eye_vector = inner - outer
    width = float(np.linalg.norm(eye_vector))
    if width <= 1e-9:
        return 0.5, 0.0, 0.0, 0.0
    unit_x = eye_vector / width
    unit_y = np.asarray([-unit_x[1], unit_x[0]])
    delta = iris - outer
    lid_centers: list[float] = []
    apertures: list[float] = []
    for upper_index, lower_index in lid_pairs:
        upper = float(np.dot(landmarks[upper_index, :2] - outer, unit_y))
        lower = float(np.dot(landmarks[lower_index, :2] - outer, unit_y))
        lid_centers.append((upper + lower) / 2.0)
        apertures.append(abs(lower - upper))
    aperture = float(np.mean(apertures))
    lid_center = float(np.mean(lid_centers))
    iris_axis_y = float(np.dot(delta, unit_y))
    iris_lid_y = (iris_axis_y - lid_center) / max(aperture, width * 0.02)
    return (
        float(np.dot(delta, unit_x) / width),
        float(iris_axis_y / width),
        float(np.clip(iris_lid_y, -2.0, 2.0)),
        float(np.clip(aperture / width, 0.0, 1.0)),
    )


def eye_geometry_features(
    face: FaceObservation,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Return independent normalized iris/lid cues for left and right eyes."""
    return (
        _eye_geometry(face, LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LID_PAIRS),
        _eye_geometry(face, RIGHT_IRIS, RIGHT_EYE_CORNERS, RIGHT_EYE_LID_PAIRS),
    )


def extract_calibration_features(
    gaze: GazePrediction,
    head_pose: HeadPose,
    face: FaceObservation,
    left_eye: EyeObservation | None,
    right_eye: EyeObservation | None,
    raw_point: ScreenPoint,
    monitor: MonitorGeometry,
) -> NDArray[np.float64]:
    left_geometry, right_geometry = eye_geometry_features(face)
    left_iris_x, left_iris_y, left_iris_lid_y, left_openness = left_geometry
    right_iris_x, right_iris_y, right_iris_lid_y, right_openness = right_geometry
    eye_corner_indices = np.asarray([*LEFT_EYE_CORNERS, *RIGHT_EYE_CORNERS])
    eye_corners = face.landmarks_normalized[eye_corner_indices, :2]
    face_center = np.mean(eye_corners, axis=0)
    left_center = np.mean(face.landmarks_normalized[list(LEFT_EYE_CORNERS), :2], axis=0)
    right_center = np.mean(face.landmarks_normalized[list(RIGHT_EYE_CORNERS), :2], axis=0)
    face_scale = abs(float(right_center[0] - left_center[0]))
    mouth_points = face.landmarks_pixels[[*MOUTH_CORNERS, *INNER_LIPS], :2]
    mouth_width_px = float(np.linalg.norm(mouth_points[1] - mouth_points[0]))
    mouth_open_px = float(np.linalg.norm(mouth_points[3] - mouth_points[2]))
    eye_span_px = float(
        np.linalg.norm(
            face.landmarks_pixels[RIGHT_EYE_CORNERS[0], :2]
            - face.landmarks_pixels[LEFT_EYE_CORNERS[0], :2]
        )
    )
    mouth_openness = mouth_open_px / max(mouth_width_px, 1.0)
    mouth_width_normalized = mouth_width_px / max(eye_span_px, 1.0)
    embedding = gaze.appearance_embedding
    if embedding is None:
        appearance = np.zeros(APPEARANCE_EMBEDDING_SIZE, dtype=np.float64)
    else:
        appearance = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if appearance.shape != (APPEARANCE_EMBEDDING_SIZE,):
            raise ValueError("gaze appearance embedding has an invalid size")
    values = np.asarray(
        [
            gaze.yaw,
            gaze.pitch,
            *gaze.vector_3d,
            head_pose.yaw,
            head_pose.pitch,
            head_pose.roll,
            head_pose.tx,
            head_pose.ty,
            head_pose.tz,
            face_center[0] - 0.5,
            face_center[1] - 0.5,
            face_scale,
            left_iris_x,
            left_iris_y,
            right_iris_x,
            right_iris_y,
            left_iris_lid_y,
            right_iris_lid_y,
            left_openness,
            right_openness,
            left_eye.confidence if left_eye is not None else 0.0,
            right_eye.confidence if right_eye is not None else 0.0,
            mouth_openness,
            mouth_width_normalized,
            raw_point.raw_x / monitor.pixel_width,
            raw_point.raw_y / monitor.pixel_height,
            *appearance,
        ],
        dtype=np.float64,
    )
    if values.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(values)):
        raise ValueError("calibration feature vector is invalid")
    return values
