from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.gaze.binocular_iris import BinocularIrisRayCorrector
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.gaze.ray_corrector import ray_corrector_from_dict
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.face_model import (
    EYE_CENTER_MODEL_MM,
    LEFT_EYE_CENTER_MODEL_MM,
    RIGHT_EYE_CENTER_MODEL_MM,
)
from eyetracker.vision.head_pose import HeadPoseEvidence
from eyetracker.vision.models import FaceObservation, HeadPose


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _target_direction(
    origin: np.ndarray, target: np.ndarray, monitor: MonitorGeometry
) -> np.ndarray:
    x_mm, y_mm = monitor.pixels_to_millimeters(float(target[0]), float(target[1]))
    point = np.asarray([x_mm, y_mm, 0.0])
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    target_camera = camera_rotation.T @ (point - monitor.camera_offset_mm)
    return _unit(target_camera - origin * monitor.camera_origin_scale)


def _cues(direction_head: np.ndarray, side: str) -> tuple[float, float]:
    pitch, yaw = np.degrees(gaze_vector_to_angles(direction_head))
    side_offset = -0.012 if side == "left" else 0.014
    return 0.5 + yaw * 0.018 + side_offset, pitch * 0.055 - side_offset


def _features(
    rotation_deg: np.ndarray,
    translation: np.ndarray,
    left_cue: tuple[float, float],
    right_cue: tuple[float, float],
) -> np.ndarray:
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    for name, value in zip(("head_yaw", "head_pitch", "head_roll"), rotation_deg, strict=True):
        values[FEATURE_NAMES.index(name)] = value
    for name, value in zip(("head_x", "head_y", "head_z"), translation, strict=True):
        values[FEATURE_NAMES.index(name)] = value
    values[FEATURE_NAMES.index("left_iris_x")] = left_cue[0]
    values[FEATURE_NAMES.index("left_iris_lid_y")] = left_cue[1]
    values[FEATURE_NAMES.index("right_iris_x")] = right_cue[0]
    values[FEATURE_NAMES.index("right_iris_lid_y")] = right_cue[1]
    values[FEATURE_NAMES.index("left_eye_confidence")] = 0.95
    values[FEATURE_NAMES.index("right_eye_confidence")] = 0.90
    return values


def _datasets() -> tuple[
    MonitorGeometry,
    list[CalibrationSample],
    list[GeometryValidationSample],
]:
    monitor = MonitorGeometry(
        1920,
        1080,
        531.0,
        299.0,
        np.asarray([5.0, 158.0, 15.0]),
        camera_rotation_deg=np.asarray([2.0, 10.0, -1.0]),
        camera_origin_scale=1.04,
    )
    training: list[CalibrationSample] = []
    validation: list[GeometryValidationSample] = []
    targets = [
        np.asarray([x * monitor.pixel_width, y * monitor.pixel_height])
        for y in np.linspace(0.08, 0.92, 5)
        for x in np.linspace(0.08, 0.92, 5)
    ]
    for target_index, target in enumerate(targets):
        for repeat in range(7):
            rotation_deg = np.asarray(
                [
                    3.0 * math.sin(target_index + repeat),
                    2.0 * math.cos(target_index * 0.7 + repeat),
                    0.6 * math.sin(repeat),
                ]
            )
            rotation = euler_degrees_to_matrix(rotation_deg)
            rotation_vector, _ = cv2.Rodrigues(rotation)
            translation = np.asarray(
                [
                    6.0 * math.sin(repeat),
                    -30.0 + 4.0 * math.cos(repeat),
                    650.0 + 3.0 * math.sin(target_index),
                ]
            )
            left_origin = translation + rotation @ LEFT_EYE_CENTER_MODEL_MM
            right_origin = translation + rotation @ RIGHT_EYE_CENTER_MODEL_MM
            center_origin = translation + rotation @ EYE_CENTER_MODEL_MM
            left_direction = _target_direction(left_origin, target, monitor)
            right_direction = _target_direction(right_origin, target, monitor)
            left_cue = _cues(rotation.T @ left_direction, "left")
            right_cue = _cues(rotation.T @ right_direction, "right")
            features = _features(rotation_deg, translation, left_cue, right_cue)
            target_direction = _target_direction(center_origin, target, monitor)
            target_angles = np.asarray(gaze_vector_to_angles(target_direction))
            neural = gaze_angles_to_vector(
                float(target_angles[0] + math.radians(3.5)),
                float(target_angles[1] - math.radians(4.0)),
            )
            evidence = HeadPoseEvidence(
                np.zeros((11, 2), dtype=np.float64),
                (1280, 720),
                rotation_vector.reshape(3),
                translation,
                0.95,
            )
            sample = CalibrationSample(
                features,
                float(target[0]),
                float(target[1]),
                1.0,
                0.9,
                *rotation_deg,
                float(translation[2]),
                center_origin,
                neural,
                center_origin.copy(),
                neural.copy(),
                evidence,
            )
            if repeat < 4:
                training.append(sample)
            else:
                validation.append(
                    GeometryValidationSample(
                        target=type(
                            "Target",
                            (),
                            {
                                "x": float(target[0]),
                                "y": float(target[1]),
                                "region": "independent",
                            },
                        )(),
                        features=features,
                        gaze_origin=center_origin,
                        gaze_direction=neural,
                        confidence=0.9,
                        distance_mm=float(translation[2]),
                        neural_raw_gaze_origin=center_origin.copy(),
                        neural_raw_gaze_direction=neural.copy(),
                        head_pose_evidence=evidence,
                    )
                )
    return monitor, training, validation


def _face_for_cues(left: tuple[float, float], right: tuple[float, float]) -> FaceObservation:
    pixels = np.zeros((478, 3), dtype=np.float64)
    normalized = np.zeros((478, 3), dtype=np.float64)
    for outer, inner, iris, lid_pairs, cue, x0 in (
        (33, 133, range(468, 473), ((159, 145), (158, 153), (160, 144)), left, 100.0),
        (362, 263, range(473, 478), ((386, 374), (385, 380), (387, 373)), right, 200.0),
    ):
        pixels[outer, :2] = [x0, 100.0]
        pixels[inner, :2] = [x0 + 40.0, 100.0]
        for upper, lower in lid_pairs:
            pixels[upper, :2] = [x0 + 20.0, 96.0]
            pixels[lower, :2] = [x0 + 20.0, 104.0]
        for index in iris:
            pixels[index, :2] = [x0 + cue[0] * 40.0, 100.0 + cue[1] * 8.0]
    normalized[:, :2] = pixels[:, :2] / np.asarray([640.0, 480.0])
    return FaceObservation(normalized, pixels, 0.95)


def test_binocular_iris_model_generalizes_to_independent_targets() -> None:
    monitor, training, validation = _datasets()
    corrector = BinocularIrisRayCorrector.fit(training, monitor, degree=1, neural_weight=0.0)

    result = corrector.validate(validation, monitor)

    assert result.median_error_px < 3.0
    assert result.p95_error_px < 5.0
    assert corrector.left.fit_rms_deg < 0.2
    assert corrector.right.fit_rms_deg < 0.2


def test_binocular_iris_live_prediction_exposes_distinct_eye_rays() -> None:
    monitor, training, _ = _datasets()
    corrector = BinocularIrisRayCorrector.fit(training, monitor, degree=1, neural_weight=0.0)
    sample = training[17]
    evidence = sample.head_pose_evidence
    assert evidence is not None
    features = sample.features
    left = (
        float(features[FEATURE_NAMES.index("left_iris_x")]),
        float(features[FEATURE_NAMES.index("left_iris_lid_y")]),
    )
    right = (
        float(features[FEATURE_NAMES.index("right_iris_x")]),
        float(features[FEATURE_NAMES.index("right_iris_lid_y")]),
    )
    pose = HeadPose(
        yaw=sample.head_yaw,
        pitch=sample.head_pitch,
        roll=sample.head_roll,
        tx=float(evidence.translation_vector_mm[0]),
        ty=float(evidence.translation_vector_mm[1]),
        tz=float(evidence.translation_vector_mm[2]),
        confidence=0.95,
        rotation_vector=evidence.rotation_vector,
        translation_vector=evidence.translation_vector_mm,
    )
    gaze = GazePrediction(
        0.0,
        0.0,
        sample.gaze_direction,
        0.9,
        GazeRay(sample.gaze_origin, sample.gaze_direction),
        1.0,
        "synthetic",
        left_eye_input_confidence=0.85,
        right_eye_input_confidence=0.90,
    )

    prediction = corrector.correct_prediction(gaze, pose, _face_for_cues(left, right))

    assert prediction.per_eye_source == "personal-binocular-iris"
    assert prediction.left_eye_ray is not None
    assert prediction.right_eye_ray is not None
    assert prediction.left_eye_gaze_confidence > 0.8
    assert prediction.right_eye_gaze_confidence > 0.85
    assert prediction.left_eye_ray.origin[0] < prediction.right_eye_ray.origin[0]
    assert not np.allclose(prediction.left_eye_ray.direction, prediction.right_eye_ray.direction)


def test_binocular_iris_falls_back_to_confident_eye_and_round_trips() -> None:
    monitor, training, _ = _datasets()
    corrector = BinocularIrisRayCorrector.fit(training, monitor, degree=2, neural_weight=0.25)
    restored = ray_corrector_from_dict(corrector.to_dict())
    assert isinstance(restored, BinocularIrisRayCorrector)
    sample = training[3]
    low_left = sample.features.copy()
    low_left[FEATURE_NAMES.index("left_eye_confidence")] = 0.0

    predicted = restored.correct_feature_direction(low_left, sample.gaze_direction)
    expected = corrector.correct_feature_direction(low_left, sample.gaze_direction)

    np.testing.assert_allclose(predicted, expected)
    assert np.linalg.norm(predicted) == pytest.approx(1.0)


def test_binocular_iris_rejects_unobservable_cue_motion() -> None:
    monitor, training, _ = _datasets()
    collapsed = []
    for sample in training:
        features = sample.features.copy()
        for name in (
            "left_iris_x",
            "left_iris_lid_y",
            "right_iris_x",
            "right_iris_lid_y",
        ):
            features[FEATURE_NAMES.index(name)] = 0.5
        collapsed.append(replace(sample, features=features))

    with pytest.raises(ValueError, match="iris motion is not observable"):
        BinocularIrisRayCorrector.fit(collapsed, monitor)
