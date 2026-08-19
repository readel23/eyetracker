from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES, eye_geometry_features
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, ValidationObservation
from eyetracker.gaze.binocular_fusion import EyeGazeEstimate, fuse_binocular_gaze
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.gaze.personal_calibration import PersonalRayValidation
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.face_model import (
    LEFT_EYE_CENTER_MODEL_MM,
    RIGHT_EYE_CENTER_MODEL_MM,
    eye_origins_from_pose,
    pose_rotation_translation,
)
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import FaceObservation, HeadPose

_HEAD_ANGLE_INDICES = np.asarray(
    [
        FEATURE_NAMES.index("head_yaw"),
        FEATURE_NAMES.index("head_pitch"),
        FEATURE_NAMES.index("head_roll"),
    ],
    dtype=np.int64,
)
_HEAD_TRANSLATION_INDICES = np.asarray(
    [FEATURE_NAMES.index("head_x"), FEATURE_NAMES.index("head_y"), FEATURE_NAMES.index("head_z")],
    dtype=np.int64,
)


def _angles_degrees(direction: NDArray[np.float64]) -> NDArray[np.float64]:
    pitch, yaw = gaze_vector_to_angles(direction)
    return np.degrees(np.asarray([pitch, yaw], dtype=np.float64))


def _design(values: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    columns = [np.ones(len(values)), values[:, 0], values[:, 1]]
    if degree == 2:
        columns.extend((values[:, 0] ** 2, values[:, 0] * values[:, 1], values[:, 1] ** 2))
    return np.column_stack(columns)


def _target_camera_direction(
    origin: NDArray[np.float64], target_x: float, target_y: float, monitor: MonitorGeometry
) -> NDArray[np.float64]:
    x_mm, y_mm = monitor.pixels_to_millimeters(target_x, target_y)
    target_monitor = np.asarray([x_mm, y_mm, 0.0], dtype=np.float64)
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    target_camera = camera_rotation.T @ (target_monitor - monitor.camera_offset_mm)
    return normalize_vector(target_camera - origin * monitor.camera_origin_scale)


def _sample_pose(
    sample: CalibrationSample | GeometryValidationSample,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    evidence = sample.head_pose_evidence
    if evidence is not None:
        rotation_vector = np.asarray(evidence.rotation_vector, dtype=np.float64).reshape(-1)
        translation = np.asarray(evidence.translation_vector_mm, dtype=np.float64).reshape(-1)
        if rotation_vector.shape == (3,) and translation.shape == (3,):
            rotation, _ = cv2.Rodrigues(rotation_vector)
            if np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation)):
                return np.asarray(rotation, dtype=np.float64), translation
    features = np.asarray(sample.features, dtype=np.float64)
    if features.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(features)):
        return None
    rotation = euler_degrees_to_matrix(features[_HEAD_ANGLE_INDICES])
    translation = features[_HEAD_TRANSLATION_INDICES]
    return rotation, translation


@dataclass(frozen=True, slots=True)
class _EyeIrisModel:
    cue_center: NDArray[np.float64]
    cue_scale: NDArray[np.float64]
    cue_lower: NDArray[np.float64]
    cue_upper: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    fit_rms_deg: float


def _fit_eye(
    samples: Sequence[CalibrationSample],
    monitor: MonitorGeometry,
    *,
    side: str,
    degree: int,
    alpha: float,
) -> _EyeIrisModel:
    if side not in {"left", "right"}:
        raise ValueError("eye side must be left or right")
    cue_names = (
        ("left_iris_x", "left_iris_lid_y", "left_eye_confidence")
        if side == "left"
        else ("right_iris_x", "right_iris_lid_y", "right_eye_confidence")
    )
    cue_indices = np.asarray([FEATURE_NAMES.index(cue_names[0]), FEATURE_NAMES.index(cue_names[1])])
    confidence_index = FEATURE_NAMES.index(cue_names[2])
    eye_point = LEFT_EYE_CENTER_MODEL_MM if side == "left" else RIGHT_EYE_CENTER_MODEL_MM
    target_counts: dict[tuple[float, float], int] = {}
    prepared = []
    for sample in samples:
        features = np.asarray(sample.features, dtype=np.float64)
        pose = _sample_pose(sample)
        if features.shape != (len(FEATURE_NAMES),) or pose is None:
            continue
        cue = features[cue_indices]
        eye_confidence = float(features[confidence_index])
        if not np.all(np.isfinite(cue)) or eye_confidence <= 0.0:
            continue
        rotation, translation = pose
        origin = translation + rotation @ eye_point
        camera_direction = _target_camera_direction(
            origin, float(sample.target_x), float(sample.target_y), monitor
        )
        head_direction = normalize_vector(rotation.T @ camera_direction)
        key = (round(float(sample.target_x), 4), round(float(sample.target_y), 4))
        target_counts[key] = target_counts.get(key, 0) + 1
        prepared.append((sample, key, cue, _angles_degrees(head_direction), eye_confidence))
    if len(prepared) < 45 or len(target_counts) < 9:
        raise ValueError(f"{side}-eye iris calibration lacks independent target coverage")
    cues = np.asarray([item[2] for item in prepared], dtype=np.float64)
    targets = np.asarray([item[3] for item in prepared], dtype=np.float64)
    weights = np.asarray(
        [max(float(item[0].weight), 0.01) * item[4] / target_counts[item[1]] for item in prepared],
        dtype=np.float64,
    )
    cue_span = np.percentile(cues, 95.0, axis=0) - np.percentile(cues, 5.0, axis=0)
    target_span = np.ptp(targets, axis=0)
    if cue_span[0] < 0.06 or cue_span[1] < 0.10:
        raise ValueError(
            f"{side}-eye iris motion is not observable "
            f"(cue span {cue_span[0]:.3f}/{cue_span[1]:.3f})"
        )
    if np.any(target_span < np.asarray([7.0, 9.0])):
        raise ValueError(
            f"{side}-eye target-angle coverage is insufficient "
            f"({target_span[0]:.1f}/{target_span[1]:.1f} deg)"
        )
    weight_sum = float(np.sum(weights))
    center = np.sum(cues * weights[:, None], axis=0) / weight_sum
    variance = np.sum((cues - center) ** 2 * weights[:, None], axis=0) / weight_sum
    scale = np.sqrt(np.maximum(variance, 1e-8))
    standardized = (cues - center) / scale
    design = _design(standardized, degree)
    weighted_design = design * np.sqrt(weights)[:, None]
    singular = np.linalg.svd(weighted_design, compute_uv=False)
    condition = float(singular[0] / max(singular[-1], 1e-12))
    if condition > 10_000.0:
        raise ValueError(f"{side}-eye iris calibration is numerically ill-conditioned")
    regularization = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
    regularization[0, 0] = 0.0
    robust = np.ones(len(design), dtype=np.float64)
    coefficients = np.zeros((design.shape[1], 2), dtype=np.float64)
    for _ in range(8):
        combined = weights * robust
        coefficients = np.linalg.solve(
            design.T @ (combined[:, None] * design) + regularization,
            design.T @ (combined[:, None] * targets),
        )
        errors = np.linalg.norm(targets - design @ coefficients, axis=1)
        median = float(np.median(errors))
        robust_scale = max(float(np.median(np.abs(errors - median))) * 1.4826, 0.15)
        robust = np.minimum(1.0, 2.5 * robust_scale / np.maximum(errors, 1e-9))
    residuals = np.linalg.norm(targets - design @ coefficients, axis=1)
    return _EyeIrisModel(
        center,
        scale,
        np.percentile(standardized, 1.0, axis=0) - 0.15,
        np.percentile(standardized, 99.0, axis=0) + 0.15,
        coefficients,
        float(np.sqrt(np.average(residuals**2, weights=weights))),
    )


class BinocularIrisRayCorrector:
    """Predict independent visual axes from each iris in head coordinates.

    The model is a personal camera-space stage.  It never predicts screen
    pixels, and it is safe to activate only after independent RAW validation.
    """

    def __init__(
        self,
        degree: int,
        left: _EyeIrisModel,
        right: _EyeIrisModel,
        neural_weight: float,
    ) -> None:
        self.degree = int(degree)
        self.left = left
        self.right = right
        self.neural_weight = float(neural_weight)
        expected_rows = 3 if self.degree == 1 else 6
        for model in (left, right):
            if (
                model.cue_center.shape != (2,)
                or model.cue_scale.shape != (2,)
                or model.cue_lower.shape != (2,)
                or model.cue_upper.shape != (2,)
                or model.coefficients.shape != (expected_rows, 2)
                or np.any(model.cue_scale <= 0.0)
                or not np.all(np.isfinite(model.coefficients))
            ):
                raise ValueError("invalid binocular iris model")
        if self.degree not in {1, 2} or not 0.0 <= self.neural_weight <= 1.0:
            raise ValueError("invalid binocular iris calibration settings")

    @classmethod
    def fit(
        cls,
        samples: Sequence[CalibrationSample],
        monitor: MonitorGeometry,
        *,
        degree: int = 1,
        neural_weight: float = 0.5,
        alpha: float = 0.04,
    ) -> Self:
        if degree not in {1, 2}:
            raise ValueError("binocular iris degree must be one or two")
        return cls(
            degree,
            _fit_eye(samples, monitor, side="left", degree=degree, alpha=alpha),
            _fit_eye(samples, monitor, side="right", degree=degree, alpha=alpha),
            neural_weight,
        )

    def _eye_direction(
        self,
        model: _EyeIrisModel,
        cue: NDArray[np.float64],
        rotation: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float]:
        standardized = (np.asarray(cue, dtype=np.float64) - model.cue_center) / model.cue_scale
        clipped = np.clip(standardized, model.cue_lower, model.cue_upper)
        angles = _design(clipped[None, :], self.degree)[0] @ model.coefficients
        head_direction = gaze_angles_to_vector(
            math.radians(float(angles[0])), math.radians(float(angles[1]))
        )
        excess = standardized - clipped
        support = float(math.exp(-float(excess @ excess)))
        return normalize_vector(rotation @ head_direction), support

    @staticmethod
    def _feature_eye_inputs(
        features: NDArray[np.float64], side: str
    ) -> tuple[NDArray[np.float64], float]:
        prefix = "left" if side == "left" else "right"
        cue = np.asarray(
            [
                features[FEATURE_NAMES.index(f"{prefix}_iris_x")],
                features[FEATURE_NAMES.index(f"{prefix}_iris_lid_y")],
            ],
            dtype=np.float64,
        )
        confidence = float(features[FEATURE_NAMES.index(f"{prefix}_eye_confidence")])
        return cue, float(np.clip(confidence, 0.0, 1.0))

    def _fused_direction_from_features(
        self, features: NDArray[np.float64], neural_direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._correct_feature_ray(
            features,
            GazeRay(np.zeros(3, dtype=np.float64), neural_direction),
        ).direction

    def _correct_feature_ray(self, features: NDArray[np.float64], neural_ray: GazeRay) -> GazeRay:
        values = np.asarray(features, dtype=np.float64)
        if values.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(values)):
            return GazeRay(
                np.asarray(neural_ray.origin, dtype=np.float64).copy(),
                normalize_vector(neural_ray.direction),
            )
        rotation = euler_degrees_to_matrix(values[_HEAD_ANGLE_INDICES])
        translation = values[_HEAD_TRANSLATION_INDICES]
        estimates: list[EyeGazeEstimate] = []
        for side, model, eye_point in (
            ("left", self.left, LEFT_EYE_CENTER_MODEL_MM),
            ("right", self.right, RIGHT_EYE_CENTER_MODEL_MM),
        ):
            cue, detector_confidence = self._feature_eye_inputs(values, side)
            direction, support = self._eye_direction(model, cue, rotation)
            confidence = detector_confidence * support
            if confidence > 1e-6:
                estimates.append(
                    EyeGazeEstimate(
                        GazeRay(translation + rotation @ eye_point, direction),
                        confidence,
                    )
                )
        if not estimates:
            return GazeRay(
                np.asarray(neural_ray.origin, dtype=np.float64).copy(),
                normalize_vector(neural_ray.direction),
            )
        fused = fuse_binocular_gaze(
            estimates[0] if len(estimates) >= 1 else None,
            estimates[1] if len(estimates) >= 2 else None,
        )
        return GazeRay(
            fused.ray.origin,
            normalize_vector(
                normalize_vector(neural_ray.direction) * self.neural_weight
                + fused.ray.direction * (1.0 - self.neural_weight)
            ),
        )

    def correct_feature_direction(
        self, features: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._fused_direction_from_features(features, direction)

    def correct_feature_ray(self, features: NDArray[np.float64], ray: GazeRay) -> GazeRay:
        return self._correct_feature_ray(features, ray)

    def correct_prediction(
        self, gaze: GazePrediction, pose: HeadPose, face: FaceObservation
    ) -> GazePrediction:
        pose_state = pose_rotation_translation(pose)
        origins = eye_origins_from_pose(pose)
        if pose_state is None or origins is None:
            return gaze
        rotation, _ = pose_state
        left_geometry, right_geometry = eye_geometry_features(face)
        left_direction, left_support = self._eye_direction(
            self.left, np.asarray([left_geometry[0], left_geometry[2]]), rotation
        )
        right_direction, right_support = self._eye_direction(
            self.right, np.asarray([right_geometry[0], right_geometry[2]]), rotation
        )
        left_confidence = float(np.clip(gaze.left_eye_input_confidence * left_support, 0.0, 1.0))
        right_confidence = float(np.clip(gaze.right_eye_input_confidence * right_support, 0.0, 1.0))
        left_estimate = (
            EyeGazeEstimate(GazeRay(origins[0], left_direction), left_confidence)
            if left_confidence > 1e-6
            else None
        )
        right_estimate = (
            EyeGazeEstimate(GazeRay(origins[1], right_direction), right_confidence)
            if right_confidence > 1e-6
            else None
        )
        try:
            fused = fuse_binocular_gaze(left_estimate, right_estimate)
        except ValueError:
            return replace(gaze, per_eye_source="binocular-iris-unavailable")
        corrected = normalize_vector(
            normalize_vector(gaze.ray.direction) * self.neural_weight
            + fused.ray.direction * (1.0 - self.neural_weight)
        )
        pitch, yaw = gaze_vector_to_angles(corrected)
        confidence_scale = self.neural_weight + (1.0 - self.neural_weight) * fused.confidence
        return replace(
            gaze,
            yaw=math.degrees(yaw),
            pitch=math.degrees(pitch),
            vector_3d=corrected,
            confidence=float(np.clip(gaze.confidence * confidence_scale, 0.0, 1.0)),
            ray=GazeRay(fused.ray.origin.copy(), corrected),
            raw_ray=gaze.raw_ray or gaze.ray,
            raw_vector_3d=(
                np.asarray(gaze.raw_vector_3d, dtype=np.float64).copy()
                if gaze.raw_vector_3d is not None
                else np.asarray(gaze.vector_3d, dtype=np.float64).copy()
            ),
            left_eye_ray=GazeRay(origins[0].copy(), left_direction),
            right_eye_ray=GazeRay(origins[1].copy(), right_direction),
            left_eye_gaze_confidence=left_confidence,
            right_eye_gaze_confidence=right_confidence,
            per_eye_source="personal-binocular-iris",
        )

    def validate(
        self, samples: Sequence[GeometryValidationSample], monitor: MonitorGeometry
    ) -> PersonalRayValidation:
        grouped: dict[tuple[float, float, str], list[NDArray[np.float64]]] = {}
        for sample in samples:
            ray = self.correct_feature_ray(
                sample.features, GazeRay(sample.gaze_origin, sample.gaze_direction)
            )
            hit = intersect_gaze_ray_with_monitor(ray, monitor)
            if math.isfinite(hit.raw_x) and math.isfinite(hit.raw_y):
                key = (sample.target.x, sample.target.y, sample.target.region)
                grouped.setdefault(key, []).append(
                    np.asarray([hit.raw_x, hit.raw_y, *ray.origin], dtype=np.float64)
                )
        observations: list[ValidationObservation] = []
        errors = []
        for (target_x, target_y, region), points in grouped.items():
            if len(points) < 3:
                continue
            point = np.median(np.asarray(points), axis=0)
            target = CalibrationTarget(target_x, target_y, region)
            observations.append(
                ValidationObservation(
                    target,
                    float(point[0]),
                    float(point[1]),
                    float(abs(point[4])),
                    point[2:5].copy(),
                )
            )
            errors.append(float(np.linalg.norm(point[:2] - np.asarray([target_x, target_y]))))
        if len(errors) < 5:
            raise ValueError("binocular iris validation lacks independent target coverage")
        return PersonalRayValidation(
            observations,
            float(np.median(errors)),
            float(np.percentile(errors, 95.0)),
            float(np.max(errors)),
        )

    @staticmethod
    def _eye_to_dict(model: _EyeIrisModel) -> dict[str, object]:
        return {
            "cue_center": model.cue_center.tolist(),
            "cue_scale": model.cue_scale.tolist(),
            "cue_lower": model.cue_lower.tolist(),
            "cue_upper": model.cue_upper.tolist(),
            "coefficients": model.coefficients.tolist(),
            "fit_rms_deg": model.fit_rms_deg,
        }

    @staticmethod
    def _eye_from_dict(data: object) -> _EyeIrisModel:
        if not isinstance(data, dict):
            raise TypeError("serialized eye iris model is invalid")
        return _EyeIrisModel(
            np.asarray(data["cue_center"], dtype=np.float64),
            np.asarray(data["cue_scale"], dtype=np.float64),
            np.asarray(data["cue_lower"], dtype=np.float64),
            np.asarray(data["cue_upper"], dtype=np.float64),
            np.asarray(data["coefficients"], dtype=np.float64),
            float(data["fit_rms_deg"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "binocular-iris-ray",
            "degree": self.degree,
            "neural_weight": self.neural_weight,
            "left": self._eye_to_dict(self.left),
            "right": self._eye_to_dict(self.right),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "binocular-iris-ray":
            raise ValueError("unsupported binocular iris corrector type")
        return cls(
            int(data["degree"]),
            cls._eye_from_dict(data["left"]),
            cls._eye_from_dict(data["right"]),
            float(data["neural_weight"]),
        )
