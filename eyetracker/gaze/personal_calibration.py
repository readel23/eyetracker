from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
)
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import FaceObservation, HeadPose


def _angles_degrees(direction: NDArray[np.float64]) -> NDArray[np.float64]:
    pitch, yaw = gaze_vector_to_angles(direction)
    return np.degrees(np.asarray([pitch, yaw], dtype=np.float64))


def _target_direction(
    origin: NDArray[np.float64],
    target_x: float,
    target_y: float,
    monitor: MonitorGeometry,
) -> NDArray[np.float64]:
    target_x_mm, target_y_mm = monitor.pixels_to_millimeters(target_x, target_y)
    target_monitor = np.asarray([target_x_mm, target_y_mm, 0.0], dtype=np.float64)
    rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    target_camera = rotation.T @ (target_monitor - monitor.camera_offset_mm)
    return normalize_vector(target_camera - origin * monitor.camera_origin_scale)


def _design(values: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    columns = [np.ones(len(values)), values[:, 0], values[:, 1]]
    if degree == 2:
        columns.extend([values[:, 0] ** 2, values[:, 0] * values[:, 1], values[:, 1] ** 2])
    return np.column_stack(columns)


def _squared_distances(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.maximum(
        np.sum(left * left, axis=1)[:, None]
        + np.sum(right * right, axis=1)[None, :]
        - 2.0 * left @ right.T,
        0.0,
    )


def _weighted_coordinate_median(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a target-balanced robust centre for one angular fixation cloud."""
    centers: list[float] = []
    for column in range(values.shape[1]):
        order = np.argsort(values[:, column])
        sorted_weights = weights[order]
        index = int(np.searchsorted(np.cumsum(sorted_weights), np.sum(sorted_weights) * 0.5))
        centers.append(float(values[order[min(index, len(order) - 1)], column]))
    return np.asarray(centers, dtype=np.float64)


def _aggregate_residual_anchors(
    standardized: NDArray[np.float64],
    residuals: NDArray[np.float64],
    weights: NDArray[np.float64],
    keys: Sequence[tuple[float, float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Collapse repeated frames so one shown target is one RBF constraint."""
    grouped: dict[tuple[float, float], list[int]] = {}
    for index, key in enumerate(keys):
        grouped.setdefault(key, []).append(index)
    points: list[NDArray[np.float64]] = []
    values: list[NDArray[np.float64]] = []
    anchor_weights: list[float] = []
    for indices in grouped.values():
        selected = np.asarray(indices, dtype=np.int64)
        group_weights = np.clip(weights[selected], 1e-5, None)
        points.append(_weighted_coordinate_median(standardized[selected], group_weights))
        values.append(_weighted_coordinate_median(residuals[selected], group_weights))
        # Every fixation gets nearly equal influence.  A clean, longer capture
        # earns a modest reliability gain without turning its frames into extra
        # spatial degrees of freedom.
        anchor_weights.append(float(np.sqrt(len(selected)) * np.median(group_weights)))
    normalized_weights = np.asarray(anchor_weights, dtype=np.float64)
    normalized_weights /= max(float(np.mean(normalized_weights)), 1e-9)
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(values, dtype=np.float64),
        normalized_weights,
    )


@dataclass(frozen=True, slots=True)
class PersonalRayValidation:
    observations: list[ValidationObservation]
    median_error_px: float
    p95_error_px: float
    maximum_error_px: float


class PersonalGazeRayCorrector:
    """Calibrate neural gaze angles into camera-space physical directions.

    This stage has no screen-space output and no head-pose inputs. It corrects
    the personal optical/visual-axis mapping before monitor intersection.
    """

    def __init__(
        self,
        degree: int,
        angle_center: NDArray[np.float64],
        angle_scale: NDArray[np.float64],
        angle_lower: NDArray[np.float64],
        angle_upper: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        anchor_equivalent_targets: float,
        residual_anchor_points: NDArray[np.float64] | None = None,
        residual_anchor_coefficients: NDArray[np.float64] | None = None,
        residual_gamma: float = 1.0,
        residual_alpha: float | None = None,
    ) -> None:
        self.degree = int(degree)
        self.angle_center = np.asarray(angle_center, dtype=np.float64)
        self.angle_scale = np.asarray(angle_scale, dtype=np.float64)
        self.angle_lower = np.asarray(angle_lower, dtype=np.float64)
        self.angle_upper = np.asarray(angle_upper, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.anchor_equivalent_targets = float(anchor_equivalent_targets)
        self.residual_anchor_points = (
            None
            if residual_anchor_points is None
            else np.asarray(residual_anchor_points, dtype=np.float64)
        )
        self.residual_anchor_coefficients = (
            None
            if residual_anchor_coefficients is None
            else np.asarray(residual_anchor_coefficients, dtype=np.float64)
        )
        self.residual_gamma = float(residual_gamma)
        self.residual_alpha = None if residual_alpha is None else float(residual_alpha)
        expected_rows = 3 if self.degree == 1 else 6
        if (
            self.degree not in {1, 2}
            or self.angle_center.shape != (2,)
            or self.angle_scale.shape != (2,)
            or self.angle_lower.shape != (2,)
            or self.angle_upper.shape != (2,)
            or self.coefficients.shape != (expected_rows, 2)
            or not np.all(np.isfinite(self.coefficients))
            or np.any(self.angle_scale <= 0.0)
            or self.anchor_equivalent_targets <= 0.0
            or self.residual_gamma <= 0.0
            or (self.residual_alpha is not None and self.residual_alpha <= 0.0)
            or (self.residual_anchor_points is None) != (self.residual_anchor_coefficients is None)
        ):
            raise ValueError("invalid personal physical-ray calibration")
        if self.residual_anchor_points is not None and (
            self.residual_anchor_points.ndim != 2
            or self.residual_anchor_points.shape[1] != 2
            or self.residual_anchor_coefficients is None
            or self.residual_anchor_coefficients.shape != self.residual_anchor_points.shape
        ):
            raise ValueError("invalid personal physical-ray residual layer")

    @classmethod
    def fit(
        cls,
        samples: Sequence[CalibrationSample],
        camera_frames: Sequence[FoundationFrame],
        center_frames: Sequence[FoundationFrame],
        monitor: MonitorGeometry,
        *,
        degree: int = 1,
        anchor_equivalent_targets: float = 1.0,
        alpha: float = 0.03,
        local_residual: bool = False,
        residual_alpha: float = 0.35,
    ) -> Self:
        if degree not in {1, 2}:
            raise ValueError("personal ray degree must be one or two")
        if len(samples) < 25 or len(camera_frames) < 8 or len(center_frames) < 8:
            raise ValueError("personal ray calibration lacks target or anchor samples")
        if residual_alpha <= 0.0:
            raise ValueError("personal ray residual alpha must be positive")
        directions: list[NDArray[np.float64]] = []
        expected: list[NDArray[np.float64]] = []
        weights: list[float] = []
        target_keys: list[tuple[float, float]] = []
        target_counts: dict[tuple[float, float], int] = {}
        for sample in samples:
            key = (round(float(sample.target_x), 4), round(float(sample.target_y), 4))
            target_counts[key] = target_counts.get(key, 0) + 1
        for sample in samples:
            direction = normalize_vector(np.asarray(sample.gaze_direction, dtype=np.float64))
            origin = np.asarray(sample.gaze_origin, dtype=np.float64)
            directions.append(direction)
            expected.append(_target_direction(origin, sample.target_x, sample.target_y, monitor))
            key = (round(float(sample.target_x), 4), round(float(sample.target_y), 4))
            weights.append(max(float(sample.weight), 0.01) / target_counts[key])
            target_keys.append(key)
        anchor_weight = float(anchor_equivalent_targets)
        for frames, target_factory in (
            (camera_frames, lambda frame: normalize_vector(-frame.origin)),
            (
                center_frames,
                lambda frame: _target_direction(
                    frame.origin,
                    monitor.pixel_width / 2.0,
                    monitor.pixel_height / 2.0,
                    monitor,
                ),
            ),
        ):
            per_frame = anchor_weight / len(frames)
            for frame in frames:
                directions.append(normalize_vector(frame.direction))
                expected.append(target_factory(frame))
                weights.append(per_frame * max(float(frame.confidence), 0.05))
                # Lens and centre are physical anchors rather than synthetic
                # screen coordinates.  Keep them out of the local screen
                # surface; they remain part of the global angular fit above.
                target_keys.append((float("nan"), float("nan")))
        raw_angles = np.asarray([_angles_degrees(value) for value in directions])
        target_angles = np.asarray([_angles_degrees(value) for value in expected])
        sample_weights = np.asarray(weights, dtype=np.float64)
        weight_sum = float(np.sum(sample_weights))
        center = np.sum(raw_angles * sample_weights[:, None], axis=0) / weight_sum
        variance = np.sum((raw_angles - center) ** 2 * sample_weights[:, None], axis=0) / weight_sum
        scale = np.maximum(np.sqrt(variance), np.asarray([1.0, 1.0]))
        standardized = (raw_angles - center) / scale
        design = _design(standardized, degree)
        regularization = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
        regularization[0, 0] = 0.0
        normal = design.T @ (sample_weights[:, None] * design) + regularization
        rhs = design.T @ (sample_weights[:, None] * target_angles)
        try:
            coefficients = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(normal, rhs, rcond=None)[0]
        residual_points: NDArray[np.float64] | None = None
        residual_coefficients: NDArray[np.float64] | None = None
        residual_gamma = 1.0
        if local_residual:
            screen_count = len(samples)
            anchor_points, anchor_residuals, anchor_weights = _aggregate_residual_anchors(
                standardized[:screen_count],
                target_angles[:screen_count] - design[:screen_count] @ coefficients,
                sample_weights[:screen_count],
                target_keys[:screen_count],
            )
            if len(anchor_points) < 8:
                raise ValueError(
                    "personal ray residual needs at least eight distinct screen anchors"
                )
            distances = _squared_distances(anchor_points, anchor_points)
            positive = distances[distances > 1e-9]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            residual_gamma = float(np.clip(1.0 / median_distance, 0.15, 4.0))
            kernel = np.exp(-residual_gamma * distances)
            regularized = kernel + np.diag(residual_alpha / np.maximum(anchor_weights, 0.1))
            try:
                residual_coefficients = np.linalg.solve(regularized, anchor_residuals)
            except np.linalg.LinAlgError:
                residual_coefficients = np.linalg.lstsq(regularized, anchor_residuals, rcond=None)[
                    0
                ]
            residual_points = anchor_points
        return cls(
            degree,
            center,
            scale,
            np.percentile(standardized, 1.0, axis=0) - 0.15,
            np.percentile(standardized, 99.0, axis=0) + 0.15,
            coefficients,
            anchor_equivalent_targets,
            residual_points,
            residual_coefficients,
            residual_gamma,
            residual_alpha if local_residual else None,
        )

    def correct_direction(self, direction: NDArray[np.float64]) -> NDArray[np.float64]:
        angles = _angles_degrees(normalize_vector(direction))
        standardized = np.clip(
            (angles - self.angle_center) / self.angle_scale,
            self.angle_lower,
            self.angle_upper,
        )
        corrected = _design(standardized[None, :], self.degree)[0] @ self.coefficients
        if (
            self.residual_anchor_points is not None
            and self.residual_anchor_coefficients is not None
        ):
            distances = _squared_distances(standardized[None, :], self.residual_anchor_points)
            corrected += (
                np.exp(-self.residual_gamma * distances)[0] @ self.residual_anchor_coefficients
            )
        return gaze_angles_to_vector(
            math.radians(float(corrected[0])), math.radians(float(corrected[1]))
        )

    def correct_prediction(
        self, gaze: GazePrediction, pose: HeadPose, face: FaceObservation
    ) -> GazePrediction:
        del pose, face
        corrected = self.correct_direction(gaze.ray.direction)
        pitch, yaw = gaze_vector_to_angles(corrected)
        return replace(
            gaze,
            yaw=math.degrees(yaw),
            pitch=math.degrees(pitch),
            vector_3d=corrected,
            ray=GazeRay(np.asarray(gaze.ray.origin, dtype=np.float64).copy(), corrected),
            raw_ray=gaze.raw_ray or gaze.ray,
            raw_vector_3d=(
                np.asarray(gaze.raw_vector_3d, dtype=np.float64).copy()
                if gaze.raw_vector_3d is not None
                else np.asarray(gaze.vector_3d, dtype=np.float64).copy()
            ),
        )

    def correct_feature_direction(
        self, features: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        del features
        return self.correct_direction(direction)

    def correct_feature_ray(self, features: NDArray[np.float64], ray: GazeRay) -> GazeRay:
        return GazeRay(
            np.asarray(ray.origin, dtype=np.float64).copy(),
            self.correct_feature_direction(features, ray.direction),
        )

    def validate(
        self,
        samples: Sequence[GeometryValidationSample],
        monitor: MonitorGeometry,
    ) -> PersonalRayValidation:
        grouped: dict[tuple[float, float, str], list[NDArray[np.float64]]] = {}
        for sample in samples:
            direction = self.correct_direction(sample.gaze_direction)
            hit = intersect_gaze_ray_with_monitor(
                GazeRay(np.asarray(sample.gaze_origin, dtype=np.float64), direction),
                monitor,
            )
            if math.isfinite(hit.raw_x) and math.isfinite(hit.raw_y):
                key = (sample.target.x, sample.target.y, sample.target.region)
                grouped.setdefault(key, []).append(
                    np.asarray([hit.raw_x, hit.raw_y, *sample.gaze_origin], dtype=np.float64)
                )
        observations = []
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
            raise ValueError("personal ray validation lacks target coverage")
        return PersonalRayValidation(
            observations,
            float(np.median(errors)),
            float(np.percentile(errors, 95)),
            float(np.max(errors)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "personal-gaze-ray",
            "degree": self.degree,
            "angle_center": self.angle_center.tolist(),
            "angle_scale": self.angle_scale.tolist(),
            "angle_lower": self.angle_lower.tolist(),
            "angle_upper": self.angle_upper.tolist(),
            "coefficients": self.coefficients.tolist(),
            "anchor_equivalent_targets": self.anchor_equivalent_targets,
            "residual_anchor_points": (
                None
                if self.residual_anchor_points is None
                else self.residual_anchor_points.tolist()
            ),
            "residual_anchor_coefficients": (
                None
                if self.residual_anchor_coefficients is None
                else self.residual_anchor_coefficients.tolist()
            ),
            "residual_gamma": self.residual_gamma,
            "residual_alpha": self.residual_alpha,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "personal-gaze-ray":
            raise ValueError("unsupported personal ray-correction type")
        return cls(
            int(data["degree"]),
            np.asarray(data["angle_center"], dtype=np.float64),
            np.asarray(data["angle_scale"], dtype=np.float64),
            np.asarray(data["angle_lower"], dtype=np.float64),
            np.asarray(data["angle_upper"], dtype=np.float64),
            np.asarray(data["coefficients"], dtype=np.float64),
            float(data["anchor_equivalent_targets"]),
            (
                None
                if data.get("residual_anchor_points") is None
                else np.asarray(data["residual_anchor_points"], dtype=np.float64)
            ),
            (
                None
                if data.get("residual_anchor_coefficients") is None
                else np.asarray(data["residual_anchor_coefficients"], dtype=np.float64)
            ),
            float(data.get("residual_gamma", 1.0)),
            (None if data.get("residual_alpha") is None else float(data["residual_alpha"])),
        )
