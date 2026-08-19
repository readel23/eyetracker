from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from eyetracker.compat import UTC
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.screen.geometry import (
    MonitorGeometry,
    euler_degrees_to_matrix,
)
from eyetracker.vision.face_model import EYE_CENTER_MODEL_MM
from eyetracker.vision.geometry import normalize_vector, rotation_matrix_to_euler_degrees

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PointGeometrySample:
    repetition: int
    pose_key: str
    fixation: str
    target_key: str
    target_x_px: float
    target_y_px: float
    state: FloatArray
    raw_origin: FloatArray
    raw_direction: FloatArray
    head_rotation: FloatArray
    head_translation: FloatArray
    confidence: float
    timestamp_unix: float


@dataclass(frozen=True, slots=True)
class PoseDirectionModel:
    neutral_state: FloatArray
    state_scale: FloatArray
    neutral_gaze_angles: FloatArray
    gaze_angle_scale: FloatArray
    coefficients: FloatArray

    def correct(self, state: FloatArray, direction: FloatArray) -> FloatArray:
        raw_angles = _angles_degrees(direction)
        normalized_state = (
            np.asarray(state, dtype=np.float64) - self.neutral_state
        ) / self.state_scale
        normalized_gaze = (raw_angles - self.neutral_gaze_angles) / self.gaze_angle_scale
        design = np.concatenate(
            (np.ones(1, dtype=np.float64), normalized_state, normalized_gaze)
        )
        correction = design @ self.coefficients
        pitch, yaw = gaze_vector_to_angles(normalize_vector(direction))
        return gaze_angles_to_vector(
            pitch + math.radians(float(correction[0])),
            yaw + math.radians(float(correction[1])),
        )


@dataclass(frozen=True, slots=True)
class PointGeometryFit:
    rotation: FloatArray
    translation_mm: FloatArray
    origin_scale: float
    eye_center_model_mm: FloatArray
    direction_model: PoseDirectionModel
    screen_residuals_mm: FloatArray
    lens_errors_deg: FloatArray
    condition_number: float


@dataclass(frozen=True, slots=True)
class PointGeometryExperimentReport:
    accepted: bool
    reason: str
    monitor: MonitorGeometry
    sample_count: int
    lens_sample_count: int
    screen_sample_count: int
    median_holdout_mm: float
    p95_holdout_mm: float
    lens_holdout_p95_deg: float
    split_translation_mm: float
    split_rotation_deg: float
    split_scale_relative: float
    split_eye_center_mm: float
    fit_median_mm: float
    fit_p95_mm: float
    condition_number: float
    eye_center_model_mm: FloatArray
    direction_model: PoseDirectionModel
    pose_coverage: FloatArray
    origin_coverage_mm: FloatArray


# Acceptance criteria directly encode the requested engineering accuracy and
# independent repeatability. They are gates only; none is added to XYZ.
MAX_SPLIT_TRANSLATION_MM = 10.0
MAX_SPLIT_ROTATION_DEG = 1.5
MAX_SPLIT_SCALE_RELATIVE = 0.03
MAX_SPLIT_EYE_CENTER_MM = 5.0
MAX_HOLDOUT_MEDIAN_MM = 12.0
MAX_HOLDOUT_P95_MM = 25.0
MAX_LENS_HOLDOUT_P95_DEG = 1.5
MAX_CONDITION_NUMBER = 100_000.0


def _angles_degrees(direction: FloatArray) -> FloatArray:
    pitch, yaw = gaze_vector_to_angles(normalize_vector(direction))
    return np.degrees(np.asarray([pitch, yaw], dtype=np.float64))


def _fit_direction_model(
    samples: list[PointGeometrySample],
    expected_directions: FloatArray | None = None,
    *,
    reference: PoseDirectionModel | None = None,
) -> PoseDirectionModel:
    selected = (
        [sample for sample in samples if sample.fixation == "lens"]
        if expected_directions is None
        else samples
    )
    if len(selected) < 35 or len({sample.pose_key for sample in selected}) < 8:
        raise ValueError("point geometry needs lens fixations in at least eight head poses")
    states = np.asarray([sample.state for sample in selected], dtype=np.float64)
    raw_directions = np.asarray(
        [sample.raw_direction for sample in selected], dtype=np.float64
    )
    raw_angles = np.asarray(
        [_angles_degrees(direction) for direction in raw_directions], dtype=np.float64
    )
    neutral_values = [sample.state for sample in selected if sample.pose_key == "neutral"]
    if len(neutral_values) < 4:
        raise ValueError("point geometry needs a neutral lens anchor")
    neutral_state = (
        reference.neutral_state
        if reference is not None
        else np.median(np.asarray(neutral_values), axis=0)
    )
    state_scale = (
        reference.state_scale
        if reference is not None
        else np.maximum(
            np.percentile(np.abs(states - neutral_state), 95.0, axis=0),
            np.asarray([8.0, 6.0, 5.0, 0.035, 0.035], dtype=np.float64),
        )
    )
    neutral_gaze = (
        reference.neutral_gaze_angles
        if reference is not None
        else np.median(raw_angles, axis=0)
    )
    gaze_scale = (
        reference.gaze_angle_scale
        if reference is not None
        else np.maximum(
            np.percentile(np.abs(raw_angles - neutral_gaze), 95.0, axis=0),
            np.asarray([8.0, 10.0], dtype=np.float64),
        )
    )
    design = np.column_stack(
        (
            np.ones(len(selected), dtype=np.float64),
            (states - neutral_state) / state_scale,
            (raw_angles - neutral_gaze) / gaze_scale,
        )
    )
    if expected_directions is None:
        expected = np.asarray(
            [normalize_vector(-sample.raw_origin) for sample in selected],
            dtype=np.float64,
        )
    else:
        expected = np.asarray(expected_directions, dtype=np.float64)
        if expected.shape != raw_directions.shape:
            raise ValueError("expected gaze directions do not match point samples")
    targets = np.asarray(
        [
            (_angles_degrees(truth) - _angles_degrees(raw) + 180.0) % 360.0
            - 180.0
            for truth, raw in zip(expected, raw_directions, strict=True)
        ],
        dtype=np.float64,
    )
    stage_counts: dict[tuple[int, str, str, str], int] = {}
    for sample in selected:
        key = (sample.repetition, sample.pose_key, sample.fixation, sample.target_key)
        stage_counts[key] = stage_counts.get(key, 0) + 1
    weights = np.asarray(
        [
            max(sample.confidence, 0.05)
            * (5.0 if sample.fixation == "lens" else 1.0)
            / stage_counts[
                (sample.repetition, sample.pose_key, sample.fixation, sample.target_key)
            ]
            for sample in selected
        ],
        dtype=np.float64,
    )
    weights *= len(weights) / max(float(np.sum(weights)), 1e-9)
    # Eight low-dimensional coefficients for dozens of independent
    # pose/target cells.  This cannot memorize one correction per pose as the
    # previous 11-column hinge basis did.
    regularization = np.eye(design.shape[1], dtype=np.float64) * 0.35
    regularization[0, 0] = 0.02
    # Angular gain is the only residual term that can partially imitate a
    # monocular metric-scale change.  Keep it much more strongly regularized
    # than bias/pose terms so parallax, not a screen-angle warp, identifies
    # the physical scale.
    regularization[-2:, -2:] = np.eye(2, dtype=np.float64) * 4.0
    # The direct lens fixation is the independent physical direction anchor.
    # During joint screen/lens refinement retain that solution as the prior;
    # otherwise the residual direction model can trade an angular warp for
    # metric eye-origin scale and produce an excellent screen fit with the
    # wrong 3-D geometry.
    prior = (
        reference.coefficients
        if reference is not None
        else np.zeros((design.shape[1], 2), dtype=np.float64)
    )
    coefficients = np.zeros((design.shape[1], 2), dtype=np.float64)
    robust = np.ones(len(design), dtype=np.float64)
    for _ in range(10):
        effective = weights * robust
        coefficients = np.linalg.solve(
            design.T @ (effective[:, None] * design) + regularization,
            design.T @ (effective[:, None] * targets) + regularization @ prior,
        )
        errors = np.linalg.norm(targets - design @ coefficients, axis=1)
        median = float(np.median(errors))
        sigma = max(float(np.median(np.abs(errors - median))) * 1.4826, 0.15)
        robust = np.minimum(1.0, (2.5 * sigma) / np.maximum(errors, 1e-9))
    return PoseDirectionModel(
        neutral_state,
        state_scale,
        neutral_gaze,
        gaze_scale,
        coefficients,
    )


def _proper_rotation(source: FloatArray, destination: FloatArray, weights: FloatArray) -> FloatArray:
    covariance = (source * weights[:, None]).T @ destination
    left, _, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        right[-1, :] *= -1.0
        rotation = right.T @ left.T
    return np.asarray(rotation, dtype=np.float64)


def _rotation_distance_degrees(first: FloatArray, second: FloatArray) -> float:
    cosine = float(np.clip((np.trace(first.T @ second) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _screen_arrays(
    samples: list[PointGeometrySample],
    monitor: MonitorGeometry,
    model: PoseDirectionModel,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    screen = [sample for sample in samples if sample.fixation == "screen"]
    if len(screen) < 35 or len({sample.target_key for sample in screen}) < 5:
        raise ValueError("point geometry needs five screen targets across multiple poses")
    pose_targets: dict[tuple[int, str], set[str]] = {}
    for sample in screen:
        pose_targets.setdefault((sample.repetition, sample.pose_key), set()).add(
            sample.target_key
        )
    crossed_pose_count = sum(len(targets) >= 5 for targets in pose_targets.values())
    if crossed_pose_count < 8:
        raise ValueError(
            "point geometry needs all five screen targets in at least eight head poses"
        )
    group_counts: dict[tuple[int, str, str], int] = {}
    for sample in screen:
        key = (sample.repetition, sample.pose_key, sample.target_key)
        group_counts[key] = group_counts.get(key, 0) + 1
    origins, directions, targets, weights = [], [], [], []
    for sample in screen:
        x_mm, y_mm = monitor.pixels_to_millimeters(
            sample.target_x_px, sample.target_y_px
        )
        origins.append(sample.raw_origin)
        directions.append(model.correct(sample.state, sample.raw_direction))
        targets.append(np.asarray([x_mm, y_mm, 0.0], dtype=np.float64))
        key = (sample.repetition, sample.pose_key, sample.target_key)
        weights.append(max(sample.confidence, 0.05) / group_counts[key])
    return tuple(
        np.asarray(values, dtype=np.float64)
        for values in (origins, directions, targets, weights)
    )


def _fit_geometry_once(
    origins: FloatArray,
    directions: FloatArray,
    targets: FloatArray,
    weights: FloatArray,
    initial_rotation: FloatArray,
) -> tuple[FloatArray, FloatArray, float, FloatArray, float]:
    rotation = np.asarray(initial_rotation, dtype=np.float64).copy()
    robust = np.ones(len(targets), dtype=np.float64)
    state = np.asarray([0.0, 0.0, 10.0, 1.0], dtype=np.float64)
    condition = math.inf
    for _ in range(60):
        monitor_directions = (rotation @ directions.T).T
        projectors = np.eye(3)[None, :, :] - np.einsum(
            "ni,nj->nij", monitor_directions, monitor_directions
        )
        origin_scale_columns = np.einsum(
            "nij,nj->ni", projectors, (rotation @ origins.T).T
        )
        matrices = np.concatenate(
            [projectors, origin_scale_columns[:, :, None]], axis=2
        )
        rhs = np.einsum("nij,nj->ni", projectors, targets)
        effective = weights * robust
        root = np.sqrt(effective)
        flat_matrix = (matrices * root[:, None, None]).reshape(-1, 4)
        flat_rhs = (rhs * root[:, None]).reshape(-1)
        singular = np.linalg.svd(flat_matrix, compute_uv=False)
        condition = float(singular[0] / max(singular[-1], 1e-12))
        candidate_state, _, rank, _ = np.linalg.lstsq(flat_matrix, flat_rhs, rcond=None)
        if rank < 4 or not np.all(np.isfinite(candidate_state)) or candidate_state[3] <= 0.0:
            raise ValueError("point geometry is not observable from the measured eye origins")
        translation = candidate_state[:3]
        origin_scale = float(candidate_state[3])
        target_camera = (rotation.T @ (targets - translation).T).T
        scaled_origins = origin_scale * origins
        parameters = np.einsum(
            "ni,ni->n", directions, target_camera - scaled_origins
        )
        closest_camera = scaled_origins + directions * parameters[:, None]
        source_center = np.average(closest_camera, axis=0, weights=effective)
        target_center = np.average(targets, axis=0, weights=effective)
        candidate_rotation = _proper_rotation(
            closest_camera - source_center,
            targets - target_center,
            effective,
        )
        ray_origins = translation + (candidate_rotation @ scaled_origins.T).T
        ray_directions = (candidate_rotation @ directions.T).T
        residuals = np.linalg.norm(
            np.cross(ray_directions, targets - ray_origins), axis=1
        )
        median = float(np.median(residuals))
        sigma = max(float(np.median(np.abs(residuals - median))) * 1.4826, 0.5)
        candidate_robust = np.minimum(1.0, (2.5 * sigma) / np.maximum(residuals, 1e-9))
        change = max(
            _rotation_distance_degrees(rotation, candidate_rotation),
            float(np.linalg.norm(candidate_state - state)) / 10.0,
            float(np.max(np.abs(candidate_robust - robust))),
        )
        rotation = candidate_rotation
        state = candidate_state
        robust = candidate_robust
        if change < 1e-4:
            break
    translation = state[:3]
    origin_scale = float(state[3])
    scaled_origins = origin_scale * origins
    ray_origins = translation + (rotation @ scaled_origins.T).T
    ray_directions = (rotation @ directions.T).T
    parameters = np.einsum("ni,ni->n", ray_directions, targets - ray_origins)
    residuals = np.linalg.norm(np.cross(ray_directions, targets - ray_origins), axis=1)
    if np.mean(parameters > 0.0) < 0.95 or np.mean(ray_origins[:, 2] > 0.0) < 0.95:
        raise ValueError("point geometry converged to a non-physical ray direction")
    return rotation, translation, origin_scale, residuals, condition


def _expected_directions(
    samples: list[PointGeometrySample],
    monitor: MonitorGeometry,
    rotation: FloatArray,
    translation: FloatArray,
    origin_scale: float,
) -> FloatArray:
    expected = []
    for sample in samples:
        if sample.fixation == "lens":
            expected.append(normalize_vector(-sample.raw_origin))
            continue
        x_mm, y_mm = monitor.pixels_to_millimeters(
            sample.target_x_px, sample.target_y_px
        )
        target = np.asarray([x_mm, y_mm, 0.0], dtype=np.float64)
        target_camera = rotation.T @ (target - translation)
        expected.append(
            normalize_vector(target_camera - origin_scale * sample.raw_origin)
        )
    return np.asarray(expected, dtype=np.float64)


def _rotation_increment(vector: FloatArray) -> FloatArray:
    """Return an SO(3) exponential without introducing another dependency."""
    angle = float(np.linalg.norm(vector))
    if angle <= 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = np.asarray(vector, dtype=np.float64) / angle
    skew = np.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _joint_refine_geometry(
    samples: list[PointGeometrySample],
    monitor: MonitorGeometry,
    initial_model: PoseDirectionModel,
    initial_rotation: FloatArray,
    initial_translation: FloatArray,
    initial_scale: float,
) -> tuple[PoseDirectionModel, FloatArray, FloatArray, float, float]:
    """Jointly solve geometry and the low-dimensional direction correction.

    Lens observations constrain direction independently of the monitor, while
    five crossed screen targets constrain camera extrinsics and metric
    parallax.  Solving both residual families together avoids the circular
    fixed point produced by alternating a screen warp and a geometry fit.
    """
    origins = np.asarray([sample.raw_origin for sample in samples], dtype=np.float64)
    raw_angles = np.asarray(
        [_angles_degrees(sample.raw_direction) for sample in samples],
        dtype=np.float64,
    )
    states = np.asarray([sample.state for sample in samples], dtype=np.float64)
    design = np.column_stack(
        (
            np.ones(len(samples), dtype=np.float64),
            (states - initial_model.neutral_state) / initial_model.state_scale,
            (raw_angles - initial_model.neutral_gaze_angles)
            / initial_model.gaze_angle_scale,
        )
    )
    screen_mask = np.asarray(
        [sample.fixation == "screen" for sample in samples], dtype=bool
    )
    targets = np.zeros((len(samples), 3), dtype=np.float64)
    for index, sample in enumerate(samples):
        if not screen_mask[index]:
            continue
        x_mm, y_mm = monitor.pixels_to_millimeters(
            sample.target_x_px, sample.target_y_px
        )
        targets[index] = np.asarray([x_mm, y_mm, 0.0], dtype=np.float64)

    group_counts: dict[tuple[int, str, str, str], int] = {}
    for sample in samples:
        key = (sample.repetition, sample.pose_key, sample.fixation, sample.target_key)
        group_counts[key] = group_counts.get(key, 0) + 1
    base_weights = np.asarray(
        [
            max(sample.confidence, 0.05)
            * (5.0 if sample.fixation == "lens" else 1.0)
            / group_counts[
                (sample.repetition, sample.pose_key, sample.fixation, sample.target_key)
            ]
            for sample in samples
        ],
        dtype=np.float64,
    )
    base_weights *= len(base_weights) / max(float(np.sum(base_weights)), 1e-9)

    rotation = np.asarray(initial_rotation, dtype=np.float64).copy()
    translation = np.asarray(initial_translation, dtype=np.float64).copy()
    origin_scale = float(initial_scale)
    coefficients = initial_model.coefficients.copy()
    active_design_columns = [0] + [
        column
        for column in range(1, design.shape[1])
        if float(np.ptp(design[:, column])) > 1e-4
    ]
    active_coefficient_indices = [
        column * coefficients.shape[1] + axis
        for column in active_design_columns
        for axis in range(coefficients.shape[1])
    ]

    def residuals(
        candidate_rotation: FloatArray,
        candidate_translation: FloatArray,
        candidate_scale: float,
        candidate_coefficients: FloatArray,
    ) -> FloatArray:
        correction = design @ candidate_coefficients
        pitch = np.radians(raw_angles[:, 0] + correction[:, 0])
        yaw = np.radians(raw_angles[:, 1] + correction[:, 1])
        cosine = np.cos(pitch)
        corrected = -np.column_stack(
            (cosine * np.sin(yaw), np.sin(pitch), cosine * np.cos(yaw))
        )
        expected = -origins.copy()
        screen_camera = (
            candidate_rotation.T
            @ (targets[screen_mask] - candidate_translation).T
        ).T - candidate_scale * origins[screen_mask]
        expected[screen_mask] = screen_camera
        expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1e-9)
        return np.cross(corrected, expected) * (180.0 / math.pi)

    epsilons = np.asarray(
        [0.05] * 3
        + [1e-4] * 3
        + [1e-4]
        + [1e-3] * len(active_coefficient_indices),
        dtype=np.float64,
    )
    damping = 1e-3
    condition = math.inf
    for _ in range(15):
        base = residuals(rotation, translation, origin_scale, coefficients)
        norms = np.linalg.norm(base, axis=1)
        median = float(np.median(norms))
        sigma = max(float(np.median(np.abs(norms - median))) * 1.4826, 0.1)
        robust = np.minimum(1.0, (2.5 * sigma) / np.maximum(norms, 1e-9))
        root_weights = np.sqrt(base_weights * robust)
        weighted_base = (base * root_weights[:, None]).reshape(-1)

        columns = []
        for parameter, epsilon in enumerate(epsilons):
            candidate_rotation = rotation
            candidate_translation = translation.copy()
            candidate_scale = origin_scale
            candidate_coefficients = coefficients.copy()
            if parameter < 3:
                candidate_translation[parameter] += epsilon
            elif parameter < 6:
                delta = np.zeros(3, dtype=np.float64)
                delta[parameter - 3] = epsilon
                candidate_rotation = _rotation_increment(delta) @ rotation
            elif parameter == 6:
                candidate_scale *= math.exp(epsilon)
            else:
                coefficient = active_coefficient_indices[parameter - 7]
                candidate_coefficients.flat[coefficient] += epsilon
            shifted = residuals(
                candidate_rotation,
                candidate_translation,
                candidate_scale,
                candidate_coefficients,
            )
            columns.append(
                ((shifted - base) * root_weights[:, None]).reshape(-1) / epsilon
            )
        jacobian = np.column_stack(columns)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        condition = float(singular[0] / max(singular[-1], 1e-12))
        normal = jacobian.T @ jacobian
        step = np.linalg.solve(
            normal + damping * np.diag(np.maximum(np.diag(normal), 1.0)),
            -(jacobian.T @ weighted_base),
        )
        old_cost = float(weighted_base @ weighted_base)
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial_translation = translation + fraction * step[:3]
            trial_rotation = _rotation_increment(fraction * step[3:6]) @ rotation
            trial_scale = origin_scale * math.exp(float(fraction * step[6]))
            trial_coefficients = coefficients.copy()
            trial_coefficients.flat[active_coefficient_indices] += fraction * step[7:]
            trial = residuals(
                trial_rotation,
                trial_translation,
                trial_scale,
                trial_coefficients,
            )
            trial_cost = float(
                np.sum((trial * root_weights[:, None]) ** 2)
            )
            if trial_cost < old_cost:
                translation = trial_translation
                rotation = trial_rotation
                origin_scale = trial_scale
                coefficients = trial_coefficients
                accepted = True
                break
        if not accepted:
            damping *= 10.0
            if damping >= 1e5:
                break
            continue
        damping = max(damping * 0.3, 1e-6)
        if float(np.linalg.norm(fraction * step)) < 1e-5:
            break

    return (
        replace(initial_model, coefficients=coefficients),
        rotation,
        translation,
        origin_scale,
        condition,
    )


def fit_point_geometry(
    samples: list[PointGeometrySample],
    monitor: MonitorGeometry,
    *,
    initial_rotation: FloatArray | None = None,
) -> PointGeometryFit:
    if len(samples) < 80:
        raise ValueError("point geometry experiment has too few reliable frames")
    start_rotation = (
        euler_degrees_to_matrix(monitor.camera_rotation_deg)
        if initial_rotation is None
        else np.asarray(initial_rotation, dtype=np.float64)
    )
    model = _fit_direction_model(samples)
    arrays = _screen_arrays(samples, monitor, model)
    rotation, translation, origin_scale, residuals, condition = _fit_geometry_once(
        *arrays, start_rotation
    )
    model, rotation, translation, origin_scale, _ = _joint_refine_geometry(
        samples,
        monitor,
        model,
        rotation,
        translation,
        origin_scale,
    )
    arrays = _screen_arrays(samples, monitor, model)
    rotation, translation, origin_scale, residuals, condition = _fit_geometry_once(
        *arrays, rotation
    )
    lens_errors = []
    for sample in samples:
        if sample.fixation != "lens":
            continue
        expected = normalize_vector(-sample.raw_origin)
        corrected = model.correct(sample.state, sample.raw_direction)
        lens_errors.append(
            math.degrees(
                math.acos(float(np.clip(expected @ corrected, -1.0, 1.0)))
            )
        )
    return PointGeometryFit(
        rotation,
        translation,
        origin_scale,
        EYE_CENTER_MODEL_MM.copy(),
        model,
        residuals,
        np.asarray(lens_errors, dtype=np.float64),
        condition,
    )


def _evaluate_screen_samples(
    fit: PointGeometryFit,
    samples: list[PointGeometrySample],
    monitor: MonitorGeometry,
) -> FloatArray:
    errors = []
    for sample in samples:
        if sample.fixation != "screen":
            continue
        x_mm, y_mm = monitor.pixels_to_millimeters(
            sample.target_x_px, sample.target_y_px
        )
        target = np.asarray([x_mm, y_mm, 0.0], dtype=np.float64)
        origin_camera = fit.origin_scale * sample.raw_origin
        direction_camera = fit.direction_model.correct(sample.state, sample.raw_direction)
        origin = fit.translation_mm + fit.rotation @ origin_camera
        direction = fit.rotation @ direction_camera
        errors.append(float(np.linalg.norm(np.cross(direction, target - origin))))
    return np.asarray(errors, dtype=np.float64)


def _evaluate_lens_samples(
    fit: PointGeometryFit, samples: list[PointGeometrySample]
) -> FloatArray:
    errors = []
    for sample in samples:
        if sample.fixation != "lens":
            continue
        expected = normalize_vector(-sample.raw_origin)
        corrected = fit.direction_model.correct(sample.state, sample.raw_direction)
        errors.append(math.degrees(math.acos(float(np.clip(expected @ corrected, -1.0, 1.0)))))
    return np.asarray(errors, dtype=np.float64)


def run_point_geometry_experiment(
    samples: list[PointGeometrySample], monitor: MonitorGeometry
) -> PointGeometryExperimentReport:
    repetitions = sorted({sample.repetition for sample in samples})
    if repetitions != [0, 1]:
        raise ValueError("point geometry needs two complete independent passes")
    first_samples = [sample for sample in samples if sample.repetition == 0]
    second_samples = [sample for sample in samples if sample.repetition == 1]
    first = fit_point_geometry(first_samples, monitor)
    second = fit_point_geometry(second_samples, monitor)
    first_holdout = _evaluate_screen_samples(first, second_samples, monitor)
    second_holdout = _evaluate_screen_samples(second, first_samples, monitor)
    lens_holdout = np.concatenate(
        (
            _evaluate_lens_samples(first, second_samples),
            _evaluate_lens_samples(second, first_samples),
        )
    )
    holdout = np.concatenate((first_holdout, second_holdout))
    full = fit_point_geometry(samples, monitor)
    split_translation = float(np.linalg.norm(first.translation_mm - second.translation_mm))
    split_rotation = _rotation_distance_degrees(first.rotation, second.rotation)
    split_scale = abs(first.origin_scale - second.origin_scale) / max(
        (first.origin_scale + second.origin_scale) * 0.5, 1e-9
    )
    split_eye = float(
        np.linalg.norm(first.eye_center_model_mm - second.eye_center_model_mm)
    )
    median_holdout = float(np.median(holdout))
    p95_holdout = float(np.percentile(holdout, 95.0))
    lens_p95 = float(np.percentile(lens_holdout, 95.0))
    fit_median = float(np.median(full.screen_residuals_mm))
    fit_p95 = float(np.percentile(full.screen_residuals_mm, 95.0))
    reasons = []
    if split_translation > MAX_SPLIT_TRANSLATION_MM:
        reasons.append(f"split translation {split_translation:.1f} > {MAX_SPLIT_TRANSLATION_MM:.0f} mm")
    if split_rotation > MAX_SPLIT_ROTATION_DEG:
        reasons.append(f"split rotation {split_rotation:.2f} > {MAX_SPLIT_ROTATION_DEG:.1f} deg")
    if split_scale > MAX_SPLIT_SCALE_RELATIVE:
        reasons.append(f"split scale {split_scale:.1%} > {MAX_SPLIT_SCALE_RELATIVE:.0%}")
    if split_eye > MAX_SPLIT_EYE_CENTER_MM:
        reasons.append(f"split eye center {split_eye:.1f} > {MAX_SPLIT_EYE_CENTER_MM:.0f} mm")
    if median_holdout > MAX_HOLDOUT_MEDIAN_MM or p95_holdout > MAX_HOLDOUT_P95_MM:
        reasons.append(f"holdout {median_holdout:.1f}/{p95_holdout:.1f} mm is too large")
    if lens_p95 > MAX_LENS_HOLDOUT_P95_DEG:
        reasons.append(f"lens holdout P95 {lens_p95:.2f} deg is too large")
    if full.condition_number > MAX_CONDITION_NUMBER:
        reasons.append(f"condition {full.condition_number:.0f} is too large")
    if not 0.60 <= full.origin_scale <= 1.50:
        reasons.append(
            f"measured eye-origin scale {full.origin_scale:.2f} is anatomically implausible"
        )
    accepted = not reasons
    confidence = float(
        np.clip(
            math.exp(-median_holdout / 12.0)
            * math.exp(-p95_holdout / 25.0)
            * math.exp(-split_translation / 10.0)
            * math.exp(-split_rotation / 1.5),
            0.0,
            1.0,
        )
    )
    candidate = replace(
        monitor,
        camera_offset_mm=full.translation_mm,
        camera_rotation_deg=np.asarray(rotation_matrix_to_euler_degrees(full.rotation)),
        camera_origin_scale=full.origin_scale,
        gaze_bias_rotation=np.eye(3, dtype=np.float64),
        camera_geometry_source=(
            "experimental-point-bundle-v2-accepted"
            if accepted
            else "experimental-point-bundle-v2-rejected"
        ),
        camera_geometry_confidence=confidence,
        camera_geometry_residual_mm=fit_median,
        camera_geometry_observations=sum(sample.fixation == "screen" for sample in samples),
    )
    states = np.asarray([sample.state[:3] for sample in samples], dtype=np.float64)
    origins = np.asarray([sample.raw_origin for sample in samples], dtype=np.float64)
    return PointGeometryExperimentReport(
        accepted=accepted,
        reason="accepted by grouped holdout" if accepted else "; ".join(reasons),
        monitor=candidate,
        sample_count=len(samples),
        lens_sample_count=sum(sample.fixation == "lens" for sample in samples),
        screen_sample_count=sum(sample.fixation == "screen" for sample in samples),
        median_holdout_mm=median_holdout,
        p95_holdout_mm=p95_holdout,
        lens_holdout_p95_deg=lens_p95,
        split_translation_mm=split_translation,
        split_rotation_deg=split_rotation,
        split_scale_relative=split_scale,
        split_eye_center_mm=split_eye,
        fit_median_mm=fit_median,
        fit_p95_mm=fit_p95,
        condition_number=full.condition_number,
        eye_center_model_mm=full.eye_center_model_mm,
        direction_model=full.direction_model,
        pose_coverage=np.ptp(states, axis=0),
        origin_coverage_mm=np.ptp(origins, axis=0),
    )


class PointGeometryExperimentStore:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or self.default_directory()

    @staticmethod
    def default_directory() -> Path:
        override = os.environ.get("OPENGAZE_POINT_GEOMETRY_RUNS")
        if override:
            return Path(override)
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
        return base / "OpenGaze" / "point_geometry_runs"

    def save(
        self,
        report: PointGeometryExperimentReport | None,
        samples: list[PointGeometrySample],
        *,
        failure_reason: str = "",
        source_monitor: MonitorGeometry | None = None,
    ) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        created = datetime.now(UTC)
        path = self.directory / created.strftime("point-geometry-%Y%m%d-%H%M%S-%f.npz")
        temporary = path.with_suffix(".tmp")
        metadata = {
            "version": 2,
            "created_at": created.isoformat(),
            "privacy": "numeric rays, rigid head pose and known targets only; no camera images",
            "failure_reason": failure_reason,
            "source_monitor": (
                None
                if source_monitor is None
                else {
                    "pixel_size": [
                        source_monitor.pixel_width,
                        source_monitor.pixel_height,
                    ],
                    "physical_size_mm": [
                        source_monitor.physical_width_mm,
                        source_monitor.physical_height_mm,
                    ],
                    "camera_offset_mm": source_monitor.camera_offset_mm.tolist(),
                    "camera_rotation_deg": source_monitor.camera_rotation_deg.tolist(),
                    "camera_origin_scale": source_monitor.camera_origin_scale,
                    "camera_geometry_source": source_monitor.camera_geometry_source,
                }
            ),
            "report": None if report is None else _report_json(report),
        }
        with temporary.open("wb") as output:
            np.savez_compressed(
                output,
                metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
                repetition=np.asarray([sample.repetition for sample in samples], dtype=np.int16),
                pose_key=np.asarray([sample.pose_key for sample in samples], dtype="U24"),
                fixation=np.asarray([sample.fixation for sample in samples], dtype="U8"),
                target_key=np.asarray([sample.target_key for sample in samples], dtype="U24"),
                target_px=np.asarray(
                    [[sample.target_x_px, sample.target_y_px] for sample in samples],
                    dtype=np.float64,
                ).reshape(-1, 2),
                state=np.asarray([sample.state for sample in samples], dtype=np.float64).reshape(-1, 5),
                raw_origin=np.asarray([sample.raw_origin for sample in samples], dtype=np.float64).reshape(-1, 3),
                raw_direction=np.asarray([sample.raw_direction for sample in samples], dtype=np.float64).reshape(-1, 3),
                head_rotation=np.asarray([sample.head_rotation for sample in samples], dtype=np.float64).reshape(-1, 3, 3),
                head_translation=np.asarray([sample.head_translation for sample in samples], dtype=np.float64).reshape(-1, 3),
                confidence=np.asarray([sample.confidence for sample in samples], dtype=np.float64),
                timestamps_unix=np.asarray([sample.timestamp_unix for sample in samples], dtype=np.float64),
            )
        temporary.replace(path)
        return path


def _report_json(report: PointGeometryExperimentReport) -> dict[str, object]:
    payload = asdict(report)
    payload["monitor"] = {
        "camera_offset_mm": report.monitor.camera_offset_mm.tolist(),
        "camera_rotation_deg": report.monitor.camera_rotation_deg.tolist(),
        "camera_origin_scale": report.monitor.camera_origin_scale,
        "source": report.monitor.camera_geometry_source,
        "confidence": report.monitor.camera_geometry_confidence,
    }
    payload["direction_model"] = {
        "neutral_state": report.direction_model.neutral_state.tolist(),
        "state_scale": report.direction_model.state_scale.tolist(),
        "neutral_gaze_angles": report.direction_model.neutral_gaze_angles.tolist(),
        "gaze_angle_scale": report.direction_model.gaze_angle_scale.tolist(),
        "coefficients": report.direction_model.coefficients.tolist(),
    }
    for key, value in tuple(payload.items()):
        if isinstance(value, np.ndarray):
            payload[key] = value.tolist()
        elif isinstance(value, float) and not math.isfinite(value):
            payload[key] = None
    return payload
