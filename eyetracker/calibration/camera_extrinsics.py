from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.session import CalibrationSample
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.geometry import normalize_vector, rotation_matrix_to_euler_degrees

MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE = 0.40


@dataclass(frozen=True, slots=True)
class CameraExtrinsicsEstimate:
    monitor: MonitorGeometry
    observation_count: int
    lens_observation_count: int
    center_observation_count: int
    residual_median_mm: float
    residual_p95_mm: float
    condition_number: float
    split_translation_mm: float
    split_rotation_deg: float
    origin_coverage_mm: NDArray[np.float64]
    confidence: float
    split_scale_relative: float = 0.0
    guided_axis_disagreement_deg: float = 0.0
    position_source: str = "automatic-ray-parallax"
    unconstrained_translation_mm: NDArray[np.float64] | None = None
    anchor_disagreement_mm: float = math.nan
    screen_anchor_observation_count: int = 0


@dataclass(frozen=True, slots=True)
class _Fit:
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]
    scale: float
    bias: NDArray[np.float64]
    residuals: NDArray[np.float64]
    condition: float


def _proper_rotation(
    source: NDArray[np.float64],
    destination: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    covariance = (source * weights[:, None]).T @ destination
    left, _, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        right[-1, :] *= -1.0
        rotation = right.T @ left.T
    return np.asarray(rotation, dtype=np.float64)


def _rotation_distance_degrees(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    cosine = float(np.clip((np.trace(first.T @ second) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _minimal_alignment_rotation(
    source: NDArray[np.float64], destination: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map one measured direction to another without inventing axial twist."""
    source = source / np.linalg.norm(source)
    destination = destination / np.linalg.norm(destination)
    axis = np.cross(source, destination)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.clip(source @ destination, -1.0, 1.0))
    if sine < 1e-9:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)
        raise ValueError("camera-lens gaze bias is axially ambiguous")
    axis /= sine
    skew = np.asarray(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + skew * sine + (skew @ skew) * (1.0 - cosine)


def _axis_angle_rotation(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    unit = normalize_vector(axis)
    skew = np.asarray(
        [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]],
        dtype=np.float64,
    )
    sine = math.sin(float(angle))
    cosine = math.cos(float(angle))
    return np.eye(3) + skew * sine + (skew @ skew) * (1.0 - cosine)


def _has_forward_screen_intersections(
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64],
    bias: NDArray[np.float64],
) -> bool:
    """Return whether all labelled rays meet the monitor in their forward half-line."""
    ray_origins = translation + (rotation @ origins.T).T
    monitor_directions = (rotation @ bias @ directions.T).T
    ray_parameters = np.einsum("ni,ni->n", monitor_directions, targets - ray_origins)
    return bool(
        np.all(np.isfinite(ray_origins))
        and np.all(np.isfinite(ray_parameters))
        and np.all(ray_origins[:, 2] > 0.0)
        and np.all(ray_parameters > 0.0)
    )


def _guided_motion_rotation(
    samples: Sequence[CalibrationSample], parity: int | None = None
) -> NDArray[np.float64]:
    """Recover camera axes from labelled physical head translations.

    Opposite translations give two measured camera-space basis vectors.  No
    gaze direction, screen residual or assumed eye height participates here.
    """
    required = ("neutral", "left", "right", "up", "down")
    groups: dict[str, list[NDArray[np.float64]]] = {key: [] for key in required}
    counters = {key: 0 for key in required}
    for sample in samples:
        key = sample.geometry_motion_step
        if key not in groups:
            continue
        index = counters[key]
        counters[key] += 1
        if parity is not None and index % 2 != parity:
            continue
        origin = np.asarray(sample.gaze_origin, dtype=np.float64)
        if origin.shape == (3,) and np.all(np.isfinite(origin)):
            groups[key].append(origin)
    minimum = 3 if parity is not None else 6
    missing = [key for key in required if len(groups[key]) < minimum]
    if missing:
        raise ValueError("guided camera-axis motion is incomplete: " + ", ".join(missing))
    centers = {key: np.median(np.asarray(values), axis=0) for key, values in groups.items()}
    x_vector = centers["right"] - centers["left"]
    y_vector = centers["down"] - centers["up"]
    x_span = float(np.linalg.norm(x_vector))
    y_span = float(np.linalg.norm(y_vector))
    if x_span < 30.0 or y_span < 22.0:
        raise ValueError(
            "guided camera-axis motion needs wider opposite translations "
            f"(X {x_span:.0f}/30 mm, Y {y_span:.0f}/22 mm)"
        )
    x_axis = x_vector / x_span
    y_measured = y_vector / y_span
    orthogonality = abs(float(x_axis @ y_measured))
    if orthogonality > 0.45:
        raise ValueError(
            f"guided head translations were not axis-separated (axis cosine {orthogonality:.2f})"
        )
    neutral = centers["neutral"]
    x_midpoint_error = float(np.linalg.norm((centers["left"] + centers["right"]) * 0.5 - neutral))
    y_midpoint_error = float(np.linalg.norm((centers["up"] + centers["down"]) * 0.5 - neutral))
    if x_midpoint_error > x_span * 0.45 or y_midpoint_error > y_span * 0.45:
        raise ValueError(
            "guided head translations were not symmetric around neutral "
            f"(X {x_midpoint_error / x_span:.2f}, Y {y_midpoint_error / y_span:.2f})"
        )
    y_axis = y_measured - x_axis * float(x_axis @ y_measured)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    if z_axis[2] <= 0.25:
        raise ValueError("guided camera axes do not face the observed user")
    rotation = np.vstack((x_axis, y_axis, z_axis))
    angles = np.abs(np.asarray(rotation_matrix_to_euler_degrees(rotation)))
    if np.any(angles > np.asarray([40.0, 40.0, 20.0])):
        raise ValueError("guided camera-axis orientation is outside the observable mount range")
    return rotation


def _screen_facing_head_rotation(
    center_frames: Sequence[FoundationFrame], parity: int | None = None
) -> NDArray[np.float64]:
    """Measure camera-to-monitor rotation while the head faces the screen.

    Looking with the eyes alone does not constrain camera orientation. During
    the explicit screen-centre anchor the UI therefore asks the user to face
    the panel squarely. The inverse metric head rotation then maps camera axes
    to monitor axes. This is an observed orientation constraint, not an
    assumed eye height or a fitted screen offset.
    """
    rotations: list[NDArray[np.float64]] = []
    weights: list[float] = []
    for index, frame in enumerate(center_frames):
        if parity is not None and index % 2 != parity:
            continue
        evidence = frame.head_pose_evidence
        if evidence is None:
            continue
        vector = np.asarray(evidence.rotation_vector, dtype=np.float64).reshape(-1)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            continue
        head_to_camera, _ = cv2.Rodrigues(vector.reshape(3, 1))
        rotations.append(head_to_camera)
        weights.append(max(float(frame.confidence), 0.05))
    minimum = 4 if parity is not None else 8
    if len(rotations) < minimum:
        raise ValueError(
            "screen-facing camera orientation needs stable head-pose evidence "
            f"({len(rotations)}/{minimum} frames)"
        )
    values = np.asarray(rotations, dtype=np.float64)
    sample_weights = np.asarray(weights, dtype=np.float64)
    average = np.einsum("n,nij->ij", sample_weights, values) / np.sum(sample_weights)
    left, _, right = np.linalg.svd(average)
    head_to_camera = left @ right
    if np.linalg.det(head_to_camera) < 0.0:
        left[:, -1] *= -1.0
        head_to_camera = left @ right
    deviations = np.asarray(
        [_rotation_distance_degrees(head_to_camera, value) for value in values],
        dtype=np.float64,
    )
    if float(np.percentile(deviations, 95)) > 4.5:
        raise ValueError(
            "screen-facing head orientation was not stable enough "
            f"(P95 {np.percentile(deviations, 95):.1f} deg)"
        )
    return np.asarray(head_to_camera.T, dtype=np.float64)


def _target_balanced_arrays(
    samples: Sequence[CalibrationSample], monitor: MonitorGeometry
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    valid: list[tuple[CalibrationSample, NDArray[np.float64]]] = []
    counts: dict[tuple[float, float], int] = {}
    for sample in samples:
        origin = np.asarray(sample.gaze_origin, dtype=np.float64)
        direction = np.asarray(sample.gaze_direction, dtype=np.float64)
        if (
            origin.shape != (3,)
            or direction.shape != (3,)
            or not np.all(np.isfinite(origin))
            or not np.all(np.isfinite(direction))
        ):
            continue
        try:
            direction = normalize_vector(direction)
        except ValueError:
            continue
        key = (round(float(sample.target_x), 3), round(float(sample.target_y), 3))
        counts[key] = counts.get(key, 0) + 1
        valid.append((sample, direction))
    if len(valid) < 40 or len(counts) < 9:
        raise ValueError("automatic extrinsics need at least nine known screen targets")
    origins, directions, targets, weights = [], [], [], []
    for sample, direction in valid:
        key = (round(float(sample.target_x), 3), round(float(sample.target_y), 3))
        x_mm, y_mm = monitor.pixels_to_millimeters(sample.target_x, sample.target_y)
        origins.append(np.asarray(sample.gaze_origin, dtype=np.float64))
        directions.append(direction)
        targets.append(np.asarray([x_mm, y_mm, 0.0], dtype=np.float64))
        weights.append(max(float(sample.weight), 0.01) / counts[key])
    return tuple(np.asarray(value) for value in (origins, directions, targets, weights))


def _lens_arrays(
    frames: Sequence[FoundationFrame],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    measured, expected, weights = [], [], []
    for frame in frames:
        try:
            measured.append(normalize_vector(frame.direction))
            expected.append(normalize_vector(-frame.origin))
        except ValueError:
            continue
        weights.append(max(float(frame.confidence), 0.05))
    if len(measured) < 8:
        raise ValueError("automatic extrinsics need stable camera-lens observations")
    return np.asarray(measured), np.asarray(expected), np.asarray(weights)


def _center_anchor_arrays(
    frames: Sequence[FoundationFrame],
    target_weight: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    origins, directions, confidences = [], [], []
    for frame in frames:
        origin = np.asarray(frame.origin, dtype=np.float64)
        try:
            direction = normalize_vector(frame.direction)
        except ValueError:
            continue
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            continue
        origins.append(origin)
        directions.append(direction)
        confidences.append(max(float(frame.confidence), 0.05))
    if len(origins) < 8:
        raise ValueError("automatic extrinsics need stable screen-center observations")
    weights = np.asarray(confidences, dtype=np.float64)
    # The explicit centre fixation contributes the same total mass as one
    # labelled screen target, regardless of camera frame rate or capture length.
    weights *= float(target_weight) / max(float(np.sum(weights)), 1e-9)
    targets = np.zeros((len(origins), 3), dtype=np.float64)
    return np.asarray(origins), np.asarray(directions), targets, weights


def _guided_center_arrays(
    samples: Sequence[CalibrationSample],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return only rays captured while looking at the known screen centre.

    Screen-edge neural error is downstream of extrinsics and must never move
    the camera. Each labelled physical endpoint contributes equal total mass,
    independent of frame count.
    """
    valid: list[tuple[CalibrationSample, NDArray[np.float64]]] = []
    counts: dict[str, int] = {}
    for sample in samples:
        step = str(sample.geometry_motion_step)
        if not step:
            continue
        origin = np.asarray(sample.gaze_origin, dtype=np.float64)
        try:
            direction = normalize_vector(sample.gaze_direction)
        except ValueError:
            continue
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            continue
        counts[step] = counts.get(step, 0) + 1
        valid.append((sample, direction))
    required = {"neutral", "left", "right", "up", "down", "near", "far"}
    missing = sorted(required - counts.keys())
    if missing:
        raise ValueError("guided center-ray motion is incomplete: " + ", ".join(missing))
    origins, directions, weights = [], [], []
    for sample, direction in valid:
        step = str(sample.geometry_motion_step)
        origins.append(np.asarray(sample.gaze_origin, dtype=np.float64))
        directions.append(direction)
        weights.append(max(float(sample.weight), 0.01) / counts[step])
    targets = np.zeros((len(origins), 3), dtype=np.float64)
    return (
        np.asarray(origins),
        np.asarray(directions),
        targets,
        np.asarray(weights),
    )


def _screen_anchor_arrays(
    samples: Sequence[CalibrationSample],
    monitor: MonitorGeometry,
    target_weight: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Convert the five physical screen fixations into balanced metric endpoints."""
    grouped: dict[tuple[float, float], list[tuple[CalibrationSample, NDArray[np.float64]]]] = {}
    for sample in samples:
        origin = np.asarray(
            sample.neural_raw_gaze_origin
            if sample.neural_raw_gaze_origin is not None
            else sample.gaze_origin,
            dtype=np.float64,
        )
        try:
            direction = normalize_vector(
                sample.neural_raw_gaze_direction
                if sample.neural_raw_gaze_direction is not None
                else sample.gaze_direction
            )
        except ValueError:
            continue
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            continue
        key = (round(float(sample.target_x), 3), round(float(sample.target_y), 3))
        grouped.setdefault(key, []).append((sample, direction))
    if len(grouped) < 5:
        raise ValueError(f"automatic extrinsics need five screen anchors ({len(grouped)}/5)")
    origins: list[NDArray[np.float64]] = []
    directions: list[NDArray[np.float64]] = []
    targets: list[NDArray[np.float64]] = []
    weights: list[float] = []
    for (target_x, target_y), group in grouped.items():
        group_mass = sum(max(float(sample.weight), 0.01) for sample, _ in group)
        x_mm, y_mm = monitor.pixels_to_millimeters(target_x, target_y)
        target = np.asarray([x_mm, y_mm, 0.0], dtype=np.float64)
        for sample, direction in group:
            origins.append(
                np.asarray(
                    sample.neural_raw_gaze_origin
                    if sample.neural_raw_gaze_origin is not None
                    else sample.gaze_origin,
                    dtype=np.float64,
                )
            )
            directions.append(direction)
            targets.append(target)
            weights.append(
                max(float(sample.weight), 0.01) * float(target_weight) / max(group_mass, 1e-9)
            )
    return (
        np.asarray(origins),
        np.asarray(directions),
        np.asarray(targets),
        np.asarray(weights),
    )


def _fit_once(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    lens_frames: Sequence[FoundationFrame],
) -> _Fit:
    lens_measured, lens_expected, lens_confidence = _lens_arrays(lens_frames)
    rotation = np.eye(3, dtype=np.float64)
    bias = _proper_rotation(lens_measured, lens_expected, lens_confidence)
    translation = np.zeros(3, dtype=np.float64)
    scale = 1.0
    condition = math.inf
    normalized_weights = weights / max(float(np.mean(weights)), 1e-9)
    target_count = max(len(np.unique(targets, axis=0)), 1)
    lens_weights = (
        lens_confidence / np.sum(lens_confidence) * (np.sum(normalized_weights) / target_count)
    )
    for _ in range(50):
        monitor_directions = (rotation @ bias @ directions.T).T
        projectors = np.eye(3)[None, :, :] - np.einsum(
            "ni,nj->nij", monitor_directions, monitor_directions
        )
        rotated_origins = (rotation @ origins.T).T
        matrices = np.concatenate(
            [projectors, np.einsum("nij,nj->ni", projectors, rotated_origins)[:, :, None]],
            axis=2,
        )
        rhs = np.einsum("nij,nj->ni", projectors, targets)
        root_weights = np.sqrt(normalized_weights)
        flat_matrix = (matrices * root_weights[:, None, None]).reshape(-1, 4)
        flat_rhs = (rhs * root_weights[:, None]).reshape(-1)
        singular = np.linalg.svd(flat_matrix, compute_uv=False)
        condition = float(singular[0] / max(singular[-1], 1e-12))
        state, _, rank, _ = np.linalg.lstsq(flat_matrix, flat_rhs, rcond=None)
        if rank < 4 or not np.all(np.isfinite(state)) or state[3] <= 0.0:
            raise ValueError("camera extrinsics are not observable from the captured motion")
        candidate_translation = state[:3]
        candidate_scale = float(state[3])
        ray_origins = candidate_translation + rotated_origins * candidate_scale
        distances = np.einsum("ni,ni->n", monitor_directions, targets - ray_origins)
        camera_points = origins * candidate_scale + (bias @ directions.T).T * distances[:, None]
        source_center = np.average(camera_points, axis=0, weights=normalized_weights)
        target_center = np.average(targets, axis=0, weights=normalized_weights)
        candidate_rotation = _proper_rotation(
            camera_points - source_center,
            targets - target_center,
            normalized_weights,
        )
        candidate_translation = target_center - candidate_rotation @ source_center
        expected_screen = np.asarray(
            [
                normalize_vector(
                    candidate_rotation.T @ (target - candidate_translation)
                    - candidate_scale * origin
                )
                for target, origin in zip(targets, origins, strict=True)
            ]
        )
        candidate_bias = _proper_rotation(
            np.vstack((directions, lens_measured)),
            np.vstack((expected_screen, lens_expected)),
            np.concatenate((normalized_weights, lens_weights)),
        )
        change = max(
            _rotation_distance_degrees(rotation, candidate_rotation),
            _rotation_distance_degrees(bias, candidate_bias),
            float(np.linalg.norm(translation - candidate_translation)) / 10.0,
            abs(scale - candidate_scale) * 10.0,
        )
        rotation, translation = candidate_rotation, candidate_translation
        scale, bias = candidate_scale, candidate_bias
        if change < 1e-4:
            break
    monitor_directions = (rotation @ bias @ directions.T).T
    ray_origins = translation + (rotation @ origins.T).T * scale
    residuals = np.linalg.norm(np.cross(monitor_directions, targets - ray_origins), axis=1)
    return _Fit(rotation, translation, scale, bias, residuals, condition)


def _fit_metric_translation(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    lens_frames: Sequence[FoundationFrame],
    rotation: NDArray[np.float64],
    *,
    fit_scale: bool = False,
) -> _Fit:
    """Fit camera translation and, only when observable, personal metric scale.

    Guided head motion alone has no known physical length and cannot identify
    scale.  ``fit_scale`` is enabled only when five known physical monitor
    targets and the independent lens anchor are also present. Their angular
    extent supplies the missing metric constraint; split validation below
    rejects a scale that merely fits neural gaze noise.
    """
    lens_measured, lens_expected, lens_confidence = _lens_arrays(lens_frames)
    base_bias = _minimal_alignment_rotation(
        np.average(lens_measured, axis=0, weights=lens_confidence),
        np.average(lens_expected, axis=0, weights=lens_confidence),
    )
    lens_axis = normalize_vector(np.average(lens_expected, axis=0, weights=lens_confidence))
    rotated_origins = (rotation @ origins.T).T
    normalized_weights = weights / max(float(np.mean(weights)), 1e-9)

    def solve_for_bias(
        bias: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float, NDArray[np.float64], float]:
        robust_weights = np.ones(len(origins), dtype=np.float64)
        translation = np.zeros(3, dtype=np.float64)
        scale = 1.0
        state_width = 4 if fit_scale else 3
        flat_matrix = np.empty((0, state_width), dtype=np.float64)
        for _ in range(30):
            monitor_directions = (rotation @ bias @ directions.T).T
            projectors = np.eye(3)[None, :, :] - np.einsum(
                "ni,nj->nij", monitor_directions, monitor_directions
            )
            if fit_scale:
                matrices = np.concatenate(
                    [
                        projectors,
                        np.einsum("nij,nj->ni", projectors, rotated_origins)[:, :, None],
                    ],
                    axis=2,
                )
                rhs = np.einsum("nij,nj->ni", projectors, targets)
            else:
                matrices = projectors
                rhs = np.einsum("nij,nj->ni", projectors, targets - rotated_origins)
            root_weights = np.sqrt(normalized_weights * robust_weights)
            flat_matrix = (matrices * root_weights[:, None, None]).reshape(-1, state_width)
            flat_rhs = (rhs * root_weights[:, None]).reshape(-1)
            candidate, _, rank, _ = np.linalg.lstsq(flat_matrix, flat_rhs, rcond=None)
            candidate_scale = float(candidate[3]) if fit_scale else 1.0
            if rank < state_width or not np.all(np.isfinite(candidate)) or candidate_scale <= 0.0:
                raise ValueError("metric camera translation is not observable from guided motion")
            candidate_translation = candidate[:3]
            ray_origins = candidate_translation + rotated_origins * candidate_scale
            residuals = np.linalg.norm(np.cross(monitor_directions, targets - ray_origins), axis=1)
            cutoff = max(float(np.median(residuals)) * 1.5, 1e-9)
            candidate_robust = np.minimum(1.0, cutoff / np.maximum(residuals, 1e-9))
            change = max(
                float(np.linalg.norm(candidate_translation - translation)) / 10.0,
                abs(candidate_scale - scale) * 10.0,
                float(np.max(np.abs(candidate_robust - robust_weights))),
            )
            translation = candidate_translation
            scale = candidate_scale
            robust_weights = candidate_robust
            if change < 1e-4:
                break
        singular = np.linalg.svd(flat_matrix, compute_uv=False)
        condition = float(singular[0] / max(singular[-1], 1e-12))
        monitor_directions = (rotation @ bias @ directions.T).T
        residuals = np.linalg.norm(
            np.cross(
                monitor_directions,
                targets - translation - rotated_origins * scale,
            ),
            axis=1,
        )
        return translation, scale, residuals, condition

    def is_forward_solution(
        bias: NDArray[np.float64], translation: NDArray[np.float64], scale: float
    ) -> bool:
        """Enforce ray/screen cheirality in monitor coordinates.

        The monitor plane is Z=0 and the observed user is on its positive-Z
        side.  A valid gaze observation must therefore start in front of the
        panel and reach its labelled target with a positive ray parameter.
        The axial lens-bias ambiguity otherwise admits a mirrored solution
        behind the display with an equally small perpendicular residual.
        """
        return _has_forward_screen_intersections(
            rotation,
            translation,
            origins * scale,
            directions,
            targets,
            bias,
        )

    unique_targets = len(np.unique(np.round(targets, 6), axis=0))
    angles = np.asarray([0.0])
    if unique_targets >= 5:
        angles = np.linspace(-math.pi, math.pi, 37, endpoint=False)
    candidates = []
    for angle in angles:
        bias = _axis_angle_rotation(lens_axis, float(angle)) @ base_bias
        try:
            translation, scale, residuals, condition = solve_for_bias(bias)
        except ValueError:
            # An axial bias branch can imply a mirrored/negative metric scale.
            # It is a physically invalid candidate, not evidence that every
            # branch of the observed system is unobservable.
            continue
        if not is_forward_solution(bias, translation, scale):
            continue
        score = float(np.sqrt(np.average(residuals**2, weights=normalized_weights)))
        candidates.append((score, float(angle), bias, translation, scale, residuals, condition))
    if not candidates:
        raise ValueError("automatic extrinsics have no forward ray/screen intersection solution")
    best = min(candidates, key=lambda item: item[0])
    if unique_targets >= 5:
        step = 2.0 * math.pi / 37.0
        for _ in range(8):
            trial_angles = (best[1] - step * 0.5, best[1] + step * 0.5)
            for angle in trial_angles:
                bias = _axis_angle_rotation(lens_axis, angle) @ base_bias
                try:
                    translation, scale, residuals, condition = solve_for_bias(bias)
                except ValueError:
                    continue
                if not is_forward_solution(bias, translation, scale):
                    continue
                score = float(np.sqrt(np.average(residuals**2, weights=normalized_weights)))
                candidate = (
                    score,
                    angle,
                    bias,
                    translation,
                    scale,
                    residuals,
                    condition,
                )
                if candidate[0] < best[0]:
                    best = candidate
            step *= 0.5
    _, _, bias, translation, scale, residuals, condition = best
    return _Fit(rotation, translation, scale, bias, residuals, condition)


def _fit_fixed_mount_translation(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    lens_frames: Sequence[FoundationFrame],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    *,
    fit_scale: bool = False,
) -> _Fit:
    """Fit gaze bias and observable scale with measured camera translation.

    A front-facing webcam cannot observe its own position relative to the panel.
    For an explicitly measured monitor mount, allowing gaze residuals to move
    XYZ makes neural pose leakage indistinguishable from camera translation.
    The mount position is therefore held fixed while rotation remains measured
    from screen-facing head pose.  With five physical screen targets, metric
    face scale is independently observable and is fitted too; without them it
    remains one rather than being invented from a single centre direction.
    """
    fixed_translation = np.asarray(translation, dtype=np.float64)
    if fixed_translation.shape != (3,) or not np.all(np.isfinite(fixed_translation)):
        raise ValueError("physical camera mount must be a finite XYZ measurement")
    lens_measured, lens_expected, lens_confidence = _lens_arrays(lens_frames)
    normalized_weights = weights / max(float(np.mean(weights)), 1e-9)
    lens_weights = lens_confidence / np.sum(lens_confidence) * (np.sum(normalized_weights) / 7.0)
    rotated_origins = (rotation @ origins.T).T
    robust_weights = np.ones(len(origins), dtype=np.float64)
    scale = 1.0
    expected_screen = np.asarray(
        [
            normalize_vector(rotation.T @ (target - fixed_translation) - scale * origin)
            for target, origin in zip(targets, origins, strict=True)
        ],
        dtype=np.float64,
    )
    bias = _proper_rotation(
        np.vstack((directions, lens_measured)),
        np.vstack((expected_screen, lens_expected)),
        np.concatenate((normalized_weights, lens_weights)),
    )
    for _ in range(20):
        monitor_directions = (rotation @ bias @ directions.T).T
        projectors = np.eye(3)[None, :, :] - np.einsum(
            "ni,nj->nij", monitor_directions, monitor_directions
        )
        if fit_scale:
            scale_columns = np.einsum("nij,nj->ni", projectors, rotated_origins)
            scale_rhs = np.einsum("nij,nj->ni", projectors, targets - fixed_translation)
            effective_weights = normalized_weights * robust_weights
            denominator = float(np.sum(effective_weights[:, None] * scale_columns**2))
            if denominator <= 1e-9:
                raise ValueError("metric face scale is not observable with the measured mount")
            candidate_scale = float(
                np.sum(effective_weights[:, None] * scale_columns * scale_rhs) / denominator
            )
            if not math.isfinite(candidate_scale) or candidate_scale <= 0.0:
                raise ValueError("measured mount produced a non-physical metric face scale")
        else:
            candidate_scale = 1.0
        ray_origins = fixed_translation + rotated_origins * candidate_scale
        residuals = np.linalg.norm(np.cross(monitor_directions, targets - ray_origins), axis=1)
        cutoff = max(float(np.median(residuals)) * 1.5, 1e-9)
        candidate_robust = np.minimum(1.0, cutoff / np.maximum(residuals, 1e-9))
        expected_screen = np.asarray(
            [
                normalize_vector(
                    rotation.T @ (target - fixed_translation) - candidate_scale * origin
                )
                for target, origin in zip(targets, origins, strict=True)
            ],
            dtype=np.float64,
        )
        candidate_bias = _proper_rotation(
            np.vstack((directions, lens_measured)),
            np.vstack((expected_screen, lens_expected)),
            np.concatenate((normalized_weights * candidate_robust, lens_weights)),
        )
        change = max(
            _rotation_distance_degrees(bias, candidate_bias),
            abs(scale - candidate_scale) * 10.0,
            float(np.max(np.abs(candidate_robust - robust_weights))),
        )
        bias = candidate_bias
        scale = candidate_scale
        robust_weights = candidate_robust
        if change < 1e-4:
            break
    monitor_directions = (rotation @ bias @ directions.T).T
    ray_origins = fixed_translation + rotated_origins * scale
    residuals = np.linalg.norm(np.cross(monitor_directions, targets - ray_origins), axis=1)
    # Translation is an external physical measurement in this branch, so the
    # ray-intersection condition number used by the free-XYZ solver is not an
    # applicable acceptance criterion. Rotation comes from the independent
    # screen-facing head-pose observation; scale comes from the known screen
    # extent only when that evidence was supplied.
    return _Fit(rotation, fixed_translation.copy(), scale, bias, residuals, 1.0)


def estimate_camera_extrinsics(
    samples: Sequence[CalibrationSample],
    lens_frames: Sequence[FoundationFrame],
    center_frames: Sequence[FoundationFrame],
    monitor: MonitorGeometry,
    *,
    camera_anchor_mm: NDArray[np.float64] | None = None,
    screen_anchor_samples: Sequence[CalibrationSample] = (),
    personal_face_scale_known: bool = False,
) -> CameraExtrinsicsEstimate:
    """Estimate camera→monitor geometry using targets and measured parallax.

    In guided mode the screen-facing head pose measures rotation and all
    labelled X/Y/depth rays share the known physical screen-centre target.
    Guided motion alone has no independently known length, so its solvePnP
    scale remains fixed.  When the five known physical monitor targets are
    also available, their angular extent makes the personal face-model scale
    observable; it is estimated jointly with translation and checked on both
    interleaved splits. Legacy unlabelled data keeps the older joint target-ray
    solver for replay compatibility.

    ``personal_face_scale_known`` should be set when a direct geometric
    measurement of this user's face scale (calibration.automatic_intrinsics
    .personal_face_scale, an iris-anchored ratio, applied to every
    ``sample.gaze_origin`` already via CameraIntrinsics.face_scale in
    head_pose.py before these samples were ever collected) is already active.
    When it is, the scale fit below is skipped even if the five-anchor/guided
    evidence that would otherwise make it observable is present: refitting an
    *additional* multiplicative scale from noisy neural gaze-ray residuals is
    not just redundant but actively worse than trusting an already-correct
    geometric measurement, confirmed directly on a real user session
    (docs/RESEARCH_LOG.md): RAW eye-origin distance 698mm (from the geometric
    fix, 0.4% from a 695mm tape measurement) was degraded by this fit to
    672mm. This mechanism remains exactly as before for a user/session where
    personal_face_scale could not be determined (e.g. too little iris
    evidence) -- it is the only way to resolve scale in that case, not
    something to remove outright.
    """
    guided = any(sample.geometry_motion_step for sample in samples)
    screen_anchor_count = 0
    if guided:
        origins, directions, targets, weights = _guided_center_arrays(samples)
        spatial_origins = origins
        target_weight = float(np.sum(weights)) / 7.0
        if screen_anchor_samples:
            (
                screen_origins,
                screen_directions,
                screen_targets,
                screen_weights,
            ) = _screen_anchor_arrays(screen_anchor_samples, monitor, target_weight)
            origins = np.vstack((origins, screen_origins))
            directions = np.vstack((directions, screen_directions))
            targets = np.vstack((targets, screen_targets))
            weights = np.concatenate((weights, screen_weights))
            screen_anchor_count = len(screen_origins)
    elif screen_anchor_samples:
        origins, directions, targets, weights = _screen_anchor_arrays(
            screen_anchor_samples, monitor, 1.0
        )
        spatial_origins = origins
        target_weight = 1.0
        screen_anchor_count = len(origins)
    else:
        origins, directions, targets, weights = _target_balanced_arrays(samples, monitor)
        spatial_origins = origins
        target_count = max(len(np.unique(targets, axis=0)), 1)
        target_weight = float(np.sum(weights)) / target_count
    center_origins, center_directions, center_targets, center_weights = _center_anchor_arrays(
        center_frames, target_weight
    )
    origins = np.vstack((origins, center_origins))
    directions = np.vstack((directions, center_directions))
    targets = np.vstack((targets, center_targets))
    weights = np.concatenate((weights, center_weights))
    coverage = np.ptp(spatial_origins, axis=0)
    minimum_depth_coverage = 50.0 if guided else 0.0
    if (guided or not screen_anchor_count) and (
        coverage[0] < 35.0 or coverage[1] < 25.0 or coverage[2] < minimum_depth_coverage
    ):
        raise ValueError(
            "automatic extrinsics need more eye-origin parallax "
            f"(captured X {coverage[0]:.0f}/35 mm, Y {coverage[1]:.0f}/25 mm, "
            f"Z {coverage[2]:.0f}/{minimum_depth_coverage:.0f} mm)"
        )
    guided_disagreement = 0.0
    unconstrained_fit: _Fit | None = None
    # Metric scale is identifiable only when both constraints are present:
    # (1) labelled translations provide eye-origin parallax and (2) the five
    # known monitor targets provide a physical angular extent.  Neither set
    # alone carries enough independent metric information. But when the scale
    # is already known directly and geometrically (personal_face_scale_known),
    # this gaze-residual-based fit is redundant and strictly worse -- see the
    # docstring above.
    fit_personal_scale = bool(guided and screen_anchor_count) and not personal_face_scale_known
    if guided or screen_anchor_count:
        measured_rotation = _screen_facing_head_rotation(center_frames)
        if guided:
            guided_disagreement = _rotation_distance_degrees(
                measured_rotation, _guided_motion_rotation(samples)
            )
        unconstrained_fit = _fit_metric_translation(
            origins,
            directions,
            targets,
            weights,
            lens_frames,
            measured_rotation,
            fit_scale=fit_personal_scale,
        )
        fit = (
            unconstrained_fit
            if camera_anchor_mm is None
            else _fit_fixed_mount_translation(
                origins,
                directions,
                targets,
                weights,
                lens_frames,
                measured_rotation,
                np.asarray(camera_anchor_mm, dtype=np.float64),
                fit_scale=bool(screen_anchor_count) and not personal_face_scale_known,
            )
        )
    else:
        fit = _fit_once(origins, directions, targets, weights, lens_frames)
    splits = []
    for parity, indices in enumerate((np.arange(len(origins))[::2], np.arange(len(origins))[1::2])):
        if guided or screen_anchor_count:
            split_rotation = _screen_facing_head_rotation(center_frames, parity)
            splits.append(
                _fit_metric_translation(
                    origins[indices],
                    directions[indices],
                    targets[indices],
                    weights[indices],
                    lens_frames,
                    split_rotation,
                    fit_scale=fit_personal_scale,
                )
                if camera_anchor_mm is None
                else _fit_fixed_mount_translation(
                    origins[indices],
                    directions[indices],
                    targets[indices],
                    weights[indices],
                    lens_frames,
                    split_rotation,
                    np.asarray(camera_anchor_mm, dtype=np.float64),
                    fit_scale=bool(screen_anchor_count) and not personal_face_scale_known,
                )
            )
        else:
            splits.append(
                _fit_once(
                    origins[indices],
                    directions[indices],
                    targets[indices],
                    weights[indices],
                    lens_frames,
                )
            )
    split_translation = float(np.linalg.norm(splits[0].translation - splits[1].translation))
    split_rotation = _rotation_distance_degrees(splits[0].rotation, splits[1].rotation)
    split_scale = abs(splits[0].scale - splits[1].scale) / max(
        (splits[0].scale + splits[1].scale) * 0.5, 1e-9
    )
    median = float(np.median(fit.residuals))
    p95 = float(np.percentile(fit.residuals, 95.0))
    if not 0.25 <= fit.scale <= 4.0:
        raise ValueError("automatic extrinsics produced an implausible monocular scale")
    if fit.condition > 100_000.0:
        raise ValueError("automatic extrinsics are numerically ill-conditioned")
    # With free XYZ, a large ray residual is evidence that the inferred camera
    # position is wrong.  With an externally measured mount, XYZ is not a gaze
    # fit at all; this residual belongs to the RAW-gaze stage and is evaluated
    # on its independent selection/confirmation passes later in the pipeline.
    if camera_anchor_mm is None and (median > 35.0 or p95 > 75.0):
        raise ValueError(
            f"automatic extrinsics ray residual is too large ({median:.1f}/{p95:.1f} mm; "
            f"scale {fit.scale:.3f})"
        )
    if split_translation > 45.0 or split_rotation > 5.0 or split_scale > 0.20:
        raise ValueError(
            "automatic extrinsics were not repeatable across interleaved observations "
            f"({split_translation:.1f} mm, {split_rotation:.1f} deg, "
            f"scale {split_scale:.1%})"
        )
    # Combining independent penalties by multiplication made confidence depend
    # on how many diagnostics happened to be reported: adding split-scale to
    # an otherwise unchanged solver could reject it.  The RMS of normalized
    # residuals has stable semantics: one bad dimension is still visible, but
    # several moderate, already hard-gated residuals do not collapse the score.
    normalized_penalties = np.asarray(
        [
            median / 25.0,
            p95 / 60.0,
            split_translation / 35.0,
            split_rotation / 4.0,
            split_scale / 0.15,
        ],
        dtype=np.float64,
    )
    confidence = float(
        np.clip(math.exp(-float(np.sqrt(np.mean(normalized_penalties**2)))), 0.0, 1.0)
    )
    if camera_anchor_mm is None and confidence < MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE:
        raise ValueError(
            "automatic extrinsics confidence is below the physical-geometry gate "
            f"({confidence:.2f}/{MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE:.2f}; "
            f"residual {median:.1f}/{p95:.1f} mm, "
            f"split XYZ {split_translation:.1f} mm, rotation {split_rotation:.1f} deg, "
            f"scale {fit.scale:.3f}, split scale {split_scale:.1%})"
        )
    fitted_monitor = replace(
        monitor,
        camera_offset_mm=fit.translation,
        camera_rotation_deg=np.asarray(rotation_matrix_to_euler_degrees(fit.rotation)),
        camera_origin_scale=fit.scale,
        gaze_bias_rotation=fit.bias,
        camera_geometry_source=(
            "measured-mount+automatic-screen-facing-orientation"
            if (guided or screen_anchor_count) and camera_anchor_mm is not None
            else (
                "automatic-five-anchor-head-pose"
                if screen_anchor_count
                else "automatic-screen-facing-head-pose"
                if guided
                else "automatic-gaze-parallax"
            )
        ),
        camera_geometry_confidence=confidence,
        camera_geometry_residual_mm=median,
        camera_geometry_observations=len(origins),
    )
    return CameraExtrinsicsEstimate(
        fitted_monitor,
        len(origins),
        len(lens_frames),
        len(center_origins),
        median,
        p95,
        fit.condition,
        split_translation,
        split_rotation,
        coverage,
        confidence,
        split_scale,
        guided_disagreement,
        (
            "measured-monitor-mount"
            if camera_anchor_mm is not None
            else (
                "automatic-five-screen-anchor" if screen_anchor_count else "automatic-ray-parallax"
            )
        ),
        (
            None
            if unconstrained_fit is None
            else np.asarray(unconstrained_fit.translation, dtype=np.float64)
        ),
        (
            math.nan
            if camera_anchor_mm is None or unconstrained_fit is None
            else float(
                np.linalg.norm(
                    unconstrained_fit.translation - np.asarray(camera_anchor_mm, dtype=np.float64)
                )
            )
        ),
        screen_anchor_count,
    )
