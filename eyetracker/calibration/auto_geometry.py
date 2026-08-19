from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    calculate_validation_metrics,
)
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import (
    MonitorGeometry,
    euler_degrees_to_matrix,
)
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import normalize_vector

RAW_X_FEATURE_INDEX = FEATURE_NAMES.index("raw_screen_x_normalized")
RAW_Y_FEATURE_INDEX = FEATURE_NAMES.index("raw_screen_y_normalized")


@dataclass(frozen=True, slots=True)
class CameraGeometryEstimate:
    offset_mm: NDArray[np.float64]
    sample_count: int
    median_ray_residual_mm: float
    condition_number: float
    gaze_bias_rotation: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )
    origin_scale: float = 1.0
    bias_angle_deg: float = 0.0
    offset_stability_mm: float = 0.0
    scale_stability: float = 0.0


@dataclass(frozen=True, slots=True)
class AutoGeometryEvaluation:
    accepted: bool
    reason: str
    monitor: MonitorGeometry
    model: CalibrationModel
    metrics: CalibrationMetrics
    baseline_metrics: CalibrationMetrics
    candidate_metrics: CalibrationMetrics
    estimate: CameraGeometryEstimate


def estimate_camera_offset(
    samples: list[CalibrationSample], monitor: MonitorGeometry
) -> CameraGeometryEstimate:
    """Jointly estimate lens XYZ, personal ray bias and monocular scale.

    A monocular gaze network has a person-specific angular bias, while a
    cropped virtual camera changes the metric scale of reconstructed face
    origins. Treating either as exact makes lens position absorb both errors.
    Alternating weighted Procrustes and projected-ray least squares separates
    the three quantities when the eye origin was deliberately translated.
    """
    origins: list[NDArray[np.float64]] = []
    directions: list[NDArray[np.float64]] = []
    targets: list[NDArray[np.float64]] = []
    base_weights: list[float] = []
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    for sample in samples:
        origin = np.asarray(sample.gaze_origin, dtype=np.float64)
        direction = np.asarray(sample.gaze_direction, dtype=np.float64)
        if origin.shape != (3,) or direction.shape != (3,):
            continue
        if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction)):
            continue
        try:
            unit = normalize_vector(direction)
        except ValueError:
            continue
        target_x_mm, target_y_mm = monitor.pixels_to_millimeters(sample.target_x, sample.target_y)
        target = np.asarray([target_x_mm, target_y_mm, 0.0], dtype=np.float64)
        origins.append(origin)
        directions.append(unit)
        targets.append(target)
        base_weights.append(max(float(sample.weight), 0.01))

    if len(origins) < 12:
        raise ValueError("automatic camera geometry needs at least 12 valid gaze rays")

    origin_values = np.asarray(origins, dtype=np.float64)
    direction_values = np.asarray(directions, dtype=np.float64)
    target_values = np.asarray(targets, dtype=np.float64)
    weights = np.asarray(base_weights, dtype=np.float64)
    initial = monitor.camera_offset_mm.astype(np.float64, copy=True)
    initial_monitor_directions = (camera_rotation @ direction_values.T).T
    initial_projectors = np.eye(3)[None, :, :] - np.einsum(
        "ni,nj->nij", initial_monitor_directions, initial_monitor_directions
    )
    initial_rhs = np.einsum(
        "nij,nj->ni",
        initial_projectors,
        target_values - (camera_rotation @ origin_values.T).T,
    )
    initial_prior = np.diag(np.asarray([0.04, 0.04, 0.10], dtype=np.float64))
    robust_offset = initial.copy()
    best_score = float("inf")
    rng = np.random.default_rng(20260812)
    for _ in range(min(180, max(60, len(origins) * 2))):
        indices = rng.choice(len(origins), size=min(5, len(origins)), replace=False)
        matrices_subset = initial_projectors[indices]
        rhs_subset = initial_rhs[indices]
        normal = np.einsum("nji,njk->ik", matrices_subset, matrices_subset) + initial_prior
        solve_rhs = np.einsum("nji,nj->i", matrices_subset, rhs_subset) + initial_prior @ initial
        try:
            candidate = np.linalg.solve(normal, solve_rhs)
        except np.linalg.LinAlgError:
            continue
        residual = np.linalg.norm(
            np.einsum("nij,j->ni", initial_projectors, candidate) - initial_rhs,
            axis=1,
        )
        score = float(np.median(residual) + 0.1 * np.percentile(residual, 70))
        if score < best_score:
            best_score = score
            robust_offset = candidate

    state = np.asarray([*robust_offset, 1.0], dtype=np.float64)
    bias_rotation = np.eye(3, dtype=np.float64)
    # Deliberate X/Y head translation supplies the actual position signal.
    # Keep only a weak stabilizing prior so the biased zero-order ray fit does
    # not pin XYZ to the wrong value; crop scale gets a modest unit prior.
    prior = np.diag(np.asarray([0.001, 0.001, 0.004, 2.0], dtype=np.float64))
    prior_state = state.copy()

    def constrained(candidate: NDArray[np.float64]) -> NDArray[np.float64]:
        bounded = candidate.copy()
        bounded[0] = np.clip(
            bounded[0],
            -monitor.physical_width_mm / 2.0 - 1000.0,
            monitor.physical_width_mm / 2.0 + 1000.0,
        )
        bounded[1] = np.clip(
            bounded[1],
            -monitor.physical_height_mm / 2.0 - 1000.0,
            monitor.physical_height_mm / 2.0 + 1000.0,
        )
        # Embedded webcams and phones placed in front of the panel are both
        # valid. Only reject a lens far behind/in front of the installation.
        bounded[2] = np.clip(bounded[2], -1000.0, 1000.0)
        bounded[3] = np.clip(bounded[3], 0.20, 5.00)
        return bounded

    geometry_normal = np.zeros((4, 4), dtype=np.float64)
    initial_residuals = np.linalg.norm(
        np.einsum("nij,j->ni", initial_projectors, robust_offset) - initial_rhs,
        axis=1,
    )
    initial_median = float(np.median(initial_residuals))
    initial_scale = max(
        float(np.median(np.abs(initial_residuals - initial_median))) * 1.4826,
        1.0,
    )
    robust = np.minimum(
        1.0,
        (2.5 * initial_scale) / np.maximum(initial_residuals, 1e-9),
    )
    for _ in range(12):
        offset = state[:3]
        origin_scale = float(state[3])
        true_vectors = (target_values - offset) @ camera_rotation - origin_values * origin_scale
        norms = np.linalg.norm(true_vectors, axis=1)
        finite = norms > 1e-6
        true_directions = true_vectors / np.maximum(norms[:, None], 1e-6)
        effective = weights * robust * finite
        covariance = (direction_values * effective[:, None]).T @ true_directions
        u, _, vt = np.linalg.svd(covariance)
        candidate_bias = vt.T @ u.T
        if np.linalg.det(candidate_bias) < 0.0:
            vt[-1, :] *= -1.0
            candidate_bias = vt.T @ u.T
        # Prevent a bad target burst from being explained by a huge personal
        # bias. Real calibration bias is small; lens pose belongs in XYZ/tilt.
        bias_angle = math.degrees(
            math.acos(float(np.clip((np.trace(candidate_bias) - 1.0) / 2.0, -1.0, 1.0)))
        )
        if bias_angle <= 15.0:
            bias_rotation = candidate_bias

        corrected_camera = (bias_rotation @ direction_values.T).T
        corrected_monitor = (camera_rotation @ corrected_camera.T).T
        projectors = np.eye(3)[None, :, :] - np.einsum(
            "ni,nj->nij", corrected_monitor, corrected_monitor
        )
        rotated_origins = (camera_rotation @ origin_values.T).T
        matrices = np.concatenate(
            [projectors, np.einsum("nij,nj->ni", projectors, rotated_origins)[:, :, None]],
            axis=2,
        )
        rhs = np.einsum("nij,nj->ni", projectors, target_values)
        residual_vectors = np.einsum("nij,j->ni", matrices, state) - rhs
        residuals = np.linalg.norm(residual_vectors, axis=1)
        median_residual = float(np.median(residuals))
        robust_scale = max(
            float(np.median(np.abs(residuals - median_residual))) * 1.4826,
            1.0,
        )
        huber_limit = 2.5 * robust_scale
        robust = np.minimum(1.0, huber_limit / np.maximum(residuals, 1e-9))
        effective = weights * robust
        geometry_normal = np.einsum("n,nji,njk->ik", effective, matrices, matrices)
        normal = geometry_normal + prior
        target_rhs = np.einsum("n,nji,nj->i", effective, matrices, rhs) + prior @ prior_state
        try:
            candidate_state = constrained(np.linalg.solve(normal, target_rhs))
        except np.linalg.LinAlgError as exc:
            raise ValueError("automatic camera geometry is numerically unstable") from exc
        if np.linalg.norm(candidate_state - state) < 1e-4:
            state = candidate_state
            break
        state = candidate_state

    final_residuals = np.linalg.norm(np.einsum("nij,j->ni", matrices, state) - rhs, axis=1)
    conditioned = geometry_normal + prior
    diagonal = np.sqrt(np.maximum(np.diag(conditioned), 1e-12))
    condition = float(np.linalg.cond(conditioned / np.outer(diagonal, diagonal)))
    if not np.all(np.isfinite(state)) or not math.isfinite(condition):
        raise ValueError("automatic camera geometry produced non-finite values")
    bias_angle = math.degrees(
        math.acos(float(np.clip((np.trace(bias_rotation) - 1.0) / 2.0, -1.0, 1.0)))
    )
    return CameraGeometryEstimate(
        offset_mm=state[:3],
        sample_count=len(origins),
        median_ray_residual_mm=float(np.median(final_residuals)),
        condition_number=condition,
        gaze_bias_rotation=bias_rotation,
        origin_scale=float(state[3]),
        bias_angle_deg=bias_angle,
    )


def features_for_monitor(
    features: NDArray[np.float64],
    gaze_origin: NDArray[np.float64],
    gaze_direction: NDArray[np.float64],
    monitor: MonitorGeometry,
) -> NDArray[np.float64]:
    projected = intersect_gaze_ray_with_monitor(
        GazeRay(
            origin=np.asarray(gaze_origin, dtype=np.float64),
            direction=np.asarray(gaze_direction, dtype=np.float64),
        ),
        monitor,
    )
    if not math.isfinite(projected.raw_x) or not math.isfinite(projected.raw_y):
        raise ValueError("candidate camera geometry cannot project a gaze ray")
    updated = np.asarray(features, dtype=np.float64).copy()
    updated[RAW_X_FEATURE_INDEX] = projected.raw_x / monitor.pixel_width
    updated[RAW_Y_FEATURE_INDEX] = projected.raw_y / monitor.pixel_height
    return updated


def should_accept_geometry(
    baseline: CalibrationMetrics, candidate: CalibrationMetrics
) -> tuple[bool, str]:
    baseline_score = baseline.median_error_px + 0.25 * baseline.p95_error_px
    candidate_score = candidate.median_error_px + 0.25 * candidate.p95_error_px
    if candidate.p95_error_px > baseline.p95_error_px * 1.05:
        return False, "candidate P95 error is worse"
    if candidate_score > baseline_score * 0.90:
        return False, "candidate did not improve held-out error by at least 10%"
    return True, "held-out validation improved"


def camera_geometry_is_plausible(
    estimate: CameraGeometryEstimate, monitor: MonitorGeometry
) -> tuple[bool, str]:
    """Reject geometries that fit biased gaze rays but cannot describe a lens."""
    del monitor
    if not np.all(np.isfinite(estimate.offset_mm)):
        return False, "estimated lens position is not finite"
    if estimate.condition_number > 200_000.0:
        return False, "camera geometry is poorly constrained"
    if estimate.median_ray_residual_mm > 80.0:
        return False, "gaze rays are inconsistent with one camera position"
    if not 0.20 <= estimate.origin_scale <= 5.00:
        return False, "camera crop scale is implausible"
    if estimate.origin_scale < 0.23 or estimate.origin_scale > 4.80:
        return False, "camera crop scale saturated its safe fitting range"
    if estimate.bias_angle_deg > 20.0:
        return False, "personal gaze bias is too large for safe geometry fitting"
    if estimate.offset_stability_mm > 60.0 or estimate.scale_stability > 0.35:
        return False, "camera position is not repeatable across calibration subsets"
    return True, "camera geometry is physically plausible"


def evaluate_auto_geometry(
    samples: list[CalibrationSample],
    validation_samples: list[GeometryValidationSample],
    baseline_observations: list[ValidationObservation],
    monitor: MonitorGeometry,
    baseline_model: CalibrationModel,
    translation_probe_samples: list[CalibrationSample] | None = None,
) -> AutoGeometryEvaluation:
    if len(validation_samples) < 20:
        raise ValueError("automatic camera geometry needs at least 20 validation samples")
    estimate = estimate_camera_offset(samples, monitor)
    subset_estimates = []
    subsets = (
        samples[::2],
        samples[1::2],
        samples[: len(samples) // 2],
        samples[len(samples) // 2 :],
    )
    for subset in subsets:
        try:
            subset_estimates.append(estimate_camera_offset(list(subset), monitor))
        except ValueError:
            continue
    # Static target coverage can repeat the same biased solution in every
    # random split. Deliberate whole-head translations provide a different
    # parallax constraint and must independently agree with it.
    if translation_probe_samples and len(translation_probe_samples) >= 12:
        try:
            subset_estimates.append(estimate_camera_offset(translation_probe_samples, monitor))
        except ValueError:
            pass
    if len(subset_estimates) >= 2:
        offset_stability = max(
            float(np.linalg.norm(item.offset_mm - estimate.offset_mm)) for item in subset_estimates
        )
        scale_stability = max(
            abs(float(item.origin_scale - estimate.origin_scale)) for item in subset_estimates
        )
        estimate = replace(
            estimate,
            offset_stability_mm=offset_stability,
            scale_stability=scale_stability,
        )
    candidate_monitor = replace(
        monitor,
        camera_offset_mm=estimate.offset_mm,
        camera_origin_scale=estimate.origin_scale,
        gaze_bias_rotation=estimate.gaze_bias_rotation,
        # This solver only fits translation/scale/bias-rotation from static
        # screen-target rays; camera_rotation_deg is deliberately left as the
        # caller's existing value because this candidate has no independent
        # observation of camera tilt (see estimate_camera_offset). Recording an
        # honest, distinct source label -- rather than silently inheriting
        # whatever provenance the input `monitor` already carried -- lets
        # downstream diagnostics and the 3D scene tell this DOF-incomplete
        # fallback apart from the rotation-observed automatic paths in
        # camera_extrinsics.py.
        camera_geometry_source="automatic-xyz-only",
        camera_geometry_confidence=0.0,
        camera_geometry_residual_mm=estimate.median_ray_residual_mm,
        camera_geometry_observations=estimate.sample_count,
    )

    def raw_observations(
        candidate: MonitorGeometry,
    ) -> list[ValidationObservation]:
        grouped: dict[tuple[float, float, str], list[tuple[float, ...]]] = {}
        for sample in validation_samples:
            origin = np.asarray(sample.gaze_origin, dtype=np.float64)
            direction = np.asarray(sample.gaze_direction, dtype=np.float64)
            point = intersect_gaze_ray_with_monitor(
                GazeRay(
                    origin=origin,
                    direction=direction,
                ),
                candidate,
            )
            if not math.isfinite(point.raw_x) or not math.isfinite(point.raw_y):
                continue
            key = (sample.target.x, sample.target.y, sample.target.region)
            grouped.setdefault(key, []).append(
                (
                    point.raw_x,
                    point.raw_y,
                    sample.distance_mm,
                    *np.asarray(sample.gaze_origin, dtype=np.float64),
                )
            )
        observations: list[ValidationObservation] = []
        for (target_x, target_y, region), values in grouped.items():
            if len(values) < 3:
                continue
            median = np.median(np.asarray(values, dtype=np.float64), axis=0)
            observations.append(
                ValidationObservation(
                    CalibrationTarget(target_x, target_y, region),
                    float(median[0]),
                    float(median[1]),
                    float(median[2]),
                    median[3:6].copy(),
                )
            )
        return observations

    baseline_raw_observations = raw_observations(monitor)
    candidate_raw_observations = raw_observations(candidate_monitor)
    if len(baseline_raw_observations) < 5 or len(candidate_raw_observations) < 5:
        raise ValueError("automatic camera geometry lacks validation target coverage")

    # Geometry is judged on untouched physical ray intersections. Personal
    # calibration deliberately ignores raw geometry, so using its predictions
    # here would make every candidate appear identical and prevent any safe
    # automatic camera estimate from ever being accepted.
    baseline_metrics = calculate_validation_metrics(baseline_raw_observations, monitor, samples)
    candidate_metrics = calculate_validation_metrics(
        candidate_raw_observations, candidate_monitor, samples
    )
    calibrated_metrics = calculate_validation_metrics(baseline_observations, monitor, samples)
    plausible, reason = camera_geometry_is_plausible(estimate, monitor)
    if plausible:
        accepted, reason = should_accept_geometry(baseline_metrics, candidate_metrics)
    else:
        accepted = False
    return AutoGeometryEvaluation(
        accepted=accepted,
        reason=reason,
        monitor=candidate_monitor if accepted else monitor,
        model=baseline_model,
        metrics=calibrated_metrics,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        estimate=estimate,
    )
