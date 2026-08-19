from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.session import CalibrationSample
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.head_pose import HeadPoseEvidence, head_pose_evidence_from_result
from eyetracker.vision.models import VisionResult


@dataclass(frozen=True, slots=True)
class FoundationFrame:
    origin: NDArray[np.float64]
    direction: NDArray[np.float64]
    confidence: float
    head_pose_evidence: HeadPoseEvidence | None = None


@dataclass(frozen=True, slots=True)
class PhysicalFoundationEstimate:
    monitor: MonitorGeometry
    camera_sample_count: int
    center_sample_count: int
    camera_dispersion_deg: float
    center_dispersion_deg: float
    anchor_separation_deg: float
    center_median_error_px: float
    center_p95_error_px: float
    bias_angle_deg: float
    camera_holdout_p95_deg: float
    center_holdout_p95_deg: float


@dataclass(frozen=True, slots=True)
class PhysicalAnchorValidation:
    """Quality evidence for the two measured anchors before geometry exists."""

    camera_frames: tuple[FoundationFrame, ...]
    center_frames: tuple[FoundationFrame, ...]
    camera_dispersion_deg: float
    center_dispersion_deg: float
    camera_temporal_drift_deg: float
    center_temporal_drift_deg: float
    measured_separation_deg: float


@dataclass(frozen=True, slots=True)
class ScreenAnchorValidation:
    samples: tuple[CalibrationSample, ...]
    target_count: int
    median_dispersion_deg: float
    p95_dispersion_deg: float
    p95_temporal_drift_deg: float
    angular_field_singular_values: NDArray[np.float64]


class PhysicalAnchorQualityError(ValueError):
    def __init__(self, anchor: str, message: str) -> None:
        super().__init__(message)
        self.anchor = anchor


class FoundationCaptureSession:
    """Collect one short, stable fixation without depending on screen projection."""

    def __init__(
        self,
        *,
        settle_seconds: float = 0.70,
        collect_seconds: float = 0.85,
        timeout_seconds: float = 8.0,
        min_samples: int = 18,
        min_confidence: float = 0.05,
    ) -> None:
        self.settle_seconds = float(settle_seconds)
        self.collect_seconds = float(collect_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.min_samples = int(min_samples)
        self.min_confidence = float(min_confidence)
        self.frames: list[FoundationFrame] = []
        self.settling = True
        self.complete = False
        self.timed_out = False
        self.failure_reason = ""
        self._started = time.monotonic()
        self._last_sequence = -1

    @property
    def progress(self) -> float:
        if self.complete:
            return 1.0
        if self.settling:
            return 0.0
        return min(1.0, len(self.frames) / max(self.min_samples, 1))

    def restart_settle(self, now: float | None = None) -> None:
        if self.settling:
            self._started = time.monotonic() if now is None else float(now)

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete or self.timed_out:
            return
        current = time.monotonic() if now is None else float(now)
        if self.settling:
            if current - self._started >= self.settle_seconds:
                self.settling = False
                self._started = current
            return
        if current - self._started >= self.timeout_seconds:
            self.timed_out = True
            self.failure_reason = (
                "physical anchor timed out waiting for valid gaze samples "
                f"({len(self.frames)}/{self.min_samples}); check face/gaze detection confidence"
            )
            return
        if result is not None and result.sequence > self._last_sequence:
            self._last_sequence = result.sequence
            frame = self._frame_from_result(result)
            if frame is not None:
                self.frames.append(frame)
        enough_time = current - self._started >= self.collect_seconds
        if enough_time and len(self.frames) >= self.min_samples:
            self.complete = True

    def _frame_from_result(self, result: VisionResult) -> FoundationFrame | None:
        if (
            result.gaze is None
            or result.face is None
            or result.blink
            or result.confidence < self.min_confidence
        ):
            return None
        ray = result.gaze.raw_ray or result.gaze.ray
        origin = np.asarray(ray.origin, dtype=np.float64)
        direction = np.asarray(ray.direction, dtype=np.float64)
        if (
            origin.shape != (3,)
            or direction.shape != (3,)
            or not np.all(np.isfinite(origin))
            or not np.all(np.isfinite(direction))
            or not 150.0 <= float(np.linalg.norm(origin)) <= 2500.0
        ):
            return None
        try:
            direction = normalize_vector(direction)
        except ValueError:
            return None
        return FoundationFrame(
            origin.copy(),
            direction.copy(),
            float(result.confidence),
            head_pose_evidence_from_result(result),
        )


def _fit_rotation(
    source: NDArray[np.float64],
    destination: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return the confidence-weighted proper rotation between unit directions.

    A foundation capture is a set of repeated video measurements, not equally
    reliable ground-truth correspondences.  Weighted orthogonal Procrustes
    minimizes ``sum_i w_i ||R source_i - destination_i||²``; using every frame
    with unit weight allowed a few low-confidence gaze estimates to rotate the
    physical bias solution just as much as a stable frame.
    """
    measured = np.asarray(source, dtype=np.float64)
    expected = np.asarray(destination, dtype=np.float64)
    if measured.ndim != 2 or measured.shape[1] != 3 or expected.shape != measured.shape:
        raise ValueError("rotation correspondences must be matching Nx3 vectors")
    if weights is None:
        sample_weights = np.ones(len(measured), dtype=np.float64)
    else:
        sample_weights = np.asarray(weights, dtype=np.float64)
        if sample_weights.shape != (len(measured),):
            raise ValueError("rotation weights must match correspondences")
        if not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0.0):
            raise ValueError("rotation weights must be finite and positive")
    # Rescaling weights changes neither the optimum nor the SVD, while keeping
    # the covariance numerically well-conditioned for long captures.
    sample_weights /= float(np.mean(sample_weights))
    covariance = (measured * sample_weights[:, None]).T @ expected
    left, _, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        right[-1, :] *= -1.0
        rotation = right.T @ left.T
    return np.asarray(rotation, dtype=np.float64)


def _angular_dispersion(directions: NDArray[np.float64]) -> float:
    center = normalize_vector(np.median(directions, axis=0))
    deviations = np.degrees(np.arccos(np.clip(directions @ center, -1.0, 1.0)))
    return float(np.median(deviations))


def _temporal_direction_drift(frames: list[FoundationFrame]) -> float:
    midpoint = len(frames) // 2
    first = normalize_vector(
        np.median(np.asarray([frame.direction for frame in frames[:midpoint]]), axis=0)
    )
    second = normalize_vector(
        np.median(np.asarray([frame.direction for frame in frames[midpoint:]]), axis=0)
    )
    return math.degrees(math.acos(float(np.clip(first @ second, -1.0, 1.0))))


def validate_physical_anchor_capture(
    camera_frames: list[FoundationFrame],
    center_frames: list[FoundationFrame],
    *,
    max_dispersion_deg: float = 2.5,
    max_temporal_drift_deg: float = 2.0,
    min_separation_deg: float = 2.0,
) -> PhysicalAnchorValidation:
    """Validate only observable anchor properties before camera extrinsics.

    Screen-centre direction in camera coordinates depends on the still unknown
    camera-to-monitor transform. Consequently this stage must not fit or test a
    gaze-bias rotation against fallback camera XYZ. It validates acquisition;
    the later joint solver consumes the retained frames and owns geometric
    fitting plus independent RAW validation.
    """
    camera_kept = _robust_frames(camera_frames)
    center_kept = _robust_frames(center_frames)
    camera_directions = np.asarray([frame.direction for frame in camera_kept])
    center_directions = np.asarray([frame.direction for frame in center_kept])
    camera_dispersion = _angular_dispersion(camera_directions)
    center_dispersion = _angular_dispersion(center_directions)
    camera_drift = _temporal_direction_drift(camera_kept)
    center_drift = _temporal_direction_drift(center_kept)
    camera_median = normalize_vector(np.median(camera_directions, axis=0))
    center_median = normalize_vector(np.median(center_directions, axis=0))
    separation = math.degrees(math.acos(float(np.clip(camera_median @ center_median, -1.0, 1.0))))
    if separation < min_separation_deg:
        raise PhysicalAnchorQualityError(
            "center", "camera and screen-center fixations were not distinct"
        )
    if camera_dispersion > max_dispersion_deg:
        raise PhysicalAnchorQualityError("camera", "camera-lens fixation moved too much")
    if center_dispersion > max_dispersion_deg:
        raise PhysicalAnchorQualityError("center", "screen-center fixation moved too much")
    if camera_drift > max_temporal_drift_deg:
        raise PhysicalAnchorQualityError("camera", "camera-lens fixation drifted during capture")
    if center_drift > max_temporal_drift_deg:
        raise PhysicalAnchorQualityError("center", "screen-center fixation drifted during capture")
    return PhysicalAnchorValidation(
        tuple(camera_kept),
        tuple(center_kept),
        camera_dispersion,
        center_dispersion,
        camera_drift,
        center_drift,
        separation,
    )


def validate_screen_anchor_capture(
    samples: list[CalibrationSample],
    *,
    expected_targets: int = 5,
    min_samples_per_target: int = 8,
    max_dispersion_deg: float = 2.5,
    max_temporal_drift_deg: float = 2.0,
) -> ScreenAnchorValidation:
    """Validate five screen directions without assuming camera extrinsics."""
    groups: dict[tuple[float, float], list[CalibrationSample]] = {}
    for sample in samples:
        key = (round(float(sample.target_x), 3), round(float(sample.target_y), 3))
        groups.setdefault(key, []).append(sample)
    if len(groups) != expected_targets:
        raise PhysicalAnchorQualityError(
            "screen", f"screen foundation captured {len(groups)}/{expected_targets} targets"
        )
    kept: list[CalibrationSample] = []
    dispersions: list[float] = []
    drifts: list[float] = []
    medians: list[NDArray[np.float64]] = []
    for target, group in groups.items():
        if len(group) < min_samples_per_target:
            raise PhysicalAnchorQualityError(
                "screen",
                f"screen anchor {target} has {len(group)}/{min_samples_per_target} samples",
            )
        frames = [
            FoundationFrame(
                np.asarray(
                    sample.neural_raw_gaze_origin
                    if sample.neural_raw_gaze_origin is not None
                    else sample.gaze_origin,
                    dtype=np.float64,
                ),
                normalize_vector(
                    sample.neural_raw_gaze_direction
                    if sample.neural_raw_gaze_direction is not None
                    else sample.gaze_direction
                ),
                float(sample.confidence),
                sample.head_pose_evidence,
            )
            for sample in group
        ]
        robust_frames = _robust_frames(frames)
        robust_ids = {id(frame) for frame in robust_frames}
        robust_group = [
            sample for sample, frame in zip(group, frames, strict=True) if id(frame) in robust_ids
        ]
        directions = np.asarray([frame.direction for frame in robust_frames], dtype=np.float64)
        dispersion = _angular_dispersion(directions)
        drift = _temporal_direction_drift(robust_frames)
        if dispersion > max_dispersion_deg:
            raise PhysicalAnchorQualityError(
                "screen", f"screen anchor {target} moved too much ({dispersion:.1f} deg)"
            )
        if drift > max_temporal_drift_deg:
            raise PhysicalAnchorQualityError(
                "screen", f"screen anchor {target} drifted during capture ({drift:.1f} deg)"
            )
        kept.extend(robust_group)
        dispersions.append(dispersion)
        drifts.append(drift)
        medians.append(normalize_vector(np.median(directions, axis=0)))
    direction_field = np.asarray(medians, dtype=np.float64)
    direction_field -= np.mean(direction_field, axis=0)
    singular = np.linalg.svd(direction_field, compute_uv=False)
    # Two non-degenerate singular directions prove that both monitor axes were
    # observed; a line or repeated fixation cannot define a screen plane.
    if len(singular) < 2 or singular[1] < math.sin(math.radians(2.0)):
        raise PhysicalAnchorQualityError(
            "screen", "screen anchors do not span two observable angular axes"
        )
    return ScreenAnchorValidation(
        tuple(kept),
        len(groups),
        float(np.median(dispersions)),
        float(np.percentile(dispersions, 95.0)),
        float(np.percentile(drifts, 95.0)),
        singular,
    )


def _robust_frames(frames: list[FoundationFrame]) -> list[FoundationFrame]:
    if len(frames) < 8:
        raise ValueError("physical foundation needs at least eight valid frames per anchor")
    directions = np.asarray([frame.direction for frame in frames], dtype=np.float64)
    center = normalize_vector(np.median(directions, axis=0))
    angles = np.degrees(np.arccos(np.clip(directions @ center, -1.0, 1.0)))
    median = float(np.median(angles))
    mad = float(np.median(np.abs(angles - median))) * 1.4826
    limit = max(2.0, median + 3.5 * max(mad, 0.15))
    kept = [frame for frame, angle in zip(frames, angles, strict=True) if angle <= limit]
    if len(kept) < 8:
        raise ValueError("anchor fixation was not stable enough")
    return kept


def _center_residuals(
    frames: list[FoundationFrame], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    points = []
    for frame in frames:
        hit = intersect_gaze_ray_with_monitor(GazeRay(frame.origin, frame.direction), monitor)
        if math.isfinite(hit.x_mm) and math.isfinite(hit.y_mm):
            points.append([hit.x_mm, hit.y_mm])
    if len(points) < 4:
        raise ValueError("screen-center ray does not intersect the monitor plane")
    return np.asarray(points, dtype=np.float64)


def _known_anchor_directions(
    camera_frames: list[FoundationFrame],
    center_frames: list[FoundationFrame],
    monitor: MonitorGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    measured = [frame.direction for frame in camera_frames]
    expected = [normalize_vector(-frame.origin) for frame in camera_frames]
    for frame in center_frames:
        eye_to_center = (
            camera_rotation.T @ (-monitor.camera_offset_mm)
            - frame.origin * monitor.camera_origin_scale
        )
        measured.append(frame.direction)
        expected.append(normalize_vector(eye_to_center))
    return np.asarray(measured, dtype=np.float64), np.asarray(expected, dtype=np.float64)


def _angular_errors(
    rotation: NDArray[np.float64],
    measured: NDArray[np.float64],
    expected: NDArray[np.float64],
) -> NDArray[np.float64]:
    corrected = (rotation @ measured.T).T
    return np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", corrected, expected), -1.0, 1.0)))


def estimate_physical_foundation(
    camera_frames: list[FoundationFrame],
    center_frames: list[FoundationFrame],
    monitor: MonitorGeometry,
) -> PhysicalFoundationEstimate:
    """Estimate gaze bias from two known directions without moving the camera.

    Looking into the lens supplies a direction that is known in camera
    coordinates (eye origin -> optical centre). Looking at screen centre then
    supplies a second known direction under the current camera-to-monitor
    geometry. Two anchors identify one 3-DOF gaze-bias rotation, but cannot
    separately identify both gaze bias and camera rotation. Camera geometry is
    therefore unchanged here and must pass its own multi-point RAW validation.
    """
    camera_frames = _robust_frames(camera_frames)
    center_frames = _robust_frames(center_frames)
    camera_directions = np.asarray([frame.direction for frame in camera_frames])
    center_directions = np.asarray([frame.direction for frame in center_frames])
    camera_training = camera_frames[::2]
    camera_holdout = camera_frames[1::2]
    center_training = center_frames[::2]
    center_holdout = center_frames[1::2]
    measured, expected = _known_anchor_directions(camera_training, center_training, monitor)
    measured_separation = math.degrees(
        math.acos(
            float(
                np.clip(
                    normalize_vector(np.median(measured[: len(camera_training)], axis=0))
                    @ normalize_vector(np.median(measured[len(camera_training) :], axis=0)),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    camera_expected = expected[: len(camera_training)]
    center_expected = expected[len(camera_training) :]
    separation = math.degrees(
        math.acos(
            float(
                np.clip(
                    normalize_vector(np.median(camera_expected, axis=0))
                    @ normalize_vector(np.median(center_expected, axis=0)),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    if separation < 2.0 or measured_separation < 2.0:
        raise ValueError("camera and screen-center fixations were not distinct")
    training_weights = np.asarray(
        [frame.confidence for frame in (*camera_training, *center_training)],
        dtype=np.float64,
    )
    bias_rotation = _fit_rotation(measured, expected, training_weights)
    bias_angle = math.degrees(
        math.acos(float(np.clip((np.trace(bias_rotation) - 1.0) * 0.5, -1.0, 1.0)))
    )
    corrected_camera = (bias_rotation @ camera_directions.T).T
    corrected_center = (bias_rotation @ center_directions.T).T
    camera_measured_holdout, camera_expected_holdout = _known_anchor_directions(
        camera_holdout, [], monitor
    )
    center_measured_holdout, center_expected_holdout = _known_anchor_directions(
        [], center_holdout, monitor
    )
    camera_holdout_errors = _angular_errors(
        bias_rotation, camera_measured_holdout, camera_expected_holdout
    )
    center_holdout_errors = _angular_errors(
        bias_rotation, center_measured_holdout, center_expected_holdout
    )
    fitted_monitor = replace(monitor, gaze_bias_rotation=bias_rotation)
    residuals = _center_residuals(center_holdout, fitted_monitor)
    pixel_errors = np.hypot(
        residuals[:, 0] / monitor.mm_per_pixel_x,
        residuals[:, 1] / monitor.mm_per_pixel_y,
    )
    camera_dispersion = _angular_dispersion(corrected_camera)
    center_dispersion = _angular_dispersion(corrected_center)
    median_error = float(np.median(pixel_errors))
    p95_error = float(np.percentile(pixel_errors, 95))
    if camera_dispersion > 2.5 or center_dispersion > 2.5:
        raise ValueError("anchor fixation moved too much; repeat the two short fixations")
    camera_holdout_p95 = float(np.percentile(camera_holdout_errors, 95))
    center_holdout_p95 = float(np.percentile(center_holdout_errors, 95))
    if max(camera_holdout_p95, center_holdout_p95) > 3.0:
        raise ValueError("two-anchor gaze bias did not generalize to held-out frames")
    # This is an acquisition/precheck bound (roughly 2.5 degrees at the
    # supported desktop distance), not the release gate. The later multipoint
    # RAW holdouts decide whether residual calibration may start.
    if median_error > 110.0 or p95_error > 160.0:
        raise ValueError("physical foundation did not reproduce the screen-center anchor")
    return PhysicalFoundationEstimate(
        fitted_monitor,
        len(camera_frames),
        len(center_frames),
        camera_dispersion,
        center_dispersion,
        separation,
        median_error,
        p95_error,
        bias_angle,
        camera_holdout_p95,
        center_holdout_p95,
    )
