from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import (
    CALIBRATION_FRAME_MIN_CONFIDENCE,
    CalibrationSample,
)
from eyetracker.screen.geometry import MonitorGeometry, camera_point_to_monitor
from eyetracker.vision.head_pose import HeadPoseEvidence, head_pose_evidence_from_result
from eyetracker.vision.models import VisionResult

if TYPE_CHECKING:
    from eyetracker.calibration.interfaces import CalibrationModel


@dataclass(frozen=True, slots=True)
class ValidationObservation:
    target: CalibrationTarget
    predicted_x: float
    predicted_y: float
    distance_mm: float
    eye_origin_camera_mm: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class GeometryValidationSample:
    target: CalibrationTarget
    features: np.ndarray
    gaze_origin: np.ndarray
    gaze_direction: np.ndarray
    confidence: float
    distance_mm: float
    neural_raw_gaze_origin: np.ndarray | None = None
    neural_raw_gaze_direction: np.ndarray | None = None
    head_pose_evidence: HeadPoseEvidence | None = None
    # Exact capture time and actually displayed (post-filter, post-clamp)
    # coordinates keep temporal filtering observable without feeding it back
    # into spatial-model fitting or validation.
    timestamp_unix: float = math.nan
    displayed_x: float = math.nan
    displayed_y: float = math.nan


@dataclass(frozen=True, slots=True)
class TemporalValidationFrame:
    """Continuous observed output around an independent target transition.

    These frames are diagnostic-only. Settling frames must never enter
    spatial model fitting, target medians, or model selection.
    """

    target: CalibrationTarget
    timestamp_unix: float
    unfiltered_x: float
    unfiltered_y: float
    displayed_x: float
    displayed_y: float
    phase: str
    confidence: float


def eye_to_screen_distance_mm(camera_distance_mm: float, monitor: MonitorGeometry) -> float:
    """Return eye-to-screen-plane distance in the shared screen coordinate system."""
    return max(abs(camera_distance_mm + float(monitor.camera_offset_mm[2])), 1.0)


def angular_screen_error_degrees(
    observation: ValidationObservation,
    monitor: MonitorGeometry,
) -> float:
    """Measure the angle between the true and predicted eye-to-screen vectors."""
    origin = observation.eye_origin_camera_mm
    if origin is not None and np.asarray(origin).shape == (3,) and np.all(np.isfinite(origin)):
        origin_monitor = camera_point_to_monitor(np.asarray(origin), monitor)
        target_mm = np.asarray(
            [*monitor.pixels_to_millimeters(observation.target.x, observation.target.y), 0.0]
        )
        predicted_mm = np.asarray(
            [
                *monitor.pixels_to_millimeters(observation.predicted_x, observation.predicted_y),
                0.0,
            ]
        )
        target_vector = target_mm - origin_monitor
        predicted_vector = predicted_mm - origin_monitor
        denominator = np.linalg.norm(target_vector) * np.linalg.norm(predicted_vector)
        cosine = float(
            np.clip(
                np.dot(target_vector, predicted_vector) / max(denominator, 1e-9),
                -1.0,
                1.0,
            )
        )
        return math.degrees(math.acos(cosine))
    dx_mm = (observation.predicted_x - observation.target.x) * monitor.mm_per_pixel_x
    dy_mm = (observation.predicted_y - observation.target.y) * monitor.mm_per_pixel_y
    distance = eye_to_screen_distance_mm(observation.distance_mm, monitor)
    return math.degrees(math.atan2(math.hypot(dx_mm, dy_mm), distance))


class ValidationSession:
    def __init__(
        self,
        targets: tuple[CalibrationTarget, ...],
        settle_seconds: float = 0.55,
        collect_seconds: float = 0.50,
        min_samples_per_target: int = 5,
        min_confidence: float = CALIBRATION_FRAME_MIN_CONFIDENCE,
        use_raw_projection: bool = False,
        preserve_neural_raw_ray: bool = False,
    ) -> None:
        if not targets:
            raise ValueError("at least one validation target is required")
        self.targets = targets
        self.settle_seconds = settle_seconds
        self.collect_seconds = collect_seconds
        self.min_samples_per_target = min_samples_per_target
        self.min_confidence = min_confidence
        self.use_raw_projection = bool(use_raw_projection)
        self.preserve_neural_raw_ray = bool(preserve_neural_raw_ray)
        self.target_index = 0
        self.settling = True
        self.complete = False
        self.observations: list[ValidationObservation] = []
        self.geometry_samples: list[GeometryValidationSample] = []
        self.temporal_frames: list[TemporalValidationFrame] = []
        self._points: list[tuple[float, float, float, float, float, float]] = []
        self._phase_started = time.monotonic()
        self._last_sequence = -1

    @property
    def target(self) -> CalibrationTarget:
        return self.targets[min(self.target_index, len(self.targets) - 1)]

    @property
    def progress(self) -> float:
        if self.complete:
            return 1.0
        fraction = (
            0.0 if self.settling else min(1.0, len(self._points) / self.min_samples_per_target)
        )
        return (self.target_index + fraction) / len(self.targets)

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete:
            return
        current_time = time.monotonic() if now is None else now
        elapsed = current_time - self._phase_started
        valid_frame = False
        point = None
        predicted_x = None
        predicted_y = None
        if result is not None and result.sequence > self._last_sequence:
            self._last_sequence = result.sequence
            point = result.screen_point
            predicted_x = point.raw_x if point is not None and self.use_raw_projection else None
            predicted_y = point.raw_y if point is not None and self.use_raw_projection else None
            if point is not None and not self.use_raw_projection:
                predicted_x = point.corrected_x if point.calibrated else None
                predicted_y = point.corrected_y if point.calibrated else None
            valid_frame = bool(
                point is not None
                and predicted_x is not None
                and predicted_y is not None
                and result.confidence >= self.min_confidence
                and not result.blink
                and math.isfinite(predicted_x)
                and math.isfinite(predicted_y)
                and math.isfinite(point.screen_x)
                and math.isfinite(point.screen_y)
            )
            if valid_frame:
                self.temporal_frames.append(
                    TemporalValidationFrame(
                        target=self.target,
                        timestamp_unix=float(result.timestamp_unix),
                        unfiltered_x=float(predicted_x),
                        unfiltered_y=float(predicted_y),
                        displayed_x=float(point.screen_x),
                        displayed_y=float(point.screen_y),
                        phase="settling" if self.settling else "collecting",
                        confidence=float(result.confidence),
                    )
                )
        if self.settling:
            if elapsed >= self.settle_seconds:
                self.settling = False
                self._phase_started = current_time
            return

        if valid_frame:
            assert result is not None
            assert point is not None
            assert predicted_x is not None
            assert predicted_y is not None
            # Measure the spatial mapper itself. The display filter keeps
            # memory of the previous target and would turn saccade lag
            # into a fake regional calibration error.
            eye_origin = (
                np.asarray(result.gaze.ray.origin, dtype=np.float64)
                if result.gaze is not None
                else np.full(3, np.nan, dtype=np.float64)
            )
            self._points.append(
                (
                    predicted_x,
                    predicted_y,
                    max(abs(result.head_pose.tz), 1.0),
                    float(eye_origin[0]),
                    float(eye_origin[1]),
                    float(eye_origin[2]),
                )
            )
            if result.calibration_features is not None and result.gaze is not None:
                neural_raw_ray = result.gaze.raw_ray or result.gaze.ray
                captured_ray = neural_raw_ray if self.preserve_neural_raw_ray else result.gaze.ray
                self.geometry_samples.append(
                    GeometryValidationSample(
                        target=self.target,
                        features=result.calibration_features.copy(),
                        gaze_origin=np.asarray(captured_ray.origin, dtype=np.float64).copy(),
                        gaze_direction=np.asarray(captured_ray.direction, dtype=np.float64).copy(),
                        confidence=result.confidence,
                        distance_mm=max(abs(result.head_pose.tz), 1.0),
                        neural_raw_gaze_origin=np.asarray(
                            neural_raw_ray.origin, dtype=np.float64
                        ).copy(),
                        neural_raw_gaze_direction=np.asarray(
                            neural_raw_ray.direction, dtype=np.float64
                        ).copy(),
                        head_pose_evidence=head_pose_evidence_from_result(result),
                        timestamp_unix=float(result.timestamp_unix),
                        displayed_x=float(point.screen_x),
                        displayed_y=float(point.screen_y),
                    )
                )

        elapsed = current_time - self._phase_started
        if elapsed >= self.collect_seconds and len(self._points) >= self.min_samples_per_target:
            values = np.asarray(self._points, dtype=np.float64)
            median = np.median(values, axis=0)
            self.observations.append(
                ValidationObservation(
                    self.target,
                    float(median[0]),
                    float(median[1]),
                    float(median[2]),
                    median[3:6].copy() if np.all(np.isfinite(median[3:6])) else None,
                )
            )
            self.target_index += 1
            self._points.clear()
            self._phase_started = current_time
            self.settling = True
            self.complete = self.target_index >= len(self.targets)

    def restart_settle(self, now: float | None = None) -> None:
        """Restart settling when a hidden target becomes visible after a card."""
        if self.settling and not self.complete:
            self._phase_started = time.monotonic() if now is None else now


def observations_for_model(
    samples: list[GeometryValidationSample], model: CalibrationModel
) -> list[ValidationObservation]:
    """Re-score a model on already captured, independent validation frames."""
    grouped: dict[tuple[float, float, str], list[tuple[float, ...]]] = {}
    for sample in samples:
        prediction = np.asarray(model.predict(sample.features), dtype=np.float64)
        if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
            continue
        key = (sample.target.x, sample.target.y, sample.target.region)
        grouped.setdefault(key, []).append(
            (
                float(prediction[0]),
                float(prediction[1]),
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


def paired_holdout_error_changes(
    baseline: list[ValidationObservation], candidate: list[ValidationObservation]
) -> np.ndarray:
    """Per-target error change, in pixels, between two models on one holdout.

    Comparing two independently summarized holdout scores wastes most of the
    information a 7-9 point holdout carries, because target-to-target
    difficulty dominates both summaries and then cancels only by luck.
    Measured by bootstrap over the recorded sessions, the 10-90% sampling
    band of an unpaired median ratio is 0.22, against 0.09 for the paired
    per-target difference -- the same points, roughly 2.4x the sensitivity
    (docs/RESEARCH_LOG.md).

    Positive values mean the candidate is worse at that target. Targets that
    only one model scored are dropped, since they carry no comparison.
    """

    def by_target(observations: list[ValidationObservation]) -> dict[tuple[float, float], float]:
        return {
            (round(item.target.x, 3), round(item.target.y, 3)): math.hypot(
                item.predicted_x - item.target.x, item.predicted_y - item.target.y
            )
            for item in observations
        }

    first, second = by_target(baseline), by_target(candidate)
    shared = sorted(set(first) & set(second))
    return np.asarray([second[key] - first[key] for key in shared], dtype=np.float64)


def calculate_validation_metrics(
    observations: list[ValidationObservation],
    monitor: MonitorGeometry,
    calibration_samples: list[CalibrationSample] | None = None,
) -> CalibrationMetrics:
    if not observations:
        raise ValueError("validation requires at least one observation")
    pixel_errors: list[float] = []
    millimeter_errors: list[float] = []
    angular_errors: list[float] = []
    region_errors: dict[str, list[float]] = {"center": [], "edge": [], "corner": []}
    for observation in observations:
        dx = observation.predicted_x - observation.target.x
        dy = observation.predicted_y - observation.target.y
        error_px = math.hypot(dx, dy)
        error_mm = math.hypot(dx * monitor.mm_per_pixel_x, dy * monitor.mm_per_pixel_y)
        pixel_errors.append(error_px)
        millimeter_errors.append(error_mm)
        angular_errors.append(angular_screen_error_degrees(observation, monitor))
        if observation.target.region == "center":
            region_errors["center"].append(error_px)
        elif "left" in observation.target.region or "right" in observation.target.region:
            region_errors["corner"].append(error_px)
        else:
            region_errors["edge"].append(error_px)

    samples = calibration_samples or []

    def coverage(attribute: str) -> float:
        values = [float(getattr(sample, attribute)) for sample in samples]
        return max(values) - min(values) if values else 0.0

    def region_mean(region: str) -> float:
        values = region_errors[region]
        return float(np.mean(values)) if values else float("nan")

    return CalibrationMetrics(
        mean_error_px=float(np.mean(pixel_errors)),
        median_error_px=float(np.median(pixel_errors)),
        p95_error_px=float(np.percentile(pixel_errors, 95)),
        mean_error_mm=float(np.mean(millimeter_errors)),
        median_error_mm=float(np.median(millimeter_errors)),
        p95_error_mm=float(np.percentile(millimeter_errors, 95)),
        mean_angular_error_deg=float(np.mean(angular_errors)),
        accepted_points=len(observations),
        center_error_px=region_mean("center"),
        edge_error_px=region_mean("edge"),
        corner_error_px=region_mean("corner"),
        yaw_coverage_deg=coverage("head_yaw"),
        pitch_coverage_deg=coverage("head_pitch"),
        roll_coverage_deg=coverage("head_roll"),
    )
