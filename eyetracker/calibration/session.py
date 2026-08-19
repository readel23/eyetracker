from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.compat import StrEnum
from eyetracker.vision.head_pose import HeadPoseEvidence, head_pose_evidence_from_result
from eyetracker.vision.models import VisionResult

CALIBRATION_FRAME_MIN_CONFIDENCE = 0.05


class CollectionPhase(StrEnum):
    SETTLING = "settling"
    COLLECTING = "collecting"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    features: NDArray[np.float64]
    target_x: float
    target_y: float
    weight: float
    confidence: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    head_distance_mm: float
    gaze_origin: NDArray[np.float64]
    gaze_direction: NDArray[np.float64]
    neural_raw_gaze_origin: NDArray[np.float64] | None = None
    neural_raw_gaze_direction: NDArray[np.float64] | None = None
    head_pose_evidence: HeadPoseEvidence | None = None
    # Populated only by the guided camera-geometry translation probe.  It is
    # measurement provenance, not a feature consumed by the screen mapper.
    geometry_motion_step: str = ""
    # Wall-clock capture time is recorded only for deterministic temporal
    # diagnostics. It is deliberately not a calibration-model feature.
    timestamp_unix: float = float("nan")


class CalibrationSession:
    def __init__(
        self,
        targets: tuple[CalibrationTarget, ...],
        settle_seconds: float = 0.35,
        collect_seconds: float = 0.90,
        min_samples_per_target: int = 12,
        min_confidence: float = CALIBRATION_FRAME_MIN_CONFIDENCE,
        minimum_sample_interval_seconds: float = 0.03,
        neutral_pose: NDArray[np.float64] | None = None,
    ) -> None:
        if not targets:
            raise ValueError("at least one calibration target is required")
        self.targets = targets
        self.settle_seconds = settle_seconds
        self.collect_seconds = collect_seconds
        self.min_samples_per_target = min_samples_per_target
        self.min_confidence = min_confidence
        self.minimum_sample_interval_seconds = minimum_sample_interval_seconds
        self.samples: list[CalibrationSample] = []
        self.rejected_samples = 0
        self.pose_rejected_samples = 0
        self.target_index = 0
        self.phase = CollectionPhase.SETTLING
        self._phase_started = time.monotonic()
        self._last_sequence = -1
        self._current_sample_count = 0
        self._last_sample_timestamp = float("-inf")
        self._current_head_poses: list[NDArray[np.float64]] = []
        self.neutral_pose = (
            None if neutral_pose is None else np.asarray(neutral_pose, dtype=np.float64).copy()
        )
        if self.neutral_pose is not None and self.neutral_pose.shape != (3,):
            raise ValueError("calibration neutral pose must contain yaw, pitch and roll")
        # Looking around a large monitor naturally moves the head by several
        # degrees.  The old 4° lock silently rejected otherwise excellent
        # fixations and made the progress bar appear frozen. Keep only a broad
        # safety bound here; ordinary movement is retained with a lower weight
        # and the dedicated motion stage models it explicitly later.
        # Primary screen calibration must never look frozen merely because the
        # user naturally follows an edge target with the head. Keep only an
        # extreme outlier guard here. Pose leakage is measured independently
        # by the factor-sweep stage and lower-quality poses are already
        # down-weighted below.
        self._pose_limits_deg = np.asarray([40.0, 34.0, 28.0], dtype=np.float64)
        self._pose_weight_scale_deg = np.asarray([10.0, 8.0, 8.0], dtype=np.float64)

    @property
    def target(self) -> CalibrationTarget:
        return self.targets[min(self.target_index, len(self.targets) - 1)]

    @property
    def progress(self) -> float:
        if self.phase is CollectionPhase.COMPLETE:
            return 1.0
        fraction = 0.0
        if self.phase is CollectionPhase.COLLECTING:
            fraction = min(1.0, self._current_sample_count / self.min_samples_per_target)
        return (self.target_index + fraction) / len(self.targets)

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.phase is CollectionPhase.COMPLETE:
            return
        current_time = time.monotonic() if now is None else now
        elapsed = current_time - self._phase_started
        if self.phase is CollectionPhase.SETTLING:
            if elapsed >= self.settle_seconds:
                self.phase = CollectionPhase.COLLECTING
                self._phase_started = current_time
            return

        if result is not None and result.sequence > self._last_sequence:
            self._last_sequence = result.sequence
            if (
                result.timestamp_unix - self._last_sample_timestamp
                >= self.minimum_sample_interval_seconds
            ):
                if not self._pose_is_acceptable(result):
                    self.pose_rejected_samples += 1
                else:
                    sample = self._sample_from_result(result)
                    if sample is None:
                        self.rejected_samples += 1
                    else:
                        self.samples.append(sample)
                        self._current_sample_count += 1
                        self._last_sample_timestamp = result.timestamp_unix
                        self._current_head_poses.append(
                            np.asarray(
                                [
                                    result.head_pose.yaw,
                                    result.head_pose.pitch,
                                    result.head_pose.roll,
                                ],
                                dtype=np.float64,
                            )
                        )

        elapsed = current_time - self._phase_started
        enough_time = elapsed >= self.collect_seconds
        enough_samples = self._current_sample_count >= self.min_samples_per_target
        timeout = elapsed >= max(self.collect_seconds * 2.5, 4.0)
        if enough_time and enough_samples:
            self._advance(current_time)
        elif timeout and self._current_sample_count < self.min_samples_per_target:
            self._phase_started = current_time

    def restart_settle(self, now: float | None = None) -> None:
        """Restart a pending settle interval after an instruction overlay.

        Instruction cards hide the target. Their display time must not count
        toward the eye-saccade settling interval for the first visible dot.
        """
        if self.phase is CollectionPhase.SETTLING:
            self._phase_started = time.monotonic() if now is None else now

    def _pose_is_acceptable(self, result: VisionResult) -> bool:
        if self.neutral_pose is None:
            return True
        pose = np.asarray(
            [result.head_pose.yaw, result.head_pose.pitch, result.head_pose.roll],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(pose)):
            return False
        return bool(np.all(np.abs(pose - self.neutral_pose) <= self._pose_limits_deg))

    def _sample_from_result(self, result: VisionResult) -> CalibrationSample | None:
        features = result.calibration_features
        if (
            features is None
            or result.blink
            or result.face is None
            or result.gaze is None
            or result.confidence < self.min_confidence
            or not np.all(np.isfinite(features))
        ):
            return None
        pose_weight = 1.0
        if self.neutral_pose is not None:
            pose = np.asarray(
                [result.head_pose.yaw, result.head_pose.pitch, result.head_pose.roll],
                dtype=np.float64,
            )
            normalized = (pose - self.neutral_pose) / self._pose_weight_scale_deg
            pose_weight = float(np.clip(np.exp(-0.5 * np.mean(normalized**2)), 0.25, 1.0))
        neural_ray = result.gaze.raw_ray or result.gaze.ray
        return CalibrationSample(
            features=features.copy(),
            target_x=self.target.x,
            target_y=self.target.y,
            weight=max(0.05, result.confidence) ** 2 * pose_weight,
            confidence=result.confidence,
            head_yaw=result.head_pose.yaw,
            head_pitch=result.head_pose.pitch,
            head_roll=result.head_pose.roll,
            head_distance_mm=result.head_pose.tz,
            gaze_origin=np.asarray(result.gaze.ray.origin, dtype=np.float64).copy(),
            gaze_direction=np.asarray(result.gaze.ray.direction, dtype=np.float64).copy(),
            neural_raw_gaze_origin=np.asarray(neural_ray.origin, dtype=np.float64).copy(),
            neural_raw_gaze_direction=np.asarray(neural_ray.direction, dtype=np.float64).copy(),
            head_pose_evidence=head_pose_evidence_from_result(result),
            timestamp_unix=float(result.timestamp_unix),
        )

    def _advance(self, now: float) -> None:
        if self.neutral_pose is None and self._current_head_poses:
            self.neutral_pose = np.median(
                np.asarray(self._current_head_poses, dtype=np.float64), axis=0
            )
        self.target_index += 1
        self._current_sample_count = 0
        self._current_head_poses.clear()
        self._phase_started = now
        if self.target_index >= len(self.targets):
            self.phase = CollectionPhase.COMPLETE
        else:
            self.phase = CollectionPhase.SETTLING
