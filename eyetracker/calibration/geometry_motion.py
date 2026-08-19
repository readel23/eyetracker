from __future__ import annotations

import time

import numpy as np

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import (
    CALIBRATION_FRAME_MIN_CONFIDENCE,
    CalibrationSample,
)
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.head_pose import head_pose_evidence_from_result
from eyetracker.vision.models import VisionResult


class GeometryMotionSession:
    """Collect eye-origin parallax at one known screen target.

    The user may move in any order. Completion is data-driven from measured
    origin coverage, so no exact head angle or hardcoded position is required.
    """

    # A labelled translation remains informative with some natural diagonal
    # motion, but not when its orthogonal component is almost as large as the
    # requested one. This is an observability angle (atan(0.45) ~= 24 deg),
    # matching the downstream camera-axis independence gate; it never changes
    # a measured coordinate.
    _MAX_CROSS_AXIS_RATIO = 0.45

    def __init__(
        self,
        monitor: MonitorGeometry,
        *,
        settle_seconds: float = 0.6,
        timeout_seconds: float = 24.0,
        min_samples: int = 40,
        min_confidence: float = CALIBRATION_FRAME_MIN_CONFIDENCE,
    ) -> None:
        self.target = CalibrationTarget(
            monitor.pixel_width / 2.0,
            monitor.pixel_height / 2.0,
            "geometry-center",
        )
        self.settle_seconds = float(settle_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.min_samples = int(min_samples)
        self.min_confidence = float(min_confidence)
        self.samples: list[CalibrationSample] = []
        self.complete = False
        self.timed_out = False
        self.failure_reason = ""
        self._started = time.monotonic()
        self._last_sequence = -1
        self._neutral_pose: np.ndarray | None = None
        self._neutral_candidates: list[np.ndarray] = []
        self._neutral_origins: list[np.ndarray] = []
        self._last_rejection = "waiting for a valid frame"
        # Image mirroring/orientation is a capture-backend property.  Learn
        # which measured translation sign corresponds to the instructed
        # physical left/up directions instead of assuming image X/Y signs.
        self._left_translation_sign = 0.0
        self._up_translation_sign = 0.0
        # X/Y translations recover the camera axes. Opposite depth motion is
        # separately required to decorrelate absolute camera Z from the
        # monocular solvePnP origin scale; without it both parameters can fit
        # the same rays while producing a wrong absolute head position.
        self._steps = ("neutral", "left", "right", "up", "down", "near", "far")
        self._step_index = 0
        self._samples_per_step = max(6, int(np.ceil(self.min_samples / len(self._steps))))

    @property
    def _neutral_noise_mm(self) -> np.ndarray:
        if len(self._neutral_origins) < 4:
            return np.ones(3, dtype=np.float64)
        values = np.asarray(self._neutral_origins, dtype=np.float64)
        center = np.median(values, axis=0)
        return np.maximum(
            np.median(np.abs(values - center), axis=0) * 1.4826,
            0.5,
        )

    @property
    def required_extent_mm(self) -> np.ndarray:
        """Minimum parallax that is distinguishable from neutral-origin noise."""
        # The absolute floors are observability requirements for the metric
        # extrinsics solve, not coordinate corrections.  The noise term makes
        # them stricter when monocular origin estimates are less repeatable.
        noise = self._neutral_noise_mm.copy()
        noise[2] = self._neutral_distance_noise_mm
        return np.maximum(
            np.asarray([18.0, 14.0, 25.0], dtype=np.float64),
            noise * 6.0,
        )

    @property
    def step_key(self) -> str:
        return self._steps[min(self._step_index, len(self._steps) - 1)]

    @property
    def neutral_origin(self) -> np.ndarray | None:
        if not self._neutral_origins:
            return None
        return np.median(np.asarray(self._neutral_origins), axis=0)

    @property
    def neutral_distance_mm(self) -> float | None:
        if not self._neutral_origins:
            return None
        distances = np.linalg.norm(np.asarray(self._neutral_origins), axis=1)
        return float(np.median(distances))

    @property
    def _neutral_distance_noise_mm(self) -> float:
        if len(self._neutral_origins) < 4:
            return 1.0
        distances = np.linalg.norm(np.asarray(self._neutral_origins), axis=1)
        center = float(np.median(distances))
        return max(float(np.median(np.abs(distances - center))) * 1.4826, 0.5)

    @property
    def coverage_mm(self) -> np.ndarray:
        if len(self.samples) < 2:
            return np.zeros(3, dtype=np.float64)
        origins = np.asarray([sample.gaze_origin for sample in self.samples])
        return np.ptp(origins, axis=0)

    @property
    def progress(self) -> float:
        if self.complete:
            return 1.0
        count = sum(sample.geometry_motion_step == self.step_key for sample in self.samples)
        extent_fraction = self._step_extent_fraction()
        return min(
            0.999,
            (self._step_index + min(count / self._samples_per_step, 1.0, extent_fraction))
            / len(self._steps),
        )

    @property
    def step_sample_count(self) -> int:
        return sum(sample.geometry_motion_step == self.step_key for sample in self.samples)

    @property
    def required_samples_per_step(self) -> int:
        return self._samples_per_step

    @property
    def step_extent_fraction(self) -> float:
        return self._step_extent_fraction()

    @property
    def status(self) -> str:
        return self._last_rejection

    def _step_extent_fraction(self) -> float:
        step = self.step_key
        if step == "neutral":
            return 1.0
        neutral = self.neutral_origin
        if neutral is None:
            return 0.0
        current = [
            sample.gaze_origin for sample in self.samples if sample.geometry_motion_step == step
        ]
        if not current:
            return 0.0
        axis, sign = {
            "left": (0, self._left_translation_sign or -1.0),
            "right": (0, -(self._left_translation_sign or -1.0)),
            "up": (1, self._up_translation_sign or -1.0),
            "down": (1, -(self._up_translation_sign or -1.0)),
            "near": (2, -1.0),
            "far": (2, 1.0),
        }[step]
        if step in {"near", "far"}:
            neutral_distance = self.neutral_distance_mm
            assert neutral_distance is not None
            directional = sign * (
                np.linalg.norm(np.asarray(current, dtype=np.float64), axis=1) - neutral_distance
            )
        else:
            directional = sign * (np.asarray(current, dtype=np.float64)[:, axis] - neutral[axis])
        extent = float(np.percentile(directional, 70.0))
        return float(np.clip(extent / self.required_extent_mm[axis], 0.0, 1.0))

    def restart_settle(self, now: float | None = None) -> None:
        self._started = time.monotonic() if now is None else float(now)

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete or self.timed_out:
            return
        current = time.monotonic() if now is None else float(now)
        elapsed = current - self._started
        if elapsed < self.settle_seconds:
            return
        if elapsed >= self.timeout_seconds:
            coverage = self.coverage_mm
            required = self.required_extent_mm
            self.timed_out = True
            self.failure_reason = (
                f"automatic camera geometry timed out during {self.step_key} translation "
                f"(X {coverage[0]:.0f}/{required[0] * 2.0:.0f} mm, "
                f"Y {coverage[1]:.0f}/{required[1] * 2.0:.0f} mm, "
                f"Z {coverage[2]:.0f}/{required[2] * 2.0:.0f} mm, "
                f"current step {self._step_extent_fraction():.0%}, "
                f"accepted samples {len(self.samples)})"
            )
            return
        if result is None or result.sequence <= self._last_sequence:
            return
        self._last_sequence = result.sequence
        if (
            result.gaze is None
            or result.calibration_features is None
            or result.blink
            or result.confidence < self.min_confidence
        ):
            self._last_rejection = "face/gaze confidence is too low or the eyes are closed"
            return
        pose = np.asarray([result.head_pose.yaw, result.head_pose.pitch], dtype=np.float64)
        if self._neutral_pose is None:
            self._neutral_candidates.append(pose)
            if len(self._neutral_candidates) >= 8:
                self._neutral_pose = np.median(np.asarray(self._neutral_candidates), axis=0)
            if self._neutral_pose is None:
                return
        # Translation must not be mixed with a large rotation; otherwise the
        # extrinsics solver cannot distinguish parallax from pose leakage.
        if np.any(np.abs(pose - self._neutral_pose) > np.asarray([8.0, 8.0])):
            delta_pose = pose - self._neutral_pose
            self._last_rejection = (
                f"head rotation is too large (yaw {delta_pose[0]:+.1f} deg, "
                f"pitch {delta_pose[1]:+.1f} deg); translate without turning"
            )
            return
        ray = result.gaze.raw_ray or result.gaze.ray
        origin = np.asarray(ray.origin, dtype=np.float64)
        direction = np.asarray(ray.direction, dtype=np.float64)
        if (
            origin.shape != (3,)
            or direction.shape != (3,)
            or not np.all(np.isfinite(origin))
            or not np.all(np.isfinite(direction))
        ):
            self._last_rejection = "the physical eye origin/ray is unavailable"
            return
        neutral = self.neutral_origin
        step = self.step_key
        if step != "neutral":
            if neutral is None:
                return
            delta = origin - neutral
            axis, sign = {
                "left": (0, self._left_translation_sign or -1.0),
                "right": (0, -(self._left_translation_sign or -1.0)),
                "up": (1, self._up_translation_sign or -1.0),
                "down": (1, -(self._up_translation_sign or -1.0)),
                "near": (2, -1.0),
                "far": (2, 1.0),
            }[step]
            # Collect the trajectory, not just an arbitrarily narrow endpoint
            # bucket.  A small noise-derived dead band rejects neutral jitter;
            # completion below still requires independently observable extent.
            if step in {"near", "far"}:
                neutral_distance = self.neutral_distance_mm
                assert neutral_distance is not None
                signed_motion = sign * (float(np.linalg.norm(origin)) - neutral_distance)
                dead_band = self._neutral_distance_noise_mm * 2.5
            else:
                dead_band = self._neutral_noise_mm[axis] * 2.5
                # The first commanded left/up excursion identifies the
                # backend sign.  Require a primary-axis displacement outside
                # measured neutral noise before locking the convention.
                if step == "left" and self._left_translation_sign == 0.0:
                    if abs(float(delta[axis])) <= dead_band:
                        self._last_rejection = (
                            f"motion magnitude is {abs(float(delta[axis])):.1f} mm; "
                            f"move beyond the measured {dead_band:.1f} mm noise band"
                        )
                        return
                    self._left_translation_sign = float(np.sign(delta[axis]))
                    sign = self._left_translation_sign
                elif step == "up" and self._up_translation_sign == 0.0:
                    if abs(float(delta[axis])) <= dead_band:
                        self._last_rejection = (
                            f"motion magnitude is {abs(float(delta[axis])):.1f} mm; "
                            f"move beyond the measured {dead_band:.1f} mm noise band"
                        )
                        return
                    self._up_translation_sign = float(np.sign(delta[axis]))
                    sign = self._up_translation_sign
                signed_motion = sign * delta[axis]
            if signed_motion <= dead_band:
                self._last_rejection = (
                    f"motion in the requested direction is {signed_motion:.1f} mm; "
                    f"move beyond the measured {dead_band:.1f} mm noise band"
                )
                return
            required = self.required_extent_mm
            if step in {"left", "right"}:
                cross_motion = abs(float(delta[1]))
                cross_allowance = max(required[1], signed_motion * self._MAX_CROSS_AXIS_RATIO)
            elif step in {"up", "down"}:
                cross_motion = abs(float(delta[0]))
                cross_allowance = max(required[0], signed_motion * self._MAX_CROSS_AXIS_RATIO)
            else:
                cross_motion = float(np.linalg.norm(delta[:2]))
                cross_allowance = max(
                    float(np.linalg.norm(required[:2])),
                    signed_motion * self._MAX_CROSS_AXIS_RATIO,
                )
            if cross_motion > cross_allowance:
                self._last_rejection = (
                    f"cross-axis motion is {cross_motion:.1f} mm, above the "
                    f"{cross_allowance:.1f} mm observability limit; return to neutral "
                    "and move only along the requested direction"
                )
                return
        sample = CalibrationSample(
            result.calibration_features.copy(),
            self.target.x,
            self.target.y,
            max(float(result.confidence), 0.05) ** 2,
            float(result.confidence),
            float(result.head_pose.yaw),
            float(result.head_pose.pitch),
            float(result.head_pose.roll),
            float(result.head_pose.tz),
            origin.copy(),
            direction.copy(),
            origin.copy(),
            direction.copy(),
            head_pose_evidence_from_result(result),
            step,
            float(result.timestamp_unix),
        )
        self.samples.append(sample)
        self._last_rejection = "frame accepted"
        if step == "neutral":
            self._neutral_origins.append(origin.copy())
        step_count = sum(item.geometry_motion_step == step for item in self.samples)
        if step_count >= self._samples_per_step and self._step_extent_fraction() >= 1.0:
            self._step_index += 1
            if self._step_index >= len(self._steps):
                self.complete = True
            else:
                # Each guided endpoint gets its own short settling period.
                self._started = current

    def feedback(self) -> str:
        coverage = self.coverage_mm
        required = self.required_extent_mm
        instruction = {
            "neutral": "Hold your head naturally",
            "left": "Slide your whole head left",
            "right": "Slide your whole head right",
            "up": "Slide your whole head up",
            "down": "Slide your whole head down",
            "near": "Move your whole head closer to the camera",
            "far": "Move your whole head farther from the camera",
        }[self.step_key]
        step_count = self.step_sample_count
        return (
            f"{instruction}; keep looking at the center: "
            f"coverage X {coverage[0]:.0f}/{required[0] * 2.0:.0f} mm, "
            f"Y {coverage[1]:.0f}/{required[1] * 2.0:.0f} mm, "
            f"Z {coverage[2]:.0f}/{required[2] * 2.0:.0f} mm; "
            f"current step {self._step_extent_fraction():.0%}, "
            f"accepted {step_count}/{self._samples_per_step}; "
            f"status: {self._last_rejection}."
        )

    @property
    def instruction(self) -> str:
        return {
            "neutral": "Hold your head naturally",
            "left": "Slide your whole head toward the screen's left edge",
            "right": "Slide your whole head toward the screen's right edge",
            "up": "Slide your whole head toward the screen's top edge",
            "down": "Slide your whole head toward the screen's bottom edge",
            "near": "Move your whole head closer to the camera",
            "far": "Move your whole head farther from the camera",
        }[self.step_key]
