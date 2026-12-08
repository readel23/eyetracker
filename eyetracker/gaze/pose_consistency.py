from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import FaceObservation, HeadPose

_V1_STATE_FEATURES = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "face_center_x_normalized",
    "face_center_y_normalized",
)
_CURRENT_STATE_FEATURES = (*_V1_STATE_FEATURES, "head_z")
_LEGACY_STATE_FEATURES = (
    "head_yaw",
    "head_pitch",
    "face_center_x_normalized",
    "face_center_y_normalized",
)
_MOTION_STEP_KEYS = frozenset(
    {
        "center",
        "left",
        "right",
        "up",
        "down",
        "shift-left",
        "shift-right",
        "shift-up",
        "shift-down",
        "near",
        "far",
    }
)


def _piecewise_basis(states: NDArray[np.float64]) -> NDArray[np.float64]:
    columns: list[NDArray[np.float64]] = [np.ones(len(states), dtype=np.float64)]
    for column in range(states.shape[1]):
        values = states[:, column]
        columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
    return np.column_stack(columns)


def _target_camera_direction(
    origin: NDArray[np.float64], monitor: MonitorGeometry
) -> NDArray[np.float64]:
    """Return the pre-bias camera ray from an eye origin to screen center.

    Camera points are transformed as ``offset + R @ (origin * scale)`` while
    directions are transformed as ``R @ bias @ direction``. Solving that
    equation here avoids silently treating a persisted gaze-bias rotation as
    identity when a new physical ray corrector is fitted.
    """
    camera_rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    eye_to_center_camera = (
        camera_rotation.T @ (-np.asarray(monitor.camera_offset_mm, dtype=np.float64))
        - np.asarray(origin, dtype=np.float64) * monitor.camera_origin_scale
    )
    return normalize_vector(monitor.gaze_bias_rotation.T @ eye_to_center_camera)


def _direction_angles_degrees(direction: NDArray[np.float64]) -> NDArray[np.float64]:
    pitch, yaw = gaze_vector_to_angles(direction)
    return np.degrees(np.asarray([pitch, yaw], dtype=np.float64))


def _observation_state(
    pose: HeadPose,
    face: FaceObservation,
    feature_names: Sequence[str],
) -> NDArray[np.float64]:
    corners = face.landmarks_normalized[[33, 133, 362, 263], :2]
    center = np.mean(corners, axis=0)
    values = {
        "head_yaw": pose.yaw,
        "head_pitch": pose.pitch,
        "head_roll": pose.roll,
        "head_x": pose.tx,
        "head_y": pose.ty,
        "head_z": pose.tz,
        "face_center_x_normalized": center[0] - 0.5,
        "face_center_y_normalized": center[1] - 0.5,
    }
    return np.asarray([values[name] for name in feature_names], dtype=np.float64)


def stabilization_is_safe(
    baseline: tuple[float, float, float],
    candidate: tuple[float, float, float],
    *,
    required_gain: float,
    regression_tolerance: float,
    p95_limit_px: float,
    stage_limit_px: float,
) -> bool:
    """Decide whether a fitted stabilization beats the uncorrected ray.

    Both arguments are the leading `(median, p95, worst-stage)` of
    `center_error_metrics`, the candidate measured on the pass it was *not*
    fitted on.

    `p95_limit_px`/`stage_limit_px` are release ceilings, applied as
    `max(limit, baseline)`: they stop a correction from dragging an already
    clean ray past the release bar, but they do not demand that one step
    clear a bar the uncorrected ray misses by more. Applied absolutely they
    refused the stage on every recorded session -- a measured 321 px
    worst-stage leak cut to 139 px was rejected for exceeding 140 px, which
    keeps the 321 px.

    That relaxation was landed, reverted, and landed again, and the reason
    is worth keeping: judged on the held-centre pose metrics it looks
    useless, because those are measured exactly where the screen-space
    correction is fitted. Judged on the benchmark runs where the user turns
    their head to follow off-centre targets, the two stages together beat
    the screen-space one alone, 67 px against 79 px median with no static
    cost (docs/RESEARCH_LOG.md,
    scripts/check_head_following_benchmark.py).
    """
    if not all(math.isfinite(value) for value in (*baseline, *candidate)):
        return False

    def score(metrics: tuple[float, float, float]) -> float:
        return metrics[0] + 0.35 * metrics[1] + 0.20 * metrics[2]

    return (
        score(candidate) <= score(baseline) * (1.0 - required_gain)
        and all(
            candidate[index] <= baseline[index] * (1.0 + regression_tolerance) + 2.0
            for index in range(3)
        )
        and candidate[1] <= max(p95_limit_px, baseline[1])
        and candidate[2] <= max(stage_limit_px, baseline[2])
    )


class PoseConsistentRayCorrector:
    """Correct systematic head-pose leakage in camera-space gaze angles.

    Every fitting frame observes the same known screen-center target. The
    desired camera-space direction is therefore fixed by the measured eye
    origin and monitor geometry; no screen-space gaze mapper participates.
    """

    def __init__(
        self,
        neutral_state: NDArray[np.float64],
        state_scale: NDArray[np.float64],
        state_lower: NDArray[np.float64],
        state_upper: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        gain: float = 1.0,
        state_feature_names: Sequence[str] | None = None,
    ) -> None:
        self.neutral_state = np.asarray(neutral_state, dtype=np.float64)
        self.state_scale = np.asarray(state_scale, dtype=np.float64)
        self.state_lower = np.asarray(state_lower, dtype=np.float64)
        self.state_upper = np.asarray(state_upper, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.gain = float(gain)
        inferred_features = (
            _LEGACY_STATE_FEATURES
            if state_feature_names is None and self.neutral_state.shape == (4,)
            else _V1_STATE_FEATURES
            if state_feature_names is None and self.neutral_state.shape == (5,)
            else _CURRENT_STATE_FEATURES
            if state_feature_names is None
            else state_feature_names
        )
        self.state_feature_names = tuple(str(name) for name in inferred_features)
        state_count = len(self.state_feature_names)
        if (
            not self.state_feature_names
            or any(name not in FEATURE_NAMES for name in self.state_feature_names)
            or len(set(self.state_feature_names)) != state_count
            or self.neutral_state.shape != (state_count,)
            or self.state_scale.shape != (state_count,)
            or self.state_lower.shape != (state_count,)
            or self.state_upper.shape != (state_count,)
            or self.coefficients.shape != (1 + 2 * state_count, 2)
            or not np.all(np.isfinite(self.coefficients))
            or not 0.0 < self.gain <= 1.0
        ):
            raise ValueError("invalid pose-consistent ray correction")

    @classmethod
    def fit_from_frames(
        cls,
        frames: Sequence[object],
        monitor: MonitorGeometry,
        gain: float = 1.0,
        *,
        use_preserved_raw: bool = True,
    ) -> Self:
        states: list[NDArray[np.float64]] = []
        residuals: list[NDArray[np.float64]] = []
        step_keys: list[str] = []
        center_states: list[NDArray[np.float64]] = []
        for frame in frames:
            if str(frame.step_key) not in _MOTION_STEP_KEYS:
                # Eye opening and mouth-expression frames diagnose different
                # failure modes and must not leak into pose compensation.
                continue
            sample = frame.sample
            features = np.asarray(sample.features, dtype=np.float64)
            preserved_origin = getattr(frame, "raw_gaze_origin", None)
            preserved_direction = getattr(frame, "raw_gaze_direction", None)
            origin = np.asarray(
                sample.gaze_origin if preserved_origin is None else preserved_origin,
                dtype=np.float64,
            )
            direction = np.asarray(
                preserved_direction
                if use_preserved_raw and preserved_direction is not None
                else sample.gaze_direction,
                dtype=np.float64,
            )
            if (
                features.shape != (len(FEATURE_NAMES),)
                or origin.shape != (3,)
                or direction.shape != (3,)
                or not np.all(np.isfinite(origin))
                or not np.all(np.isfinite(direction))
            ):
                continue
            state = features[[FEATURE_NAMES.index(name) for name in _CURRENT_STATE_FEATURES]]
            expected = _target_camera_direction(origin, monitor)
            residual = _direction_angles_degrees(expected) - _direction_angles_degrees(direction)
            # No valid center-target geometry needs a wrap this large; wrapping
            # prevents atan2 discontinuities from creating a fake 360° label.
            residual = (residual + 180.0) % 360.0 - 180.0
            if np.max(np.abs(residual)) > 35.0:
                continue
            states.append(state)
            residuals.append(residual)
            step_keys.append(str(frame.step_key))
            if str(frame.step_key) == "center":
                center_states.append(state)
        if len(states) < 25 or len(center_states) < 4:
            raise ValueError("ray stabilization requires reliable center-motion frames")
        state_matrix = np.asarray(states, dtype=np.float64)
        target_matrix = np.asarray(residuals, dtype=np.float64)
        neutral = np.median(np.asarray(center_states, dtype=np.float64), axis=0)
        # These are observability scales in the units produced by solvePnP;
        # they prevent a nearly unobserved axis from acquiring an enormous
        # coefficient, but never add a coordinate correction.
        minimum_scale = np.asarray([8.0, 6.0, 5.0, 0.035, 0.035, 25.0], dtype=np.float64)
        scale = np.maximum(
            np.percentile(np.abs(state_matrix - neutral), 95.0, axis=0), minimum_scale
        )
        standardized = (state_matrix - neutral) / scale
        design = _piecewise_basis(standardized)
        regularization = np.diag(
            np.asarray([0.01, *([0.08] * (design.shape[1] - 1))], dtype=np.float64)
        )
        coefficients = np.zeros((design.shape[1], 2), dtype=np.float64)
        # Give each physical motion direction equal total influence.  This is
        # essential now that trajectories are sampled continuously: a slower
        # near/far sweep must not drown out yaw, pitch, or lateral motion.
        counts = {key: step_keys.count(key) for key in set(step_keys)}
        base_weights = np.asarray(
            [1.0 / max(counts[key], 1) for key in step_keys], dtype=np.float64
        )
        base_weights *= len(base_weights) / float(np.sum(base_weights))
        weights = base_weights.copy()
        for _ in range(8):
            coefficients = np.linalg.solve(
                design.T @ (weights[:, None] * design) + regularization,
                design.T @ (weights[:, None] * target_matrix),
            )
            errors = np.linalg.norm(target_matrix - design @ coefficients, axis=1)
            median = float(np.median(errors))
            robust_scale = max(float(np.median(np.abs(errors - median))) * 1.4826, 0.20)
            robust_weights = np.minimum(1.0, (2.5 * robust_scale) / np.maximum(errors, 1e-9))
            weights = base_weights * robust_weights
        return cls(
            neutral,
            scale,
            np.percentile(standardized, 1.0, axis=0) - 0.15,
            np.percentile(standardized, 99.0, axis=0) + 0.15,
            coefficients,
            gain,
            _CURRENT_STATE_FEATURES,
        )

    def correction_degrees(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(state, dtype=np.float64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != len(self.state_feature_names):
            raise ValueError("ray-correction state does not match its measured pose schema")
        standardized = np.clip(
            (values - self.neutral_state) / self.state_scale,
            self.state_lower,
            self.state_upper,
        )
        correction = _piecewise_basis(standardized) @ self.coefficients * self.gain
        return correction[0] if single else correction

    def correct_direction(
        self, direction: NDArray[np.float64], state: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        angles = _direction_angles_degrees(direction) + self.correction_degrees(state)
        return gaze_angles_to_vector(math.radians(float(angles[0])), math.radians(float(angles[1])))

    def replace_correction(
        self,
        direction: NDArray[np.float64],
        state: NDArray[np.float64],
        previous: PoseConsistentRayCorrector,
    ) -> NDArray[np.float64]:
        """Replace an already-applied corrector without accumulating it."""
        angles = (
            _direction_angles_degrees(direction)
            - previous.correction_degrees(state)
            + self.correction_degrees(state)
        )
        return gaze_angles_to_vector(math.radians(float(angles[0])), math.radians(float(angles[1])))

    def correct_prediction(
        self, gaze: GazePrediction, pose: HeadPose, face: FaceObservation
    ) -> GazePrediction:
        state = _observation_state(pose, face, self.state_feature_names)
        corrected = self.correct_direction(gaze.ray.direction, state)
        left_eye_ray = (
            None
            if gaze.left_eye_ray is None
            else GazeRay(
                np.asarray(gaze.left_eye_ray.origin, dtype=np.float64).copy(),
                self.correct_direction(gaze.left_eye_ray.direction, state),
            )
        )
        right_eye_ray = (
            None
            if gaze.right_eye_ray is None
            else GazeRay(
                np.asarray(gaze.right_eye_ray.origin, dtype=np.float64).copy(),
                self.correct_direction(gaze.right_eye_ray.direction, state),
            )
        )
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
            left_eye_ray=left_eye_ray,
            right_eye_ray=right_eye_ray,
        )

    def correct_feature_direction(
        self, features: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self.correct_direction(
            direction,
            np.asarray(features, dtype=np.float64)[
                [FEATURE_NAMES.index(name) for name in self.state_feature_names]
            ],
        )

    def correct_feature_ray(self, features: NDArray[np.float64], ray: GazeRay) -> GazeRay:
        return GazeRay(
            np.asarray(ray.origin, dtype=np.float64).copy(),
            self.correct_feature_direction(features, ray.direction),
        )

    @staticmethod
    def center_error_metrics(
        frames: Sequence[object],
        monitor: MonitorGeometry,
        corrector: PoseConsistentRayCorrector | None = None,
        *,
        use_preserved_raw: bool = True,
    ) -> tuple[float, float, float, dict[str, float]]:
        errors: list[float] = []
        grouped: dict[str, list[NDArray[np.float64]]] = {}
        center_px = np.asarray([monitor.pixel_width / 2.0, monitor.pixel_height / 2.0])
        for frame in frames:
            if str(frame.step_key) not in _MOTION_STEP_KEYS:
                continue
            sample = frame.sample
            preserved_origin = getattr(frame, "raw_gaze_origin", None)
            preserved_direction = getattr(frame, "raw_gaze_direction", None)
            origin = np.asarray(
                sample.gaze_origin if preserved_origin is None else preserved_origin,
                dtype=np.float64,
            )
            direction = np.asarray(sample.gaze_direction, dtype=np.float64)
            if corrector is not None:
                if use_preserved_raw and preserved_direction is not None:
                    direction = np.asarray(preserved_direction, dtype=np.float64)
                direction = corrector.correct_feature_direction(sample.features, direction)
            hit = intersect_gaze_ray_with_monitor(GazeRay(origin, direction), monitor)
            point = np.asarray([hit.raw_x, hit.raw_y], dtype=np.float64)
            if not np.all(np.isfinite(point)):
                continue
            errors.append(float(np.linalg.norm(point - center_px)))
            grouped.setdefault(str(frame.step_key), []).append(point)
        if not errors:
            raise ValueError("no valid ray intersections for pose-consistency check")
        stage_errors = {
            key: float(np.linalg.norm(np.median(np.asarray(points), axis=0) - center_px))
            for key, points in grouped.items()
            if len(points) >= 2
        }
        return (
            float(np.median(errors)),
            float(np.percentile(errors, 95.0)),
            max(stage_errors.values()),
            stage_errors,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "pose-consistent-ray",
            "neutral_state": self.neutral_state.tolist(),
            "state_scale": self.state_scale.tolist(),
            "state_lower": self.state_lower.tolist(),
            "state_upper": self.state_upper.tolist(),
            "coefficients": self.coefficients.tolist(),
            "gain": self.gain,
            "state_feature_names": list(self.state_feature_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "pose-consistent-ray":
            raise ValueError("unsupported ray-correction type")
        neutral = np.asarray(data["neutral_state"], dtype=np.float64)
        feature_names_value = data.get("state_feature_names")
        feature_names = (
            _LEGACY_STATE_FEATURES
            if feature_names_value is None and neutral.shape == (4,)
            else _V1_STATE_FEATURES
            if feature_names_value is None and neutral.shape == (5,)
            else tuple(str(value) for value in feature_names_value or _CURRENT_STATE_FEATURES)
        )
        return cls(
            neutral,
            np.asarray(data["state_scale"], dtype=np.float64),
            np.asarray(data["state_lower"], dtype=np.float64),
            np.asarray(data["state_upper"], dtype=np.float64),
            np.asarray(data["coefficients"], dtype=np.float64),
            float(data.get("gain", 1.0)),
            feature_names,
        )
