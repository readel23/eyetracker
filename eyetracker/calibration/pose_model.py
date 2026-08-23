from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel

_HEAD_YAW = FEATURE_NAMES.index("head_yaw")
_HEAD_PITCH = FEATURE_NAMES.index("head_pitch")
_FACE_X = FEATURE_NAMES.index("face_center_x_normalized")
_FACE_Y = FEATURE_NAMES.index("face_center_y_normalized")
_HEAD_Z = FEATURE_NAMES.index("head_z")
_HEAD_ROLL = FEATURE_NAMES.index("head_roll")


# Ridge strength for the piecewise-linear pose basis, in standardized state
# units. Ten coefficients per output axis are fitted from about ten legs'
# worth of genuinely independent information, so this is the main control
# over how much of the in-sample fit survives to an independent pass.
# Swept against the held-out per-leg error in
# scripts/check_pose_generalization.py.
_REGULARIZATION_STRENGTH_ORDER_1 = 0.08
_REGULARIZATION_STRENGTH_ORDER_2 = 0.03
# Positions of yaw, pitch and roll inside the six-state vector.
_ROTATION_STATES = (0, 1, 5)


def _rotation_pairs(state_count: int) -> tuple[tuple[int, int], ...]:
    """Which state products the rotation-interaction basis adds.

    The tilt legs deliberately refuse a tilt taken while the head also
    turns, so the roll coefficient is fitted from *isolated* roll -- but
    during natural head-following roll and yaw arrive together, and a purely
    additive basis cannot express that. Measured on the two sessions that
    have a roll leg, adding just these three products took the head-following
    benchmark from 84 to 60 px and from 76 to 68 px with the still-head
    number unchanged, while adding *every* pairwise product (the existing
    order-2 basis) was worse than either (docs/RESEARCH_LOG.md).
    """
    if state_count < 6:
        return ()
    return tuple(
        (first, second)
        for index, first in enumerate(_ROTATION_STATES)
        for second in _ROTATION_STATES[index + 1 :]
    )


class HeadPoseCompensatedCalibrationModel(CalibrationModel):
    """Bounded additive correction learned from held-target head motion.

    Spatial calibration remains entirely gaze-driven. Head pose is introduced
    only here, where the same center target is observed at known left/right/up/
    down poses, so its coefficient is identifiable instead of a target shortcut.
    """

    def __init__(
        self,
        base_model: CalibrationModel,
        neutral_pose: NDArray[np.float64],
        pose_scale: NDArray[np.float64],
        pose_lower: NDArray[np.float64],
        pose_upper: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        pose_deadzone: NDArray[np.float64] | None = None,
    ) -> None:
        self.base_model = base_model
        self.neutral_pose = np.asarray(neutral_pose, dtype=np.float64)
        self.pose_scale = np.asarray(pose_scale, dtype=np.float64)
        self.pose_lower = np.asarray(pose_lower, dtype=np.float64)
        self.pose_upper = np.asarray(pose_upper, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.pose_deadzone = (
            np.zeros_like(self.neutral_pose)
            if pose_deadzone is None
            else np.asarray(pose_deadzone, dtype=np.float64)
        )
        self.comparison_results = list(getattr(base_model, "comparison_results", []))
        if (
            self.neutral_pose.shape not in {(2,), (4,), (5,), (6,)}
            or self.pose_scale.shape != self.neutral_pose.shape
            or self.pose_lower.shape != self.neutral_pose.shape
            or self.pose_upper.shape != self.neutral_pose.shape
            or self.pose_deadzone.shape != self.neutral_pose.shape
            or np.any(self.pose_deadzone < 0.0)
            or self.coefficients.shape
            not in {(3, 2), (5, 2), (8, 2), (9, 2), (11, 2), (13, 2), (16, 2), (19, 2), (26, 2)}
        ):
            raise ValueError("invalid head-pose compensation parameters")

    @property
    def is_fitted(self) -> bool:
        return self.base_model.is_fitted

    def scaled(self, gain: float) -> HeadPoseCompensatedCalibrationModel:
        """Return a predeclared shrinkage variant of the same correction."""
        if not 0.0 < gain <= 1.0:
            raise ValueError("pose correction gain must be in (0, 1]")
        return HeadPoseCompensatedCalibrationModel(
            self.base_model,
            self.neutral_pose.copy(),
            self.pose_scale.copy(),
            self.pose_lower.copy(),
            self.pose_upper.copy(),
            self.coefficients * float(gain),
            self.pose_deadzone.copy(),
        )

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        raise RuntimeError(
            "fit the spatial model first, then create pose compensation from held-target frames"
        )

    @classmethod
    def fit_from_frames(
        cls,
        base_model: CalibrationModel,
        frames: Sequence[object],
        target: NDArray[np.float64],
        basis_order: int = 2,
    ) -> Self:
        if basis_order not in {1, 2, 3}:
            raise ValueError("motion compensation basis order must be 1, 2 or 3")
        expected = np.asarray(target, dtype=np.float64)
        if expected.shape != (2,):
            raise ValueError("pose target must be a 2D point")
        grouped: dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = {}
        for frame in frames:
            step_key = str(frame.step_key)
            sample = frame.sample
            features = np.asarray(sample.features, dtype=np.float64)
            prediction = np.asarray(base_model.predict(features), dtype=np.float64)
            if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
                continue
            pose = np.asarray(
                [
                    features[_HEAD_YAW],
                    features[_HEAD_PITCH],
                    features[_FACE_X],
                    features[_FACE_Y],
                    features[_HEAD_Z],
                    features[_HEAD_ROLL],
                ],
                dtype=np.float64,
            )
            grouped.setdefault(step_key, []).append((pose, expected - prediction))
        rotation_keys = ("center", "left", "right", "up", "down")
        translation_keys = (
            "shift-left",
            "shift-right",
            "shift-up",
            "shift-down",
        )
        depth_keys = (
            "near",
            "far",
        )
        roll_keys = (
            "tilt-left",
            "tilt-right",
        )
        required = set(rotation_keys)
        if not required.issubset(grouped) or any(len(grouped[key]) < 2 for key in required):
            raise ValueError("pose compensation requires all five head directions")

        use_translation = set(translation_keys).issubset(grouped) and all(
            len(grouped[key]) >= 2 for key in translation_keys
        )
        use_depth = (
            use_translation
            and set(depth_keys).issubset(grouped)
            and all(len(grouped[key]) >= 2 for key in depth_keys)
        )
        # Roll rides last in the state vector so every previously written
        # profile keeps deserializing from its own prefix. It is only enabled
        # once depth is, which the protocol guarantees (the tilt legs sit
        # between the rotation and translation blocks), and which keeps the
        # active state a contiguous prefix rather than a sparse selection.
        use_roll = (
            use_depth
            and set(roll_keys).issubset(grouped)
            and all(len(grouped[key]) >= 2 for key in roll_keys)
        )
        active_keys = (
            (*rotation_keys, *roll_keys, *translation_keys, *depth_keys)
            if use_roll
            else (*rotation_keys, *translation_keys, *depth_keys)
            if use_depth
            else (*rotation_keys, *translation_keys)
            if use_translation
            else rotation_keys
        )

        center_poses = np.asarray([pose for pose, _ in grouped["center"]], dtype=np.float64)
        neutral = np.median(center_poses, axis=0)
        rows: list[NDArray[np.float64]] = []
        for key in active_keys:
            poses = np.asarray([pose for pose, _ in grouped[key]], dtype=np.float64)
            rows.append(np.median(poses, axis=0))
        pose_rows = np.asarray(rows, dtype=np.float64)
        deltas = pose_rows - neutral
        if use_roll:
            pass
        elif use_depth:
            pose_rows = pose_rows[:, :5]
            neutral = neutral[:5]
            deltas = pose_rows - neutral
        elif use_translation:
            pose_rows = pose_rows[:, :4]
            neutral = neutral[:4]
            deltas = pose_rows - neutral
        else:
            pose_rows = pose_rows[:, :2]
            neutral = neutral[:2]
            deltas = pose_rows - neutral
        # Image-normalized eye/face position is more stable than monocular
        # solvePnP millimeters and does not change when camera XYZ/scale is
        # refined after this pass. It also follows lateral/vertical head
        # translation in the axes the user actually sees on screen.
        minimum_scale = np.asarray(
            [8.0, 6.0, 0.035, 0.035, 25.0, 6.0], dtype=np.float64
        )[: neutral.size]
        scale = np.maximum(np.max(np.abs(deltas), axis=0), minimum_scale)
        deadzone = (
            np.asarray([2.5, 2.0, 0.010, 0.010, 6.0, 2.0], dtype=np.float64)[: neutral.size]
            / scale
        )
        # Preserve the independently validated neutral mapping exactly.  The
        # former intercept learned the center residual a second time, shifted
        # every static target, and caused otherwise useful pose correction to
        # fail the spatial regression gate.  Only residual *change* relative
        # to the center pose is identifiable from this held-target sequence.
        # Fit every accepted frame instead of only nine stage medians. Live
        # turns cover a substantial range while the frame is being collected;
        # a median-only solve matched one instant but left a 112 px error on
        # alternating held-out frames in the 2026-08-12 run. Stage-balanced
        # robust IRLS learns the continuous path without letting a longer step
        # dominate the fit.
        all_poses: list[NDArray[np.float64]] = []
        all_residuals: list[NDArray[np.float64]] = []
        stage_weights: list[float] = []
        center_residual = np.median(
            np.asarray([error for _, error in grouped["center"]], dtype=np.float64),
            axis=0,
        )
        for key in active_keys:
            count = len(grouped[key])
            for pose, error in grouped[key]:
                all_poses.append(pose[: neutral.size])
                all_residuals.append(error - center_residual)
                stage_weights.append(1.0 / count)
        sample_states = (np.asarray(all_poses) - neutral) / scale
        sample_states = np.sign(sample_states) * np.maximum(
            np.abs(sample_states) - deadzone,
            0.0,
        )
        relative_residuals = np.asarray(all_residuals, dtype=np.float64)
        basis_columns = []
        for column in range(sample_states.shape[1]):
            values = sample_states[:, column]
            basis_columns.extend((np.minimum(values, 0.0), np.maximum(values, 0.0)))
        if basis_order == 2:
            basis_columns.extend(
                sample_states[:, first] * sample_states[:, second]
                for first, second in combinations(range(sample_states.shape[1]), 2)
            )
            basis_columns.extend(
                sample_states[:, column] ** 2 for column in range(sample_states.shape[1])
            )
        elif basis_order == 3:
            pairs = _rotation_pairs(sample_states.shape[1])
            if not pairs:
                raise ValueError("rotation interactions need a measured roll axis")
            basis_columns.extend(
                sample_states[:, first] * sample_states[:, second] for first, second in pairs
            )
        pose_basis = np.column_stack(basis_columns)
        regularization_strength = (
            _REGULARIZATION_STRENGTH_ORDER_2
            if basis_order == 2
            else _REGULARIZATION_STRENGTH_ORDER_1
        )
        regularization = np.eye(pose_basis.shape[1], dtype=np.float64) * regularization_strength
        weights = np.asarray(stage_weights, dtype=np.float64)
        # Leaning this toward the small-angle band, where ordinary use sits,
        # was measured and rejected: it leaves the benchmark unchanged and
        # wrecks the held-out worst leg (114 -> 250 px at the strongest
        # setting). See scripts/check_pose_weighting.py.
        weights *= len(weights) / np.sum(weights)
        slopes = np.zeros((pose_basis.shape[1], 2), dtype=np.float64)
        for _ in range(8):
            residual_norm = np.linalg.norm(relative_residuals - pose_basis @ slopes, axis=1)
            median_residual = float(np.median(residual_norm))
            robust_scale = max(
                float(np.median(np.abs(residual_norm - median_residual))) * 1.4826,
                5.0,
            )
            robust = np.minimum(
                1.0,
                (2.5 * robust_scale) / np.maximum(residual_norm, 1e-9),
            )
            effective = weights * robust
            slopes = np.linalg.solve(
                pose_basis.T @ (effective[:, None] * pose_basis) + regularization,
                pose_basis.T @ (effective[:, None] * relative_residuals),
            )
        coefficients = np.vstack([np.zeros((1, 2), dtype=np.float64), slopes])
        return cls(
            base_model,
            neutral,
            scale,
            np.percentile(sample_states, 2.0, axis=0) - 0.20,
            np.percentile(sample_states, 98.0, axis=0) + 0.20,
            coefficients,
            deadzone,
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("head-pose compensation requires the current full feature vector")
        base = np.asarray(self.base_model.predict(values), dtype=np.float64)
        state_indices = [_HEAD_YAW, _HEAD_PITCH]
        if self.neutral_pose.size >= 4:
            state_indices.extend((_FACE_X, _FACE_Y))
        if self.neutral_pose.size >= 5:
            state_indices.append(_HEAD_Z)
        if self.neutral_pose.size == 6:
            state_indices.append(_HEAD_ROLL)
        poses = values[:, state_indices]
        standardized = np.clip(
            np.sign((poses - self.neutral_pose) / self.pose_scale)
            * np.maximum(
                np.abs((poses - self.neutral_pose) / self.pose_scale) - self.pose_deadzone,
                0.0,
            ),
            self.pose_lower,
            self.pose_upper,
        )
        if self.coefficients.shape in {
            (5, 2),
            (8, 2),
            (9, 2),
            (11, 2),
            (13, 2),
            (16, 2),
            (19, 2),
            (26, 2),
        }:
            columns = [np.ones(len(standardized))]
            for column in range(standardized.shape[1]):
                state = standardized[:, column]
                columns.extend((np.minimum(state, 0.0), np.maximum(state, 0.0)))
            if self.coefficients.shape in {(8, 2), (19, 2), (26, 2)}:
                columns.extend(
                    standardized[:, first] * standardized[:, second]
                    for first, second in combinations(range(standardized.shape[1]), 2)
                )
                columns.extend(
                    standardized[:, column] ** 2 for column in range(standardized.shape[1])
                )
            elif self.coefficients.shape == (16, 2):
                columns.extend(
                    standardized[:, first] * standardized[:, second]
                    for first, second in _rotation_pairs(standardized.shape[1])
                )
            design = np.column_stack(columns)
        else:
            # Backward-compatible path for profiles written before the
            # asymmetric neutral-preserving pose model.
            design = np.column_stack([np.ones(len(standardized)), standardized])
        prediction = base + design @ self.coefficients
        return prediction[0] if single else prediction

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        values = np.asarray(features, dtype=np.float64)
        correction = np.asarray(self.predict(values), dtype=np.float64) - np.asarray(
            self.base_model.predict(values), dtype=np.float64
        )
        self.base_model.adapt(values, np.asarray(target, dtype=np.float64) - correction, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted pose-compensated model")
        return {
            "type": "head-pose-compensated",
            "base_model": self.base_model.to_dict(),
            "neutral_pose": self.neutral_pose.tolist(),
            "pose_scale": self.pose_scale.tolist(),
            "pose_lower": self.pose_lower.tolist(),
            "pose_upper": self.pose_upper.tolist(),
            "coefficients": self.coefficients.tolist(),
            "pose_deadzone": self.pose_deadzone.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "head-pose-compensated":
            raise ValueError("unsupported head-pose compensated model type")
        from eyetracker.calibration.model import calibration_model_from_dict

        base_payload = data.get("base_model")
        if not isinstance(base_payload, dict):
            raise TypeError("head-pose compensated model is missing its base model")
        return cls(
            calibration_model_from_dict(base_payload),
            np.asarray(data["neutral_pose"], dtype=np.float64),
            np.asarray(data["pose_scale"], dtype=np.float64),
            np.asarray(data["pose_lower"], dtype=np.float64),
            np.asarray(data["pose_upper"], dtype=np.float64),
            np.asarray(data["coefficients"], dtype=np.float64),
            np.asarray(
                data.get("pose_deadzone", np.zeros_like(data["neutral_pose"])),
                dtype=np.float64,
            ),
        )
