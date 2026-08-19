from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import (
    APPEARANCE_EMBEDDING_SIZE,
    APPEARANCE_FEATURE_NAMES,
    FEATURE_NAMES,
)
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.online_correction import OnlineResidualLayer

_YAW = FEATURE_NAMES.index("gaze_yaw")
_PITCH = FEATURE_NAMES.index("gaze_pitch")
_LEFT_IRIS_X = FEATURE_NAMES.index("left_iris_x")
_RIGHT_IRIS_X = FEATURE_NAMES.index("right_iris_x")
_LEFT_IRIS_Y = FEATURE_NAMES.index("left_iris_y")
_RIGHT_IRIS_Y = FEATURE_NAMES.index("right_iris_y")
_APPEARANCE_START = FEATURE_NAMES.index(APPEARANCE_FEATURE_NAMES[0])
_APPEARANCE_STOP = _APPEARANCE_START + APPEARANCE_EMBEDDING_SIZE


def _weighted_column_medians(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Vectorized weighted median for every feature column."""
    if values.ndim != 2 or weights.shape != (values.shape[0],):
        raise ValueError("weighted column median inputs are incompatible")
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights, axis=0)
    cutoff = float(np.sum(weights)) * 0.5
    indices = np.argmax(cumulative >= cutoff, axis=0)
    return sorted_values[indices, np.arange(values.shape[1])]


def _stable_cues(features: NDArray[np.float64], mode: str) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("robust gaze mapper requires the current full feature vector")
    yaw_tangent = np.tan(np.radians(np.clip(values[:, _YAW], -65.0, 65.0)))
    pitch_tangent = np.tan(np.radians(np.clip(values[:, _PITCH], -65.0, 65.0)))
    iris_x = (values[:, _LEFT_IRIS_X] + values[:, _RIGHT_IRIS_X]) * 0.5 - 0.5
    # Vertical iris position is measured in the eye's roll-corrected basis and
    # divided by eye width. Unlike lid-relative position, opening the eyelids
    # wider therefore does not rescale the gaze cue.
    iris_y = (values[:, _LEFT_IRIS_Y] + values[:, _RIGHT_IRIS_Y]) * 0.5
    columns: list[NDArray[np.float64]]
    if mode == "fused":
        columns = [yaw_tangent, pitch_tangent, iris_x, iris_y]
    elif mode == "iris":
        columns = [iris_x, iris_y]
    elif mode == "neural":
        columns = [yaw_tangent, pitch_tangent]
    else:
        raise ValueError(f"unsupported robust gaze cue mode: {mode}")
    cues = np.column_stack(columns)
    return cues[0] if single else cues


def _aggregate_targets(
    cues: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    # Consecutive camera frames at one dot are repeated measurements, not
    # independent targets. Collapse each dot to a robust weighted centroid so
    # 20 noisy frames cannot create 20 fake degrees of freedom.
    rounded = np.round(targets, decimals=4)
    unique_targets, inverse = np.unique(rounded, axis=0, return_inverse=True)
    aggregate_cues: list[NDArray[np.float64]] = []
    aggregate_targets: list[NDArray[np.float64]] = []
    aggregate_weights: list[float] = []
    for target_index, target in enumerate(unique_targets):
        mask = inverse == target_index
        group_cues = cues[mask]
        group_weights = weights[mask]
        finite = np.all(np.isfinite(group_cues), axis=1) & np.isfinite(group_weights)
        group_cues = group_cues[finite]
        group_weights = np.clip(group_weights[finite], 1e-3, None)
        if len(group_cues) < 2:
            continue
        center = _weighted_column_medians(group_cues, group_weights)
        absolute = np.abs(group_cues - center)
        mad = np.median(absolute, axis=0) * 1.4826
        floor = np.asarray([0.002] * group_cues.shape[1], dtype=np.float64)
        robust_scale = np.maximum(mad, floor)
        scores = np.median(absolute / robust_scale, axis=1)
        inliers = scores <= 4.5
        if int(np.count_nonzero(inliers)) >= 2:
            group_cues = group_cues[inliers]
            group_weights = group_weights[inliers]
            center = _weighted_column_medians(group_cues, group_weights)
        aggregate_cues.append(center)
        aggregate_targets.append(target.astype(np.float64))
        # Equalize dots while still giving a modest advantage to a clean,
        # well-sampled fixation.
        aggregate_weights.append(float(np.sqrt(len(group_cues)) * np.median(group_weights)))
    if len(aggregate_cues) < 5:
        raise ValueError("robust gaze calibration requires at least five distinct targets")
    result_weights = np.asarray(aggregate_weights, dtype=np.float64)
    result_weights /= max(float(np.mean(result_weights)), 1e-9)
    return (
        np.asarray(aggregate_cues, dtype=np.float64),
        np.asarray(aggregate_targets, dtype=np.float64),
        result_weights,
    )


class RobustGazeCalibrationModel(CalibrationModel):
    """Target-balanced low-dimensional personal gaze-to-screen mapper.

    Head pose, face position, estimated distance and raw ray projection are
    deliberately excluded. The neural output is already a camera-space gaze
    direction; fitting those correlated quantities again from nine targets
    creates the catastrophic head-motion extrapolation seen in live profiles.
    """

    def __init__(self, cue_mode: str = "neural", local_correction: bool = False) -> None:
        if cue_mode not in {"neural", "fused", "iris", "appearance"}:
            raise ValueError("cue mode must be neural, fused, iris or appearance")
        self.cue_mode = cue_mode
        self.local_correction = bool(local_correction)
        self.cue_center: NDArray[np.float64] | None = None
        self.cue_scale: NDArray[np.float64] | None = None
        self.cue_lower: NDArray[np.float64] | None = None
        self.cue_upper: NDArray[np.float64] | None = None
        self.coefficients: NDArray[np.float64] | None = None
        self.output_lower: NDArray[np.float64] | None = None
        self.output_upper: NDArray[np.float64] | None = None
        self.anchor_points: NDArray[np.float64] | None = None
        self.anchor_coefficients: NDArray[np.float64] | None = None
        self.anchor_gamma = 1.0
        self.appearance_center: NDArray[np.float64] | None = None
        self.appearance_components: NDArray[np.float64] | None = None
        self.online_residual = OnlineResidualLayer()

    @property
    def is_fitted(self) -> bool:
        return self.coefficients is not None

    @staticmethod
    def _squared_distances(
        left: NDArray[np.float64], right: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.maximum(
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2.0 * left @ right.T,
            0.0,
        )

    @staticmethod
    def _normalized_appearance(features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("appearance mapper requires the current full feature vector")
        embedding = values[:, _APPEARANCE_START:_APPEARANCE_STOP]
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding / np.maximum(norms, 1e-9)

    def _appearance_cues_for_prediction(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.appearance_center is None or self.appearance_components is None:
            raise RuntimeError("appearance gaze mapper is not fitted")
        values = np.asarray(features, dtype=np.float64)
        yaw_pitch = _stable_cues(values, "neural")
        if yaw_pitch.ndim == 1:
            yaw_pitch = yaw_pitch[None, :]
        appearance = self._normalized_appearance(values[None, :] if values.ndim == 1 else values)
        projected = (appearance - self.appearance_center) @ self.appearance_components.T
        return np.column_stack([yaw_pitch, projected])

    def _cues_for_prediction(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.cue_mode == "appearance":
            return self._appearance_cues_for_prediction(features)
        return _stable_cues(features, self.cue_mode)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        values = np.asarray(features, dtype=np.float64)
        expected = np.asarray(targets, dtype=np.float64)
        if values.ndim != 2 or expected.shape != (values.shape[0], 2):
            raise ValueError("robust gaze features and targets have incompatible shapes")
        weights = (
            np.ones(values.shape[0], dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (values.shape[0],) or np.any(weights <= 0):
            raise ValueError("robust gaze weights must be positive and match samples")
        if self.cue_mode == "appearance":
            base_cues = _stable_cues(values, "neural")
            appearance = self._normalized_appearance(values)
            raw_cues = np.column_stack([base_cues, appearance])
            grouped_raw, group_targets, group_weights = _aggregate_targets(
                raw_cues, expected, weights
            )
            grouped_appearance = grouped_raw[:, 2:]
            self.appearance_center = np.median(grouped_appearance, axis=0)
            centered_appearance = grouped_appearance - self.appearance_center
            # There are at most a few target centroids but 512 embedding
            # dimensions. Eigendecomposing the small target Gram matrix is
            # exactly equivalent to a thin SVD and avoids repeatedly solving
            # a 9x512 SVD in every cross-validation fold.
            gram = centered_appearance @ centered_appearance.T
            eigenvalues, left_vectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = np.maximum(eigenvalues[order], 0.0)
            left_vectors = left_vectors[:, order]
            singular_values = np.sqrt(eigenvalues)
            useful = (
                int(np.count_nonzero(singular_values > max(float(singular_values[0]) * 0.05, 1e-8)))
                if singular_values.size
                else 0
            )
            component_count = min(2, useful)
            if component_count:
                self.appearance_components = (
                    left_vectors[:, :component_count].T @ centered_appearance
                ) / singular_values[:component_count, None]
            else:
                self.appearance_components = np.empty(
                    (0, APPEARANCE_EMBEDDING_SIZE), dtype=np.float64
                )
            group_cues = np.column_stack(
                [
                    grouped_raw[:, :2],
                    centered_appearance @ self.appearance_components.T,
                ]
            )
        else:
            cues = _stable_cues(values, self.cue_mode)
            group_cues, group_targets, group_weights = _aggregate_targets(cues, expected, weights)
            self.appearance_center = None
            self.appearance_components = None

        self.cue_center = np.median(group_cues, axis=0)
        scale = np.std(group_cues, axis=0)
        if self.cue_mode == "fused":
            floors = np.asarray([0.015, 0.015, 0.01, 0.01], dtype=np.float64)
        elif self.cue_mode == "iris":
            floors = np.asarray([0.01, 0.01], dtype=np.float64)
        elif self.cue_mode == "appearance":
            floors = np.asarray(
                [0.015, 0.015, *([0.005] * (group_cues.shape[1] - 2))],
                dtype=np.float64,
            )
        else:
            floors = np.asarray([0.015, 0.015], dtype=np.float64)
        self.cue_scale = np.maximum(scale, floors)
        standardized = (group_cues - self.cue_center) / self.cue_scale
        self.cue_lower = np.min(standardized, axis=0) - 0.35
        self.cue_upper = np.max(standardized, axis=0) + 0.35
        design = np.column_stack([np.ones(len(standardized)), standardized])
        root_weights = np.sqrt(group_weights)[:, None]
        weighted_design = design * root_weights
        weighted_targets = group_targets * root_weights
        # Only two (or four) target-balanced cues are fitted here. Mild Ridge
        # is enough to stabilize them without shrinking screen coverage by
        # hundreds of pixels as high-dimensional frame-level Ridge did.
        alpha = {
            "neural": 0.10,
            "iris": 0.20,
            "fused": 0.75,
            # Only two target-level principal components are allowed, so a
            # moderate penalty is sufficient without shrinking screen reach.
            "appearance": 0.50,
        }[self.cue_mode]
        regularization = np.eye(design.shape[1], dtype=np.float64) * alpha
        regularization[0, 0] = 0.0
        system = weighted_design.T @ weighted_design + regularization
        rhs = weighted_design.T @ weighted_targets
        try:
            self.coefficients = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            self.coefficients = np.linalg.lstsq(system, rhs, rcond=None)[0]

        target_min = np.min(group_targets, axis=0)
        target_max = np.max(group_targets, axis=0)
        target_span = np.maximum(target_max - target_min, 1.0)
        self.output_lower = target_min - target_span * 0.20
        self.output_upper = target_max + target_span * 0.20

        self.anchor_points = None
        self.anchor_coefficients = None
        if self.local_correction:
            base = design @ self.coefficients
            target_center = (target_min + target_max) * 0.5
            target_scale = np.maximum(target_span * 0.5, 1.0)
            anchors = (base - target_center) / target_scale
            distances = self._squared_distances(anchors, anchors)
            positive = distances[distances > 1e-8]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            self.anchor_gamma = 1.0 / max(median_distance, 0.05)
            kernel = np.exp(-self.anchor_gamma * distances)
            residuals = group_targets - base
            # The residual layer is intentionally conservative. It models the
            # smooth personal kappa/bias surface without memorizing every frame.
            self.anchor_points = anchors
            self.anchor_coefficients = np.linalg.solve(
                kernel + np.eye(len(kernel), dtype=np.float64) * 0.75,
                residuals,
            )

    def _predict_matrix(
        self, features: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if (
            self.cue_center is None
            or self.cue_scale is None
            or self.cue_lower is None
            or self.cue_upper is None
            or self.coefficients is None
            or self.output_lower is None
            or self.output_upper is None
        ):
            raise RuntimeError("robust gaze calibration model is not fitted")
        cues = self._cues_for_prediction(features)
        if cues.ndim == 1:
            cues = cues[None, :]
        standardized = (cues - self.cue_center) / self.cue_scale
        bounded = np.clip(standardized, self.cue_lower, self.cue_upper)
        design = np.column_stack([np.ones(len(bounded)), bounded])
        prediction = design @ self.coefficients
        if self.anchor_points is not None and self.anchor_coefficients is not None:
            target_center = (self.output_lower + self.output_upper) * 0.5
            # Undo the 20% safety margin to recover the calibration target span.
            target_scale = np.maximum(
                (self.output_upper - self.output_lower) / 2.8,
                1.0,
            )
            locations = (prediction - target_center) / target_scale
            kernel = np.exp(
                -self.anchor_gamma * self._squared_distances(locations, self.anchor_points)
            )
            prediction += kernel @ self.anchor_coefficients
        prediction += self.online_residual.correction(bounded)
        return np.clip(prediction, self.output_lower, self.output_upper), bounded

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        prediction, _ = self._predict_matrix(values)
        return prediction[0] if single else prediction

    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        if not 0.0 < weight <= 1.0:
            raise ValueError("adaptation weight must be in (0, 1]")
        expected = np.asarray(target, dtype=np.float64)
        if expected.shape != (2,) or not np.all(np.isfinite(expected)):
            raise ValueError("adaptation target must be a finite screen point")
        prediction, bounded = self._predict_matrix(np.asarray(features, dtype=np.float64))
        residual = np.clip(expected - prediction[0], -200.0, 200.0)
        self.online_residual.add(bounded[0], residual, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted robust gaze mapper")

        def values(array: NDArray[np.float64] | None) -> list[object] | None:
            return None if array is None else array.tolist()

        return {
            "type": "robust-gaze-mapper",
            "cue_mode": self.cue_mode,
            "local_correction": self.local_correction,
            "cue_center": values(self.cue_center),
            "cue_scale": values(self.cue_scale),
            "cue_lower": values(self.cue_lower),
            "cue_upper": values(self.cue_upper),
            "coefficients": values(self.coefficients),
            "output_lower": values(self.output_lower),
            "output_upper": values(self.output_upper),
            "anchor_points": values(self.anchor_points),
            "anchor_coefficients": values(self.anchor_coefficients),
            "anchor_gamma": self.anchor_gamma,
            "appearance_center": values(self.appearance_center),
            "appearance_components": values(self.appearance_components),
            "online_residual": self.online_residual.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "robust-gaze-mapper":
            raise ValueError("unsupported robust gaze mapper type")
        model = cls(
            cue_mode=str(data["cue_mode"]),
            local_correction=bool(data["local_correction"]),
        )
        required = (
            "cue_center",
            "cue_scale",
            "cue_lower",
            "cue_upper",
            "coefficients",
            "output_lower",
            "output_upper",
        )
        for name in required:
            setattr(model, name, np.asarray(data[name], dtype=np.float64))
        if data.get("anchor_points") is not None:
            model.anchor_points = np.asarray(data["anchor_points"], dtype=np.float64)
        if data.get("anchor_coefficients") is not None:
            model.anchor_coefficients = np.asarray(data["anchor_coefficients"], dtype=np.float64)
        if data.get("appearance_center") is not None:
            model.appearance_center = np.asarray(data["appearance_center"], dtype=np.float64)
        if data.get("appearance_components") is not None:
            model.appearance_components = np.asarray(
                data["appearance_components"], dtype=np.float64
            )
            if model.appearance_components.size == 0:
                model.appearance_components = model.appearance_components.reshape(
                    0, APPEARANCE_EMBEDDING_SIZE
                )
        model.anchor_gamma = float(data.get("anchor_gamma", 1.0))
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        if model.coefficients is None or model.coefficients.ndim != 2:
            raise ValueError("invalid robust gaze mapper coefficients")
        if model.cue_mode == "appearance" and (
            model.appearance_center is None or model.appearance_components is None
        ):
            raise ValueError("invalid appearance gaze mapper state")
        if model.cue_mode == "appearance" and (
            model.appearance_center.shape != (APPEARANCE_EMBEDDING_SIZE,)
            or model.appearance_components.ndim != 2
            or model.appearance_components.shape[1] != APPEARANCE_EMBEDDING_SIZE
        ):
            raise ValueError("invalid appearance gaze mapper dimensions")
        return model
