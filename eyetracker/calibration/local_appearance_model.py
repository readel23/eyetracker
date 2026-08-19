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
_APPEARANCE_START = FEATURE_NAMES.index(APPEARANCE_FEATURE_NAMES[0])
_APPEARANCE_STOP = _APPEARANCE_START + APPEARANCE_EMBEDDING_SIZE


def _neural_cues(features: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.column_stack(
        [
            np.tan(np.radians(np.clip(features[:, _YAW], -65.0, 65.0))),
            np.tan(np.radians(np.clip(features[:, _PITCH], -65.0, 65.0))),
        ]
    )


def _normalized_appearance(features: NDArray[np.float64]) -> NDArray[np.float64]:
    appearance = features[:, _APPEARANCE_START:_APPEARANCE_STOP]
    return appearance / np.maximum(np.linalg.norm(appearance, axis=1, keepdims=True), 1e-9)


class LocalAppearanceCalibrationModel(CalibrationModel):
    """Target-balanced local interpolation of personal gaze appearance.

    A global neural-angle affine map provides safe extrapolation. Six
    target-level appearance components then describe the person's local eye
    response, and four-neighbor inverse-distance interpolation corrects only
    the remaining smooth residual. Repeated camera frames are collapsed to
    one robust anchor per dot, preventing dense fixations from becoming fake
    degrees of freedom.
    """

    def __init__(
        self,
        component_count: int = 6,
        neighbor_count: int = 4,
        affine_alpha: float = 0.10,
        distance_power: float = 1.0,
    ) -> None:
        if component_count < 1 or component_count > 12:
            raise ValueError("local appearance component count must be in [1, 12]")
        if neighbor_count < 2 or neighbor_count > 12:
            raise ValueError("local appearance neighbor count must be in [2, 12]")
        if affine_alpha <= 0.0 or distance_power <= 0.0:
            raise ValueError("local appearance regularization parameters must be positive")
        self.component_count = int(component_count)
        self.neighbor_count = int(neighbor_count)
        self.affine_alpha = float(affine_alpha)
        self.distance_power = float(distance_power)
        self.appearance_center: NDArray[np.float64] | None = None
        self.appearance_components: NDArray[np.float64] | None = None
        self.cue_center: NDArray[np.float64] | None = None
        self.cue_scale: NDArray[np.float64] | None = None
        self.cue_lower: NDArray[np.float64] | None = None
        self.cue_upper: NDArray[np.float64] | None = None
        self.affine_coefficients: NDArray[np.float64] | None = None
        self.anchor_points: NDArray[np.float64] | None = None
        self.anchor_residuals: NDArray[np.float64] | None = None
        self.output_lower: NDArray[np.float64] | None = None
        self.output_upper: NDArray[np.float64] | None = None
        self.online_residual = OnlineResidualLayer()
        self.comparison_results: list[object] = []

    @property
    def is_fitted(self) -> bool:
        return self.affine_coefficients is not None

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
    def _validated_features(features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("local appearance mapper requires the current full feature vector")
        if not np.all(np.isfinite(values)):
            raise ValueError("local appearance features must be finite")
        return values

    def _aggregate_targets(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        rounded = np.round(targets, 4)
        unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
        grouped_features: list[NDArray[np.float64]] = []
        grouped_targets: list[NDArray[np.float64]] = []
        for index, target in enumerate(unique):
            selected = inverse == index
            if int(np.count_nonzero(selected)) < 2:
                continue
            # Treat the 512 appearance values as one vector: first collapse
            # the complete target fixation, then normalize its centroid.
            # Normalizing each noisy frame before aggregation measurably bent
            # the held-out local surface in live replay.
            grouped_features.append(np.median(features[selected], axis=0))
            grouped_targets.append(target.astype(np.float64))
        if len(grouped_targets) < 8:
            raise ValueError("local appearance mapper requires at least eight distinct targets")
        centroids = np.asarray(grouped_features, dtype=np.float64)
        return (
            _neural_cues(centroids),
            _normalized_appearance(centroids),
            np.asarray(grouped_targets, dtype=np.float64),
            np.ones(len(grouped_targets), dtype=np.float64),
        )

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        values = self._validated_features(features)
        expected = np.asarray(targets, dtype=np.float64)
        if expected.shape != (len(values), 2) or not np.all(np.isfinite(expected)):
            raise ValueError("local appearance targets are incompatible")
        weights = (
            np.ones(len(values), dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (len(values),) or np.any(weights <= 0.0):
            raise ValueError("local appearance weights must be positive and match samples")
        neural, appearance, grouped_targets, grouped_weights = self._aggregate_targets(
            values, expected, weights
        )

        self.appearance_center = np.median(appearance, axis=0)
        centered_appearance = appearance - self.appearance_center
        gram = centered_appearance @ centered_appearance.T
        eigenvalues, left_vectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        singular_values = np.sqrt(eigenvalues)
        useful = (
            int(np.count_nonzero(singular_values > max(float(singular_values[0]) * 0.02, 1e-9)))
            if singular_values.size
            else 0
        )
        keep = min(self.component_count, useful)
        if keep < 1:
            raise ValueError("local appearance signal has no stable component")
        self.appearance_components = (
            left_vectors[:, order[:keep]].T @ centered_appearance
        ) / singular_values[:keep, None]
        cues = np.column_stack([neural, centered_appearance @ self.appearance_components.T])
        self.cue_center = np.median(cues, axis=0)
        # The PCA threshold already removes numerically empty components.
        # Preserve the measured scale of the remaining personal dimensions;
        # a generic 0.005 floor suppressed components five and six and lost
        # roughly nine held-out pixels in the clean live replay.
        self.cue_scale = np.maximum(np.std(cues, axis=0), 1e-4)
        standardized = (cues - self.cue_center) / self.cue_scale
        self.cue_lower = np.min(standardized, axis=0) - 0.35
        self.cue_upper = np.max(standardized, axis=0) + 0.35

        design = np.column_stack([np.ones(len(standardized)), standardized])
        root_weights = np.sqrt(grouped_weights)[:, None]
        weighted_design = design * root_weights
        weighted_targets = grouped_targets * root_weights
        regularization = np.eye(design.shape[1], dtype=np.float64) * self.affine_alpha
        regularization[0, 0] = 0.0
        try:
            self.affine_coefficients = np.linalg.solve(
                weighted_design.T @ weighted_design + regularization,
                weighted_design.T @ weighted_targets,
            )
        except np.linalg.LinAlgError:
            self.affine_coefficients = np.linalg.lstsq(
                weighted_design.T @ weighted_design + regularization,
                weighted_design.T @ weighted_targets,
                rcond=None,
            )[0]
        self.anchor_points = standardized
        residuals = grouped_targets - design @ self.affine_coefficients
        self.anchor_residuals = np.clip(residuals, -300.0, 300.0)

        target_min = np.min(grouped_targets, axis=0)
        target_max = np.max(grouped_targets, axis=0)
        target_span = np.maximum(target_max - target_min, 1.0)
        self.output_lower = target_min - target_span * 0.20
        self.output_upper = target_max + target_span * 0.20

    def _standardized(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if (
            self.appearance_center is None
            or self.appearance_components is None
            or self.cue_center is None
            or self.cue_scale is None
            or self.cue_lower is None
            or self.cue_upper is None
        ):
            raise RuntimeError("local appearance mapper is not fitted")
        values = self._validated_features(features)
        appearance = _normalized_appearance(values)
        projected = (appearance - self.appearance_center) @ self.appearance_components.T
        cues = np.column_stack([_neural_cues(values), projected])
        standardized = (cues - self.cue_center) / self.cue_scale
        return np.clip(standardized, self.cue_lower, self.cue_upper)

    def _predict_matrix(
        self, features: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if (
            self.affine_coefficients is None
            or self.anchor_points is None
            or self.anchor_residuals is None
            or self.output_lower is None
            or self.output_upper is None
        ):
            raise RuntimeError("local appearance mapper is not fitted")
        standardized = self._standardized(features)
        design = np.column_stack([np.ones(len(standardized)), standardized])
        prediction = design @ self.affine_coefficients
        distances = self._squared_distances(standardized, self.anchor_points)
        count = min(self.neighbor_count, len(self.anchor_points))
        nearest = np.argpartition(distances, count - 1, axis=1)[:, :count]
        selected_distances = np.take_along_axis(distances, nearest, axis=1)
        selected_residuals = self.anchor_residuals[nearest]
        influences = 1.0 / np.maximum(selected_distances, 1e-8) ** (self.distance_power * 0.5)
        prediction += np.sum(influences[:, :, None] * selected_residuals, axis=1) / np.sum(
            influences, axis=1, keepdims=True
        )
        prediction += self.online_residual.correction(standardized)
        return np.clip(prediction, self.output_lower, self.output_upper), standardized

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        prediction, _ = self._predict_matrix(values[None, :] if single else values)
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
        prediction, standardized = self._predict_matrix(
            np.asarray(features, dtype=np.float64).reshape(1, -1)
        )
        residual = np.clip(expected - prediction[0], -200.0, 200.0)
        self.online_residual.add(standardized[0], residual, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted local appearance mapper")

        def values(array: NDArray[np.float64] | None) -> list[object] | None:
            return None if array is None else array.tolist()

        return {
            "type": "local-appearance-interpolator",
            "component_count": self.component_count,
            "neighbor_count": self.neighbor_count,
            "affine_alpha": self.affine_alpha,
            "distance_power": self.distance_power,
            "appearance_center": values(self.appearance_center),
            "appearance_components": values(self.appearance_components),
            "cue_center": values(self.cue_center),
            "cue_scale": values(self.cue_scale),
            "cue_lower": values(self.cue_lower),
            "cue_upper": values(self.cue_upper),
            "affine_coefficients": values(self.affine_coefficients),
            "anchor_points": values(self.anchor_points),
            "anchor_residuals": values(self.anchor_residuals),
            "output_lower": values(self.output_lower),
            "output_upper": values(self.output_upper),
            "online_residual": self.online_residual.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "local-appearance-interpolator":
            raise ValueError("unsupported local appearance mapper type")
        model = cls(
            component_count=int(data["component_count"]),
            neighbor_count=int(data["neighbor_count"]),
            affine_alpha=float(data["affine_alpha"]),
            distance_power=float(data["distance_power"]),
        )
        for name in (
            "appearance_center",
            "appearance_components",
            "cue_center",
            "cue_scale",
            "cue_lower",
            "cue_upper",
            "affine_coefficients",
            "anchor_points",
            "anchor_residuals",
            "output_lower",
            "output_upper",
        ):
            setattr(model, name, np.asarray(data[name], dtype=np.float64))
        if (
            model.appearance_center is None
            or model.appearance_center.shape != (APPEARANCE_EMBEDDING_SIZE,)
            or model.appearance_components is None
            or model.appearance_components.ndim != 2
            or model.appearance_components.shape[1] != APPEARANCE_EMBEDDING_SIZE
            or model.anchor_points is None
            or model.anchor_residuals is None
            or model.anchor_residuals.shape != (len(model.anchor_points), 2)
        ):
            raise ValueError("invalid local appearance mapper state")
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        return model
