from __future__ import annotations

from itertools import pairwise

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

_RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
_RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
_APPEARANCE_START = FEATURE_NAMES.index(APPEARANCE_FEATURE_NAMES[0])
_APPEARANCE_STOP = _APPEARANCE_START + APPEARANCE_EMBEDDING_SIZE


def _validated_features(features: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("dense appearance mapper requires the current full feature vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("dense appearance features must be finite")
    return values


def _aggregate_fixation_runs(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Collapse each contiguous fixation without merging repeated later passes."""
    rounded = np.round(targets, decimals=4)
    boundaries = np.r_[True, np.any(rounded[1:] != rounded[:-1], axis=1), True]
    indices = np.flatnonzero(boundaries)
    anchors: list[NDArray[np.float64]] = []
    anchor_targets: list[NDArray[np.float64]] = []
    anchor_weights: list[float] = []
    for start, stop in pairwise(indices):
        group = features[start:stop]
        group_weights = weights[start:stop]
        if not len(group):
            continue
        # The joint feature median is already robust. Selecting frames by the
        # noisy RAW ray first looked attractive, but it conditionally shifted
        # the eye-appearance centroid and lost about fifteen pixels on the
        # untouched shifted-grid replay.
        anchors.append(np.median(group, axis=0))
        anchor_targets.append(rounded[start].astype(np.float64))
        anchor_weights.append(float(np.sqrt(len(group)) * np.median(group_weights)))
    if len({tuple(target) for target in anchor_targets}) < 16:
        raise ValueError("dense appearance mapper requires at least sixteen distinct targets")
    result_weights = np.asarray(anchor_weights, dtype=np.float64)
    result_weights /= max(float(np.mean(result_weights)), 1e-9)
    return (
        np.asarray(anchors, dtype=np.float64),
        np.asarray(anchor_targets, dtype=np.float64),
        result_weights,
    )


class DenseAppearanceCalibrationModel(CalibrationModel):
    """Target-balanced RAW-ray plus personal-appearance mapper for dense grids.

    The 512-value embedding is never fitted frame-by-frame. Each fixation is
    collapsed first and PCA is learned only across target centroids. This
    prevents hundreds of near-duplicate video frames from becoming fake
    degrees of freedom while retaining person-specific eye appearance that is
    complementary to the physical ray.
    """

    def __init__(
        self,
        component_count: int = 20,
        alpha: float = 0.01,
        physical_blend_weight: float = 0.0,
    ) -> None:
        if not 2 <= component_count <= 32:
            raise ValueError("dense appearance component count must be in [2, 32]")
        if alpha <= 0.0:
            raise ValueError("dense appearance alpha must be positive")
        if not 0.0 <= physical_blend_weight <= 0.4:
            raise ValueError("physical blend weight must be in [0, 0.4]")
        self.component_count = int(component_count)
        self.alpha = float(alpha)
        self.physical_blend_weight = float(physical_blend_weight)
        self.guard_model: CalibrationModel | None = None
        self.appearance_center: NDArray[np.float64] | None = None
        self.appearance_components: NDArray[np.float64] | None = None
        self.cue_center: NDArray[np.float64] | None = None
        self.cue_scale: NDArray[np.float64] | None = None
        self.cue_lower: NDArray[np.float64] | None = None
        self.cue_upper: NDArray[np.float64] | None = None
        self.coefficients: NDArray[np.float64] | None = None
        self.output_lower: NDArray[np.float64] | None = None
        self.output_upper: NDArray[np.float64] | None = None
        self.anchor_features: NDArray[np.float64] | None = None
        self.anchor_targets: NDArray[np.float64] | None = None
        self.anchor_weights: NDArray[np.float64] | None = None
        self.online_residual = OnlineResidualLayer(max_correction_px=90.0)
        self.benchmark_refinement_rounds = 0
        self.comparison_results: list[object] = []

    @property
    def is_fitted(self) -> bool:
        return self.coefficients is not None and (
            self.physical_blend_weight == 0.0
            or (self.guard_model is not None and self.guard_model.is_fitted)
        )

    def _cues(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.appearance_center is None or self.appearance_components is None:
            raise RuntimeError("dense appearance mapper is not fitted")
        appearance = values[:, _APPEARANCE_START:_APPEARANCE_STOP]
        projected = (appearance - self.appearance_center) @ self.appearance_components.T
        return np.column_stack([values[:, [_RAW_X, _RAW_Y]], projected])

    def _standardized(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if any(
            item is None
            for item in (self.cue_center, self.cue_scale, self.cue_lower, self.cue_upper)
        ):
            raise RuntimeError("dense appearance mapper is not fitted")
        cues = self._cues(values)
        standardized = (cues - self.cue_center) / self.cue_scale  # type: ignore[operator]
        return np.clip(standardized, self.cue_lower, self.cue_upper)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        values = _validated_features(features)
        expected = np.asarray(targets, dtype=np.float64)
        weights = (
            np.ones(len(values), dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if expected.shape != (len(values), 2) or not np.all(np.isfinite(expected)):
            raise ValueError("dense appearance targets are incompatible")
        if weights.shape != (len(values),) or np.any(weights <= 0.0):
            raise ValueError("dense appearance weights must be positive and match samples")
        anchors, anchor_targets, anchor_weights = _aggregate_fixation_runs(
            values, expected, weights
        )
        self.anchor_features = anchors.copy()
        self.anchor_targets = anchor_targets.copy()
        self.anchor_weights = anchor_weights.copy()

        appearance = anchors[:, _APPEARANCE_START:_APPEARANCE_STOP]
        self.appearance_center = np.mean(appearance, axis=0)
        centered = appearance - self.appearance_center
        _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
        useful = int(
            np.count_nonzero(singular_values > max(float(singular_values[0]) * 0.005, 1e-10))
        )
        keep = min(self.component_count, useful, len(anchors) - 2)
        if keep < 2:
            raise ValueError("dense appearance signal has too few stable components")
        self.appearance_components = components[:keep]

        cues = self._cues(anchors)
        self.cue_center = np.median(cues, axis=0)
        self.cue_scale = np.maximum(
            np.median(np.abs(cues - self.cue_center), axis=0) * 1.4826,
            1e-5,
        )
        standardized = (cues - self.cue_center) / self.cue_scale
        # A shifted validation grid legitimately extends some personal PCA
        # coordinates beyond the calibration extrema. Keep a safety bound,
        # but leave enough room for interpolation near screen edges.
        self.cue_lower = np.min(standardized, axis=0) - 1.0
        self.cue_upper = np.max(standardized, axis=0) + 1.0
        design = np.column_stack([np.ones(len(standardized)), standardized])
        root_weights = np.sqrt(anchor_weights)[:, None]
        weighted_design = design * root_weights
        weighted_targets = anchor_targets * root_weights
        regularization = np.eye(design.shape[1], dtype=np.float64) * self.alpha
        regularization[0, 0] = 0.0
        system = weighted_design.T @ weighted_design + regularization
        rhs = weighted_design.T @ weighted_targets
        try:
            self.coefficients = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            self.coefficients = np.linalg.lstsq(system, rhs, rcond=None)[0]
        span = np.maximum(np.ptp(anchor_targets, axis=0), 1.0)
        self.output_lower = np.min(anchor_targets, axis=0) - span * 0.20
        self.output_upper = np.max(anchor_targets, axis=0) + span * 0.20
        self.online_residual = OnlineResidualLayer(max_correction_px=90.0)
        self.guard_model = None
        if self.physical_blend_weight > 0.0:
            # Imported lazily because ray_model also exposes this model's
            # factories. The conservative local RAW branch reduces the tail
            # error when an appearance component drifts with illumination.
            from eyetracker.calibration.ray_model import PhysicalRayCalibrationModel

            self.guard_model = PhysicalRayCalibrationModel(
                local_correction=True, residual_alpha=0.05
            )
            self.guard_model.fit(values, expected, weights)

    def _appearance_prediction(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.coefficients is None or self.output_lower is None or self.output_upper is None:
            raise RuntimeError("dense appearance mapper is not fitted")
        standardized = self._standardized(matrix)
        design = np.column_stack([np.ones(len(standardized)), standardized])
        prediction = design @ self.coefficients
        prediction += self.online_residual.correction(standardized)
        return np.clip(prediction, self.output_lower, self.output_upper)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = _validated_features(values[None, :] if single else values)
        prediction = self._appearance_prediction(matrix)
        if self.physical_blend_weight > 0.0:
            if self.guard_model is None or not self.guard_model.is_fitted:
                raise RuntimeError("dense appearance guard is not fitted")
            guard = np.asarray(self.guard_model.predict(matrix), dtype=np.float64)
            prediction = (
                1.0 - self.physical_blend_weight
            ) * prediction + self.physical_blend_weight * guard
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
        values = _validated_features(np.asarray(features, dtype=np.float64).reshape(1, -1))
        standardized = self._standardized(values)[0]
        if self.physical_blend_weight > 0.0:
            if self.guard_model is None:
                raise RuntimeError("dense appearance guard is not fitted")
            guard = np.asarray(self.guard_model.predict(values[0]), dtype=np.float64)
            appearance_target = (expected - self.physical_blend_weight * guard) / (
                1.0 - self.physical_blend_weight
            )
        else:
            appearance_target = expected
        residual = np.clip(
            appearance_target - self._appearance_prediction(values)[0], -250.0, 250.0
        )
        self.online_residual.add(standardized, residual, weight)

    def to_dict(self) -> dict[str, object]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize an unfitted dense appearance mapper")

        def payload(value: NDArray[np.float64] | None) -> object:
            return None if value is None else value.tolist()

        return {
            "type": "dense-ray-appearance",
            "component_count": self.component_count,
            "alpha": self.alpha,
            "physical_blend_weight": self.physical_blend_weight,
            "guard_model": None if self.guard_model is None else self.guard_model.to_dict(),
            "appearance_center": payload(self.appearance_center),
            "appearance_components": payload(self.appearance_components),
            "cue_center": payload(self.cue_center),
            "cue_scale": payload(self.cue_scale),
            "cue_lower": payload(self.cue_lower),
            "cue_upper": payload(self.cue_upper),
            "coefficients": payload(self.coefficients),
            "output_lower": payload(self.output_lower),
            "output_upper": payload(self.output_upper),
            "anchor_features": payload(self.anchor_features),
            "anchor_targets": payload(self.anchor_targets),
            "anchor_weights": payload(self.anchor_weights),
            "online_residual": self.online_residual.to_dict(),
            "benchmark_refinement_rounds": self.benchmark_refinement_rounds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "dense-ray-appearance":
            raise ValueError("unsupported dense appearance mapper type")
        model = cls(
            int(data["component_count"]),
            float(data["alpha"]),
            float(data.get("physical_blend_weight", 0.0)),
        )
        for name in (
            "appearance_center",
            "appearance_components",
            "cue_center",
            "cue_scale",
            "cue_lower",
            "cue_upper",
            "coefficients",
            "output_lower",
            "output_upper",
            "anchor_features",
            "anchor_targets",
            "anchor_weights",
        ):
            value = data.get(name)
            setattr(model, name, None if value is None else np.asarray(value, dtype=np.float64))
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        guard = data.get("guard_model")
        if guard is not None:
            if not isinstance(guard, dict):
                raise ValueError("invalid dense appearance guard payload")
            from eyetracker.calibration.ray_model import PhysicalRayCalibrationModel

            model.guard_model = PhysicalRayCalibrationModel.from_dict(guard)
        model.benchmark_refinement_rounds = int(data.get("benchmark_refinement_rounds", 0))
        if model.benchmark_refinement_rounds not in {0, 1}:
            raise ValueError("invalid dense appearance benchmark refinement count")
        if (
            model.appearance_center is None
            or model.appearance_center.shape != (APPEARANCE_EMBEDDING_SIZE,)
            or model.appearance_components is None
            or model.appearance_components.ndim != 2
            or model.appearance_components.shape[1] != APPEARANCE_EMBEDDING_SIZE
            or model.coefficients is None
            or model.coefficients.shape != (model.appearance_components.shape[0] + 3, 2)
        ):
            raise ValueError("invalid dense appearance mapper state")
        return model


DENSE_APPEARANCE_FACTORIES = {
    "ray-appearance-12": lambda: DenseAppearanceCalibrationModel(12, 0.03),
    "ray-appearance-20": lambda: DenseAppearanceCalibrationModel(20, 0.03, 0.20),
}
