from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.online_correction import OnlineResidualLayer

_RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
_RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
_POSE_SUPPORT_INDICES = np.asarray(
    [
        FEATURE_NAMES.index("head_yaw"),
        FEATURE_NAMES.index("head_pitch"),
        FEATURE_NAMES.index("head_roll"),
        FEATURE_NAMES.index("face_center_x_normalized"),
        FEATURE_NAMES.index("face_center_y_normalized"),
    ],
    dtype=np.int64,
)

# Regularisation belongs to the statistical fit, not to monitor geometry.  The
# grid is intentionally small because every value is evaluated on target-level
# holdouts during the user's own calibration; no value is a hidden screen
# offset or a user-specific tuning constant.
_AFFINE_ALPHA_CANDIDATES = (0.01, 0.03, 0.08, 0.20, 0.50, 1.00)
_DEFAULT_AFFINE_ALPHA = 0.08


def _raw_ray_cues(features: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("physical-ray mapper requires the current full feature vector")
    cues = values[:, [_RAW_X, _RAW_Y]]
    return cues[0] if single else cues


def _aggregate_fixations(
    cues: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Collapse repeated video frames into one robust observation per dot."""
    rounded = np.round(targets, decimals=4)
    unique_targets, inverse = np.unique(rounded, axis=0, return_inverse=True)
    aggregate_cues: list[NDArray[np.float64]] = []
    aggregate_targets: list[NDArray[np.float64]] = []
    aggregate_weights: list[float] = []
    for target_index, target in enumerate(unique_targets):
        mask = inverse == target_index
        group = cues[mask]
        group_weights = np.clip(weights[mask], 1e-3, None)
        finite = np.all(np.isfinite(group), axis=1) & np.isfinite(group_weights)
        group = group[finite]
        group_weights = group_weights[finite]
        if len(group) < 2:
            continue
        center = np.median(group, axis=0)
        distances = np.linalg.norm(group - center, axis=1)
        median_distance = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median_distance))) * 1.4826
        limit = median_distance + max(4.5 * mad, 0.004)
        inliers = distances <= limit
        if int(np.count_nonzero(inliers)) >= 2:
            group = group[inliers]
            group_weights = group_weights[inliers]
        # The ray has already been pose-corrected. A weighted mean of the
        # inlier cloud is less quantized than a coordinate-wise median while
        # retaining protection against an occasional bad landmark frame.
        center = np.average(group, axis=0, weights=group_weights)
        aggregate_cues.append(center)
        aggregate_targets.append(target.astype(np.float64))
        aggregate_weights.append(float(np.sqrt(len(group)) * np.median(group_weights)))
    if len(aggregate_cues) < 5:
        raise ValueError("physical-ray calibration requires at least five distinct targets")
    result_weights = np.asarray(aggregate_weights, dtype=np.float64)
    result_weights /= max(float(np.mean(result_weights)), 1e-9)
    return (
        np.asarray(aggregate_cues, dtype=np.float64),
        np.asarray(aggregate_targets, dtype=np.float64),
        result_weights,
    )


def _fit_affine_coefficients(
    design: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.float64]:
    """Solve the target-balanced affine ridge problem for one alpha."""
    root_weights = np.sqrt(weights)[:, None]
    weighted_design = design * root_weights
    weighted_targets = targets * root_weights
    regularization = np.eye(design.shape[1], dtype=np.float64) * alpha
    regularization[0, 0] = 0.0
    system = weighted_design.T @ weighted_design + regularization
    rhs = weighted_design.T @ weighted_targets
    try:
        return np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(system, rhs, rcond=None)[0]


def _select_affine_alpha(
    design: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> float:
    """Choose affine regularisation by leave-one-fixation-out prediction.

    ``targets`` has already been collapsed to one robust centroid per shown
    dot.  Leaving one row out therefore tests interpolation/extrapolation to a
    genuinely unseen fixation rather than leaking adjacent camera frames into
    the same fold.  The later seven-point and final validations remain the
    release gates; this only prevents a fixed ridge strength from being chosen
    blindly for every person and webcam.
    """
    if len(design) < 6:
        return _DEFAULT_AFFINE_ALPHA
    scored: list[tuple[float, float, float]] = []
    for alpha in _AFFINE_ALPHA_CANDIDATES:
        errors: list[float] = []
        for held_out in range(len(design)):
            train = np.ones(len(design), dtype=bool)
            train[held_out] = False
            coefficients = _fit_affine_coefficients(
                design[train], targets[train], weights[train], alpha
            )
            prediction = design[held_out] @ coefficients
            errors.append(float(np.linalg.norm(prediction - targets[held_out])))
        error_values = np.asarray(errors, dtype=np.float64)
        # Tail error matters for screen corners, so a candidate cannot win only
        # by improving the easy central fixations.
        scored.append(
            (
                float(np.median(error_values) + 0.35 * np.percentile(error_values, 95.0)),
                float(np.percentile(error_values, 95.0)),
                alpha,
            )
        )
    # Prefer the more regularized equally predictive solution.  That is the
    # conventional conservative tie-breaker and protects live head motion.
    return min(scored, key=lambda item: (item[0], item[1], -item[2]))[2]


class PhysicalRayCalibrationModel(CalibrationModel):
    """A conservative 2D calibration on the stabilized screen-plane ray.

    Once the 3D ray has been corrected for pose, using neural gaze, iris, or
    head-pose features again can reintroduce exactly the leakage removed by
    that correction. This mapper deliberately consumes only the corrected
    ray/monitor intersection stored in the two raw-screen feature slots.
    """

    def __init__(
        self,
        local_correction: bool = False,
        residual_alpha: float = 0.75,
        affine_alpha: float | None = None,
    ) -> None:
        if residual_alpha <= 0.0:
            raise ValueError("residual alpha must be positive")
        if affine_alpha is not None and affine_alpha <= 0.0:
            raise ValueError("affine alpha must be positive when explicitly supplied")
        self.local_correction = bool(local_correction)
        self.residual_alpha = float(residual_alpha)
        # ``None`` means select on the aggregate target holdouts in ``fit``.
        self.affine_alpha = None if affine_alpha is None else float(affine_alpha)
        self.cue_center: NDArray[np.float64] | None = None
        self.cue_scale: NDArray[np.float64] | None = None
        self.cue_lower: NDArray[np.float64] | None = None
        self.cue_upper: NDArray[np.float64] | None = None
        self.coefficients: NDArray[np.float64] | None = None
        self.anchor_cues: NDArray[np.float64] | None = None
        self.anchor_coefficients: NDArray[np.float64] | None = None
        self.training_cues: NDArray[np.float64] | None = None
        self.training_targets: NDArray[np.float64] | None = None
        self.training_weights: NDArray[np.float64] | None = None
        self.kernel_gamma = 1.0
        self.output_lower: NDArray[np.float64] | None = None
        self.output_upper: NDArray[np.float64] | None = None
        self.pose_support_center: NDArray[np.float64] | None = None
        self.pose_support_scale: NDArray[np.float64] | None = None
        self.pose_support_radius: float | None = None
        self.online_residual = OnlineResidualLayer(max_correction_px=90.0)
        # A dense 25-point refinement is allowed once. The following shifted
        # benchmark remains report-only and cannot repeatedly train on tests.
        self.benchmark_refinement_rounds = 0

    @property
    def is_fitted(self) -> bool:
        return self.coefficients is not None

    @staticmethod
    def _design(standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack([np.ones(standardized.shape[0], dtype=np.float64), standardized])

    def _standardize(self, cues: NDArray[np.float64]) -> NDArray[np.float64]:
        if (
            self.cue_center is None
            or self.cue_scale is None
            or self.cue_lower is None
            or self.cue_upper is None
        ):
            raise RuntimeError("physical-ray calibration model is not fitted")
        standardized = (cues - self.cue_center) / self.cue_scale
        # A bad ray/plane intersection can be thousands of pixels away. Do
        # not let one such frame turn into an unbounded cursor excursion.
        return np.clip(standardized, self.cue_lower, self.cue_upper)

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        feature_matrix = np.asarray(features, dtype=np.float64)
        cues = np.asarray(_raw_ray_cues(feature_matrix), dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if cues.ndim != 2 or y.shape != (cues.shape[0], 2):
            raise ValueError("features and 2D targets have incompatible shapes")
        weights = (
            np.ones(cues.shape[0], dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (cues.shape[0],) or np.any(weights <= 0.0):
            raise ValueError("sample weights must be positive and match samples")
        if not np.all(np.isfinite(cues)) or not np.all(np.isfinite(y)):
            raise ValueError("physical-ray calibration data contains non-finite values")
        self.fit_pose_support(feature_matrix)
        cues, y, weights = _aggregate_fixations(cues, y, weights)
        self.training_cues = cues.copy()
        self.training_targets = y.copy()
        self.training_weights = weights.copy()

        self.cue_center = np.average(cues, axis=0, weights=weights)
        variance = np.average((cues - self.cue_center) ** 2, axis=0, weights=weights)
        self.cue_scale = np.maximum(np.sqrt(variance), 0.025)
        standardized = (cues - self.cue_center) / self.cue_scale
        self.cue_lower = np.min(standardized, axis=0) - 0.40
        self.cue_upper = np.max(standardized, axis=0) + 0.40

        design = self._design(standardized)
        selected_alpha = (
            self.affine_alpha
            if self.affine_alpha is not None
            else _select_affine_alpha(design, y, weights)
        )
        self.affine_alpha = float(selected_alpha)
        self.coefficients = _fit_affine_coefficients(design, y, weights, self.affine_alpha)

        span = np.maximum(np.ptp(y, axis=0), 1.0)
        self.output_lower = np.min(y, axis=0) - 0.20 * span
        self.output_upper = np.max(y, axis=0) + 0.20 * span
        self.anchor_cues = None
        self.anchor_coefficients = None
        if self.local_correction:
            base = design @ self.coefficients
            residuals = y - base
            distances = np.sum(
                (standardized[:, None, :] - standardized[None, :, :]) ** 2,
                axis=2,
            )
            positive = distances[distances > 1e-9]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            self.kernel_gamma = float(np.clip(1.0 / median_distance, 0.15, 4.0))
            kernel = np.exp(-self.kernel_gamma * distances)
            regularized = kernel + np.diag(self.residual_alpha / np.maximum(weights, 0.1))
            try:
                self.anchor_coefficients = np.linalg.solve(regularized, residuals)
            except np.linalg.LinAlgError:
                self.anchor_coefficients = np.linalg.lstsq(regularized, residuals, rcond=None)[0]
            self.anchor_cues = standardized

        self.online_residual = OnlineResidualLayer(max_correction_px=90.0)

    def fit_pose_support(self, features: NDArray[np.float64]) -> None:
        """Measure where pose-conditioned local residuals were actually observed."""
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("pose support requires the current full feature matrix")
        states = values[:, _POSE_SUPPORT_INDICES]
        finite = np.all(np.isfinite(states), axis=1)
        states = states[finite]
        if len(states) < 5:
            self.pose_support_center = None
            self.pose_support_scale = None
            self.pose_support_radius = None
            return
        center = np.median(states, axis=0)
        scale = np.percentile(np.abs(states - center), 95.0, axis=0)
        # This floor is numerical only. A nearly constant training coordinate
        # must make local residual support narrow, not divide by zero.
        scale = np.maximum(scale, np.finfo(np.float64).eps * 1024.0)
        standardized = np.abs((states - center) / scale)
        self.pose_support_center = center
        self.pose_support_scale = scale
        self.pose_support_radius = max(
            float(np.percentile(np.max(standardized, axis=1), 95.0)), 1.0
        )

    def _pose_support_weight(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        matrix = values[None, :] if single else values
        if (
            self.pose_support_center is None
            or self.pose_support_scale is None
            or self.pose_support_radius is None
        ):
            return np.ones(1 if single else len(matrix), dtype=np.float64)
        states = matrix[:, _POSE_SUPPORT_INDICES]
        standardized = np.max(
            np.abs((states - self.pose_support_center) / self.pose_support_scale), axis=1
        )
        # One inside the measured 95% support. Outside, Gaussian falloff is a
        # confidence model: it suppresses only the learned local residual and
        # never changes the physical ray or the global affine mapping.
        excess = np.maximum(standardized - self.pose_support_radius, 0.0)
        excess /= self.pose_support_radius
        return np.exp(-0.5 * excess**2)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.coefficients is None:
            raise RuntimeError("physical-ray calibration model is not fitted")
        cues = np.asarray(_raw_ray_cues(features), dtype=np.float64)
        single = cues.ndim == 1
        matrix = cues[None, :] if single else cues
        standardized = self._standardize(matrix)
        prediction = self._design(standardized) @ self.coefficients
        support = self._pose_support_weight(features)[:, None]
        if self.anchor_cues is not None and self.anchor_coefficients is not None:
            distances = np.sum(
                (standardized[:, None, :] - self.anchor_cues[None, :, :]) ** 2,
                axis=2,
            )
            prediction += support * (
                np.exp(-self.kernel_gamma * distances) @ self.anchor_coefficients
            )
        prediction += support * self.online_residual.correction(standardized)
        if self.output_lower is not None and self.output_upper is not None:
            prediction = np.clip(prediction, self.output_lower, self.output_upper)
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
        cues = np.asarray(_raw_ray_cues(features), dtype=np.float64).reshape(1, 2)
        standardized = self._standardize(cues)[0]
        residual = np.clip(expected - self.predict(features), -300.0, 300.0)
        self.online_residual.add(standardized, residual, weight)

    def to_dict(self) -> dict[str, object]:
        required = (
            self.cue_center,
            self.cue_scale,
            self.cue_lower,
            self.cue_upper,
            self.coefficients,
            self.output_lower,
            self.output_upper,
        )
        if any(value is None for value in required):
            raise RuntimeError("cannot serialize an unfitted physical-ray model")
        return {
            "type": "physical-ray",
            "local_correction": self.local_correction,
            "residual_alpha": self.residual_alpha,
            "affine_alpha": self.affine_alpha,
            "cue_center": self.cue_center.tolist(),  # type: ignore[union-attr]
            "cue_scale": self.cue_scale.tolist(),  # type: ignore[union-attr]
            "cue_lower": self.cue_lower.tolist(),  # type: ignore[union-attr]
            "cue_upper": self.cue_upper.tolist(),  # type: ignore[union-attr]
            "coefficients": self.coefficients.tolist(),  # type: ignore[union-attr]
            "anchor_cues": None if self.anchor_cues is None else self.anchor_cues.tolist(),
            "anchor_coefficients": (
                None if self.anchor_coefficients is None else self.anchor_coefficients.tolist()
            ),
            "training_cues": None if self.training_cues is None else self.training_cues.tolist(),
            "training_targets": (
                None if self.training_targets is None else self.training_targets.tolist()
            ),
            "training_weights": (
                None if self.training_weights is None else self.training_weights.tolist()
            ),
            "kernel_gamma": self.kernel_gamma,
            "output_lower": self.output_lower.tolist(),  # type: ignore[union-attr]
            "output_upper": self.output_upper.tolist(),  # type: ignore[union-attr]
            "pose_support_center": (
                None
                if self.pose_support_center is None
                else self.pose_support_center.tolist()
            ),
            "pose_support_scale": (
                None if self.pose_support_scale is None else self.pose_support_scale.tolist()
            ),
            "pose_support_radius": self.pose_support_radius,
            "online_residual": self.online_residual.to_dict(),
            "benchmark_refinement_rounds": self.benchmark_refinement_rounds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "physical-ray":
            raise ValueError("unsupported calibration model type")
        model = cls(
            local_correction=bool(data.get("local_correction", False)),
            residual_alpha=float(data.get("residual_alpha", 0.75)),
            affine_alpha=(
                None if data.get("affine_alpha") is None else float(data["affine_alpha"])
            ),
        )
        for name in (
            "cue_center",
            "cue_scale",
            "cue_lower",
            "cue_upper",
            "coefficients",
            "output_lower",
            "output_upper",
        ):
            setattr(model, name, np.asarray(data[name], dtype=np.float64))
        anchor_cues = data.get("anchor_cues")
        anchor_coefficients = data.get("anchor_coefficients")
        model.anchor_cues = (
            None if anchor_cues is None else np.asarray(anchor_cues, dtype=np.float64)
        )
        model.anchor_coefficients = (
            None
            if anchor_coefficients is None
            else np.asarray(anchor_coefficients, dtype=np.float64)
        )
        for name in ("training_cues", "training_targets", "training_weights"):
            value = data.get(name)
            setattr(model, name, None if value is None else np.asarray(value, dtype=np.float64))
        model.kernel_gamma = float(data.get("kernel_gamma", 1.0))
        model.online_residual = OnlineResidualLayer.from_dict(data.get("online_residual"))
        pose_center = data.get("pose_support_center")
        pose_scale = data.get("pose_support_scale")
        pose_radius = data.get("pose_support_radius")
        model.pose_support_center = (
            None if pose_center is None else np.asarray(pose_center, dtype=np.float64)
        )
        model.pose_support_scale = (
            None if pose_scale is None else np.asarray(pose_scale, dtype=np.float64)
        )
        model.pose_support_radius = None if pose_radius is None else float(pose_radius)
        model.benchmark_refinement_rounds = int(data.get("benchmark_refinement_rounds", 0))
        if model.benchmark_refinement_rounds not in {0, 1}:
            raise ValueError("invalid physical-ray benchmark refinement count")
        if model.coefficients is None or model.coefficients.shape != (3, 2):
            raise ValueError("invalid physical-ray coefficient matrix")
        vectors = (
            model.cue_center,
            model.cue_scale,
            model.cue_lower,
            model.cue_upper,
            model.output_lower,
            model.output_upper,
        )
        if any(value is None or value.shape != (2,) for value in vectors):
            raise ValueError("invalid physical-ray model vectors")
        pose_values = (model.pose_support_center, model.pose_support_scale)
        if any(
            value is not None and value.shape != (len(_POSE_SUPPORT_INDICES),)
            for value in pose_values
        ):
            raise ValueError("invalid physical-ray pose-support vectors")
        if (model.pose_support_center is None) != (model.pose_support_scale is None):
            raise ValueError("incomplete physical-ray pose support")
        if model.pose_support_radius is not None and model.pose_support_radius <= 0.0:
            raise ValueError("invalid physical-ray pose-support radius")
        return model


PHYSICAL_RAY_FACTORIES: dict[str, Callable[[], CalibrationModel]] = {
    "ray-affine": lambda: PhysicalRayCalibrationModel(local_correction=False),
    "ray-local": lambda: PhysicalRayCalibrationModel(local_correction=True, residual_alpha=0.75),
    "ray-local-flex": lambda: PhysicalRayCalibrationModel(
        local_correction=True, residual_alpha=0.25
    ),
    "ray-local-dense": lambda: PhysicalRayCalibrationModel(
        local_correction=True, residual_alpha=0.05
    ),
}


def stabilized_screen_factories() -> dict[str, Callable[[], CalibrationModel]]:
    """Candidates whose inputs remain meaningful after RAW-ray stabilization."""
    from eyetracker.calibration.dense_appearance_model import (
        DENSE_APPEARANCE_FACTORIES,
    )

    return {**PHYSICAL_RAY_FACTORIES, **DENSE_APPEARANCE_FACTORIES}
