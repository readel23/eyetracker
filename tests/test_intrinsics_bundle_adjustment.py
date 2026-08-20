from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.calibration.automatic_intrinsics import IntrinsicsObservation
from eyetracker.calibration.intrinsics_bundle_adjustment import (
    fit_intrinsics_bundle_adjustment,
)
from eyetracker.vision.face_model import IRIS_DIAMETER_MM
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

_EYE_CORNER_ROWS = (3, 4, 5, 6)


def _synthetic_ba_observations(
    true_fx: float,
    true_fy: float,
    true_face_scale: float,
    *,
    depth_range_mm: float,
    noise_px: float = 0.2,
    seed: int = 0,
    with_iris: bool = True,
) -> list[IntrinsicsObservation]:
    """Real near/far depth diversity (unlike test_automatic_intrinsics.py's
    _weak_depth_observations, which deliberately models the OLD rotation-only
    regime) plus rotation, with a known ground-truth fx/fy/face_scale to
    recover -- the only way to trust a bundle-adjustment result on real data
    is to first prove it recovers a known answer on synthetic data.
    """
    matrix = np.asarray([[true_fx, 0.0, 640.0], [0.0, true_fy, 360.0], [0.0, 0.0, 1.0]])
    model = SolvePnPHeadPoseEstimator.MODEL_POINTS
    # Matches the solver's own assumption (intrinsics_bundle_adjustment
    # ._scaled_model_points): a single uniform face_scale over all 11
    # points. A non-uniform (rigid-canonical, eye-region-scaled) variant was
    # tried and reverted -- see intrinsics_bundle_adjustment.py's comment on
    # _scaled_model_points for the real-session regression that caused that.
    scaled_model = model * true_face_scale
    iris_centre = (
        np.asarray(
            [0.0, model[list(_EYE_CORNER_ROWS), 1].mean(), model[list(_EYE_CORNER_ROWS), 2].mean()]
        )
        * true_face_scale
    )
    half_iris = IRIS_DIAMETER_MM / 2.0  # fixed anatomical constant, not scaled by face size
    iris_endpoints = np.asarray(
        [iris_centre + [half_iris, 0.0, 0.0], iris_centre - [half_iris, 0.0, 0.0]]
    )
    rng = np.random.default_rng(seed)
    observations = []
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            rotation = np.radians(np.asarray([pitch, yaw, 1.5 * np.sin(row + column)]))
            distance = 620.0 + depth_range_mm * 0.5 * np.sin(row * 1.7 + column * 0.9)
            translation = np.asarray(
                [55.0 * np.sin(column), 38.0 * np.cos(row), distance]
            )
            points, _ = cv2.projectPoints(scaled_model, rotation, translation, matrix, np.zeros(5))
            points = points.reshape(-1, 2) + rng.normal(0.0, noise_px, (len(scaled_model), 2))
            facial_rotation, _ = cv2.Rodrigues(rotation)
            if with_iris:
                iris_2d, _ = cv2.projectPoints(
                    iris_endpoints, rotation, translation, matrix, np.zeros(5)
                )
                iris_2d = iris_2d.reshape(-1, 2)
                iris_diameter = float(np.linalg.norm(iris_2d[0] - iris_2d[1]))
                iris_diameter += rng.normal(0.0, noise_px * 0.5)
            else:
                iris_diameter = float("nan")
            observations.append(
                IntrinsicsObservation(
                    points,
                    (1280, 720),
                    float(yaw),
                    float(pitch),
                    np.mean(points, axis=0) / np.asarray([1280.0, 720.0]),
                    facial_rotation,
                    iris_diameter,
                    float(distance),
                )
            )
    return observations


def test_bundle_adjustment_recovers_known_focal_length_and_face_scale_with_real_depth() -> None:
    observations = _synthetic_ba_observations(
        true_fx=1400.0, true_fy=1400.0, true_face_scale=1.10, depth_range_mm=70.0
    )

    result = fit_intrinsics_bundle_adjustment(observations, (1280, 720))

    assert result.converged
    assert result.matrix[0, 0] == pytest.approx(1400.0, rel=0.02)
    assert result.matrix[1, 1] == pytest.approx(1400.0, rel=0.02)
    assert result.face_scale == pytest.approx(1.10, abs=0.02)
    assert result.rigid_rms_px < 1.0
    assert result.iris_observation_count == len(observations)


def test_bundle_adjustment_requires_iris_evidence() -> None:
    observations = _synthetic_ba_observations(
        true_fx=1400.0, true_fy=1400.0, true_face_scale=1.0, depth_range_mm=70.0, with_iris=False
    )

    with pytest.raises(ValueError, match="iris evidence"):
        fit_intrinsics_bundle_adjustment(observations, (1280, 720))


def test_bundle_adjustment_rejects_too_few_observations() -> None:
    observations = _synthetic_ba_observations(
        true_fx=1400.0, true_fy=1400.0, true_face_scale=1.0, depth_range_mm=70.0
    )[:10]

    with pytest.raises(ValueError, match="at least 20"):
        fit_intrinsics_bundle_adjustment(observations, (1280, 720))


def test_bundle_adjustment_face_scale_matches_a_second_true_value() -> None:
    """One recovery test proves the solver can hit a target; a second,
    different target rules out a lucky coincidence at one specific value.
    """
    observations = _synthetic_ba_observations(
        true_fx=1550.0, true_fy=1480.0, true_face_scale=0.88, depth_range_mm=65.0, seed=7
    )

    result = fit_intrinsics_bundle_adjustment(observations, (1280, 720))

    assert result.matrix[0, 0] == pytest.approx(1550.0, rel=0.02)
    assert result.matrix[1, 1] == pytest.approx(1480.0, rel=0.02)
    assert result.face_scale == pytest.approx(0.88, abs=0.02)
