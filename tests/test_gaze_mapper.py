from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.blend_model import (
    AppearanceRidgeBlendCalibrationModel,
    GazeBlendCalibrationModel,
)
from eyetracker.calibration.expression_model import ExpressionRobustCalibrationModel
from eyetracker.calibration.features import APPEARANCE_FEATURE_NAMES, FEATURE_NAMES
from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.local_appearance_model import LocalAppearanceCalibrationModel
from eyetracker.calibration.model import calibration_model_from_dict


def _feature(target_x: float, target_y: float, noise: float = 0.0) -> np.ndarray:
    horizontal = (target_x / 2560.0 - 0.5) * 2.0
    vertical = (target_y / 1440.0 - 0.5) * 2.0
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    values[FEATURE_NAMES.index("gaze_yaw")] = (
        np.degrees(np.arctan(0.47 * horizontal + 0.025 * vertical)) + noise
    )
    values[FEATURE_NAMES.index("gaze_pitch")] = (
        np.degrees(np.arctan(0.31 * vertical - 0.018 * horizontal)) - noise * 0.4
    )
    values[FEATURE_NAMES.index("left_iris_x")] = 0.5 + 0.13 * horizontal + noise * 0.001
    values[FEATURE_NAMES.index("right_iris_x")] = 0.5 + 0.12 * horizontal - noise * 0.001
    values[FEATURE_NAMES.index("left_iris_y")] = -0.04 + 0.11 * vertical + noise * 0.001
    values[FEATURE_NAMES.index("right_iris_y")] = -0.03 + 0.10 * vertical - noise * 0.001
    values[FEATURE_NAMES.index("left_iris_lid_y")] = -0.08 + 0.10 * vertical
    values[FEATURE_NAMES.index("right_iris_lid_y")] = -0.09 + 0.095 * vertical
    values[FEATURE_NAMES.index("left_eye_openness")] = 0.20 + noise * 0.002
    values[FEATURE_NAMES.index("right_eye_openness")] = 0.19 - noise * 0.002
    return values


def _calibration_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260811)
    points = np.asarray([(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)])
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for point_index, point in enumerate(points):
        for frame in range(16):
            noise = float(rng.normal(0.0, 0.10))
            feature = _feature(point[0], point[1], noise)
            # Deliberately correlate head pose and face position with target.
            # A 21-feature regression learns these shortcuts and explodes when
            # the correlation changes; the robust gaze mapper must ignore them.
            horizontal = point[0] / 2560.0 - 0.5
            feature[FEATURE_NAMES.index("head_yaw")] = horizontal * 28.0
            feature[FEATURE_NAMES.index("head_pitch")] = (point[1] / 1440.0 - 0.5) * 20.0
            feature[FEATURE_NAMES.index("face_center_x_normalized")] = horizontal * 0.2
            if point_index == 8 and frame == 0:
                feature[FEATURE_NAMES.index("gaze_yaw")] += 25.0
            features.append(feature)
            targets.append(point)
    return np.asarray(features), np.asarray(targets), np.ones(len(features))


@pytest.mark.parametrize(
    ("mode", "local"),
    (("neural", False), ("neural", True), ("fused", True), ("iris", True)),
)
def test_robust_gaze_mapper_is_accurate_and_round_trips(mode: str, local: bool) -> None:
    features, targets, weights = _calibration_data()
    model = RobustGazeCalibrationModel(mode, local)
    model.fit(features, targets, weights)
    probes = np.asarray(
        [
            _feature(640.0, 360.0),
            _feature(1920.0, 360.0),
            _feature(640.0, 1080.0),
            _feature(1920.0, 1080.0),
            _feature(1280.0, 720.0),
        ]
    )
    expected = np.asarray(
        [[640.0, 360.0], [1920.0, 360.0], [640.0, 1080.0], [1920.0, 1080.0], [1280.0, 720.0]]
    )
    predicted = model.predict(probes)

    assert np.max(np.linalg.norm(predicted - expected, axis=1)) < 30.0
    restored = RobustGazeCalibrationModel.from_dict(model.to_dict())
    assert restored.predict(probes) == pytest.approx(predicted)


def test_head_pose_and_eye_openness_cannot_move_robust_prediction() -> None:
    features, targets, weights = _calibration_data()
    model = RobustGazeCalibrationModel("fused", local_correction=True)
    model.fit(features, targets, weights)
    normal = _feature(1280.0, 720.0)
    changed = normal.copy()
    changed[FEATURE_NAMES.index("head_yaw")] = 24.0
    changed[FEATURE_NAMES.index("head_pitch")] = -18.0
    changed[FEATURE_NAMES.index("head_roll")] = 15.0
    changed[FEATURE_NAMES.index("face_center_x_normalized")] = 0.25
    changed[FEATURE_NAMES.index("face_center_y_normalized")] = -0.20
    changed[FEATURE_NAMES.index("left_eye_openness")] = 0.55
    changed[FEATURE_NAMES.index("right_eye_openness")] = 0.52
    changed[FEATURE_NAMES.index("left_iris_lid_y")] = -0.80
    changed[FEATURE_NAMES.index("right_iris_lid_y")] = 0.75

    assert model.predict(changed) == pytest.approx(model.predict(normal))


def test_geometric_iris_model_ignores_expression_shift_in_neural_angles() -> None:
    features, targets, weights = _calibration_data()
    model = RobustGazeCalibrationModel("iris", local_correction=True)
    model.fit(features, targets, weights)
    normal = _feature(1920.0, 360.0)
    wide_eyes = normal.copy()
    wide_eyes[FEATURE_NAMES.index("gaze_yaw")] += 7.0
    wide_eyes[FEATURE_NAMES.index("gaze_pitch")] -= 6.0
    wide_eyes[FEATURE_NAMES.index("left_eye_openness")] = 0.60
    wide_eyes[FEATURE_NAMES.index("right_eye_openness")] = 0.58
    wide_eyes[FEATURE_NAMES.index("left_iris_lid_y")] = -1.20
    wide_eyes[FEATURE_NAMES.index("right_iris_lid_y")] = -1.10

    assert model.predict(wide_eyes) == pytest.approx(model.predict(normal))


@pytest.mark.parametrize("primary_mode", ("neural", "appearance"))
def test_expression_guard_uses_iris_when_eye_aperture_is_out_of_range(
    primary_mode: str,
) -> None:
    features, targets, weights = _calibration_data()
    model = ExpressionRobustCalibrationModel(primary_mode)
    model.fit(features, targets, weights)
    normal = _feature(1920.0, 360.0)
    wide = normal.copy()
    wide[FEATURE_NAMES.index("gaze_yaw")] += 7.0
    wide[FEATURE_NAMES.index("gaze_pitch")] -= 6.0
    wide[FEATURE_NAMES.index("left_eye_openness")] = 0.52
    wide[FEATURE_NAMES.index("right_eye_openness")] = 0.50
    guarded = model.predict(wide)
    iris = model.iris.predict(wide)
    unguarded = model.primary.predict(wide)

    assert guarded == pytest.approx(iris)
    assert np.linalg.norm(guarded - np.asarray([1920.0, 360.0])) < 10.0
    assert np.linalg.norm(unguarded - model.predict(normal)) > 150.0
    restored = calibration_model_from_dict(model.to_dict())
    assert restored.predict(wide) == pytest.approx(guarded)


def test_appearance_mapper_uses_low_rank_personal_signal_and_round_trips() -> None:
    rng = np.random.default_rng(31)
    points = np.asarray([(x, y) for y in (144.0, 720.0, 1296.0) for x in (256.0, 1280.0, 2304.0)])
    appearance_start = FEATURE_NAMES.index(APPEARANCE_FEATURE_NAMES[0])
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for point in points:
        horizontal = (point[0] / 2560.0 - 0.5) * 2.0
        vertical = (point[1] / 1440.0 - 0.5) * 2.0
        for _ in range(12):
            feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            # Simulate an expression-biased final network head with no useful
            # target information, while the penultimate representation still
            # contains the two gaze factors.
            feature[FEATURE_NAMES.index("gaze_yaw")] = rng.normal(0.0, 0.03)
            feature[FEATURE_NAMES.index("gaze_pitch")] = rng.normal(0.0, 0.03)
            embedding = np.full(512, 0.04, dtype=np.float64)
            embedding[0] += 0.020 * horizontal + rng.normal(0.0, 0.0002)
            embedding[1] += 0.018 * vertical + rng.normal(0.0, 0.0002)
            feature[appearance_start:] = embedding
            features.append(feature)
            targets.append(point)
    values = np.asarray(features)
    expected = np.asarray(targets)
    weights = np.ones(len(values))
    model = RobustGazeCalibrationModel("appearance", local_correction=False)
    model.fit(values, expected, weights)
    predicted = model.predict(values)
    neural = RobustGazeCalibrationModel("neural", local_correction=False)
    neural.fit(values, expected, weights)

    appearance_error = np.median(np.linalg.norm(predicted - expected, axis=1))
    neural_error = np.median(np.linalg.norm(neural.predict(values) - expected, axis=1))
    assert appearance_error < 150.0
    assert appearance_error < neural_error * 0.4
    restored = RobustGazeCalibrationModel.from_dict(model.to_dict())
    assert restored.predict(values[:5]) == pytest.approx(predicted[:5])


def test_local_appearance_mapper_interpolates_target_centroids_and_round_trips() -> None:
    features, targets, weights = _calibration_data()
    appearance_start = FEATURE_NAMES.index(APPEARANCE_FEATURE_NAMES[0])
    for feature, target in zip(features, targets, strict=True):
        horizontal = (target[0] / 2560.0 - 0.5) * 2.0
        vertical = (target[1] / 1440.0 - 0.5) * 2.0
        embedding = np.full(512, 0.04, dtype=np.float64)
        embedding[0] += 0.020 * horizontal
        embedding[1] += 0.018 * vertical
        embedding[2] += 0.006 * horizontal * vertical
        feature[appearance_start:] = embedding
    model = LocalAppearanceCalibrationModel()
    model.fit(features, targets, weights)
    predicted = model.predict(features)

    assert np.median(np.linalg.norm(predicted - targets, axis=1)) < 5.0
    restored = calibration_model_from_dict(model.to_dict())
    assert restored.predict(features[:5]) == pytest.approx(predicted[:5])

    before = model.predict(features[0])
    model.adapt(features[0], before + np.asarray([80.0, -20.0]), weight=0.5)
    after = model.predict(features[0])
    assert after[0] > before[0]


def test_extreme_cues_are_bounded_instead_of_exploding() -> None:
    features, targets, weights = _calibration_data()
    model = RobustGazeCalibrationModel("neural", local_correction=False)
    model.fit(features, targets, weights)
    extreme = _feature(1280.0, 720.0)
    extreme[FEATURE_NAMES.index("gaze_yaw")] = 89.0
    extreme[FEATURE_NAMES.index("gaze_pitch")] = -89.0

    predicted = model.predict(extreme)

    assert np.all(np.isfinite(predicted))
    assert -200.0 <= predicted[0] <= 2760.0
    assert -200.0 <= predicted[1] <= 1640.0


def test_affine_appearance_blend_round_trips() -> None:
    features, targets, weights = _calibration_data()
    model = GazeBlendCalibrationModel(0.40)
    model.fit(features, targets, weights)
    probes = np.asarray(
        [
            _feature(640.0, 360.0),
            _feature(1920.0, 1080.0),
            _feature(1280.0, 720.0),
        ]
    )
    predicted = model.predict(probes)
    restored = calibration_model_from_dict(model.to_dict())

    assert restored.predict(probes) == pytest.approx(predicted)


def test_appearance_ridge_blend_round_trips() -> None:
    features, targets, weights = _calibration_data()
    model = AppearanceRidgeBlendCalibrationModel(0.40)
    model.fit(features, targets, weights)
    probes = np.asarray(
        [
            _feature(640.0, 360.0),
            _feature(1920.0, 1080.0),
            _feature(1280.0, 720.0),
        ]
    )
    predicted = model.predict(probes)
    restored = calibration_model_from_dict(model.to_dict())

    assert restored.predict(probes) == pytest.approx(predicted)
