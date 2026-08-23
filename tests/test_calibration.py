from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from eyetracker.calibration.bias_model import ScreenBiasCalibrationModel
from eyetracker.calibration.dense_appearance_model import DenseAppearanceCalibrationModel
from eyetracker.calibration.features import (
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    select_model_features,
)
from eyetracker.calibration.mlp_model import MLPCalibrationModel
from eyetracker.calibration.model import (
    PolynomialRidgeCalibrationModel,
    calibration_model_from_dict,
)
from eyetracker.calibration.points import (
    CalibrationTarget,
    calibration_targets,
    dense_calibration_targets,
    final_validation_targets,
    rescue_validation_targets,
    validation_targets,
)
from eyetracker.calibration.profile import (
    CalibrationMetrics,
    CalibrationProfileStore,
    calibration_context_fingerprint,
)
from eyetracker.calibration.ray_model import PhysicalRayCalibrationModel
from eyetracker.calibration.rbf_model import RBFCalibrationModel
from eyetracker.calibration.session import CalibrationSession, CollectionPhase
from eyetracker.calibration.validation import (
    ValidationObservation,
    ValidationSession,
    calculate_validation_metrics,
    paired_holdout_error_changes,
)
from eyetracker.config import ScreenConfig
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.gaze.personal_calibration import PersonalGazeRayCorrector
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector
from eyetracker.gaze.ray_corrector import ChainedRayCorrector
from eyetracker.screen.geometry import MonitorGeometry, ScreenPoint
from eyetracker.vision.models import FaceObservation, HeadPose, PipelineMetrics, VisionResult


def _monitor() -> MonitorGeometry:
    return MonitorGeometry.from_config(ScreenConfig())


def _metrics() -> CalibrationMetrics:
    return CalibrationMetrics(10.0, 9.0, 18.0, 2.7, 2.4, 4.9, 0.25, 7)


def test_calibration_metrics_accepts_all_depth_translation_diagnostics() -> None:
    metrics = replace(
        _metrics(),
        translation_near_error_px=21.0,
        translation_far_error_px=24.0,
        translation_coverage_z_mm=83.0,
    )

    assert metrics.translation_near_error_px == 21.0
    assert metrics.translation_far_error_px == 24.0
    assert metrics.translation_coverage_z_mm == 83.0


def test_calibration_context_fingerprints_checkpoint_contents(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"checkpoint A")
    first = calibration_context_fingerprint(0, 1280, 720, checkpoint, None)
    first_stat = checkpoint.stat()

    checkpoint.write_bytes(b"checkpoint B")
    # Preserve the timestamp and byte count to prove the content hash is the
    # discriminator rather than incidental filesystem metadata.
    os.utime(checkpoint, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
    second = calibration_context_fingerprint(0, 1280, 720, checkpoint, None)

    assert first["gaze_model"]["size"] == second["gaze_model"]["size"]
    assert first["gaze_model"]["mtime_ns"] == second["gaze_model"]["mtime_ns"]
    assert first["gaze_model"]["sha256"] != second["gaze_model"]["sha256"]


def _vision_result(sequence: int, *, blink: bool = False, confidence: float = 0.9) -> VisionResult:
    vector = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    ray = GazeRay(np.asarray([0.0, 0.0, 600.0]), vector)
    point = ScreenPoint(960.0, 540.0, 0.0, 0.0, 600.0, True, True).with_calibration(
        950.0, 530.0, _monitor()
    )
    face = FaceObservation(np.zeros((478, 3)), np.zeros((478, 3)), 1.0)
    return VisionResult(
        sequence=sequence,
        timestamp_unix=time.time(),
        source_bgr=np.zeros((4, 4, 3), dtype=np.uint8),
        annotated_bgr=np.zeros((4, 4, 3), dtype=np.uint8),
        face=face,
        head_pose=HeadPose(tz=600.0, confidence=1.0),
        left_eye=None,
        right_eye=None,
        gaze=GazePrediction(0.0, 0.0, vector, confidence, ray, 1.0, "fake"),
        screen_point=point,
        calibration_features=np.ones(len(FEATURE_NAMES), dtype=np.float64),
        blink=blink,
        blink_state="closed" if blink else "open",
        confidence=confidence,
        gaze_valid=not blink and confidence >= 0.15,
        metrics=PipelineMetrics(1.0, 2.0, 3.0, 30.0),
    )


def test_ridge_model_learns_affine_screen_mapping_and_round_trips() -> None:
    rng = np.random.default_rng(42)
    features = rng.normal(size=(240, len(FEATURE_NAMES)))
    selected_features = select_model_features(features)
    coefficients = rng.normal(size=(len(MODEL_FEATURE_NAMES), 2))
    targets = selected_features @ coefficients + np.asarray([960.0, 540.0])
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-8)
    model.fit(features, targets)

    predicted = model.predict(features[:10])
    assert np.max(np.abs(predicted - targets[:10])) < 1e-5
    restored = PolynomialRidgeCalibrationModel.from_dict(model.to_dict())
    assert restored.predict(features[0]) == pytest.approx(targets[0], abs=1e-5)


def test_personal_mapper_ignores_unidentifiable_camera_geometry_features() -> None:
    rng = np.random.default_rng(123)
    features = rng.normal(size=(120, len(FEATURE_NAMES)))
    targets = np.column_stack([500.0 + 300.0 * features[:, 0], 400.0 + 200.0 * features[:, 1]])
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1.0)
    model.fit(features, targets)
    changed = features[0].copy()
    for name, value in (
        ("head_x", 9000.0),
        ("head_y", -9000.0),
        ("head_z", 50.0),
        ("raw_screen_x_normalized", 8.0),
        ("raw_screen_y_normalized", -8.0),
    ):
        changed[FEATURE_NAMES.index(name)] = value

    assert model.feature_mean is not None
    assert model.feature_mean.shape == (len(MODEL_FEATURE_NAMES),)
    assert model.predict(changed) == pytest.approx(model.predict(features[0]))


def test_ridge_model_applies_conservative_online_bias() -> None:
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([500.0, 300.0], (20, 1))
    model = PolynomialRidgeCalibrationModel()
    model.fit(features, targets)

    before = model.predict(features[0])
    model.adapt(features[0], np.asarray([600.0, 300.0]), weight=0.15)
    after = model.predict(features[0])

    assert before[0] < after[0] < 600.0
    restored = PolynomialRidgeCalibrationModel.from_dict(model.to_dict())
    assert restored.predict(features[0]) == pytest.approx(after)


def test_physical_ray_model_learns_stabilized_projection_and_round_trips() -> None:
    rng = np.random.default_rng(20260812)
    target_points = np.asarray(
        [
            [120.0, 100.0],
            [960.0, 100.0],
            [1800.0, 100.0],
            [120.0, 540.0],
            [960.0, 540.0],
            [1800.0, 540.0],
            [120.0, 980.0],
            [960.0, 980.0],
            [1800.0, 980.0],
        ],
        dtype=np.float64,
    )
    targets = np.repeat(target_points, 8, axis=0)
    features = np.zeros((len(targets), len(FEATURE_NAMES)), dtype=np.float64)
    raw_x = FEATURE_NAMES.index("raw_screen_x_normalized")
    raw_y = FEATURE_NAMES.index("raw_screen_y_normalized")
    # Deliberately biased physical projection plus small frame noise.
    features[:, raw_x] = (targets[:, 0] - 70.0) / 1760.0
    features[:, raw_y] = (targets[:, 1] + 45.0) / 990.0
    features[:, [raw_x, raw_y]] += rng.normal(0.0, 0.0005, size=(len(targets), 2))
    # Huge changes in appearance features must not affect this model. Pose
    # features now act only as an explicit support guard for local residuals.
    changed = features[0].copy()
    changed[28:] = rng.normal(0.0, 1000.0, size=len(FEATURE_NAMES) - 28)

    model = PhysicalRayCalibrationModel(local_correction=True)
    model.fit(features, targets)

    assert np.median(np.linalg.norm(model.predict(features) - targets, axis=1)) < 3.0
    assert model.predict(changed) == pytest.approx(model.predict(features[0]), abs=1e-9)
    restored = calibration_model_from_dict(model.to_dict())
    assert isinstance(restored, PhysicalRayCalibrationModel)
    np.testing.assert_allclose(restored.training_cues, model.training_cues)
    np.testing.assert_allclose(restored.training_targets, model.training_targets)
    np.testing.assert_allclose(restored.training_weights, model.training_weights)
    assert restored.predict(features[0]) == pytest.approx(model.predict(features[0]))
    assert model.affine_alpha is not None
    assert restored.affine_alpha == pytest.approx(model.affine_alpha)


def test_physical_ray_model_adaptation_is_local() -> None:
    target_points = np.asarray(
        [[x, y] for y in (100.0, 540.0, 980.0) for x in (120.0, 960.0, 1800.0)]
    )
    targets = np.repeat(target_points, 3, axis=0)
    features = np.zeros((len(targets), len(FEATURE_NAMES)), dtype=np.float64)
    features[:, FEATURE_NAMES.index("raw_screen_x_normalized")] = targets[:, 0] / 1920.0
    features[:, FEATURE_NAMES.index("raw_screen_y_normalized")] = targets[:, 1] / 1080.0
    model = PhysicalRayCalibrationModel()
    model.fit(features, targets)
    near = features[0]
    far = features[-1]
    near_before = model.predict(near)
    far_before = model.predict(far)

    model.adapt(near, near_before + np.asarray([90.0, 0.0]), weight=0.5)

    near_shift = model.predict(near)[0] - near_before[0]
    far_shift = model.predict(far)[0] - far_before[0]
    assert near_shift > 20.0
    assert abs(far_shift) < near_shift * 0.2


def test_screen_bias_wrapper_round_trips_and_preserves_adaptation_coordinates() -> None:
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([500.0, 300.0], (20, 1))
    base = PolynomialRidgeCalibrationModel()
    base.fit(features, targets)
    model = ScreenBiasCalibrationModel(base, np.asarray([24.0, -17.0]))

    assert model.predict(features[0]) == pytest.approx([524.0, 283.0])
    model.adapt(features[0], np.asarray([624.0, 283.0]), weight=0.15)
    adapted = model.predict(features[0])
    assert 524.0 < adapted[0] < 624.0

    restored = calibration_model_from_dict(model.to_dict())
    assert restored.predict(features[0]) == pytest.approx(adapted)


def test_screen_bias_allows_large_offset_for_fresh_confirmation() -> None:
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([500.0, 300.0], (20, 1))
    base = PolynomialRidgeCalibrationModel()
    base.fit(features, targets)

    model = ScreenBiasCalibrationModel(base, np.asarray([80.0, -190.0]))

    assert model.predict(features[0]) - base.predict(features[0]) == pytest.approx([80.0, -190.0])


def test_online_click_correction_is_local_in_feature_space() -> None:
    rng = np.random.default_rng(27)
    features = rng.normal(size=(80, len(FEATURE_NAMES)))
    targets = np.column_stack((features[:, 0] * 100 + 960, features[:, 1] * 80 + 540))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    near = features[0]
    far = features[1] + 8.0
    near_before = model.predict(near)
    far_before = model.predict(far)
    model.adapt(near, near_before + np.asarray([120.0, 0.0]), weight=0.15)
    near_shift = model.predict(near)[0] - near_before[0]
    far_shift = model.predict(far)[0] - far_before[0]
    assert near_shift > 10.0
    assert abs(far_shift) < near_shift * 0.1


def test_profile_only_loads_for_matching_monitor(tmp_path: Path) -> None:
    monitor = _monitor()
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([960.0, 540.0], (20, 1))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    store = CalibrationProfileStore(tmp_path / "profile.json")
    store.save(model, monitor, 180, _metrics())

    assert store.load(monitor) is not None
    loaded_metrics = store.load_metrics(monitor)
    assert loaded_metrics is not None
    assert loaded_metrics.median_error_px == _metrics().median_error_px
    assert loaded_metrics.p95_error_mm == _metrics().p95_error_mm
    changed = MonitorGeometry.from_config(ScreenConfig(physical_width_mm=600.0))
    assert store.load(changed) is None
    assert store.load_metrics(changed) is None


def test_profile_only_loads_for_matching_camera_and_model_context(tmp_path: Path) -> None:
    monitor = _monitor()
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([960.0, 540.0], (20, 1))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    store = CalibrationProfileStore(tmp_path / "profile.json")
    context = {"camera_index": 0, "capture_width": 1280, "model": "baseline"}
    store.save(model, monitor, 20, context=context)

    assert store.load(monitor, context) is not None
    assert store.load(monitor, {**context, "camera_index": 1}) is None
    assert store.load(monitor, {**context, "model": "candidate"}) is None


def test_profile_round_trips_physical_ray_corrector(tmp_path: Path) -> None:
    monitor = _monitor()
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([960.0, 540.0], (20, 1))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    coefficients = np.arange(18, dtype=np.float64).reshape(9, 2) * 0.01
    corrector = PoseConsistentRayCorrector(
        np.zeros(4),
        np.ones(4),
        np.full(4, -2.0),
        np.full(4, 2.0),
        coefficients,
    )
    store = CalibrationProfileStore(tmp_path / "ray-profile.json")
    store.save(model, monitor, 20, ray_corrector=corrector)

    restored = store.load_ray_corrector(monitor)
    assert restored is not None
    np.testing.assert_allclose(restored.coefficients, coefficients)
    assert (
        store.load_ray_corrector(MonitorGeometry.from_config(ScreenConfig(physical_width_mm=600.0)))
        is None
    )


def test_profile_round_trips_ordered_ray_correction_chain(tmp_path: Path) -> None:
    monitor = _monitor()
    features = np.zeros((20, len(FEATURE_NAMES)), dtype=np.float64)
    targets = np.tile([960.0, 540.0], (20, 1))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    personal = PersonalGazeRayCorrector(
        1,
        np.zeros(2),
        np.ones(2),
        np.full(2, -2.0),
        np.full(2, 2.0),
        np.asarray([[0.1, -0.2], [1.0, 0.0], [0.0, 1.0]]),
        1.0,
    )
    pose = PoseConsistentRayCorrector(
        np.zeros(4),
        np.ones(4),
        np.full(4, -2.0),
        np.full(4, 2.0),
        np.zeros((9, 2)),
    )
    store = CalibrationProfileStore(tmp_path / "chain-profile.json")
    store.save(
        model,
        monitor,
        20,
        ray_corrector=ChainedRayCorrector((personal, pose)),
    )

    restored = store.load_ray_corrector(monitor)

    assert isinstance(restored, ChainedRayCorrector)
    assert len(restored.stages) == 2
    assert isinstance(restored.stages[0], PersonalGazeRayCorrector)
    assert isinstance(restored.stages[1], PoseConsistentRayCorrector)


def test_profile_round_trips_rbf_model(tmp_path: Path) -> None:
    monitor = _monitor()
    rng = np.random.default_rng(9)
    features = rng.normal(size=(24, len(FEATURE_NAMES)))
    targets = rng.uniform([0.0, 0.0], [1920.0, 1080.0], size=(24, 2))
    model = RBFCalibrationModel(alpha=2.0)
    model.fit(features, targets)
    store = CalibrationProfileStore(tmp_path / "rbf-profile.json")
    store.save(model, monitor, 24)

    restored = store.load(monitor)
    assert isinstance(restored, RBFCalibrationModel)
    assert restored.predict(features[0]) == pytest.approx(model.predict(features[0]))


def test_profile_round_trips_mlp_model(tmp_path: Path) -> None:
    monitor = _monitor()
    rng = np.random.default_rng(19)
    features = rng.normal(size=(40, len(FEATURE_NAMES)))
    targets = rng.uniform([0.0, 0.0], [1920.0, 1080.0], size=(40, 2))
    model = MLPCalibrationModel(hidden_units=8, epochs=20)
    model.fit(features, targets)
    store = CalibrationProfileStore(tmp_path / "mlp-profile.json")
    store.save(model, monitor, 40)

    restored = store.load(monitor)
    assert isinstance(restored, MLPCalibrationModel)
    assert restored.predict(features[0]) == pytest.approx(model.predict(features[0]))


def test_target_sets_use_distinct_validation_locations() -> None:
    monitor = _monitor()
    calibration = calibration_targets(monitor)
    dense = dense_calibration_targets(monitor)
    validation = validation_targets(monitor)
    final_validation = final_validation_targets(monitor)
    rescue_validation = rescue_validation_targets(monitor)
    assert len(calibration) == 9
    assert len(dense) == 25
    assert len(validation) == 7
    assert len(final_validation) == 7
    assert len(rescue_validation) == 7
    assert calibration[0].region == "center"
    assert dense[0].region == "center"
    assert len({(point.x, point.y) for point in dense}) == 25
    calibration_positions = {(point.x, point.y) for point in calibration}
    validation_positions = {(point.x, point.y) for point in validation}
    final_positions = {(point.x, point.y) for point in final_validation}
    rescue_positions = {(point.x, point.y) for point in rescue_validation}
    assert calibration_positions.isdisjoint(validation_positions)
    assert calibration_positions.isdisjoint(final_positions)
    assert validation_positions.isdisjoint(final_positions)
    assert calibration_positions.isdisjoint(rescue_positions)
    assert validation_positions.isdisjoint(rescue_positions)
    assert final_positions.isdisjoint(rescue_positions)


def test_dense_grid_edge_margin_is_physically_equal_on_both_axes() -> None:
    """A margin ratio applied identically to width and height is not the
    same physical distance from the edge on a non-square monitor -- reported
    live as the left/right dense-grid points visibly sitting further from
    the screen edge than the top/bottom ones. Both axes' nearest points
    should sit the same physical distance (mm) from their respective edges.
    """
    monitor = _monitor()
    dense = dense_calibration_targets(monitor)
    xs = sorted({point.x for point in dense})
    ys = sorted({point.y for point in dense})
    left_margin_mm = xs[0] / monitor.pixel_width * monitor.physical_width_mm
    right_margin_mm = (
        (monitor.pixel_width - xs[-1]) / monitor.pixel_width * monitor.physical_width_mm
    )
    top_margin_mm = ys[0] / monitor.pixel_height * monitor.physical_height_mm
    bottom_margin_mm = (
        (monitor.pixel_height - ys[-1]) / monitor.pixel_height * monitor.physical_height_mm
    )
    assert left_margin_mm == pytest.approx(right_margin_mm, abs=0.1)
    assert left_margin_mm == pytest.approx(top_margin_mm, abs=0.1)
    assert left_margin_mm == pytest.approx(bottom_margin_mm, abs=0.1)


def test_dense_appearance_model_round_trips_and_uses_target_balanced_anchors() -> None:
    monitor = _monitor()
    targets = dense_calibration_targets(monitor)
    feature_rows = []
    expected_rows = []
    raw_x = FEATURE_NAMES.index("raw_screen_x_normalized")
    raw_y = FEATURE_NAMES.index("raw_screen_y_normalized")
    appearance = FEATURE_NAMES.index("appearance_000")
    for index, target in enumerate(targets):
        for repeat in range(3):
            values = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            values[raw_x] = target.x / monitor.pixel_width + (repeat - 1) * 0.0005
            values[raw_y] = target.y / monitor.pixel_height - (repeat - 1) * 0.0005
            values[appearance + index] = 1.0
            feature_rows.append(values)
            expected_rows.append([target.x, target.y])
    features = np.asarray(feature_rows)
    expected = np.asarray(expected_rows)
    model = DenseAppearanceCalibrationModel(
        component_count=20, alpha=0.03, physical_blend_weight=0.20
    )
    model.fit(features, expected)

    prediction = model.predict(features)
    assert np.median(np.linalg.norm(prediction - expected, axis=1)) < 2.0
    restored = calibration_model_from_dict(model.to_dict())
    assert isinstance(restored, DenseAppearanceCalibrationModel)
    assert restored.physical_blend_weight == pytest.approx(0.20)
    assert restored.guard_model is not None
    np.testing.assert_allclose(restored.predict(features), prediction)


def test_calibration_session_rejects_blinks_and_accepts_good_samples() -> None:
    target = CalibrationTarget(100.0, 200.0, "test")
    session = CalibrationSession(
        (target,), settle_seconds=0.1, collect_seconds=0.1, min_samples_per_target=1
    )
    started = time.monotonic()
    session.update(None, started + 0.2)
    session.update(_vision_result(1, blink=True), started + 0.21)
    session.update(_vision_result(2), started + 0.22)
    session.update(None, started + 0.4)

    assert session.phase is CollectionPhase.COMPLETE
    assert session.rejected_samples == 1
    assert len(session.samples) == 1
    assert session.samples[0].target_x == 100.0


def test_calibration_session_uses_the_pipeline_confidence_floor() -> None:
    target = CalibrationTarget(100.0, 200.0, "test")
    session = CalibrationSession(
        (target,), settle_seconds=0.0, collect_seconds=0.0, min_samples_per_target=1
    )
    started = time.monotonic()
    session.update(None, started)
    session.update(_vision_result(1, confidence=0.06), started + 0.01)

    assert session.phase is CollectionPhase.COMPLETE
    assert len(session.samples) == 1


def test_calibration_session_subsamples_adjacent_frames() -> None:
    target = CalibrationTarget(100.0, 200.0, "test")
    session = CalibrationSession(
        (target,),
        settle_seconds=0.01,
        collect_seconds=1.0,
        min_samples_per_target=2,
        minimum_sample_interval_seconds=0.05,
    )
    started = time.monotonic()
    session.update(None, started + 0.02)
    base_timestamp = time.time()
    session.update(replace(_vision_result(1), timestamp_unix=base_timestamp), started + 0.03)
    session.update(replace(_vision_result(2), timestamp_unix=base_timestamp + 0.01), started + 0.04)
    session.update(replace(_vision_result(3), timestamp_unix=base_timestamp + 0.06), started + 0.09)
    assert len(session.samples) == 2


def test_spatial_calibration_accepts_natural_head_motion_with_lower_weight() -> None:
    targets = (
        CalibrationTarget(960.0, 540.0, "center"),
        CalibrationTarget(160.0, 100.0, "top-left"),
    )
    session = CalibrationSession(
        targets,
        settle_seconds=0.01,
        collect_seconds=0.01,
        min_samples_per_target=1,
    )
    started = time.monotonic()
    base_timestamp = time.time()
    session.update(None, started + 0.02)
    center = replace(
        _vision_result(1),
        timestamp_unix=base_timestamp,
        head_pose=HeadPose(yaw=1.0, pitch=-9.0, roll=2.0, tz=600.0, confidence=1.0),
    )
    session.update(center, started + 0.04)
    assert session.neutral_pose == pytest.approx([1.0, -9.0, 2.0])

    session.update(None, started + 0.06)
    moved = replace(
        _vision_result(2),
        timestamp_unix=base_timestamp + 0.05,
        head_pose=HeadPose(yaw=9.0, pitch=-9.0, roll=2.0, tz=600.0, confidence=1.0),
    )
    session.update(moved, started + 0.08)
    assert session.pose_rejected_samples == 0
    assert session.phase is CollectionPhase.COMPLETE
    assert len(session.samples) == 2
    assert session.samples[1].weight < session.samples[0].weight


def test_spatial_calibration_rejects_only_extreme_pose() -> None:
    target = CalibrationTarget(960.0, 540.0, "center")
    session = CalibrationSession(
        (target,),
        settle_seconds=0.01,
        collect_seconds=0.01,
        min_samples_per_target=1,
        neutral_pose=np.asarray([1.0, -9.0, 2.0]),
    )
    started = time.monotonic()
    base_timestamp = time.time()
    session.update(None, started + 0.02)
    extreme = replace(
        _vision_result(1),
        timestamp_unix=base_timestamp,
        head_pose=HeadPose(yaw=45.0, pitch=-9.0, roll=2.0, tz=600.0, confidence=1.0),
    )
    session.update(extreme, started + 0.04)
    assert session.pose_rejected_samples == 1
    assert not session.samples

    natural = replace(
        _vision_result(2),
        timestamp_unix=base_timestamp + 0.05,
        head_pose=HeadPose(yaw=8.0, pitch=-7.0, roll=3.0, tz=600.0, confidence=1.0),
    )
    session.update(natural, started + 0.08)
    assert session.phase is CollectionPhase.COMPLETE


def test_validation_measures_unfiltered_calibration_coordinate() -> None:
    target = CalibrationTarget(950.0, 530.0, "test")
    session = ValidationSession(
        (target,), settle_seconds=0.01, collect_seconds=0.01, min_samples_per_target=1
    )
    started = time.monotonic()
    session.update(None, started + 0.02)
    result = _vision_result(1)
    assert result.screen_point is not None
    lagging = result.screen_point.with_filter(300.0, 200.0, _monitor())
    session.update(replace(result, screen_point=lagging), started + 0.04)

    assert session.complete
    assert session.observations[0].predicted_x == pytest.approx(950.0)
    assert session.observations[0].predicted_y == pytest.approx(530.0)
    assert session.geometry_samples[0].timestamp_unix == result.timestamp_unix
    assert session.geometry_samples[0].displayed_x == pytest.approx(300.0)
    assert session.geometry_samples[0].displayed_y == pytest.approx(200.0)


def test_validation_uses_the_pipeline_confidence_floor() -> None:
    target = CalibrationTarget(950.0, 530.0, "test")
    session = ValidationSession(
        (target,), settle_seconds=0.0, collect_seconds=0.0, min_samples_per_target=1
    )
    started = time.monotonic()
    session.update(None, started)
    session.update(_vision_result(1, confidence=0.06), started + 0.01)

    assert session.complete
    assert len(session.observations) == 1


def test_validation_default_settle_excludes_normal_saccade_transition() -> None:
    target = CalibrationTarget(960.0, 540.0, "center")

    session = ValidationSession((target,))

    assert session.settle_seconds >= 0.50


def test_validation_records_continuous_settling_without_spatial_holdout_leakage() -> None:
    targets = (
        CalibrationTarget(400.0, 300.0, "first"),
        CalibrationTarget(1400.0, 800.0, "second"),
    )
    session = ValidationSession(
        targets,
        settle_seconds=0.05,
        collect_seconds=0.01,
        min_samples_per_target=1,
    )
    started = time.monotonic()
    base_timestamp = time.time()

    settling_first = replace(_vision_result(1), timestamp_unix=base_timestamp)
    session.update(settling_first, started + 0.01)
    session.update(None, started + 0.06)
    collecting_first = replace(_vision_result(2), timestamp_unix=base_timestamp + 0.06)
    session.update(collecting_first, started + 0.08)
    settling_second = replace(_vision_result(3), timestamp_unix=base_timestamp + 0.09)
    session.update(settling_second, started + 0.09)

    assert [frame.phase for frame in session.temporal_frames] == [
        "settling",
        "collecting",
        "settling",
    ]
    assert [frame.target.region for frame in session.temporal_frames] == [
        "first",
        "first",
        "second",
    ]
    assert len(session.geometry_samples) == 1
    assert session.geometry_samples[0].target.region == "first"


def test_default_calibration_target_finishes_quickly_at_moderate_confidence() -> None:
    target = CalibrationTarget(100.0, 200.0, "test")
    session = CalibrationSession((target,))
    started = time.monotonic()
    session.update(None, started + 0.36)
    base_timestamp = time.time()
    for index in range(12):
        result = replace(
            _vision_result(index + 1, confidence=0.10),
            timestamp_unix=base_timestamp + index * 0.04,
        )
        session.update(result, started + 0.40 + index * 0.04)
    session.update(None, started + 1.30)

    assert session.phase is CollectionPhase.COMPLETE
    assert len(session.samples) == 12


def test_validation_reports_pixel_physical_and_angular_error() -> None:
    monitor = _monitor()
    target = CalibrationTarget(960.0, 540.0, "center")
    observations = [ValidationObservation(target, 1060.0, 540.0, 600.0)]
    metrics = calculate_validation_metrics(observations, monitor)

    assert metrics.mean_error_px == pytest.approx(100.0)
    assert metrics.mean_error_mm == pytest.approx(100.0 * monitor.mm_per_pixel_x)
    assert metrics.mean_angular_error_deg > 0.0


def test_validation_angular_error_includes_camera_z_offset() -> None:
    monitor = MonitorGeometry.from_config(
        ScreenConfig(camera_placement="custom", camera_offset_z_mm=100.0)
    )
    target = CalibrationTarget(960.0, 540.0, "center")
    observations = [ValidationObservation(target, 1060.0, 540.0, 600.0)]

    metrics = calculate_validation_metrics(observations, monitor)

    error_mm = 100.0 * monitor.mm_per_pixel_x
    assert metrics.mean_angular_error_deg == pytest.approx(np.degrees(np.arctan2(error_mm, 700.0)))


def test_paired_holdout_comparison_cancels_target_difficulty() -> None:
    """Two summary scores waste most of what a 7-9 point holdout carries.

    Target-to-target difficulty dominates both summaries, so an unpaired
    comparison only cancels it by luck. Bootstrapped over the recorded
    sessions the paired per-target difference has a 10-90% sampling band of
    0.09 of the baseline median against 0.22 unpaired (docs/RESEARCH_LOG.md).
    """
    targets = [CalibrationTarget(float(x), 500.0, f"t{x}") for x in (100, 600, 1100, 1600)]
    # Wildly different per-target difficulty, and a uniform 6 px degradation.
    baseline = [
        ValidationObservation(target, target.x + offset, 500.0, 600.0)
        for target, offset in zip(targets, (5.0, 40.0, 12.0, 90.0), strict=True)
    ]
    candidate = [
        ValidationObservation(target, target.x + offset, 500.0, 600.0)
        for target, offset in zip(targets, (11.0, 46.0, 18.0, 96.0), strict=True)
    ]

    changes = paired_holdout_error_changes(baseline, candidate)

    assert changes.tolist() == pytest.approx([6.0, 6.0, 6.0, 6.0])


def test_paired_holdout_comparison_drops_targets_only_one_model_scored() -> None:
    first = CalibrationTarget(100.0, 500.0, "shared")
    second = CalibrationTarget(600.0, 500.0, "candidate-only")
    baseline = [ValidationObservation(first, 110.0, 500.0, 600.0)]
    candidate = [
        ValidationObservation(first, 105.0, 500.0, 600.0),
        ValidationObservation(second, 690.0, 500.0, 600.0),
    ]

    assert paired_holdout_error_changes(baseline, candidate).tolist() == pytest.approx([-5.0])
