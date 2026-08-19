from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from eyetracker.calibration.auto_geometry import (
    CameraGeometryEstimate,
    camera_geometry_is_plausible,
    estimate_camera_offset,
    evaluate_auto_geometry,
    should_accept_geometry,
)
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.geometry_store import AutomaticGeometryStore, GeometryContext


def _monitor() -> MonitorGeometry:
    return MonitorGeometry(
        1920,
        1080,
        531.0,
        299.0,
        np.asarray([0.0, -161.5, 0.0]),
    )


def _synthetic_samples(
    monitor: MonitorGeometry,
    true_offset: np.ndarray,
    *,
    seed: int = 42,
) -> list[CalibrationSample]:
    rng = np.random.default_rng(seed)
    samples: list[CalibrationSample] = []
    for target_x in np.linspace(150.0, 1770.0, 5):
        for target_y in np.linspace(100.0, 980.0, 4):
            target_x_mm, target_y_mm = monitor.pixels_to_millimeters(target_x, target_y)
            target = np.asarray([target_x_mm, target_y_mm, 0.0])
            for _ in range(3):
                origin = np.asarray(
                    [rng.normal(0.0, 18.0), rng.normal(0.0, 12.0), rng.normal(610.0, 25.0)]
                )
                direction = target - true_offset - origin
                direction /= np.linalg.norm(direction)
                direction += rng.normal(0.0, 0.0005, 3)
                direction /= np.linalg.norm(direction)
                samples.append(
                    CalibrationSample(
                        features=np.zeros(19),
                        target_x=target_x,
                        target_y=target_y,
                        weight=1.0,
                        confidence=1.0,
                        head_yaw=0.0,
                        head_pitch=0.0,
                        head_roll=0.0,
                        head_distance_mm=float(origin[2]),
                        gaze_origin=origin,
                        gaze_direction=direction,
                    )
                )
    return samples


def _metrics(median: float, p95: float) -> CalibrationMetrics:
    return CalibrationMetrics(
        mean_error_px=median,
        median_error_px=median,
        p95_error_px=p95,
        mean_error_mm=1.0,
        median_error_mm=1.0,
        p95_error_mm=2.0,
        mean_angular_error_deg=0.2,
        accepted_points=9,
    )


def test_camera_offset_is_recovered_from_calibration_rays() -> None:
    monitor = _monitor()
    true_offset = np.asarray([45.0, -205.0, 30.0])

    estimate = estimate_camera_offset(_synthetic_samples(monitor, true_offset), monitor)

    np.testing.assert_allclose(estimate.offset_mm[:2], true_offset[:2], atol=3.0)
    assert abs(estimate.offset_mm[2] - true_offset[2]) < 8.0
    assert estimate.sample_count == 60
    assert estimate.median_ray_residual_mm < 2.0


def test_camera_offset_estimation_rejects_a_burst_of_bad_rays() -> None:
    monitor = _monitor()
    true_offset = np.asarray([45.0, -205.0, 30.0])
    samples = _synthetic_samples(monitor, true_offset)
    rng = np.random.default_rng(7)
    for index in range(8):
        bad_direction = rng.normal(size=3)
        bad_direction[2] = -abs(bad_direction[2])
        bad_direction /= np.linalg.norm(bad_direction)
        samples[index] = replace(samples[index], gaze_direction=bad_direction)

    estimate = estimate_camera_offset(samples, monitor)

    np.testing.assert_allclose(estimate.offset_mm[:2], true_offset[:2], atol=8.0)
    assert abs(estimate.offset_mm[2] - true_offset[2]) < 15.0


def test_camera_offset_separates_crop_scale_and_personal_ray_bias() -> None:
    monitor = _monitor()
    true_offset = np.asarray([32.0, 18.0, 125.0])
    origin_scale = 1.22
    bias = euler_degrees_to_matrix(np.asarray([2.2, -1.6, 0.5]))
    rng = np.random.default_rng(91)
    samples: list[CalibrationSample] = []
    origins = (
        (-45.0, 0.0, 590.0),
        (45.0, 0.0, 590.0),
        (0.0, -35.0, 590.0),
        (0.0, 35.0, 590.0),
    )
    for target_x in np.linspace(220.0, 1700.0, 4):
        for target_y in np.linspace(140.0, 940.0, 3):
            target_mm = np.asarray([*monitor.pixels_to_millimeters(target_x, target_y), 0.0])
            for true_origin in origins:
                reported_origin = np.asarray(true_origin) / origin_scale
                true_direction = target_mm - true_offset - np.asarray(true_origin)
                true_direction /= np.linalg.norm(true_direction)
                reported_direction = bias.T @ true_direction
                reported_direction += rng.normal(0.0, 0.0003, 3)
                reported_direction /= np.linalg.norm(reported_direction)
                samples.append(
                    CalibrationSample(
                        features=np.zeros(19),
                        target_x=target_x,
                        target_y=target_y,
                        weight=1.0,
                        confidence=1.0,
                        head_yaw=0.0,
                        head_pitch=0.0,
                        head_roll=0.0,
                        head_distance_mm=float(reported_origin[2]),
                        gaze_origin=reported_origin,
                        gaze_direction=reported_direction,
                    )
                )

    estimate = estimate_camera_offset(samples, monitor)

    # Constant angular bias and lens X/Y remain weakly coupled even with
    # parallax, but the joint solver must keep the physical anchor close and
    # recover depth/crop scale instead of producing a monitor-edge fantasy.
    np.testing.assert_allclose(estimate.offset_mm[:2], true_offset[:2], atol=30.0)
    assert estimate.offset_mm[2] == pytest.approx(true_offset[2], abs=12.0)
    assert estimate.origin_scale == pytest.approx(origin_scale, abs=0.10)
    assert estimate.median_ray_residual_mm < 3.0


def test_geometry_is_accepted_only_when_held_out_score_improves_safely() -> None:
    baseline = _metrics(100.0, 200.0)

    assert should_accept_geometry(baseline, _metrics(85.0, 190.0))[0]
    assert not should_accept_geometry(baseline, _metrics(85.0, 220.0))[0]
    assert not should_accept_geometry(baseline, _metrics(99.0, 199.0))[0]


def test_geometry_allows_arbitrary_lens_placement_but_rejects_unstable_fit() -> None:
    monitor = _monitor()
    inside = CameraGeometryEstimate(np.asarray([20.0, 30.0, 0.0]), 60, 10.0, 20.0)
    deep = CameraGeometryEstimate(np.asarray([0.0, -170.0, -140.0]), 60, 10.0, 20.0)
    plausible = CameraGeometryEstimate(np.asarray([20.0, -170.0, 25.0]), 60, 10.0, 20.0)
    saturated_crop = CameraGeometryEstimate(
        np.asarray([20.0, -170.0, 25.0]),
        60,
        10.0,
        20.0,
        origin_scale=4.90,
    )
    unstable = CameraGeometryEstimate(
        np.asarray([20.0, -170.0, 25.0]),
        60,
        10.0,
        20.0,
        offset_stability_mm=90.0,
    )

    assert camera_geometry_is_plausible(inside, monitor)[0]
    assert camera_geometry_is_plausible(deep, monitor)[0]
    assert not camera_geometry_is_plausible(saturated_crop, monitor)[0]
    assert not camera_geometry_is_plausible(unstable, monitor)[0]
    assert camera_geometry_is_plausible(plausible, monitor)[0]


def test_auto_geometry_is_scored_on_independent_raw_ray_intersections() -> None:
    monitor = _monitor()
    true_offset = np.asarray([45.0, -205.0, 30.0])
    training = _synthetic_samples(monitor, true_offset, seed=11)
    held_out = _synthetic_samples(monitor, true_offset, seed=19)
    geometry_samples = [
        GeometryValidationSample(
            target=CalibrationTarget(sample.target_x, sample.target_y, "edge"),
            features=sample.features,
            gaze_origin=sample.gaze_origin,
            gaze_direction=sample.gaze_direction,
            confidence=sample.confidence,
            distance_mm=sample.head_distance_mm,
        )
        for sample in held_out
    ]
    exact_observations = [
        ValidationObservation(target, target.x, target.y, 610.0)
        for target in {sample.target for sample in geometry_samples}
    ]
    marker_model = object()

    evaluation = evaluate_auto_geometry(
        training,
        geometry_samples,
        exact_observations,
        monitor,
        marker_model,
    )

    assert evaluation.accepted
    assert evaluation.model is marker_model
    assert evaluation.metrics.median_error_px == 0.0
    assert evaluation.candidate_metrics.median_error_px < (
        evaluation.baseline_metrics.median_error_px * 0.25
    )
    np.testing.assert_allclose(evaluation.monitor.camera_offset_mm[:2], true_offset[:2], atol=4.0)
    # This solver never observes camera rotation (it is not part of the fit in
    # estimate_camera_offset), so the accepted candidate must carry an honest,
    # distinct provenance label rather than silently inheriting whatever the
    # input monitor's camera_geometry_source happened to be. See auto_geometry.py.
    assert evaluation.monitor.camera_geometry_source == "automatic-xyz-only"
    assert evaluation.monitor.camera_geometry_observations == evaluation.estimate.sample_count
    assert (
        evaluation.monitor.camera_geometry_residual_mm == evaluation.estimate.median_ray_residual_mm
    )
    np.testing.assert_array_equal(
        evaluation.monitor.camera_rotation_deg, monitor.camera_rotation_deg
    )


def test_auto_geometry_rejects_static_fit_that_disagrees_with_translation_probe() -> None:
    monitor = _monitor()
    true_offset = np.asarray([45.0, -205.0, 30.0])
    training = _synthetic_samples(monitor, true_offset, seed=11)
    held_out = _synthetic_samples(monitor, true_offset, seed=19)
    conflicting_probe = _synthetic_samples(monitor, np.asarray([420.0, 380.0, 450.0]), seed=23)
    geometry_samples = [
        GeometryValidationSample(
            target=CalibrationTarget(sample.target_x, sample.target_y, "edge"),
            features=sample.features,
            gaze_origin=sample.gaze_origin,
            gaze_direction=sample.gaze_direction,
            confidence=sample.confidence,
            distance_mm=sample.head_distance_mm,
        )
        for sample in held_out
    ]
    observations = [
        ValidationObservation(target, target.x, target.y, 610.0)
        for target in {sample.target for sample in geometry_samples}
    ]

    evaluation = evaluate_auto_geometry(
        training,
        geometry_samples,
        observations,
        monitor,
        object(),
        translation_probe_samples=conflicting_probe,
    )

    assert not evaluation.accepted
    assert "repeatable" in evaluation.reason


def test_automatic_geometry_store_is_scoped_to_camera_resolution_and_screen(tmp_path) -> None:
    store = AutomaticGeometryStore(tmp_path / "geometry.json")
    context = GeometryContext(2, 1280, 720, 1920, 1080, 531.0, 299.0)
    offset = np.asarray([31.0, -184.0, 12.0])
    rotation = np.asarray([1.5, -9.0, 0.5])
    gaze_bias = euler_degrees_to_matrix(np.asarray([2.0, -1.0, 0.5]))
    store.save(
        context,
        offset,
        camera_rotation_deg=rotation,
        origin_scale=1.24,
        gaze_bias_rotation=gaze_bias,
        position_trusted=True,
        baseline_median_error_px=120.0,
        candidate_median_error_px=90.0,
        baseline_p95_error_px=250.0,
        candidate_p95_error_px=220.0,
    )

    loaded = store.load(context)
    assert loaded is not None
    np.testing.assert_allclose(loaded.offset_mm, offset)
    np.testing.assert_allclose(loaded.camera_rotation_deg, rotation)
    assert loaded.origin_scale == pytest.approx(1.24)
    np.testing.assert_allclose(loaded.gaze_bias_rotation, gaze_bias, atol=1e-7)
    assert loaded.position_trusted
    assert store.load(GeometryContext(2, 1920, 1080, 1920, 1080, 531.0, 299.0)) is None
    changed_lens = GeometryContext(
        2,
        1280,
        720,
        1920,
        1080,
        531.0,
        299.0,
        camera_intrinsics_fingerprint="different-optical-model",
    )
    assert store.load(changed_lens) is None
    manual_mode = GeometryContext(
        2,
        1280,
        720,
        1920,
        1080,
        531.0,
        299.0,
        position_mode="manual",
    )
    assert store.load(manual_mode) is None


def test_rotation_only_geometry_does_not_claim_a_measured_position(tmp_path) -> None:
    store = AutomaticGeometryStore(tmp_path / "geometry.json")
    context = GeometryContext(0, 1280, 720, 2560, 1440, 598.0, 336.0)
    store.save(
        context,
        np.asarray([0.0, 180.0, 0.0]),
        camera_rotation_deg=np.asarray([0.0, 2.0, 0.0]),
        position_trusted=False,
        baseline_median_error_px=70.0,
        candidate_median_error_px=70.0,
        baseline_p95_error_px=123.0,
        candidate_p95_error_px=123.0,
    )

    loaded = store.load(context)

    assert loaded is not None
    assert not loaded.position_trusted


def test_v9_geometry_is_not_loaded_but_exposes_rotation_for_one_time_migration(
    tmp_path,
) -> None:
    path = tmp_path / "geometry.json"
    rotation = [-27.891, -28.125, 0.1]
    path.write_text(
        json.dumps(
            {
                "version": 9,
                "entries": {
                    "legacy": {
                        "camera_rotation_deg": rotation,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    store = AutomaticGeometryStore(path)
    context = GeometryContext(0, 1280, 720, 2560, 1440, 598.0, 336.0)

    assert store.load(context) is None
    [legacy_rotation] = store.legacy_v9_rotations()
    np.testing.assert_allclose(legacy_rotation, rotation)
