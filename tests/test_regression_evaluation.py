from __future__ import annotations

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from eyetracker.calibration.automatic_intrinsics import IntrinsicsObservation
from eyetracker.calibration.benchmark import BenchmarkMetrics
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel
from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.run_store import CalibrationRunStore
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample, TemporalValidationFrame
from eyetracker.evaluation.regression import compare_reports, evaluate_recorded_run, write_report
from eyetracker.gaze.binocular_iris import BinocularIrisRayCorrector
from eyetracker.recording.benchmark_history import BenchmarkHistoryStore
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.head_pose import HeadPoseEvidence, SolvePnPHeadPoseEstimator


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _intrinsics_observations(
    matrix: np.ndarray, distortion: np.ndarray
) -> list[IntrinsicsObservation]:
    observations = []
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            rotation = np.radians(np.asarray([pitch, yaw, np.sin(row + column)]))
            translation = np.asarray(
                [50.0 * np.sin(column), 35.0 * np.cos(row), 600.0 + 20.0 * np.sin(row + column)]
            )
            points, _ = cv2.projectPoints(
                SolvePnPHeadPoseEstimator.MODEL_POINTS,
                rotation,
                translation,
                matrix,
                distortion,
            )
            points = points.reshape(-1, 2)
            facial_rotation, _ = cv2.Rodrigues(rotation)
            observations.append(
                IntrinsicsObservation(
                    points,
                    (1280, 720),
                    yaw,
                    pitch,
                    np.mean(points, axis=0) / np.asarray([1280.0, 720.0]),
                    facial_rotation,
                )
            )
    return observations


def test_numeric_benchmark_separates_neural_raw_physical_and_final(tmp_path) -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.asarray([0.0, 160.0, 0.0]))
    samples = []
    temporal: list[TemporalValidationFrame] = []
    training_features = []
    training_targets = []
    previous_target = np.asarray([0.1 * monitor.pixel_width, 0.1 * monitor.pixel_height])
    for row, target_y in enumerate(np.linspace(0.1, 0.9, 3)):
        for column, target_x in enumerate(np.linspace(0.1, 0.9, 3)):
            target = CalibrationTarget(
                float(target_x * monitor.pixel_width),
                float(target_y * monitor.pixel_height),
                f"test-{row}-{column}",
            )
            target_point = np.asarray([target.x, target.y])
            midpoint = (previous_target + target_point) * 0.5
            for temporal_index in range(7):
                unfiltered = previous_target if temporal_index == 0 else target_point
                displayed = (
                    previous_target
                    if temporal_index == 0
                    else midpoint
                    if temporal_index == 1
                    else target_point
                )
                temporal.append(
                    TemporalValidationFrame(
                        target,
                        1700000100.0 + len(temporal) / 30.0,
                        float(unfiltered[0]),
                        float(unfiltered[1]),
                        float(displayed[0]),
                        float(displayed[1]),
                        "settling" if temporal_index < 4 else "collecting",
                        0.9,
                    )
                )
            previous_target = target_point
            x_mm, y_mm = monitor.pixels_to_millimeters(target.x, target.y)
            for repeat in range(4):
                origin = np.asarray(
                    [-18.0 + repeat * 12.0, -30.0 + row * 18.0, 590.0 + repeat * 8.0]
                )
                physical_direction = _unit(
                    np.asarray([x_mm, y_mm, 0.0]) - monitor.camera_offset_mm - origin
                )
                neural_raw = _unit(physical_direction + np.asarray([0.025, -0.012, 0.0]))
                features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                features[FEATURE_NAMES.index("gaze_yaw")] = target_x
                features[FEATURE_NAMES.index("gaze_pitch")] = target_y
                features[FEATURE_NAMES.index("head_yaw")] = -6.0 + repeat * 4.0
                features[FEATURE_NAMES.index("head_pitch")] = -4.0 + row * 4.0
                features[FEATURE_NAMES.index("head_roll")] = -3.0 + column * 3.0
                features[FEATURE_NAMES.index("head_z")] = origin[2]
                features[FEATURE_NAMES.index("raw_screen_x_normalized")] = target_x
                features[FEATURE_NAMES.index("raw_screen_y_normalized")] = target_y
                samples.append(
                    GeometryValidationSample(
                        target,
                        features,
                        origin,
                        physical_direction,
                        0.9,
                        origin[2],
                        origin.copy(),
                        neural_raw,
                        timestamp_unix=1700000000.0 + len(samples) / 30.0,
                        displayed_x=target.x + (-1.0 if repeat % 2 else 1.0),
                        displayed_y=target.y,
                    )
                )
                training_features.append(features)
                training_targets.append([target.x, target.y])
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-6)
    model.fit(np.asarray(training_features), np.asarray(training_targets))
    store = BenchmarkHistoryStore(tmp_path / "history.jsonl")
    path = store.append(
        BenchmarkMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9),
        monitor,
        model,
        samples=samples,
        temporal_frames=temporal,
    )
    assert path is not None

    report = evaluate_recorded_run(path)

    assert report["raw_available"]
    stages = report["stages"]
    assert stages["stored_final"]["overall"]["median_px"] < 0.1
    assert stages["physical_corrected"]["overall"]["median_px"] < 0.1
    assert stages["neural_raw"]["overall"]["median_px"] > 20.0
    assert stages["recorded_display"]["overall"]["median_px"] == 0.0
    assert report["temporal_filter"]["available"]
    assert report["temporal_filter"]["displayed_stability_p90_px"] == 1.0
    assert report["temporal_filter"]["median_frame_interval_ms"] == pytest.approx(
        1000.0 / 30.0, abs=1e-3
    )
    assert report["temporal_filter"]["settling_latency_available"]
    assert report["temporal_filter"]["transition_count"] == 8
    assert report["temporal_filter"]["displayed_settling_median_ms"] == pytest.approx(
        2.0 * 1000.0 / 30.0, abs=1e-3
    )
    assert report["temporal_filter"]["filter_added_settling_median_ms"] == pytest.approx(
        1000.0 / 30.0, abs=1e-3
    )
    assert "yaw_deg" in stages["stored_final"]["buckets"]
    assert stages["stored_final"]["overall"]["samples"] == len(samples)


def test_calibration_replay_refits_extrinsics_from_preserved_neural_raw(tmp_path) -> None:
    base_monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    true_rotation = euler_degrees_to_matrix(np.asarray([3.0, 12.0, -1.0]))
    true_translation = np.asarray([6.0, 164.0, 11.0])
    true_scale = 1.08
    true_bias = euler_degrees_to_matrix(np.asarray([1.5, -2.5, 0.5]))
    training = []
    validation = []
    for row, fraction_y in enumerate(np.linspace(0.08, 0.92, 5)):
        for column, fraction_x in enumerate(np.linspace(0.08, 0.92, 5)):
            target_x = float(fraction_x * base_monitor.pixel_width)
            target_y = float(fraction_y * base_monitor.pixel_height)
            x_mm, y_mm = base_monitor.pixels_to_millimeters(target_x, target_y)
            target_monitor = np.asarray([x_mm, y_mm, 0.0])
            for repeat in range(4):
                phase = repeat * np.pi / 2.0 + row * 0.2 + column * 0.3
                origin = np.asarray([42.0 * np.sin(phase), -24.0 + 31.0 * np.cos(phase), 610.0])
                expected = _unit(
                    true_rotation.T @ (target_monitor - true_translation) - true_scale * origin
                )
                raw = _unit(true_bias.T @ expected)
                features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                features[FEATURE_NAMES.index("gaze_yaw")] = fraction_x
                features[FEATURE_NAMES.index("gaze_pitch")] = fraction_y
                features[FEATURE_NAMES.index("head_x")] = origin[0]
                features[FEATURE_NAMES.index("head_y")] = origin[1]
                features[FEATURE_NAMES.index("head_z")] = origin[2]
                training.append(
                    CalibrationSample(
                        features,
                        target_x,
                        target_y,
                        1.0,
                        0.9,
                        0.0,
                        0.0,
                        0.0,
                        origin[2],
                        origin,
                        raw,
                        origin.copy(),
                        raw.copy(),
                    )
                )
                if row % 2 == 0 and column % 2 == 0:
                    validation.append(
                        GeometryValidationSample(
                            CalibrationTarget(target_x, target_y, "independent"),
                            features.copy(),
                            origin.copy(),
                            raw.copy(),
                            0.9,
                            origin[2],
                            origin.copy(),
                            raw.copy(),
                        )
                    )
    lens_frames = []
    center_frames = []
    for index in range(16):
        origin = np.asarray([12.0 * np.sin(index), -22.0 + 6.0 * np.cos(index), 610.0])
        lens_frames.append(FoundationFrame(origin, _unit(true_bias.T @ _unit(-origin)), 0.9))
        center_expected = _unit(true_rotation.T @ -true_translation - true_scale * origin)
        center_frames.append(FoundationFrame(origin, _unit(true_bias.T @ center_expected), 0.9))
    features = np.asarray([sample.features for sample in training])
    targets = np.asarray([[sample.target_x, sample.target_y] for sample in training])
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-6)
    model.fit(features, targets)
    true_monitor = replace(
        base_monitor,
        camera_offset_mm=true_translation,
        camera_rotation_deg=np.asarray([3.0, 12.0, -1.0]),
        camera_origin_scale=true_scale,
        gaze_bias_rotation=true_bias,
    )
    path = CalibrationRunStore(tmp_path).save(
        training_samples=training,
        validation_samples=validation,
        pose_frames=[],
        model=model,
        monitor=true_monitor,
        metrics=CalibrationMetrics(1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 0.1, 9),
        context={"camera_intrinsics": {"matrix": "synthetic"}},
        foundation_camera_frames=lens_frames,
        foundation_center_frames=center_frames,
    )

    report = evaluate_recorded_run(path)

    replay = report["current_extrinsics_replay"]
    assert replay["accepted"]
    assert replay["median_residual_mm"] < 2.0
    assert report["stages"]["current_extrinsics_physical"]["overall"]["median_px"] < 3.0

    # The as-recorded provenance of the geometry actually used to capture this
    # run must be surfaced even when (as here) no fresh in-memory refit is
    # requested, so a saved run can always be attributed to the geometry path
    # that produced it without depending on refit_current succeeding.
    recorded_geometry = report["recorded_camera_geometry"]
    assert recorded_geometry["source"] == true_monitor.camera_geometry_source == "fallback-config"


def test_calibration_report_reprojects_independent_head_pose_evidence(tmp_path) -> None:
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    matrix = np.asarray([[920.0, 0.0, 640.0], [0.0, 915.0, 360.0], [0.0, 0.0, 1.0]])
    distortion = np.asarray([0.01, -0.02, 0.001, -0.001, 0.0])
    targets = np.asarray([(x, y) for y in (180.0, 540.0, 900.0) for x in (240.0, 960.0, 1680.0)])
    training: list[CalibrationSample] = []
    validation: list[GeometryValidationSample] = []
    for index, target in enumerate(targets):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        features[FEATURE_NAMES.index("gaze_yaw")] = target[0] / monitor.pixel_width
        features[FEATURE_NAMES.index("gaze_pitch")] = target[1] / monitor.pixel_height
        features[FEATURE_NAMES.index("head_z")] = 600.0 + index
        rotation = np.asarray([0.01 * (index - 4), -0.008 * index, 0.004 * index])
        translation = np.asarray([3.0 * (index - 4), 2.0 * (index - 4), 600.0 + index])
        projected, _ = cv2.projectPoints(
            SolvePnPHeadPoseEstimator.MODEL_POINTS,
            rotation,
            translation,
            matrix,
            distortion,
        )
        evidence = HeadPoseEvidence(
            projected.reshape(-1, 2),
            (1280, 720),
            rotation,
            translation,
            0.9,
        )
        origin = np.asarray([translation[0], translation[1], translation[2]])
        direction = _unit(np.asarray([0.0, 0.0, 0.0]) - origin)
        sample = CalibrationSample(
            features,
            float(target[0]),
            float(target[1]),
            1.0,
            0.9,
            0.0,
            0.0,
            0.0,
            float(translation[2]),
            origin,
            direction,
            origin.copy(),
            direction.copy(),
            evidence,
        )
        training.extend([sample, sample])
        validation.append(
            GeometryValidationSample(
                CalibrationTarget(float(target[0]), float(target[1]), "independent"),
                features,
                origin,
                direction,
                0.9,
                float(translation[2]),
                origin.copy(),
                direction.copy(),
                evidence,
            )
        )
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-6)
    model.fit(
        np.asarray([sample.features for sample in training]),
        np.asarray([[sample.target_x, sample.target_y] for sample in training]),
    )
    context = {
        "camera_intrinsics": {
            "calibration_width": 1280,
            "calibration_height": 720,
            "matrix": matrix.tolist(),
            "distortion": distortion.tolist(),
        }
    }
    path = CalibrationRunStore(tmp_path).save(
        training_samples=training,
        validation_samples=validation,
        pose_frames=[],
        model=model,
        monitor=monitor,
        metrics=CalibrationMetrics(1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 0.1, 9),
        context=context,
        intrinsics_observations=_intrinsics_observations(matrix, distortion),
    )

    report = evaluate_recorded_run(path)
    diagnostic = report["head_pose_reprojection"]

    assert diagnostic["available"]
    assert diagnostic["intrinsics_source"] == "calibrated"
    assert diagnostic["valid_frames"] == 9
    assert diagnostic["solve_point_count"] == 6
    assert diagnostic["p95_rms_px"] < 1e-6
    assert diagnostic["translation_span_mm"] == [24.0, 16.0, 8.0]
    intrinsics_replay = report["automatic_intrinsics_replay"]
    assert intrinsics_replay["available"]
    assert intrinsics_replay["accepted"]
    assert intrinsics_replay["cross_holdout_p95_px"] < 1.0


def test_calibration_replay_reselects_binocular_ray_on_separate_raw_holdouts(
    tmp_path,
) -> None:
    # Reuse the deterministic physical two-eye fixture, but keep the production
    # replay path fully numeric: no image, face crop, or fitted validation point
    # is passed to training.
    from tests.test_binocular_iris import _datasets

    monitor, training, validation = _datasets()
    grouped: dict[tuple[float, float], list[GeometryValidationSample]] = {}
    for sample in validation:
        grouped.setdefault((sample.target.x, sample.target.y), []).append(sample)
    groups = list(grouped.values())
    raw_selection = [sample for group in groups[::2] for sample in group]
    raw_confirmation = [sample for group in groups[1::2] for sample in group]
    stored_corrector = BinocularIrisRayCorrector.fit(training, monitor, degree=1, neural_weight=0.0)
    features = np.asarray([sample.features for sample in training])
    targets = np.asarray([[sample.target_x, sample.target_y] for sample in training])
    model = PolynomialRidgeCalibrationModel(degree=1, alpha=1e-3)
    model.fit(features, targets)

    path = CalibrationRunStore(tmp_path).save(
        training_samples=training,
        validation_samples=raw_confirmation,
        pose_frames=[],
        model=model,
        monitor=monitor,
        metrics=CalibrationMetrics(1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 0.1, 12),
        ray_corrector=stored_corrector,
        raw_foundation_monitor=monitor,
        raw_selection_samples=raw_selection,
        raw_confirmation_samples=raw_confirmation,
    )

    report = evaluate_recorded_run(path)

    replay = report["current_personal_ray_replay"]
    assert replay["available"]
    assert replay["accepted"]
    assert replay["selected"].startswith("binocular-iris")
    assert replay["candidate_count"] >= 2
    assert replay["confirmation"]["median_error_px"] < 5.0
    assert report["stages"]["current_personal_ray"]["overall"]["median_px"] < 5.0
    assert report["stages"]["stored_ray_replay"]["overall"]["median_px"] < 5.0


def _report(fingerprint: str, median: float, p95: float, stability: float = 10.0) -> dict:
    overall = {
        "median_px": median,
        "p95_px": p95,
        "center_px": median,
        "edges_px": median,
        "corners_px": median,
        "stability_p90_px": stability,
    }
    stage = {"overall": overall, "buckets": {}, "pose_drift_p95_px": {}}
    return {
        "runs": [
            {
                "dataset_fingerprint": fingerprint,
                "stages": {
                    "current_inner_cv_refit": stage,
                    "physical_corrected": stage,
                },
            }
        ]
    }


def test_regression_gate_rejects_tail_regression_on_identical_dataset() -> None:
    baseline = _report("same-data", 10.0, 20.0)
    candidate = _report("same-data", 10.5, 35.0)

    result = compare_reports(candidate, baseline)

    assert not result["passed"]
    assert any(item.get("metric") == "final/p95_px" for item in result["failures"])


def test_regression_gate_rejects_stationary_jitter_regression() -> None:
    baseline = _report("same-data", 10.0, 20.0, stability=8.0)
    candidate = _report("same-data", 9.0, 19.0, stability=18.0)

    result = compare_reports(candidate, baseline)

    assert not result["passed"]
    assert any(item.get("metric") == "final/stability_p90_px" for item in result["failures"])


def test_regression_gate_ignores_uncovered_null_region() -> None:
    baseline = _report("same-data", 10.0, 20.0)
    candidate = _report("same-data", 10.0, 20.0)
    baseline["runs"][0]["stages"]["current_inner_cv_refit"]["overall"]["corners_px"] = None
    candidate["runs"][0]["stages"]["current_inner_cv_refit"]["overall"]["corners_px"] = None

    result = compare_reports(candidate, baseline)

    assert result["passed"]


def test_report_writer_emits_strict_json_for_uncovered_metrics(tmp_path) -> None:
    path = tmp_path / "report.json"

    write_report(path, {"metric": float("nan"), "nested": [float("inf")]})

    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    assert json.loads(text) == {"metric": None, "nested": [None]}


def test_regression_gate_requires_the_exact_baseline_dataset_set() -> None:
    result = compare_reports(_report("new-data", 10.0, 20.0), _report("old-data", 10.0, 20.0))

    assert not result["passed"]
    reasons = {item.get("reason") for item in result["failures"]}
    assert "dataset missing from baseline" in reasons
    assert "baseline dataset was not evaluated" in reasons


def test_equal_candidate_passes_safety_gate_but_is_not_a_new_best() -> None:
    report = _report("same-data", 10.0, 20.0)

    result = compare_reports(report, report)

    assert result["passed"]
    assert not result["eligible_for_promotion"]
