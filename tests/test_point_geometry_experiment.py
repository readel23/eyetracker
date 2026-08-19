from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from eyetracker.calibration.point_geometry_experiment import (
    PointGeometryExperimentStore,
    PointGeometrySample,
    run_point_geometry_experiment,
)
from eyetracker.calibration.points import geometry_foundation_targets
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.ui.point_geometry_experiment_dialog import (
    PointGeometryExperimentDialog,
    _PointGeometrySession,
)
from eyetracker.vision.face_model import EYE_CENTER_MODEL_MM


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _raw_with_pose_error(direction: np.ndarray, state: np.ndarray) -> np.ndarray:
    pitch, yaw = gaze_vector_to_angles(direction)
    pitch_deg, yaw_deg = np.degrees([pitch, yaw])
    pose_yaw, pose_pitch, pose_roll, face_x, face_y = state
    correction_pitch_deg = (
        1.1
        + 0.045 * pose_pitch
        - 0.012 * pose_yaw
        + 2.4 * face_y
        + 0.035 * pitch_deg
        - 0.012 * yaw_deg
    )
    correction_yaw_deg = (
        -1.6
        + 0.052 * pose_yaw
        + 0.010 * pose_roll
        - 2.0 * face_x
        + 0.042 * yaw_deg
        + 0.008 * pitch_deg
    )
    return gaze_angles_to_vector(
        pitch - math.radians(correction_pitch_deg),
        yaw - math.radians(correction_yaw_deg),
    )


def _synthetic_samples(
    *, second_pass_translation_error: np.ndarray | None = None
) -> tuple[list[PointGeometrySample], MonitorGeometry, np.ndarray, np.ndarray, float]:
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    camera_rotation = euler_degrees_to_matrix(np.asarray([-2.0, 13.0, 1.2]))
    camera_translation = np.asarray([8.0, 178.0, 16.0])
    origin_scale = 1.07
    targets = geometry_foundation_targets(monitor)
    poses = (
        ("neutral", np.zeros(3), np.zeros(3)),
        ("shift-left", np.asarray([-38.0, 0.0, 0.0]), np.zeros(3)),
        ("shift-right", np.asarray([38.0, 0.0, 0.0]), np.zeros(3)),
        ("shift-up", np.asarray([0.0, -30.0, 0.0]), np.zeros(3)),
        ("shift-down", np.asarray([0.0, 30.0, 0.0]), np.zeros(3)),
        ("near", np.asarray([0.0, 0.0, -45.0]), np.zeros(3)),
        ("far", np.asarray([0.0, 0.0, 45.0]), np.zeros(3)),
        ("yaw-left", np.zeros(3), np.asarray([-17.0, 0.0, 0.0])),
        ("yaw-right", np.zeros(3), np.asarray([17.0, 0.0, 0.0])),
        ("pitch-up", np.zeros(3), np.asarray([0.0, -14.0, 0.0])),
        ("pitch-down", np.zeros(3), np.asarray([0.0, 14.0, 0.0])),
    )
    samples: list[PointGeometrySample] = []
    for repetition in range(2):
        geometry_translation = camera_translation.copy()
        if repetition == 1 and second_pass_translation_error is not None:
            geometry_translation += second_pass_translation_error
        for pose_index, (pose_key, translation_delta, angles) in enumerate(poses):
            head_rotation = euler_degrees_to_matrix(angles)
            fixations = [
                (
                    "screen",
                    targets[(target_index + pose_index + repetition * 2) % len(targets)],
                )
                for target_index in range(len(targets))
            ]
            fixations.append(("lens", targets[0]))
            for fixation, target in fixations:
                x_mm, y_mm = monitor.pixels_to_millimeters(target.x, target.y)
                target_monitor = np.asarray([x_mm, y_mm, 0.0])
                for frame in range(8):
                    phase = frame * math.tau / 8.0 + repetition * 0.31
                    head_translation = (
                        np.asarray([0.0, -5.0, 610.0])
                        + translation_delta
                        + np.asarray(
                            [
                                0.35 * math.sin(phase),
                                0.25 * math.cos(phase),
                                0.2 * math.sin(phase * 0.7),
                            ]
                        )
                    )
                    eye_origin = head_translation + head_rotation @ EYE_CENTER_MODEL_MM
                    if fixation == "lens":
                        expected = _unit(-eye_origin)
                    else:
                        target_camera = camera_rotation.T @ (target_monitor - geometry_translation)
                        expected = _unit(target_camera - origin_scale * eye_origin)
                    state = np.asarray(
                        [
                            *angles,
                            head_translation[0] / head_translation[2],
                            head_translation[1] / head_translation[2],
                        ]
                    )
                    raw = _raw_with_pose_error(expected, state)
                    samples.append(
                        PointGeometrySample(
                            repetition=repetition,
                            pose_key=pose_key,
                            fixation=fixation,
                            target_key=target.region,
                            target_x_px=target.x,
                            target_y_px=target.y,
                            state=state,
                            raw_origin=eye_origin,
                            raw_direction=raw,
                            head_rotation=head_rotation,
                            head_translation=head_translation,
                            confidence=0.95,
                            timestamp_unix=float(len(samples)),
                        )
                    )
    return samples, monitor, camera_rotation, camera_translation, origin_scale


def test_point_geometry_recovers_metric_camera_and_passes_grouped_holdout() -> None:
    samples, monitor, true_rotation, true_translation, true_scale = _synthetic_samples()

    report = run_point_geometry_experiment(samples, monitor)

    rotation_delta = report.monitor.camera_rotation_deg - np.asarray([-2.0, 13.0, 1.2])
    assert report.accepted, report.reason
    assert np.linalg.norm(report.monitor.camera_offset_mm - true_translation) < 6.0
    assert np.linalg.norm(rotation_delta) < 0.8
    assert abs(report.monitor.camera_origin_scale - true_scale) < 0.02
    assert report.p95_holdout_mm < 5.0
    assert np.allclose(true_rotation.T @ true_rotation, np.eye(3), atol=1e-9)


def test_point_geometry_rejects_nonrepeatable_camera_translation() -> None:
    samples, monitor, _, _, _ = _synthetic_samples(
        second_pass_translation_error=np.asarray([24.0, 0.0, 0.0])
    )

    report = run_point_geometry_experiment(samples, monitor)

    assert not report.accepted
    assert report.split_translation_mm > 10.0
    assert "split translation" in report.reason


def test_point_geometry_rejects_old_one_target_per_pose_design() -> None:
    samples, monitor, _, _, _ = _synthetic_samples()
    first_screen_key: dict[tuple[int, str], str] = {}
    under_crossed = []
    for sample in samples:
        if sample.fixation == "lens":
            under_crossed.append(sample)
            continue
        pose = (sample.repetition, sample.pose_key)
        first_screen_key.setdefault(pose, sample.target_key)
        if sample.target_key == first_screen_key[pose]:
            under_crossed.append(sample)

    with pytest.raises(ValueError, match="all five screen targets"):
        run_point_geometry_experiment(under_crossed, monitor)


def test_point_geometry_store_contains_only_numeric_observations(tmp_path) -> None:
    samples, monitor, _, _, _ = _synthetic_samples()
    report = run_point_geometry_experiment(samples, monitor)
    path = PointGeometryExperimentStore(tmp_path).save(report, samples)

    with np.load(path, allow_pickle=False) as payload:
        assert set(payload.files) == {
            "metadata_json",
            "repetition",
            "pose_key",
            "fixation",
            "target_key",
            "target_px",
            "state",
            "raw_origin",
            "raw_direction",
            "head_rotation",
            "head_translation",
            "confidence",
            "timestamps_unix",
        }
        assert payload["raw_direction"].shape == (1056, 3)


def test_capture_plan_pairs_screen_and_lens_at_every_pose_in_two_passes() -> None:
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    session = _PointGeometrySession(monitor)

    assert len(session.states) == 132
    for index in range(0, len(session.states), 6):
        block = session.states[index : index + 6]
        assert [state.fixation for state in block] == ["screen"] * 5 + ["lens"]
        assert {state.target_index for state in block[:5]} == set(range(5))
        assert len({(state.repetition, state.pose_key) for state in block}) == 1
    for repetition in (0, 1):
        assert {
            state.target_index
            for state in session.states
            if state.repetition == repetition and state.fixation == "screen"
        } == set(range(5))


def test_each_measurement_waits_for_explicit_space_after_instruction_and_aiming() -> None:
    _app = QApplication.instance() or QApplication([])
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.zeros(3))
    dialog = PointGeometryExperimentDialog(object(), monitor, language="en")

    def press_space() -> None:
        dialog.keyPressEvent(
            QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Space,
                Qt.KeyboardModifier.NoModifier,
            )
        )

    assert dialog._showing_overview
    assert dialog.instruction_active
    press_space()
    assert dialog._awaiting_state_confirmation
    assert dialog.instruction_active
    press_space()
    assert dialog._awaiting_measurement_confirmation
    assert dialog.instruction_active
    press_space()
    assert not dialog.instruction_active
    assert dialog.session.state_index == 0
    assert dialog.session.state_sample_count == 0

    dialog.close()


def test_unstable_fixation_is_discarded_and_requested_again() -> None:
    samples, monitor, _, _, _ = _synthetic_samples()
    session = _PointGeometrySession(monitor)
    base = samples[0]
    session.samples = [
        replace(
            base,
            raw_direction=gaze_angles_to_vector(0.0, math.radians(-2.2 if index % 2 else 2.2)),
        )
        for index in range(session.MIN_SAMPLES_PER_STATE)
    ]

    session._finish_state(0.0)

    assert session.state_index == 0
    assert session.samples == []
    assert "unstable capture" in session.last_retry_reason
