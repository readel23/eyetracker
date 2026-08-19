from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.physical_foundation import (
    FoundationCaptureSession,
    FoundationFrame,
    _fit_rotation,
    estimate_physical_foundation,
    validate_physical_anchor_capture,
    validate_screen_anchor_capture,
)
from eyetracker.calibration.session import CalibrationSample
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor


def _normalize(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _noisy_frames(
    origin: np.ndarray,
    raw_direction: np.ndarray,
    count: int = 28,
) -> list[FoundationFrame]:
    frames = []
    for index in range(count):
        phase = index - (count - 1) / 2.0
        varied_origin = origin + np.asarray(
            [0.18 * np.sin(phase), 0.15 * np.cos(phase), 0.25 * np.sin(phase * 0.3)]
        )
        varied_direction = _normalize(
            raw_direction
            + np.asarray(
                [
                    0.00020 * np.sin(phase * 0.8),
                    0.00018 * np.cos(phase * 0.7),
                    0.0,
                ]
            )
        )
        frames.append(FoundationFrame(varied_origin, varied_direction, 0.8))
    return frames


def _screen_anchor_samples() -> list[CalibrationSample]:
    origin = np.asarray([10.0, 15.0, 600.0])
    targets = ((960.0, 540.0), (80.0, 60.0), (1840.0, 60.0), (1840.0, 1020.0), (80.0, 1020.0))
    samples = []
    for target_x, target_y in targets:
        target_mm = np.asarray([(target_x - 960.0) * 0.25, (target_y - 540.0) * 0.25, 0.0])
        direction = _normalize(target_mm - origin)
        for index in range(12):
            jitter = np.asarray([1e-4 * np.sin(index), 1e-4 * np.cos(index), 0.0])
            samples.append(
                CalibrationSample(
                    np.zeros(len(FEATURE_NAMES)),
                    target_x,
                    target_y,
                    0.9,
                    0.95,
                    0.0,
                    0.0,
                    0.0,
                    origin[2],
                    origin.copy(),
                    _normalize(direction + jitter),
                )
            )
    return samples


def test_two_anchor_foundation_centres_the_physical_ray() -> None:
    monitor = MonitorGeometry(
        2560,
        1440,
        598.0,
        336.0,
        np.asarray([0.0, 168.0, 12.5]),
        camera_rotation_deg=np.asarray([5.0, 13.0, 0.0]),
    )
    true_rotation_deg = np.asarray([5.0, 13.0, 0.0])
    true_rotation = euler_degrees_to_matrix(true_rotation_deg)
    bias_vector = np.radians(np.asarray([2.5, -3.5, 0.0]))
    true_bias, _ = cv2.Rodrigues(bias_vector)
    origin = np.asarray([8.0, 31.0, 612.0])

    camera_target = _normalize(-origin)
    raw_camera = _normalize(true_bias.T @ camera_target)
    screen_center_camera = true_rotation.T @ (-monitor.camera_offset_mm)
    corrected_center = _normalize(screen_center_camera - origin)
    raw_center = _normalize(true_bias.T @ corrected_center)

    estimate = estimate_physical_foundation(
        _noisy_frames(origin, raw_camera),
        _noisy_frames(origin, raw_center),
        monitor,
    )

    hit = intersect_gaze_ray_with_monitor(GazeRay(origin, raw_center), estimate.monitor)
    assert abs(hit.raw_x - monitor.pixel_width / 2.0) < 8.0
    assert abs(hit.raw_y - monitor.pixel_height / 2.0) < 8.0
    assert estimate.center_median_error_px < 8.0
    assert estimate.anchor_separation_deg > 5.0
    np.testing.assert_allclose(estimate.monitor.camera_rotation_deg, true_rotation_deg)


def test_two_anchor_foundation_rejects_identical_fixations() -> None:
    monitor = MonitorGeometry(
        1920,
        1080,
        531.0,
        299.0,
        np.asarray([0.0, -160.0, 10.0]),
    )
    origin = np.asarray([0.0, 20.0, 600.0])
    direction = _normalize(-origin)
    frames = _noisy_frames(origin, direction)

    try:
        estimate_physical_foundation(frames, frames, monitor)
    except ValueError as exc:
        assert "distinct" in str(exc)
    else:
        raise AssertionError("identical anchors must be rejected")


def test_weighted_rotation_rejects_a_low_confidence_direction_outlier() -> None:
    """A bad video frame must not rotate the physical-bias estimate equally."""
    angle = np.radians(12.0)
    truth, _ = cv2.Rodrigues(np.asarray([0.0, angle, 0.0]))
    source = np.asarray(
        [
            _normalize(np.asarray([0.0, 0.0, -1.0])),
            _normalize(np.asarray([0.2, 0.1, -1.0])),
            _normalize(np.asarray([-0.3, 0.1, -1.0])),
            _normalize(np.asarray([0.2, -0.2, -1.0])),
            _normalize(np.asarray([-0.2, -0.2, -1.0])),
        ]
    )
    destination = (truth @ source.T).T
    destination[-1] = _normalize(np.asarray([1.0, 0.0, 0.0]))

    unweighted = _fit_rotation(source, destination)
    weighted = _fit_rotation(source, destination, np.asarray([1.0, 1.0, 1.0, 1.0, 0.01]))
    expected = (truth @ source[:-1].T).T
    unweighted_error = np.degrees(
        np.arccos(np.clip(np.sum((unweighted @ source[:-1].T).T * expected, axis=1), -1.0, 1.0))
    )
    weighted_error = np.degrees(
        np.arccos(np.clip(np.sum((weighted @ source[:-1].T).T * expected, axis=1), -1.0, 1.0))
    )

    assert float(np.median(weighted_error)) < float(np.median(unweighted_error)) * 0.2


def test_precalibration_validates_measured_anchors_without_camera_geometry() -> None:
    origin = np.asarray([8.0, 31.0, 612.0])
    camera_direction = _normalize(-origin)
    center_direction = _normalize(np.asarray([-8.0, -190.0, -612.0]))

    result = validate_physical_anchor_capture(
        _noisy_frames(origin, camera_direction),
        _noisy_frames(origin, center_direction),
    )

    assert len(result.camera_frames) >= 8
    assert len(result.center_frames) >= 8
    assert result.camera_dispersion_deg < 1.0
    assert result.center_dispersion_deg < 1.0
    assert result.measured_separation_deg > 2.0


def test_precalibration_rejects_measured_temporal_anchor_drift() -> None:
    origin = np.asarray([8.0, 31.0, 612.0])
    camera_direction = _normalize(-origin)
    center_direction = _normalize(np.asarray([-8.0, -190.0, -612.0]))
    drifting = _noisy_frames(origin, center_direction, count=28)
    rotation, _ = cv2.Rodrigues(np.asarray([0.0, np.radians(4.0), 0.0]))
    drifting[14:] = [
        FoundationFrame(frame.origin, _normalize(rotation @ frame.direction), frame.confidence)
        for frame in drifting[14:]
    ]

    with pytest.raises(ValueError, match="drifted"):
        validate_physical_anchor_capture(
            _noisy_frames(origin, camera_direction),
            drifting,
        )


def test_five_screen_anchors_span_two_physical_angular_axes() -> None:
    result = validate_screen_anchor_capture(_screen_anchor_samples())

    assert result.target_count == 5
    assert len(result.samples) >= 40
    assert result.p95_dispersion_deg < 1.0
    assert result.angular_field_singular_values[1] > 0.1


def test_screen_foundation_rejects_five_labels_with_one_repeated_fixation() -> None:
    samples = _screen_anchor_samples()
    repeated = np.asarray(samples[0].gaze_direction)
    samples = [
        CalibrationSample(
            sample.features,
            sample.target_x,
            sample.target_y,
            sample.weight,
            sample.confidence,
            sample.head_yaw,
            sample.head_pitch,
            sample.head_roll,
            sample.head_distance_mm,
            sample.gaze_origin,
            repeated,
        )
        for sample in samples
    ]

    with pytest.raises(ValueError, match="two observable angular axes"):
        validate_screen_anchor_capture(samples)


def test_foundation_capture_times_out_with_an_actionable_reason() -> None:
    session = FoundationCaptureSession(
        settle_seconds=0.1,
        timeout_seconds=1.0,
        min_samples=4,
    )
    session.restart_settle(100.0)

    session.update(None, now=100.2)
    session.update(None, now=101.3)

    assert session.timed_out
    assert not session.complete
    assert "0/4" in session.failure_reason
    assert "face/gaze detection confidence" in session.failure_reason
