from __future__ import annotations

import math

import numpy as np
import pytest

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.physical_foundation import FoundationFrame
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.gaze.geometry import gaze_angles_to_vector, gaze_vector_to_angles
from eyetracker.gaze.personal_calibration import PersonalGazeRayCorrector
from eyetracker.screen.geometry import MonitorGeometry


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values)


def _physical_direction(
    monitor: MonitorGeometry, origin: np.ndarray, x: float, y: float
) -> np.ndarray:
    x_mm, y_mm = monitor.pixels_to_millimeters(x, y)
    target = np.asarray([x_mm, y_mm, 0.0]) - monitor.camera_offset_mm
    return _unit(target - origin)


def _neural_direction(physical: np.ndarray) -> np.ndarray:
    pitch, yaw = gaze_vector_to_angles(physical)
    raw_pitch = (math.degrees(pitch) - 1.7) / 1.06
    raw_yaw = (math.degrees(yaw) + 2.4) / 0.93
    return gaze_angles_to_vector(math.radians(raw_pitch), math.radians(raw_yaw))


def _nonlinear_neural_direction(physical: np.ndarray) -> np.ndarray:
    """Synthetic smooth visual-axis curve which a global affine map misses."""
    pitch, yaw = gaze_vector_to_angles(physical)
    pitch_deg = math.degrees(pitch)
    yaw_deg = math.degrees(yaw)
    raw_pitch = pitch_deg - 1.2 + 1.8 * math.sin(math.radians(yaw_deg * 3.0))
    raw_yaw = yaw_deg + 1.7 - 1.5 * math.sin(math.radians(pitch_deg * 3.0))
    return gaze_angles_to_vector(math.radians(raw_pitch), math.radians(raw_yaw))


def test_personal_camera_space_mapping_generalizes_to_unseen_points() -> None:
    monitor = MonitorGeometry(
        2560,
        1440,
        598.0,
        336.0,
        np.asarray([0.0, 168.0, 12.5]),
    )
    origin = np.asarray([-12.0, -22.0, 600.0])
    samples = []
    for y_fraction in np.linspace(0.08, 0.92, 5):
        for x_fraction in np.linspace(0.08, 0.92, 5):
            x = float(x_fraction * monitor.pixel_width)
            y = float(y_fraction * monitor.pixel_height)
            direction = _neural_direction(_physical_direction(monitor, origin, x, y))
            for _ in range(3):
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        x,
                        y,
                        1.0,
                        0.8,
                        0.0,
                        0.0,
                        0.0,
                        600.0,
                        origin.copy(),
                        direction.copy(),
                    )
                )

    camera_direction = _neural_direction(_unit(-origin))
    center_direction = _neural_direction(
        _physical_direction(monitor, origin, monitor.pixel_width / 2.0, monitor.pixel_height / 2.0)
    )
    camera_frames = [FoundationFrame(origin, camera_direction, 0.8) for _ in range(12)]
    center_frames = [FoundationFrame(origin, center_direction, 0.8) for _ in range(12)]
    corrector = PersonalGazeRayCorrector.fit(
        samples, camera_frames, center_frames, monitor, degree=1
    )

    validation = []
    for index, (xf, yf) in enumerate(
        ((0.16, 0.23), (0.84, 0.23), (0.31, 0.77), (0.69, 0.77), (0.50, 0.38))
    ):
        target = CalibrationTarget(
            xf * monitor.pixel_width,
            yf * monitor.pixel_height,
            "center" if index == 4 else "edge",
        )
        direction = _neural_direction(_physical_direction(monitor, origin, target.x, target.y))
        for _ in range(4):
            validation.append(
                GeometryValidationSample(
                    target,
                    np.zeros(len(FEATURE_NAMES)),
                    origin.copy(),
                    direction.copy(),
                    0.8,
                    600.0,
                )
            )

    result = corrector.validate(validation, monitor)

    assert result.median_error_px < 2.0
    assert result.p95_error_px < 3.0


def test_local_personal_ray_residual_recovers_smooth_edge_kappa() -> None:
    monitor = MonitorGeometry(
        2560,
        1440,
        598.0,
        336.0,
        np.asarray([0.0, 168.0, 12.5]),
    )
    origin = np.asarray([-12.0, -22.0, 600.0])
    samples = []
    for y_fraction in np.linspace(0.06, 0.94, 5):
        for x_fraction in np.linspace(0.06, 0.94, 5):
            x = float(x_fraction * monitor.pixel_width)
            y = float(y_fraction * monitor.pixel_height)
            direction = _nonlinear_neural_direction(_physical_direction(monitor, origin, x, y))
            for _ in range(3):
                samples.append(
                    CalibrationSample(
                        np.zeros(len(FEATURE_NAMES)),
                        x,
                        y,
                        1.0,
                        0.8,
                        0.0,
                        0.0,
                        0.0,
                        600.0,
                        origin.copy(),
                        direction.copy(),
                    )
                )
    camera_direction = _nonlinear_neural_direction(_unit(-origin))
    center_direction = _nonlinear_neural_direction(
        _physical_direction(monitor, origin, monitor.pixel_width / 2.0, monitor.pixel_height / 2.0)
    )
    camera_frames = [FoundationFrame(origin, camera_direction, 0.8) for _ in range(12)]
    center_frames = [FoundationFrame(origin, center_direction, 0.8) for _ in range(12)]
    affine = PersonalGazeRayCorrector.fit(samples, camera_frames, center_frames, monitor, degree=1)
    local = PersonalGazeRayCorrector.fit(
        samples,
        camera_frames,
        center_frames,
        monitor,
        degree=1,
        local_residual=True,
        residual_alpha=0.05,
    )

    validation = []
    for index, (xf, yf) in enumerate(
        ((0.17, 0.22), (0.83, 0.22), (0.29, 0.78), (0.71, 0.78), (0.50, 0.41))
    ):
        target = CalibrationTarget(
            xf * monitor.pixel_width,
            yf * monitor.pixel_height,
            "center" if index == 4 else "edge",
        )
        direction = _nonlinear_neural_direction(
            _physical_direction(monitor, origin, target.x, target.y)
        )
        for _ in range(4):
            validation.append(
                GeometryValidationSample(
                    target,
                    np.zeros(len(FEATURE_NAMES)),
                    origin.copy(),
                    direction.copy(),
                    0.8,
                    600.0,
                )
            )

    affine_result = affine.validate(validation, monitor)
    local_result = local.validate(validation, monitor)

    assert local_result.median_error_px < affine_result.median_error_px * 0.45
    assert local_result.p95_error_px < affine_result.p95_error_px * 0.45
    restored = PersonalGazeRayCorrector.from_dict(local.to_dict())
    assert restored.validate(validation, monitor).p95_error_px == pytest.approx(
        local_result.p95_error_px
    )
