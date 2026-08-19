from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from eyetracker.filtering.interfaces import TemporalFilter


class KalmanGazeFilter(TemporalFilter):
    """Constant-velocity 2D Kalman filter for controlled gaze experiments."""

    def __init__(self, process_noise: float = 900.0, measurement_noise: float = 225.0) -> None:
        if process_noise <= 0 or measurement_noise <= 0:
            raise ValueError("Kalman noise parameters must be positive")
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self._state: NDArray[np.float64] | None = None
        self._covariance: NDArray[np.float64] | None = None
        self._last_timestamp: float | None = None

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        if not all(math.isfinite(value) for value in (x, y, timestamp)):
            raise ValueError("Kalman input must be finite")
        if self._state is None or self._last_timestamp is None or timestamp <= self._last_timestamp:
            self._state = np.asarray([x, y, 0.0, 0.0], dtype=np.float64)
            self._covariance = np.diag([self.measurement_noise] * 2 + [10_000.0] * 2)
            self._last_timestamp = float(timestamp)
            return float(x), float(y)
        assert self._covariance is not None
        delta = min(max(timestamp - self._last_timestamp, 1.0 / 240.0), 0.25)
        self._last_timestamp = float(timestamp)
        transition = np.asarray(
            [[1.0, 0.0, delta, 0.0], [0.0, 1.0, 0.0, delta], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        dt2 = delta * delta
        dt3 = dt2 * delta
        dt4 = dt2 * dt2
        process = self.process_noise * np.asarray(
            [
                [dt4 / 4, 0, dt3 / 2, 0],
                [0, dt4 / 4, 0, dt3 / 2],
                [dt3 / 2, 0, dt2, 0],
                [0, dt3 / 2, 0, dt2],
            ],
            dtype=np.float64,
        )
        predicted_state = transition @ self._state
        predicted_covariance = transition @ self._covariance @ transition.T + process
        observation = np.asarray([x, y], dtype=np.float64)
        measurement = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        innovation = observation - measurement @ predicted_state
        innovation_covariance = (
            measurement @ predicted_covariance @ measurement.T + np.eye(2) * self.measurement_noise
        )
        gain = np.linalg.solve(innovation_covariance, measurement @ predicted_covariance).T
        self._state = predicted_state + gain @ innovation
        identity = np.eye(4)
        # Joseph form keeps covariance symmetric and positive under floating-point error.
        residual = identity - gain @ measurement
        self._covariance = (
            residual @ predicted_covariance @ residual.T
            + gain @ (np.eye(2) * self.measurement_noise) @ gain.T
        )
        return float(self._state[0]), float(self._state[1])

    def reset(self) -> None:
        self._state = None
        self._covariance = None
        self._last_timestamp = None
