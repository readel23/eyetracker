from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from eyetracker.filtering.interfaces import TemporalFilter


def _alpha(cutoff: float, delta_seconds: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / delta_seconds)


@dataclass(slots=True)
class _AxisState:
    value: float | None = None
    raw_value: float | None = None
    derivative: float = 0.0
    recent: deque[float] | None = None


class OneEuroGazeFilter(TemporalFilter):
    """Fixation-aware adaptive low-pass filter in physical screen units.

    The factory feeds this filter millimeters.  A rolling noise estimate
    separates stationary microsaccade/measurement noise from a sustained
    target transition, allowing stronger smoothing during fixation without
    paying the same lag during a real saccade.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.003,
        derivative_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or beta < 0 or derivative_cutoff <= 0:
            raise ValueError("One Euro parameters must be positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._x = _AxisState()
        self._y = _AxisState()
        self._last_timestamp: float | None = None
        self._motion_history: deque[float] = deque(maxlen=30)
        self._stable_frames = 0
        self._transition_frames = 0

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        if not all(math.isfinite(value) for value in (x, y, timestamp)):
            raise ValueError("One Euro input must be finite")
        if self._last_timestamp is None or timestamp <= self._last_timestamp:
            self._x.value = float(x)
            self._y.value = float(y)
            self._x.raw_value = float(x)
            self._y.raw_value = float(y)
            self._x.recent = deque([float(x)], maxlen=3)
            self._y.recent = deque([float(y)], maxlen=3)
            self._last_timestamp = float(timestamp)
            self._motion_history.clear()
            self._stable_frames = 0
            self._transition_frames = 0
            return float(x), float(y)
        delta = min(max(timestamp - self._last_timestamp, 1.0 / 240.0), 0.25)
        self._last_timestamp = float(timestamp)
        if self._x.recent is None:
            self._x.recent = deque(maxlen=3)
        if self._y.recent is None:
            self._y.recent = deque(maxlen=3)
        self._x.recent.append(float(x))
        self._y.recent.append(float(y))
        robust_x = sorted(self._x.recent)[len(self._x.recent) // 2]
        robust_y = sorted(self._y.recent)[len(self._y.recent) // 2]
        previous_raw_x = self._x.raw_value if self._x.raw_value is not None else robust_x
        previous_raw_y = self._y.raw_value if self._y.raw_value is not None else robust_y
        raw_motion = math.hypot(robust_x - previous_raw_x, robust_y - previous_raw_y)
        if raw_motion > 1e-9:
            self._motion_history.append(raw_motion)
        noise = (
            sorted(self._motion_history)[len(self._motion_history) // 2]
            if self._motion_history
            else 0.0
        )
        stable_threshold = max(1.5, noise * 2.5)
        saccade_threshold = max(10.0, noise * 6.0)
        displacement = math.hypot(
            robust_x - (self._x.value if self._x.value is not None else robust_x),
            robust_y - (self._y.value if self._y.value is not None else robust_y),
        )
        if raw_motion <= stable_threshold:
            self._stable_frames += 1
        else:
            self._stable_frames = 0
        if displacement >= saccade_threshold and raw_motion >= stable_threshold:
            self._transition_frames = 5
        cutoff_scale = 0.45 if self._stable_frames >= 5 else 1.0
        cutoff_floor = 12.0 if self._transition_frames > 0 else 0.0
        self._transition_frames = max(0, self._transition_frames - 1)
        return (
            self._filter_axis(self._x, robust_x, delta, cutoff_scale, cutoff_floor),
            self._filter_axis(self._y, robust_y, delta, cutoff_scale, cutoff_floor),
        )

    def _filter_axis(
        self,
        state: _AxisState,
        robust_value: float,
        delta: float,
        cutoff_scale: float,
        cutoff_floor: float,
    ) -> float:
        if state.value is None:
            state.value = robust_value
            state.raw_value = robust_value
            return robust_value
        # Differentiate consecutive raw measurements. Using the previous
        # filtered value creates positive feedback after an outlier: filter
        # lag masquerades as continued motion, raises the cutoff, and lets
        # stationary gaze jitter through at large amplitude.
        previous_raw = state.raw_value if state.raw_value is not None else state.value
        raw_derivative = (robust_value - previous_raw) / delta
        state.raw_value = robust_value
        derivative_alpha = _alpha(self.derivative_cutoff, delta)
        state.derivative += derivative_alpha * (raw_derivative - state.derivative)
        cutoff = max(
            self.min_cutoff * cutoff_scale + self.beta * abs(state.derivative),
            cutoff_floor,
        )
        value_alpha = _alpha(cutoff, delta)
        state.value += value_alpha * (robust_value - state.value)
        return state.value

    def reset(self) -> None:
        self._x = _AxisState()
        self._y = _AxisState()
        self._last_timestamp = None
        self._motion_history.clear()
        self._stable_frames = 0
        self._transition_frames = 0
