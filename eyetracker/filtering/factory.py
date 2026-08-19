from __future__ import annotations

from eyetracker.config import FilteringConfig
from eyetracker.filtering.interfaces import TemporalFilter
from eyetracker.filtering.kalman import KalmanGazeFilter
from eyetracker.filtering.one_euro import OneEuroGazeFilter
from eyetracker.filtering.scaled import ScaledTemporalFilter
from eyetracker.screen.geometry import MonitorGeometry


def create_temporal_filter(
    config: FilteringConfig,
    monitor: MonitorGeometry | None = None,
) -> TemporalFilter | None:
    if not config.enabled or config.backend == "off":
        return None
    if config.backend == "one-euro":
        base = OneEuroGazeFilter(config.min_cutoff, config.beta, config.derivative_cutoff)
        if monitor is None:
            return base
        return ScaledTemporalFilter(base, monitor.mm_per_pixel_x, monitor.mm_per_pixel_y)
    if config.backend == "kalman":
        return KalmanGazeFilter(config.process_noise, config.measurement_noise)
    raise ValueError(f"unsupported temporal filter backend: {config.backend}")
