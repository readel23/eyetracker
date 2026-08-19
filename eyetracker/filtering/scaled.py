from __future__ import annotations

import math

from eyetracker.filtering.interfaces import TemporalFilter


class ScaledTemporalFilter(TemporalFilter):
    """Run a temporal filter in physical units while exposing pixel I/O."""

    def __init__(self, base: TemporalFilter, scale_x: float, scale_y: float) -> None:
        if not all(math.isfinite(value) and value > 0.0 for value in (scale_x, scale_y)):
            raise ValueError("temporal-filter coordinate scales must be positive")
        self.base = base
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_y)

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        scaled_x, scaled_y = self.base.filter(
            x * self.scale_x,
            y * self.scale_y,
            timestamp,
        )
        return scaled_x / self.scale_x, scaled_y / self.scale_y

    def reset(self) -> None:
        self.base.reset()
