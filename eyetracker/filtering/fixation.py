from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Fixation:
    x: float
    y: float
    start_time: float
    duration: float
    dispersion: float
    sample_count: int


class FixationDetector:
    def __init__(self, minimum_duration: float = 0.12, max_dispersion_px: float = 90.0) -> None:
        self.minimum_duration = minimum_duration
        self.max_dispersion_px = max_dispersion_px
        self._cluster: list[tuple[float, float, float]] = []

    def update(self, x: float, y: float, timestamp: float) -> Fixation | None:
        if not self._cluster:
            self._cluster.append((x, y, timestamp))
            return None
        candidate_x = [point[0] for point in self._cluster] + [x]
        candidate_y = [point[1] for point in self._cluster] + [y]
        dispersion = math.hypot(
            max(candidate_x) - min(candidate_x), max(candidate_y) - min(candidate_y)
        )
        if dispersion <= self.max_dispersion_px:
            self._cluster.append((x, y, timestamp))
            return None
        fixation = self._finalize_cluster()
        self._cluster = [(x, y, timestamp)]
        return fixation

    def finish(self) -> Fixation | None:
        fixation = self._finalize_cluster()
        self._cluster.clear()
        return fixation

    def _finalize_cluster(self) -> Fixation | None:
        if len(self._cluster) < 2:
            return None
        start = self._cluster[0][2]
        duration = self._cluster[-1][2] - start
        if duration < self.minimum_duration:
            return None
        xs = [point[0] for point in self._cluster]
        ys = [point[1] for point in self._cluster]
        return Fixation(
            x=sum(xs) / len(xs),
            y=sum(ys) / len(ys),
            start_time=start,
            duration=duration,
            dispersion=math.hypot(max(xs) - min(xs), max(ys) - min(ys)),
            sample_count=len(self._cluster),
        )
