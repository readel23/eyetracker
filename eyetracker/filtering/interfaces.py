from __future__ import annotations

from abc import ABC, abstractmethod


class TemporalFilter(ABC):
    @abstractmethod
    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        """Filter one screen point."""

    @abstractmethod
    def reset(self) -> None:
        """Forget prior points."""
