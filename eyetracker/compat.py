from __future__ import annotations

from datetime import timezone

UTC = timezone.utc

try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        """Small Python 3.10-compatible subset of enum.StrEnum."""

        def __str__(self) -> str:
            return str(self.value)


__all__ = ["UTC", "StrEnum"]
