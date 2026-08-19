from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class CameraFrame:
    sequence: int
    captured_monotonic: float
    timestamp_unix: float
    read_latency_ms: float
    image_bgr: NDArray[np.uint8]
    capture_fps: float = 0.0
