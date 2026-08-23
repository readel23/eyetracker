from __future__ import annotations

from collections.abc import Sequence
from datetime import timezone
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

UTC = timezone.utc

try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        """Small Python 3.10-compatible subset of enum.StrEnum."""

        def __str__(self) -> str:
            return str(self.value)


def write_image(path: Path, image: NDArray[np.uint8], params: Sequence[int] = ()) -> None:
    """Encode and write an image, tolerating non-ASCII paths.

    `cv2.imwrite` hands the path to OpenCV's C++ layer, which on Windows
    converts it to the active ANSI codepage and silently returns False when
    that conversion loses characters. Every Russian-locale Windows install
    hits this by default: "Документы" is the standard Documents folder name,
    and a dataset capture written there produced an empty session and a
    mojibake error. Encoding in memory and writing the bytes through Python
    keeps the path in Unicode the whole way.
    """
    encoded, buffer = cv2.imencode(path.suffix or ".png", image, list(params))
    if not encoded:
        raise OSError(f"could not encode image for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.tobytes())


__all__ = ["UTC", "StrEnum", "write_image"]
