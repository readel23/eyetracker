from __future__ import annotations

import cv2
import numpy as np

from eyetracker.vision.eye_cropper import EyeCropper
from eyetracker.vision.models import FaceObservation


def test_eye_rotation_operates_on_local_regions(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    width, height = 1280, 720
    pixels = np.zeros((478, 3), dtype=np.float64)
    pixels[[33, 160, 158, 133, 153, 144], :2] = np.asarray(
        [[400, 300], [410, 292], [420, 293], [430, 300], [420, 307], [410, 308]]
    )
    pixels[[362, 385, 387, 263, 373, 380], :2] = np.asarray(
        [[500, 300], [510, 292], [520, 293], [530, 300], [520, 307], [510, 308]]
    )
    normalized = pixels.copy()
    normalized[:, 0] /= width
    normalized[:, 1] /= height
    face = FaceObservation(normalized, pixels, 1.0)
    image = np.full((height, width, 3), 127, dtype=np.uint8)

    original_warp = cv2.warpAffine
    sizes: list[tuple[int, int]] = []

    def observed_warp(*args, **kwargs):  # type: ignore[no-untyped-def]
        sizes.append(args[2])
        return original_warp(*args, **kwargs)

    monkeypatch.setattr(cv2, "warpAffine", observed_warp)
    left, right = EyeCropper((64, 64)).crop_pair(image, face)

    assert left is not None and left.image_bgr.shape == (64, 64, 3)
    assert right is not None and right.image_bgr.shape == (64, 64, 3)
    assert len(sizes) == 2
    assert all(local_width < width / 4 for local_width, _ in sizes)
    assert all(local_height < height / 4 for _, local_height in sizes)
