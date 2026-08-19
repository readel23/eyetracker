from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.features import (
    LEFT_EYE_CORNERS,
    LEFT_EYE_LID_PAIRS,
    LEFT_IRIS,
    LEGACY_FEATURE_NAMES_V3,
    MODEL_FEATURE_NAMES,
    _eye_geometry,
    select_model_features,
)
from eyetracker.vision.models import FaceObservation


def _face_with_left_eye(aperture_px: float) -> FaceObservation:
    pixels = np.zeros((478, 3), dtype=np.float64)
    outer_index, inner_index = LEFT_EYE_CORNERS
    pixels[outer_index, :2] = [100.0, 100.0]
    pixels[inner_index, :2] = [200.0, 100.0]
    for upper_index, lower_index in LEFT_EYE_LID_PAIRS:
        pixels[upper_index, :2] = [150.0, 100.0 - aperture_px / 2.0]
        pixels[lower_index, :2] = [150.0, 100.0 + aperture_px / 2.0]
    pixels[LEFT_IRIS, :2] = [150.0, 100.0]
    normalized = pixels.copy()
    normalized[:, 0] /= 1280.0
    normalized[:, 1] /= 720.0
    return FaceObservation(normalized, pixels, 1.0)


def test_eye_geometry_separates_gaze_position_from_eye_openness() -> None:
    normal = _eye_geometry(
        _face_with_left_eye(20.0), LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LID_PAIRS
    )
    wide = _eye_geometry(_face_with_left_eye(40.0), LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LID_PAIRS)

    assert normal[:3] == pytest.approx((0.5, 0.0, 0.0))
    assert wide[:3] == pytest.approx((0.5, 0.0, 0.0))
    assert normal[3] == pytest.approx(0.2)
    assert wide[3] == pytest.approx(0.4)


def test_eye_geometry_uses_pixel_isotropic_basis() -> None:
    face = _face_with_left_eye(20.0)
    distorted_normalized = face.landmarks_normalized.copy()
    distorted_normalized[:, 1] *= 4.0
    distorted = FaceObservation(distorted_normalized, face.landmarks_pixels, 1.0)

    expected = _eye_geometry(face, LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LID_PAIRS)
    actual = _eye_geometry(distorted, LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LID_PAIRS)
    assert actual == pytest.approx(expected)


def test_legacy_recorded_features_remain_replayable() -> None:
    legacy = np.arange(len(LEGACY_FEATURE_NAMES_V3), dtype=np.float64)
    selected = select_model_features(legacy)

    assert selected.shape == (len(MODEL_FEATURE_NAMES),)
    assert selected[MODEL_FEATURE_NAMES.index("gaze_yaw")] == 0.0
    assert selected[MODEL_FEATURE_NAMES.index("left_iris_lid_y")] == 0.0
