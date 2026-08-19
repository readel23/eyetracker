from __future__ import annotations

import numpy as np
import pytest

from eyetracker.gaze.binocular_fusion import EyeGazeEstimate, fuse_binocular_gaze
from eyetracker.gaze.models import GazeRay


def _eye(origin_x: float, direction_x: float, confidence: float) -> EyeGazeEstimate:
    return EyeGazeEstimate(
        GazeRay(
            np.asarray([origin_x, 0.0, 600.0]),
            np.asarray([direction_x, 0.0, -1.0]),
        ),
        confidence,
    )


def test_binocular_fusion_weights_visible_eye_more_strongly() -> None:
    fused = fuse_binocular_gaze(_eye(-30.0, -0.3, 0.2), _eye(30.0, 0.1, 0.9))
    assert fused.right_weight > fused.left_weight
    assert fused.ray.origin[0] > 0.0
    assert fused.ray.direction[0] > -0.1
    assert np.linalg.norm(fused.ray.direction) == pytest.approx(1.0)


def test_binocular_fusion_handles_temporary_loss_of_one_eye() -> None:
    right = _eye(30.0, 0.1, 0.8)
    fused = fuse_binocular_gaze(None, right)
    assert fused.right_weight == 1.0
    assert fused.left_weight == 0.0
    assert fused.confidence == pytest.approx(0.8)


def test_binocular_fusion_rejects_no_confident_eye() -> None:
    with pytest.raises(ValueError):
        fuse_binocular_gaze(_eye(-30.0, 0.0, 0.0), None)
