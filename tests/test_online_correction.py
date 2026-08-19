from __future__ import annotations

import numpy as np
import pytest

from eyetracker.calibration.online_correction import OnlineResidualLayer


def test_online_residual_layer_bounds_memory_and_round_trips() -> None:
    layer = OnlineResidualLayer(max_anchors=3)
    for index in range(5):
        layer.add(np.asarray([float(index), 0.0]), np.asarray([10.0, 2.0]), 0.15)
    assert len(layer.centers) == 3
    restored = OnlineResidualLayer.from_dict(layer.to_dict())
    query = np.asarray([[4.0, 0.0]])
    np.testing.assert_allclose(restored.correction(query), layer.correction(query))


def test_online_residual_correction_cannot_accumulate_unbounded_drift() -> None:
    layer = OnlineResidualLayer(max_correction_px=60.0)
    for _ in range(64):
        layer.add(np.zeros(3), np.asarray([250.0, -250.0]), 1.0)

    correction = layer.correction(np.zeros((1, 3)))[0]

    assert np.linalg.norm(correction) == pytest.approx(60.0)
