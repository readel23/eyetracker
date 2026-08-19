from __future__ import annotations

import numpy as np
import pytest

from eyetracker.config import FilteringConfig
from eyetracker.filtering.factory import create_temporal_filter
from eyetracker.filtering.kalman import KalmanGazeFilter


def test_kalman_reduces_stationary_noise() -> None:
    rng = np.random.default_rng(22)
    noisy = 500.0 + rng.normal(0.0, 15.0, 240)
    gaze_filter = KalmanGazeFilter(process_noise=300.0, measurement_noise=225.0)
    filtered = [
        gaze_filter.filter(value, 300.0, index / 60.0)[0] for index, value in enumerate(noisy)
    ]
    assert np.std(filtered[60:]) < np.std(noisy[60:]) * 0.45


def test_kalman_tracks_constant_velocity_and_resets() -> None:
    gaze_filter = KalmanGazeFilter()
    outputs = [gaze_filter.filter(index * 10.0, index * 5.0, index / 60.0) for index in range(30)]
    assert outputs[-1][0] == pytest.approx(290.0, abs=12.0)
    gaze_filter.reset()
    assert gaze_filter.filter(20.0, 30.0, 5.0) == (20.0, 30.0)


def test_filter_factory_selects_backend() -> None:
    assert isinstance(create_temporal_filter(FilteringConfig(backend="kalman")), KalmanGazeFilter)
    assert create_temporal_filter(FilteringConfig(enabled=False)) is None
    with pytest.raises(ValueError):
        create_temporal_filter(FilteringConfig(backend="unknown"))
