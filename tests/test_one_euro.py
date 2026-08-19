from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from eyetracker.config import FilteringConfig, ScreenConfig
from eyetracker.filtering.factory import create_temporal_filter
from eyetracker.filtering.one_euro import OneEuroGazeFilter
from eyetracker.screen.geometry import MonitorGeometry


def test_one_euro_reduces_stationary_noise() -> None:
    rng = np.random.default_rng(5)
    noisy = 500.0 + rng.normal(0.0, 12.0, size=180)
    gaze_filter = OneEuroGazeFilter(min_cutoff=1.0, beta=0.0)
    filtered = [
        gaze_filter.filter(value, 300.0, index / 60.0)[0] for index, value in enumerate(noisy)
    ]

    assert np.std(filtered[30:]) < np.std(noisy[30:]) * 0.5


def test_one_euro_follows_fast_motion_more_quickly_with_beta() -> None:
    fixed = OneEuroGazeFilter(min_cutoff=1.0, beta=0.0)
    adaptive = OneEuroGazeFilter(min_cutoff=1.0, beta=0.01)
    fixed.filter(0.0, 0.0, 0.0)
    adaptive.filter(0.0, 0.0, 0.0)

    fixed_x, _ = fixed.filter(1000.0, 0.0, 1.0 / 60.0)
    adaptive_x, _ = adaptive.filter(1000.0, 0.0, 1.0 / 60.0)
    assert adaptive_x > fixed_x


def test_one_euro_rejects_non_finite_values_and_can_reset() -> None:
    gaze_filter = OneEuroGazeFilter()
    gaze_filter.filter(10.0, 20.0, 1.0)
    gaze_filter.reset()
    assert gaze_filter.filter(100.0, 200.0, 2.0) == (100.0, 200.0)
    with pytest.raises(ValueError):
        gaze_filter.filter(float("nan"), 0.0, 3.0)


def test_one_euro_outlier_does_not_leave_cutoff_in_feedback_runaway() -> None:
    gaze_filter = OneEuroGazeFilter(min_cutoff=0.8, beta=0.006, derivative_cutoff=1.0)
    values = [500.0] * 20 + [650.0] + [500.0] * 50
    outputs = [
        gaze_filter.filter(value, 300.0, index / 60.0)[0] for index, value in enumerate(values)
    ]

    assert abs(outputs[-1] - 500.0) < 2.0
    assert abs(gaze_filter._x.derivative) < 1.0


def test_one_euro_physical_response_is_independent_of_screen_resolution() -> None:
    full_hd = MonitorGeometry.from_config(ScreenConfig())
    four_k = MonitorGeometry.from_config(
        replace(ScreenConfig(), pixel_width=3840, pixel_height=2160)
    )
    config = FilteringConfig(min_cutoff=1.0, beta=0.012)
    filters = [
        create_temporal_filter(config, full_hd),
        create_temporal_filter(config, four_k),
    ]
    outputs = []
    for gaze_filter, monitor in zip(filters, (full_hd, four_k), strict=True):
        assert gaze_filter is not None
        physical = []
        for index, x_mm in enumerate([0.0] * 5 + [120.0] * 12):
            x_px, y_px = monitor.millimeters_to_pixels(x_mm, 0.0)
            filtered_x, filtered_y = gaze_filter.filter(x_px, y_px, index / 60.0)
            physical.append(monitor.pixels_to_millimeters(filtered_x, filtered_y))
        outputs.append(np.asarray(physical))

    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-9)


def test_fixation_mode_strongly_reduces_jitter_without_long_saccade_lag() -> None:
    rng = np.random.default_rng(17)
    gaze_filter = OneEuroGazeFilter(min_cutoff=1.2, beta=0.012)
    stationary = rng.normal(0.0, 3.0, size=240)
    filtered = [
        gaze_filter.filter(value, 0.0, index / 60.0)[0]
        for index, value in enumerate(stationary)
    ]

    assert np.std(filtered[60:]) < np.std(stationary[60:]) * 0.35

    start = len(stationary)
    transition = [
        gaze_filter.filter(80.0, 0.0, (start + index) / 60.0)[0]
        for index in range(7)
    ]
    assert transition[-1] >= 72.0
