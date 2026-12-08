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
        gaze_filter.filter(value, 0.0, index / 60.0)[0] for index, value in enumerate(stationary)
    ]

    assert np.std(filtered[60:]) < np.std(stationary[60:]) * 0.35

    start = len(stationary)
    transition = [gaze_filter.filter(80.0, 0.0, (start + index) / 60.0)[0] for index in range(7)]
    assert transition[-1] >= 72.0


def test_filter_parameters_default_to_the_shipped_values(monkeypatch) -> None:
    monkeypatch.delenv("OPENGAZE_FILTER_MIN_CUTOFF", raising=False)
    monkeypatch.delenv("OPENGAZE_FILTER_BETA", raising=False)

    config = FilteringConfig()

    assert config.min_cutoff == pytest.approx(1.2)
    assert config.beta == pytest.approx(0.012)


def test_filter_parameters_can_be_overridden_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENGAZE_FILTER_MIN_CUTOFF", "0.1")
    monkeypatch.setenv("OPENGAZE_FILTER_BETA", "0.004")

    config = FilteringConfig()

    assert config.min_cutoff == pytest.approx(0.1)
    assert config.beta == pytest.approx(0.004)


@pytest.mark.parametrize("value", ["", "  ", "steady", "0", "-1", "1e9", "nan"])
def test_unusable_filter_overrides_fall_back_rather_than_failing_startup(
    monkeypatch, value: str
) -> None:
    monkeypatch.setenv("OPENGAZE_FILTER_MIN_CUTOFF", value)

    assert FilteringConfig().min_cutoff == pytest.approx(1.2)


def test_lower_cutoff_steadies_a_fixation_without_delaying_a_saccade() -> None:
    """The mechanism behind Finding 63, guarded so a later edit cannot lose it.

    One Euro widens its own cutoff in proportion to the signal's speed, so the
    steady-state cutoff governs a held fixation and barely participates in a
    jump. A change that made the steadier setting also the slower one would
    break the trade this project measured.
    """
    rng = np.random.default_rng(63)
    held = 400.0 + rng.normal(0.0, 8.0, size=120)
    step_to = 700.0

    def run(min_cutoff: float, beta: float) -> tuple[float, int]:
        gaze_filter = OneEuroGazeFilter(min_cutoff=min_cutoff, beta=beta)
        during_fixation = [
            gaze_filter.filter(value, 0.0, index / 60.0)[0] for index, value in enumerate(held)
        ]
        arrival = None
        for offset in range(120):
            moment = (len(held) + offset) / 60.0
            x, _ = gaze_filter.filter(step_to, 0.0, moment)
            if arrival is None and x >= 400.0 + 0.9 * (step_to - 400.0):
                arrival = offset
        return float(np.std(during_fixation[40:])), (arrival if arrival is not None else 120)

    shipped_wander, shipped_arrival = run(1.2, 0.012)
    steady_wander, steady_arrival = run(0.1, 0.004)

    # A quarter is well inside what the recordings showed -- they gave 57% --
    # and the synthetic noise here is white, while the real wander is correlated
    # over 250-300 ms, so the two numbers should not be expected to match.
    assert steady_wander < shipped_wander * 0.75
    assert steady_arrival <= shipped_arrival + 2
