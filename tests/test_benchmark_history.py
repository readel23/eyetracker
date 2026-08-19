from __future__ import annotations

from pathlib import Path

import numpy as np

from eyetracker.calibration.benchmark import BenchmarkMetrics, benchmark_targets
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    TemporalValidationFrame,
    ValidationObservation,
)
from eyetracker.config import ScreenConfig
from eyetracker.recording.benchmark_history import BenchmarkHistoryStore
from eyetracker.screen.geometry import MonitorGeometry


def test_benchmark_history_appends_comparable_records(tmp_path: Path) -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    metrics = BenchmarkMetrics(10.0, 9.0, 15.0, 18.0, 2.7, 0.3, 25)
    store = BenchmarkHistoryStore(tmp_path / "history.jsonl")
    store.append(metrics, monitor, model=None)
    store.append(metrics, monitor, model=None)

    records = store.read_all()
    assert len(records) == 2
    assert records[0]["metrics"]["median_error_px"] == 9.0


def test_benchmark_history_skips_corrupt_lines(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    path.write_text('{"valid":true}\nnot-json\n', encoding="utf-8")
    assert BenchmarkHistoryStore(path).read_all() == [{"valid": True}]


def test_benchmark_history_saves_per_point_and_numeric_replay(tmp_path: Path) -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = benchmark_targets(monitor, count=1)[0]
    observation = ValidationObservation(target, target.x + 12.0, target.y - 5.0, 600.0)
    feature = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    sample = GeometryValidationSample(
        target,
        feature,
        np.asarray([0.0, 0.0, 600.0]),
        np.asarray([0.0, 0.0, -1.0]),
        0.9,
        600.0,
        timestamp_unix=1234.5,
        displayed_x=target.x + 5.0,
        displayed_y=target.y - 2.0,
    )
    temporal = [
        TemporalValidationFrame(
            target,
            1234.4,
            target.x,
            target.y,
            target.x - 20.0,
            target.y,
            "settling",
            0.9,
        ),
        TemporalValidationFrame(
            target,
            1234.5,
            target.x,
            target.y,
            target.x + 5.0,
            target.y - 2.0,
            "collecting",
            0.9,
        ),
    ]
    store = BenchmarkHistoryStore(tmp_path / "history.jsonl")

    replay_path = store.append(
        BenchmarkMetrics(13.0, 13.0, 13.0, 13.0, 3.0, 0.3, 1),
        monitor,
        model=None,
        observations=[observation],
        samples=[sample],
        temporal_frames=temporal,
        target_variant="confirmation",
        model_label="ray-local-dense + eyes + mouth",
        context={"camera_index": 2, "capture_width": 1280, "capture_height": 720},
    )

    assert replay_path is not None and replay_path.is_file()
    record = store.read_all()[0]
    assert record["points"][0]["error_px"] == 13.0
    assert record["target_variant"] == "confirmation"
    assert record["model_label"] == "ray-local-dense + eyes + mouth"
    assert record["context"]["camera_index"] == 2
    with np.load(replay_path, allow_pickle=False) as payload:
        assert payload["features"].shape == (1, len(FEATURE_NAMES))
        np.testing.assert_allclose(payload["targets"], [[target.x, target.y]])
        assert payload["neural_raw_gaze_directions"].shape == (1, 3)
        assert payload["timestamps_unix"].tolist() == [1234.5]
        np.testing.assert_allclose(payload["displayed_points"], [[target.x + 5.0, target.y - 2.0]])
        assert payload["temporal_phases"].tolist() == ["settling", "collecting"]
        np.testing.assert_allclose(
            payload["temporal_displayed_points"],
            [[target.x - 20.0, target.y], [target.x + 5.0, target.y - 2.0]],
        )
