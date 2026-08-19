from __future__ import annotations

from pathlib import Path

import cv2

from eyetracker.filtering.fixation import FixationDetector
from eyetracker.recording.csv_recorder import CsvRecorder
from eyetracker.recording.heatmap import export_heatmap
from eyetracker.recording.replay import ReplayTimeline, iter_recording
from eyetracker.tracking.gaze_sample import GazeSample


def _sample(timestamp: float, x: float, y: float) -> GazeSample:
    return GazeSample(
        timestamp,
        x,
        y,
        x,
        y,
        x,
        y,
        0.9,
        0.8,
        0.85,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        600.0,
        False,
        True,
    )


def test_csv_recording_replay_and_heatmap(tmp_path: Path) -> None:
    csv_path = tmp_path / "session.csv"
    recorder = CsvRecorder(csv_path)
    recorder.start()
    for index in range(12):
        recorder.submit_sample(_sample(100.0 + index / 60.0, 40.0 + index, 30.0))
    recorder.stop()

    replayed = list(iter_recording(csv_path))
    assert recorder.written_samples == 12
    assert len(replayed) == 12
    assert recorder.fixation_path.is_file()
    assert replayed[0].filtered_x == 40.0
    output_path = tmp_path / "heatmap.png"
    assert export_heatmap(csv_path, output_path, 160, 90, kernel_size=15) == 12
    image = cv2.imread(str(output_path))
    assert image is not None
    assert image.shape == (90, 160, 3)


def test_fixation_detector_emits_stable_cluster() -> None:
    detector = FixationDetector(minimum_duration=0.1, max_dispersion_px=20.0)
    for index in range(8):
        assert detector.update(100.0 + index % 2, 200.0, index * 0.02) is None
    fixation = detector.update(400.0, 400.0, 0.2)

    assert fixation is not None
    assert fixation.duration >= 0.1
    assert fixation.sample_count == 8


def test_fixation_detector_does_not_merge_slow_unbounded_drift() -> None:
    detector = FixationDetector(minimum_duration=0.1, max_dispersion_px=30.0)
    emitted = None
    for index in range(20):
        result = detector.update(index * 3.0, 100.0, index * 0.02)
        emitted = emitted or result
    assert emitted is not None
    assert emitted.dispersion <= 30.0


def test_replay_timeline_preserves_recorded_timing_and_speed() -> None:
    samples = [_sample(10.0, 1.0, 2.0), _sample(10.5, 3.0, 4.0), _sample(11.0, 5.0, 6.0)]
    timeline = ReplayTimeline(samples, speed=2.0)
    assert timeline.duration == 0.5
    assert timeline.advance(0.0) == [samples[0]]
    assert timeline.advance(0.24) == []
    assert timeline.advance(0.25) == [samples[1]]
    assert timeline.advance(0.5) == [samples[2]]
    assert timeline.complete
    timeline.reset()
    assert not timeline.complete
