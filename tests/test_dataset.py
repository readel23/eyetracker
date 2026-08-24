from __future__ import annotations

import csv
import json
import threading
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from benchmarks.compare_gaze import _gaze_configuration_from_metadata
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import calibration_context_fingerprint
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.compat import write_image
from eyetracker.config import GazeConfig, ScreenConfig
from eyetracker.dataset.recorder import DatasetRecorder, create_dataset_session
from eyetracker.dataset.replay import load_calibration_arrays, read_dataset
from eyetracker.screen.geometry import MonitorGeometry
from tests.test_calibration import _vision_result


def test_dataset_session_directory_never_overwrites(tmp_path: Path) -> None:
    moment = datetime(2026, 8, 10, 12, 30, 45, tzinfo=UTC)
    first = create_dataset_session(tmp_path, moment)
    second = create_dataset_session(tmp_path, moment)
    assert first.name == "session_20260810_123045"
    assert second.name == "session_20260810_123045_01"


def test_dataset_recorder_writes_images_features_and_metadata(tmp_path: Path) -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = CalibrationTarget(960.0, 540.0, "center")
    session_directory = create_dataset_session(tmp_path)
    intrinsics = CameraIntrinsics(
        0,
        1280,
        720,
        np.asarray([[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        0.2,
        20,
    )
    recorder = DatasetRecorder(
        session_directory,
        monitor,
        (target,),
        minimum_interval_seconds=0.0,
        capture_context={
            "calibration": calibration_context_fingerprint(
                0, 1280, 720, GazeConfig().model_path, intrinsics
            ),
            "gaze": {
                "image_size": [224, 224],
                "normalized_focal_length": 960.0,
                "normalized_distance_mm": 600.0,
            },
        },
    )
    recorder.start()
    for index in range(3):
        result = replace(_vision_result(index), timestamp_unix=100.0 + index * 0.1)
        assert recorder.submit(result, target)
    recorder.stop()

    metadata = json.loads((session_directory / "metadata.json").read_text(encoding="utf-8"))
    with (session_directory / "samples.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert metadata["complete"] is True
    assert metadata["contains_identifiable_camera_images"] is True
    assert metadata["written_samples"] == 3
    assert metadata["dataset_version"] == 4
    assert metadata["calibration_feature_names"] == list(FEATURE_NAMES)
    assert metadata["capture_context"]["calibration"]["camera_intrinsics"] is not None
    replay_config, replay_intrinsics = _gaze_configuration_from_metadata(
        metadata, Path("candidate.safetensors"), "cpu"
    )
    assert replay_config.image_size == (224, 224)
    assert replay_config.normalized_focal_length == 960.0
    assert replay_intrinsics is not None
    np.testing.assert_allclose(replay_intrinsics.matrix, intrinsics.matrix)
    assert len(rows) == 3
    assert (session_directory / rows[0]["frame_path"]).is_file()
    feature_bundle = np.load(session_directory / rows[0]["features_path"])
    assert feature_bundle["landmarks_normalized"].shape == (478, 3)
    assert feature_bundle["calibration_features"].shape == (len(FEATURE_NAMES),)
    _, records = read_dataset(session_directory)
    features, targets, weights = load_calibration_arrays(session_directory)
    assert len(records) == 3
    assert features.shape == (3, len(FEATURE_NAMES))
    assert targets.shape == (3, 2)
    assert np.all(weights > 0)


def test_cancelled_dataset_is_marked_partial(tmp_path: Path) -> None:
    monitor = MonitorGeometry.from_config(ScreenConfig())
    target = CalibrationTarget(960.0, 540.0, "center")
    session_directory = create_dataset_session(tmp_path)
    recorder = DatasetRecorder(session_directory, monitor, (target,))
    recorder.start()
    recorder.stop(complete=False)
    metadata = json.loads((session_directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["complete"] is False


def test_dataset_stop_does_not_block_after_writer_has_already_failed(tmp_path: Path) -> None:
    (tmp_path / "session").mkdir()
    recorder = DatasetRecorder(
        tmp_path / "session",
        MonitorGeometry.from_config(ScreenConfig()),
        (),
    )
    ended = threading.Thread(target=lambda: None)
    ended.start()
    ended.join()
    recorder._thread = ended
    for _ in range(recorder._queue.maxsize):
        recorder._queue.put_nowait(None)

    recorder.stop(complete=True)

    assert recorder._thread is None


def test_dataset_images_write_to_a_non_ascii_path(tmp_path: Path) -> None:
    """`cv2.imwrite` silently fails on paths it cannot fit in the ANSI codepage.

    Every Russian-locale Windows install hits this by default -- "Документы"
    is the standard Documents folder name -- and a real capture there ended
    with zero written samples and a mojibake error message.
    """
    destination = tmp_path / "Документы" / "data" / "frames" / "000000.jpg"

    write_image(destination, np.zeros((8, 8, 3), dtype=np.uint8), (cv2.IMWRITE_JPEG_QUALITY, 90))

    assert destination.exists()
    assert destination.stat().st_size > 0


def test_recorder_labels_each_sample_with_its_capture_phase(tmp_path):
    """Replay fits on one pass and scores on another; the label is what splits them."""
    session_directory = create_dataset_session(tmp_path)
    recorder = DatasetRecorder(
        session_directory,
        MonitorGeometry.from_config(ScreenConfig()),
        (CalibrationTarget(100.0, 200.0, "a"),),
        minimum_interval_seconds=0.0,
    )
    target = CalibrationTarget(100.0, 200.0, "a")
    recorder.start()
    for index, phase in enumerate(("calibration", "calibration", "still", "motion")):
        result = replace(_vision_result(index), timestamp_unix=100.0 + index * 0.05)
        assert recorder.submit(result, target, phase)
    recorder.stop()

    with (session_directory / "samples.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert [row["phase"] for row in rows] == ["calibration", "calibration", "still", "motion"]
    metadata = json.loads((session_directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["phase_counts"] == {"calibration": 2, "still": 1, "motion": 1}


def test_recorder_without_a_throttle_keeps_consecutive_frames(tmp_path):
    """The 80 ms default threw away most of a capture that asks for head motion."""
    session_directory = create_dataset_session(tmp_path)
    recorder = DatasetRecorder(
        session_directory,
        MonitorGeometry.from_config(ScreenConfig()),
        (CalibrationTarget(100.0, 200.0, "a"),),
        minimum_confidence=0.05,
        minimum_interval_seconds=0.0,
    )
    target = CalibrationTarget(100.0, 200.0, "a")
    recorder.start()
    accepted = sum(
        recorder.submit(
            replace(_vision_result(index), timestamp_unix=100.0 + index / 30.0), target, "motion"
        )
        for index in range(10)
    )
    recorder.stop()

    assert accepted == 10
