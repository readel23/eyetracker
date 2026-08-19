from __future__ import annotations

import numpy as np

from eyetracker.vision.blink_detector import BlinkDetector, BlinkState
from eyetracker.vision.models import EyeObservation
from eyetracker.vision.quality_estimator import face_image_quality_confidence, pose_confidence


def _eye(aspect_ratio: float) -> EyeObservation:
    return EyeObservation(np.zeros((4, 4, 3), dtype=np.uint8), (0, 0, 4, 4), aspect_ratio, 1.0)


def test_blink_detector_tracks_close_and_open_transitions() -> None:
    detector = BlinkDetector()
    assert detector.update(_eye(0.25), _eye(0.24)) is BlinkState.OPEN
    assert detector.update(_eye(0.10), _eye(0.11)) is BlinkState.CLOSING
    assert detector.update(_eye(0.10), _eye(0.11)) is BlinkState.CLOSED
    assert detector.update(_eye(0.24), _eye(0.23)) is BlinkState.OPENING
    assert detector.update(_eye(0.24), _eye(0.23)) is BlinkState.OPEN


def test_one_closed_or_missing_eye_blocks_binocular_gaze() -> None:
    detector = BlinkDetector()
    assert detector.update(_eye(0.10), _eye(0.25)) is BlinkState.CLOSING
    assert detector.gaze_blocked
    assert detector.update(_eye(0.10), _eye(0.25)) is BlinkState.CLOSED
    assert detector.update(_eye(0.25), _eye(0.25)) is BlinkState.OPENING
    assert detector.update(_eye(0.25), _eye(0.25)) is BlinkState.OPEN
    assert detector.update(None, _eye(0.25)) is BlinkState.CLOSED
    assert detector.gaze_blocked


def test_pose_confidence_penalizes_extreme_orientation() -> None:
    assert pose_confidence(0.0, 0.0, 0.0) == 1.0
    assert pose_confidence(70.0, 0.0, 0.0) < 0.2


def test_face_quality_ignores_sharp_background_around_blurry_face() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[::2, ::2] = 255
    image[1::2, 1::2] = 255
    image[50:210, 80:240] = 110
    landmarks = np.asarray([[110.0, 80.0], [210.0, 180.0]], dtype=np.float64)

    confidence = face_image_quality_confidence(image, landmarks, 120.0)

    assert confidence < 0.05


def test_face_quality_rejects_clipped_exposure() -> None:
    landmarks = np.asarray([[20.0, 20.0], [80.0, 80.0]], dtype=np.float64)
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    bright = np.full((100, 100, 3), 255, dtype=np.uint8)

    assert face_image_quality_confidence(dark, landmarks, 120.0) == 0.0
    assert face_image_quality_confidence(bright, landmarks, 120.0) == 0.0
