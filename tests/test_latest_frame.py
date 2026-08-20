from __future__ import annotations

import unittest

import cv2
import numpy as np
import pytest

from eyetracker.camera.camera_manager import CameraManager
from eyetracker.camera.frame import CameraFrame
from eyetracker.config import CameraConfig


class CameraFrameTests(unittest.TestCase):
    def test_frame_metadata_is_kept_with_image(self) -> None:
        image = np.zeros((4, 8, 3), dtype=np.uint8)
        frame = CameraFrame(7, 12.5, 1000.0, 3.2, image)
        self.assertEqual(frame.sequence, 7)
        self.assertEqual(frame.image_bgr.shape, (4, 8, 3))
        self.assertAlmostEqual(frame.read_latency_ms, 3.2)


if __name__ == "__main__":
    unittest.main()


class _FakeCapture:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.opened = True
        self.first = True
        self.properties: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened

    def set(self, key: int, value: float) -> bool:
        self.properties[key] = value
        return True

    def get(self, key: int) -> float:
        return self.properties.get(key, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.first:
            self.first = False
            return True, self.image.copy()
        return False, None

    def release(self) -> None:
        self.opened = False


class _NoSignalCapture(_FakeCapture):
    def read(self) -> tuple[bool, np.ndarray | None]:
        return False, None


def test_camera_rejects_silent_resolution_fallback(monkeypatch) -> None:
    capture = _FakeCapture(np.zeros((480, 640, 3), dtype=np.uint8))
    monkeypatch.setattr("eyetracker.camera.camera_manager.cv2.VideoCapture", lambda *_: capture)
    manager = CameraManager(CameraConfig(width=1280, height=720))

    with np.testing.assert_raises_regex(RuntimeError, "negotiated 640x480"):
        manager.start()

    assert not capture.opened
    assert manager.active_device is None


def test_camera_seeds_first_negotiated_frame(monkeypatch) -> None:
    capture = _FakeCapture(np.full((720, 1280, 3), 80, dtype=np.uint8))
    monkeypatch.setattr("eyetracker.camera.camera_manager.cv2.VideoCapture", lambda *_: capture)
    manager = CameraManager(CameraConfig(width=1280, height=720, fps=60))
    manager.start()
    try:
        frame = manager.latest_frame()
        assert frame is not None
        assert frame.sequence == 1
        assert frame.image_bgr.shape == (720, 1280, 3)
        assert manager.active_device is not None
        assert (manager.active_device.width, manager.active_device.height) == (1280, 720)
    finally:
        manager.stop()


def test_discover_keeps_named_virtual_camera_when_source_has_no_signal(monkeypatch) -> None:
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    monkeypatch.setattr(
        "eyetracker.camera.camera_manager.cv2.VideoCapture",
        lambda *_: _NoSignalCapture(np.zeros((720, 1280, 3), dtype=np.uint8)),
    )

    devices = CameraManager.discover(max_index=1)

    assert len(devices) == 1
    assert devices[0].index == 0
    assert devices[0].label == "Camo"
    assert not devices[0].available


def test_camera_falls_back_when_first_backend_returns_black(monkeypatch) -> None:
    captures = iter(
        (
            _FakeCapture(np.zeros((720, 1280, 3), dtype=np.uint8)),
            _FakeCapture(np.full((720, 1280, 3), 90, dtype=np.uint8)),
        )
    )
    monkeypatch.setattr(
        CameraManager,
        "_backend_candidates",
        staticmethod(lambda: (cv2.CAP_MSMF, cv2.CAP_DSHOW)),
    )
    monkeypatch.setattr(
        "eyetracker.camera.camera_manager.cv2.VideoCapture", lambda *_: next(captures)
    )
    manager = CameraManager(CameraConfig(width=1280, height=720))

    manager.start()
    try:
        assert manager.active_device is not None
        assert manager.active_device.backend == "DirectShow"
        assert manager.latest_frame() is not None
    finally:
        manager.stop()


class _UnlimitedFakeCapture(_FakeCapture):
    """Unlike _FakeCapture, keeps returning frames after the first read --
    needed to exercise the post-signal-check settle period _lock_exposure
    reads through before writing camera controls.
    """

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.first = False
        return True, self.image.copy()


class _AutoExposureStuckCapture(_UnlimitedFakeCapture):
    """Models a driver that reports success but silently ignores
    CAP_PROP_AUTO_EXPOSURE -- the exact MSMF-on-Windows failure mode
    _lock_exposure's readback verification exists to catch.
    """

    def set(self, key: int, value: float) -> bool:
        if key == cv2.CAP_PROP_AUTO_EXPOSURE:
            return True  # accepted, but silently not applied
        self.properties[key] = value
        return True


def test_lock_exposure_uses_dshow_convention_and_verifies_the_readback() -> None:
    capture = _UnlimitedFakeCapture(np.full((720, 1280, 3), 90, dtype=np.uint8))

    locked, last_frame = CameraManager._lock_exposure(capture, cv2.CAP_DSHOW)

    assert locked
    assert capture.properties[cv2.CAP_PROP_AUTO_EXPOSURE] == pytest.approx(0.25)
    assert last_frame is not None


def test_lock_exposure_uses_msmf_convention() -> None:
    capture = _UnlimitedFakeCapture(np.full((720, 1280, 3), 90, dtype=np.uint8))

    locked, _ = CameraManager._lock_exposure(capture, cv2.CAP_MSMF)

    assert locked
    assert capture.properties[cv2.CAP_PROP_AUTO_EXPOSURE] == pytest.approx(0.0)


def test_lock_exposure_reports_unlocked_when_the_driver_ignores_the_request() -> None:
    # DSHOW specifically: its manual value (0.25) cannot be confused with a
    # missing/default property readback (0.0), so this is the one backend
    # where the readback can actually distinguish "ignored" from "locked".
    # MSMF's own manual value is 0.0, identical to a fake/missing readback's
    # default -- see _lock_exposure's docstring for why that backend's
    # verification is inherently weaker, not a gap in this test.
    capture = _AutoExposureStuckCapture(np.full((720, 1280, 3), 90, dtype=np.uint8))

    locked, _ = CameraManager._lock_exposure(capture, cv2.CAP_DSHOW)

    assert not locked


def test_camera_manager_records_exposure_lock_status_on_the_active_device(monkeypatch) -> None:
    capture = _UnlimitedFakeCapture(np.full((720, 1280, 3), 90, dtype=np.uint8))
    monkeypatch.setattr("eyetracker.camera.camera_manager.cv2.VideoCapture", lambda *_: capture)
    manager = CameraManager(CameraConfig(width=1280, height=720))

    manager.start()
    try:
        assert manager.active_device is not None
        assert manager.active_device.exposure_locked is True
    finally:
        manager.stop()


def test_camera_manager_skips_locking_when_disabled_in_config(monkeypatch) -> None:
    capture = _UnlimitedFakeCapture(np.full((720, 1280, 3), 90, dtype=np.uint8))
    monkeypatch.setattr("eyetracker.camera.camera_manager.cv2.VideoCapture", lambda *_: capture)
    manager = CameraManager(CameraConfig(width=1280, height=720, lock_exposure=False))

    manager.start()
    try:
        assert manager.active_device is not None
        assert manager.active_device.exposure_locked is None
        assert cv2.CAP_PROP_AUTO_EXPOSURE not in capture.properties
    finally:
        manager.stop()
