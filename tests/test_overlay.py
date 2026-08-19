from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from eyetracker.overlay.gaze_overlay import GazeOverlay, OverlayMode


def test_overlay_is_transparent_for_input_and_tracks_point() -> None:
    app = QApplication.instance() or QApplication([])
    overlay = GazeOverlay(OverlayMode.DOT)
    overlay.resize(800, 600)
    overlay.update_gaze(320.0, 240.0, 0.8)
    app.processEvents()

    assert overlay.current_point is not None
    assert overlay.current_point.x == 320.0
    assert overlay.current_point.confidence == 0.8
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput

    overlay.invalidate(grace_seconds=0.20)
    assert overlay.current_point is not None
    overlay.invalidate()
    assert overlay.current_point is None
    overlay.close()
