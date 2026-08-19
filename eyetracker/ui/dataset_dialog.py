from __future__ import annotations

import math
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSession, CollectionPhase
from eyetracker.dataset.recorder import DatasetRecorder
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.tracking.tracker import Tracker


class DatasetCaptureDialog(QDialog):
    completed = Signal(object, int, int, object)

    def __init__(
        self,
        tracker: Tracker,
        monitor: MonitorGeometry,
        targets: tuple[CalibrationTarget, ...],
        recorder: DatasetRecorder,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.tracker = tracker
        self.monitor = monitor
        self.recorder = recorder
        self.session = CalibrationSession(
            targets,
            settle_seconds=0.30,
            collect_seconds=1.50,
            min_samples_per_target=10,
            min_confidence=recorder.minimum_confidence,
        )
        self._last_sequence = -1
        self._stopped = False
        self.setWindowTitle("OpenGaze - developer dataset capture")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.BlankCursor)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    @property
    def session_directory(self) -> Path:
        return self.recorder.session_directory

    def start(self) -> None:
        self.recorder.start()
        self._timer.start()
        self.showFullScreen()

    def _tick(self) -> None:
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
        target = self.session.target
        prior_sample_count = len(self.session.samples)
        self.session.update(result)
        if result is not None and len(self.session.samples) > prior_sample_count:
            self.recorder.submit(result, target)
        if self.session.phase is CollectionPhase.COMPLETE:
            self._finish_capture()
        self.update()

    def _finish_capture(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._timer.stop()
        self.recorder.stop(complete=True)
        self.completed.emit(
            self.session_directory,
            self.recorder.written_samples,
            self.recorder.dropped_samples,
            self.recorder.last_error,
        )
        super().accept()

    def reject(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._timer.stop()
            self.recorder.stop(complete=False)
        super().reject()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        target = self.session.target
        x = round(target.x * self.width() / self.monitor.pixel_width)
        y = round(target.y * self.height() / self.monitor.pixel_height)
        center = self.rect().topLeft()
        center.setX(x)
        center.setY(y)
        radius = round(18 + 3 * math.sin(time.monotonic() * 5))
        painter.setPen(QPen(QColor("#fbbf24"), 4))
        painter.setBrush(QColor("#92400e"))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f8fafc"))
        painter.drawEllipse(center, 5, 5)

        painter.setPen(QColor("#f8fafc"))
        font = painter.font()
        font.setPixelSize(23)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            0,
            32,
            self.width(),
            42,
            Qt.AlignmentFlag.AlignHCenter,
            "Developer dataset capture",
        )
        font.setPixelSize(15)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#fde68a"))
        painter.drawText(
            40,
            76,
            self.width() - 80,
            46,
            Qt.AlignmentFlag.AlignHCenter,
            "Camera frames, normalized faces, eye crops and landmarks are being saved to disk.",
        )
        painter.setPen(QColor("#bfdbfe"))
        painter.drawText(
            40,
            108,
            self.width() - 80,
            46,
            Qt.AlignmentFlag.AlignHCenter,
            "Keep looking at the target while gently moving your head left/right and up/down.",
        )
        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(
            40,
            self.height() - 64,
            self.width() - 80,
            30,
            Qt.AlignmentFlag.AlignHCenter,
            f"{round(self.session.progress * 100)}%  |  Esc to stop and keep a partial dataset",
        )
        painter.fillRect(
            0,
            self.height() - 8,
            round(self.width() * self.session.progress),
            8,
            QColor("#f59e0b"),
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)
