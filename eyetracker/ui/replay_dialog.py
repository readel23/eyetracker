from __future__ import annotations

import math
import time
from collections import deque

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.recording.replay import ReplayTimeline
from eyetracker.tracking.gaze_sample import GazeSample


class ReplayDialog(QDialog):
    def __init__(self, timeline: ReplayTimeline, parent=None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self._started_at = time.monotonic()
        self._elapsed_before_pause = 0.0
        self._paused = False
        self._current: GazeSample | None = None
        self._trail: deque[GazeSample] = deque(maxlen=120)
        self.setWindowTitle("OpenGaze - recorded session replay")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._timer.start()
        self.showFullScreen()

    def _elapsed(self) -> float:
        if self._paused:
            return self._elapsed_before_pause
        return self._elapsed_before_pause + time.monotonic() - self._started_at

    def _tick(self) -> None:
        if self._paused:
            return
        for sample in self.timeline.advance(self._elapsed()):
            if (
                sample.valid
                and math.isfinite(sample.filtered_x)
                and math.isfinite(sample.filtered_y)
            ):
                self._current = sample
                self._trail.append(sample)
            else:
                self._current = None
        if self.timeline.complete:
            self._paused = True
            self._elapsed_before_pause = self.timeline.duration
            self._timer.stop()
        self.update()

    def _toggle_pause(self) -> None:
        if self.timeline.complete:
            return
        if self._paused:
            self._started_at = time.monotonic()
            self._paused = False
            self._timer.start()
        else:
            self._elapsed_before_pause = self._elapsed()
            self._paused = True
            self._timer.stop()
        self.update()

    def _restart(self) -> None:
        self.timeline.reset()
        self._current = None
        self._trail.clear()
        self._elapsed_before_pause = 0.0
        self._started_at = time.monotonic()
        self._paused = False
        self._timer.start()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        if self._trail:
            first_timestamp = self._trail[-1].timestamp - 0.8
            for sample in self._trail:
                opacity = max(0.0, min(1.0, (sample.timestamp - first_timestamp) / 0.8))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(34, 211, 238, round(110 * opacity)))
                painter.drawEllipse(QPointF(sample.filtered_x, sample.filtered_y), 4.0, 4.0)
        if self._current is not None:
            point = QPointF(self._current.filtered_x, self._current.filtered_y)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#22d3ee"), 4))
            painter.drawEllipse(point, 12.0, 12.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#f8fafc"))
            painter.drawEllipse(point, 3.0, 3.0)
        painter.setPen(QColor("#f8fafc"))
        font = painter.font()
        font.setPixelSize(18)
        font.setBold(True)
        painter.setFont(font)
        state = "COMPLETE" if self.timeline.complete else ("PAUSED" if self._paused else "PLAYING")
        painter.drawText(
            0,
            24,
            self.width(),
            34,
            Qt.AlignmentFlag.AlignHCenter,
            f"Recorded gaze replay - {state}",
        )
        font.setPixelSize(14)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(
            0,
            self.height() - 46,
            self.width(),
            28,
            Qt.AlignmentFlag.AlignHCenter,
            "Space pause/resume | R restart | Esc close",
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._timer.stop()
            self.reject()
        elif event.key() == Qt.Key.Key_Space:
            self._toggle_pause()
        elif event.key() == Qt.Key.Key_R:
            self._restart()
        else:
            super().keyPressEvent(event)
