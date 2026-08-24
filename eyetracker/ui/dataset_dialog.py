from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSession, CollectionPhase
from eyetracker.dataset.recorder import DatasetRecorder
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.tracking.tracker import Tracker


@dataclass(frozen=True, slots=True)
class DatasetPhase:
    """One pass of a capture, recorded under its own label.

    Offline replay has to be able to fit on one pass and score on another,
    the way the live pipeline fits a calibration and then benchmarks it. A
    single-pass dataset can only ever be scored in-sample, which is what made
    the earlier 143-frame recording agree with experiments that live sessions
    then contradicted (docs/RESEARCH_LOG.md, Finding 34).
    """

    name: str
    targets: tuple[CalibrationTarget, ...]
    title: str
    instruction: str


class DatasetCaptureDialog(QDialog):
    completed = Signal(object, int, int, object)

    def __init__(
        self,
        tracker: Tracker,
        monitor: MonitorGeometry,
        phases: tuple[DatasetPhase, ...],
        recorder: DatasetRecorder,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if not phases:
            raise ValueError("dataset capture needs at least one phase")
        self.tracker = tracker
        self.monitor = monitor
        self.recorder = recorder
        self.phases = phases
        self._phase_index = 0
        self._awaiting_space = True
        self._last_sequence = -1
        self._stopped = False
        self.session = self._session_for(phases[0])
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

    def _session_for(self, phase: DatasetPhase) -> CalibrationSession:
        return CalibrationSession(
            phase.targets,
            settle_seconds=0.45,
            # Long enough that a full window is worth many frames now that the
            # recorder no longer throttles, short enough that three passes of
            # 25 targets stay under about five minutes.
            collect_seconds=1.20,
            min_samples_per_target=8,
            min_confidence=self.recorder.minimum_confidence,
        )

    @property
    def phase(self) -> DatasetPhase:
        return self.phases[self._phase_index]

    @property
    def session_directory(self) -> Path:
        return self.recorder.session_directory

    @property
    def progress(self) -> float:
        return (self._phase_index + self.session.progress) / len(self.phases)

    def start(self) -> None:
        self.recorder.start()
        self._timer.start()
        self.showFullScreen()

    def _tick(self) -> None:
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
        if self._awaiting_space:
            self.update()
            return
        target = self.session.target
        prior_sample_count = len(self.session.samples)
        self.session.update(result)
        if result is not None and len(self.session.samples) > prior_sample_count:
            self.recorder.submit(result, target, self.phase.name)
        if self.session.phase is CollectionPhase.COMPLETE:
            if self._phase_index + 1 < len(self.phases):
                self._phase_index += 1
                self.session = self._session_for(self.phase)
                self._awaiting_space = True
            else:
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

    def _paint_instruction(self, painter: QPainter) -> None:
        painter.setPen(QColor("#f8fafc"))
        font = painter.font()
        font.setPixelSize(30)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            60,
            round(self.height() * 0.32),
            self.width() - 120,
            60,
            Qt.AlignmentFlag.AlignHCenter,
            self.phase.title,
        )
        font.setPixelSize(19)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#bfdbfe"))
        painter.drawText(
            120,
            round(self.height() * 0.32) + 78,
            self.width() - 240,
            160,
            int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap),
            self.phase.instruction,
        )
        painter.setPen(QColor("#fde68a"))
        font.setPixelSize(16)
        painter.setFont(font)
        painter.drawText(
            60,
            round(self.height() * 0.66),
            self.width() - 120,
            40,
            Qt.AlignmentFlag.AlignHCenter,
            f"Пасс {self._phase_index + 1} из {len(self.phases)}  ·  пробел — начать",
        )

    def _paint_target(self, painter: QPainter) -> None:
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
        painter.drawText(0, 32, self.width(), 42, Qt.AlignmentFlag.AlignHCenter, self.phase.title)
        font.setPixelSize(15)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#bfdbfe"))
        painter.drawText(
            40,
            76,
            self.width() - 80,
            46,
            Qt.AlignmentFlag.AlignHCenter,
            self.phase.instruction,
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        if self._awaiting_space:
            self._paint_instruction(painter)
            return
        self._paint_target(painter)

        painter.setPen(QColor("#cbd5e1"))
        font = painter.font()
        font.setPixelSize(15)
        painter.setFont(font)
        painter.drawText(
            40,
            self.height() - 64,
            self.width() - 80,
            30,
            Qt.AlignmentFlag.AlignHCenter,
            f"{round(self.progress * 100)}%  ·  {self.recorder.written_samples} кадров записано"
            "  ·  Esc — остановить и сохранить частичный набор",
        )
        painter.fillRect(
            0,
            self.height() - 8,
            round(self.width() * self.progress),
            8,
            QColor("#f59e0b"),
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        if self._awaiting_space and event.key() == Qt.Key.Key_Space:
            self._awaiting_space = False
            self.session.restart_settle()
            return
        super().keyPressEvent(event)
