from __future__ import annotations

import math
import time
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.calibration.benchmark import (
    BenchmarkMetrics,
    benchmark_targets,
    calculate_benchmark_metrics,
    with_head_motion_metrics,
    with_runtime_metrics,
)
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    TemporalValidationFrame,
    ValidationObservation,
    ValidationSession,
)
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.tracking.tracker import Tracker
from eyetracker.ui.i18n import tr
from eyetracker.vision.models import PipelineMetrics


@dataclass(frozen=True, slots=True)
class BenchmarkRunResult:
    """Immutable benchmark payload that survives closing the fullscreen dialog."""

    metrics: BenchmarkMetrics
    observations: tuple[ValidationObservation, ...]
    geometry_samples: tuple[GeometryValidationSample, ...]
    temporal_frames: tuple[TemporalValidationFrame, ...]
    target_variant: str


class BenchmarkDialog(QDialog):
    completed = Signal(object)
    _INSTRUCTION_SECONDS = 5.0

    def __init__(
        self,
        tracker: Tracker,
        monitor: MonitorGeometry,
        parent=None,
        language: str = "en",
        target_variant: str = "standard",
    ) -> None:
        super().__init__(parent)
        self.language = language
        self.target_variant = target_variant
        self.tracker = tracker
        self.monitor = monitor
        self.session = ValidationSession(
            benchmark_targets(monitor, variant=target_variant),
            # Doubled from 0.55/0.75s for the same reason the main
            # calibration session's window was doubled (calibration_dialog
            # .py, "Doubled from 0.45s"): RAW gaze noise is temporally
            # correlated over ~250-300ms (docs/RESEARCH_LOG.md, Finding 9),
            # so a short window under-averages. Here there is also direct
            # live evidence beyond that general reasoning: the user reported
            # "не успеваю довести взгляд" (cannot bring gaze to the target
            # in time) on a dense 25-point grid, and that session's own
            # results showed exactly the pattern under-settling would
            # produce -- accuracy near the grid's centre but visibly worse
            # toward the edges/corners, i.e. specifically where saccades are
            # largest and take longest to land and settle, while the settle
            # window is the same fixed 0.55s regardless of jump size.
            settle_seconds=0.90,
            collect_seconds=0.90,
            min_samples_per_target=12,
        )
        self._last_sequence = -1
        self._runtime_metrics: list[PipelineMetrics] = []
        self._instruction_until = 0.0
        self._instruction_resume_pending = False
        self.setWindowTitle(f"OpenGaze - {tr(language, '25-point benchmark')}")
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

    def start(self) -> None:
        self._instruction_until = time.monotonic() + self._INSTRUCTION_SECONDS
        self._instruction_resume_pending = True
        self._timer.start()
        self.showFullScreen()

    @property
    def instruction_active(self) -> bool:
        return time.monotonic() < self._instruction_until

    def _tick(self) -> None:
        if self.instruction_active:
            self.update()
            return
        if self._instruction_resume_pending:
            self._instruction_resume_pending = False
            self.session.restart_settle()
            self.update()
            return
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
            self._runtime_metrics.append(result.metrics)
        self.session.update(result)
        if self.session.complete:
            self._timer.stop()
            run_result = BenchmarkRunResult(
                metrics=with_head_motion_metrics(
                    with_runtime_metrics(
                        calculate_benchmark_metrics(self.session.observations, self.monitor),
                        self._runtime_metrics,
                    ),
                    self.session.geometry_samples,
                ),
                observations=tuple(self.session.observations),
                geometry_samples=tuple(self.session.geometry_samples),
                temporal_frames=tuple(self.session.temporal_frames),
                target_variant=self.target_variant,
            )
            # Close first: the result map is modal too. Emitting while this
            # fullscreen ApplicationModal dialog is alive hides and blocks it.
            self.accept()
            QTimer.singleShot(0, lambda result=run_result: self.completed.emit(result))
            return
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        if self.instruction_active:
            self._paint_instruction(painter)
            return
        target = self.session.target
        x = round(target.x * self.width() / self.monitor.pixel_width)
        y = round(target.y * self.height() / self.monitor.pixel_height)
        center = self.rect().topLeft()
        center.setX(x)
        center.setY(y)
        radius = round(18 + 3 * math.sin(time.monotonic() * 5))
        painter.setPen(QPen(QColor("#67e8f9"), 4))
        painter.setBrush(QColor("#0e7490"))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f8fafc"))
        painter.drawEllipse(center, 5, 5)
        painter.fillRect(
            0,
            self.height() - 8,
            round(self.width() * self.session.progress),
            8,
            QColor("#22d3ee"),
        )

    def _paint_instruction(self, painter: QPainter) -> None:
        card_width = min(920.0, max(480.0, self.width() - 120.0))
        card_height = min(420.0, max(300.0, self.height() - 160.0))
        card = QRectF(
            (self.width() - card_width) / 2.0,
            (self.height() - card_height) / 2.0,
            card_width,
            card_height,
        )
        painter.setPen(QPen(QColor("#334155"), 2))
        painter.setBrush(QColor("#101a2e"))
        painter.drawRoundedRect(card, 22, 22)

        painter.setPen(QColor("#67e8f9"))
        font = painter.font()
        font.setPixelSize(24)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            card.adjusted(48, 38, -48, -card.height() + 92),
            Qt.AlignmentFlag.AlignCenter,
            tr(self.language, "25-point benchmark"),
        )

        painter.setPen(QColor("#f8fafc"))
        font.setPixelSize(29)
        painter.setFont(font)
        painter.drawText(
            card.adjusted(64, 105, -64, -105),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            tr(self.language, "Accuracy check: keep looking at the center of each target."),
        )

        remaining = max(1, math.ceil(self._instruction_until - time.monotonic()))
        painter.setPen(QColor("#94a3b8"))
        font.setPixelSize(16)
        font.setBold(False)
        painter.setFont(font)
        footer = (
            f"{tr(self.language, 'Look only at the target after this screen disappears.')}\n"
            f"{tr(self.language, 'Starting in')} {remaining}"
        )
        painter.drawText(
            card.adjusted(48, card.height() - 92, -48, -28),
            Qt.AlignmentFlag.AlignCenter,
            footer,
        )
        painter.drawText(
            0,
            self.height() - 46,
            self.width(),
            28,
            Qt.AlignmentFlag.AlignHCenter,
            tr(self.language, "Esc to cancel"),
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._timer.stop()
            self.reject()
            return
        super().keyPressEvent(event)
