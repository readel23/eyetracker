from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from eyetracker.calibration.benchmark import BenchmarkMetrics
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry

_LABELS = {
    "en": {
        "title": "25-point accuracy result",
        "target": "Target",
        "prediction": "Calculated gaze",
        "vector": "Error vector",
        "summary": "Median {median:.1f} px · P95 {p95:.1f} px · Mean {mean:.1f} px",
        "hint": "Blue points are shown targets; red points are calculated gaze hits; white lines are errors.",
        "close": "Close",
        "empty": "No valid per-target observations were recorded.",
    },
    "ru": {
        "title": "Результат проверки по 25 точкам",
        "target": "Целевая точка",
        "prediction": "Рассчитанный взгляд",
        "vector": "Вектор ошибки",
        "summary": "Медиана {median:.1f} px · P95 {p95:.1f} px · Средняя {mean:.1f} px",
        "hint": "Синие точки — показанные цели; красные точки — рассчитанные попадания взгляда; белые линии — ошибки.",
        "close": "Закрыть",
        "empty": "Не записано корректных наблюдений по отдельным точкам.",
    },
}


class BenchmarkErrorMap(QWidget):
    """A metric-preserving 2D target-to-hit diagnostic."""

    _OUTER_MARGIN_FRACTION = 0.05

    def __init__(
        self,
        observations: list[ValidationObservation],
        monitor: MonitorGeometry,
        *,
        language: str = "en",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.observations = tuple(observations)
        self.monitor = monitor
        self.labels = _LABELS.get(language, _LABELS["en"])
        self.setMinimumSize(720, 405)
        self.setAccessibleName(self.labels["title"])

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def _plot_rect(self) -> QRectF:
        available = self.rect().adjusted(30, 30, -30, -70)
        ratio = self.monitor.pixel_width / self.monitor.pixel_height
        width = float(available.width())
        height = width / ratio
        if height > available.height():
            height = float(available.height())
            width = height * ratio
        return QRectF(
            available.center().x() - width / 2.0,
            available.center().y() - height / 2.0,
            width,
            height,
        )

    def screen_to_canvas(self, x: float, y: float) -> tuple[QPointF, bool]:
        """Map an unbounded screen prediction into the padded diagnostic plane."""
        plot = self._plot_rect()
        margin = self._OUTER_MARGIN_FRACTION
        nx = float(x) / self.monitor.pixel_width
        ny = float(y) / self.monitor.pixel_height
        clipped = not (-margin <= nx <= 1.0 + margin and -margin <= ny <= 1.0 + margin)
        nx = min(max(nx, -margin), 1.0 + margin)
        ny = min(max(ny, -margin), 1.0 + margin)
        return QPointF(plot.left() + nx * plot.width(), plot.top() + ny * plot.height()), clipped

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#07101f"))
        plot = self._plot_rect()
        painter.setPen(QPen(QColor("#60a5fa"), 2))
        painter.setBrush(QColor("#0b1730"))
        painter.drawRect(plot)

        if not self.observations:
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, self.labels["empty"])
            return

        line_pen = QPen(QColor(248, 250, 252, 205), 1.5)
        for observation in self.observations:
            target, _ = self.screen_to_canvas(observation.target.x, observation.target.y)
            predicted, _ = self.screen_to_canvas(
                observation.predicted_x, observation.predicted_y
            )
            painter.setPen(line_pen)
            painter.drawLine(target, predicted)

        for observation in self.observations:
            target, _ = self.screen_to_canvas(observation.target.x, observation.target.y)
            predicted, clipped = self.screen_to_canvas(
                observation.predicted_x, observation.predicted_y
            )
            painter.setPen(QPen(QColor("#93c5fd"), 2))
            painter.setBrush(QColor("#2563eb"))
            painter.drawEllipse(target, 6, 6)
            painter.setPen(QPen(QColor("#fecaca"), 2 if not clipped else 3))
            painter.setBrush(QColor("#ef4444"))
            painter.drawEllipse(predicted, 7, 7)

        legend_y = self.height() - 34
        painter.setPen(QPen(QColor("#93c5fd"), 2))
        painter.setBrush(QColor("#2563eb"))
        painter.drawEllipse(QPointF(42, legend_y), 6, 6)
        painter.setPen(QColor("#e2e8f0"))
        painter.drawText(56, legend_y + 5, self.labels["target"])

        x_prediction = 210
        painter.setPen(QPen(QColor("#fecaca"), 2))
        painter.setBrush(QColor("#ef4444"))
        painter.drawEllipse(QPointF(x_prediction, legend_y), 7, 7)
        painter.setPen(QColor("#e2e8f0"))
        painter.drawText(x_prediction + 14, legend_y + 5, self.labels["prediction"])

        x_vector = 435
        painter.setPen(line_pen)
        painter.drawLine(x_vector - 10, legend_y, x_vector + 10, legend_y)
        painter.setPen(QColor("#e2e8f0"))
        painter.drawText(x_vector + 18, legend_y + 5, self.labels["vector"])


class BenchmarkResultDialog(QDialog):
    def __init__(
        self,
        observations: list[ValidationObservation],
        monitor: MonitorGeometry,
        metrics: BenchmarkMetrics,
        details: str,
        *,
        language: str = "en",
        parent=None,
    ) -> None:
        super().__init__(parent)
        labels = _LABELS.get(language, _LABELS["en"])
        self.setWindowTitle(f"OpenGaze - {labels['title']}")
        self.setMinimumSize(900, 680)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        title = QLabel(labels["title"])
        title.setObjectName("title")
        root.addWidget(title)
        summary = QLabel(
            labels["summary"].format(
                median=metrics.median_error_px,
                p95=metrics.p95_error_px,
                mean=metrics.mean_error_px,
            )
        )
        summary.setStyleSheet("font-size: 16px; font-weight: 700; color: #f8fafc;")
        root.addWidget(summary)
        hint = QLabel(labels["hint"])
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.error_map = BenchmarkErrorMap(
            observations, monitor, language=language, parent=self
        )
        root.addWidget(self.error_map, 1)

        detail_label = QLabel(details)
        detail_label.setObjectName("muted")
        detail_label.setWordWrap(True)
        detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(detail_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(labels["close"])
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
