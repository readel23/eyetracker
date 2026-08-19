from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QScreen
from PySide6.QtWidgets import QWidget

from eyetracker.compat import StrEnum


class OverlayMode(StrEnum):
    OFF = "off"
    DOT = "dot"
    TRAIL = "trail"
    DEBUG = "debug"


@dataclass(frozen=True, slots=True)
class OverlayPoint:
    x: float
    y: float
    confidence: float
    created_at: float


@dataclass(frozen=True, slots=True)
class OverlayDebugInfo:
    raw_x: float
    raw_y: float
    corrected_x: float
    corrected_y: float
    filtered_x: float
    filtered_y: float
    fps: float
    capture_fps: float
    dropped_frames: int
    latency_ms: float
    yaw: float
    pitch: float
    roll: float
    face_distance_mm: float
    camera_resolution: str


class GazeOverlay(QWidget):
    """Transparent, click-through desktop overlay for the projected gaze point."""

    TRAIL_LIFETIME_SECONDS = 0.9

    def __init__(self, mode: OverlayMode | str = OverlayMode.OFF) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("OpenGaze Overlay")
        self._mode = OverlayMode.OFF
        self._current: OverlayPoint | None = None
        self._trail: deque[OverlayPoint] = deque(maxlen=64)
        self._debug_info: OverlayDebugInfo | None = None
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(33)
        self._fade_timer.timeout.connect(self._on_fade_tick)
        self.set_mode(mode)

    @property
    def mode(self) -> OverlayMode:
        return self._mode

    @property
    def current_point(self) -> OverlayPoint | None:
        return self._current

    def attach_to_screen(self, screen: QScreen) -> None:
        self.setGeometry(screen.geometry())

    def set_mode(self, mode: OverlayMode | str) -> None:
        self._mode = OverlayMode(mode)
        if self._mode is OverlayMode.OFF:
            self._fade_timer.stop()
            self.hide()
            return
        if self._mode in (OverlayMode.TRAIL, OverlayMode.DEBUG):
            self._fade_timer.start()
        else:
            self._fade_timer.stop()
            self._trail.clear()
        self.show()
        self.raise_()
        self.update()

    def update_gaze(
        self,
        x: float,
        y: float,
        confidence: float,
        debug_info: OverlayDebugInfo | None = None,
    ) -> None:
        point = OverlayPoint(float(x), float(y), float(confidence), time.monotonic())
        self._current = point
        self._debug_info = debug_info
        if self._mode in (OverlayMode.TRAIL, OverlayMode.DEBUG):
            self._trail.append(point)
        if self._mode is not OverlayMode.OFF and not self.isVisible():
            self.show()
        self.update()

    def invalidate(self, grace_seconds: float = 0.0) -> None:
        if (
            self._current is not None
            and grace_seconds > 0.0
            and time.monotonic() - self._current.created_at < grace_seconds
        ):
            return
        self._current = None
        self._debug_info = None
        if self._mode is OverlayMode.DOT:
            self._trail.clear()
        self.update()

    def _on_fade_tick(self) -> None:
        cutoff = time.monotonic() - self.TRAIL_LIFETIME_SECONDS
        while self._trail and self._trail[0].created_at < cutoff:
            self._trail.popleft()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if self._mode is OverlayMode.OFF:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._mode in (OverlayMode.TRAIL, OverlayMode.DEBUG):
            self._paint_trail(painter)
        if self._current is not None:
            self._paint_dot(painter, self._current)
            if self._mode is OverlayMode.DEBUG:
                self._paint_debug_label(painter, self._current, self._debug_info)
        painter.end()

    def _paint_trail(self, painter: QPainter) -> None:
        now = time.monotonic()
        for point in self._trail:
            age = now - point.created_at
            opacity = max(0.0, 1.0 - age / self.TRAIL_LIFETIME_SECONDS)
            color = QColor(34, 211, 238, round(125 * opacity))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            radius = 3.0 + 3.0 * opacity
            painter.drawEllipse(QPointF(point.x, point.y), radius, radius)

    @staticmethod
    def _paint_dot(painter: QPainter, point: OverlayPoint) -> None:
        center = QPointF(point.x, point.y)
        # Low confidence changes presentation, not visibility. Hiding every
        # sub-threshold estimate made normal webcam noise look like tracking
        # loss; calibration and filtering still keep their stricter gates.
        confidence_alpha = round(120 + 125 * min(max(point.confidence, 0.0), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(2, 6, 23, confidence_alpha), 7.0))
        painter.drawEllipse(center, 15.0, 15.0)
        painter.setPen(QPen(QColor(34, 211, 238, confidence_alpha), 4.0))
        painter.drawEllipse(center, 10.0, 10.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(248, 250, 252, confidence_alpha))
        painter.drawEllipse(center, 3.2, 3.2)

    @staticmethod
    def _paint_debug_label(
        painter: QPainter, point: OverlayPoint, info: OverlayDebugInfo | None
    ) -> None:
        lines = [f"final {point.x:0.0f}, {point.y:0.0f}  confidence {point.confidence:0.2f}"]
        if info is not None:
            lines.extend(
                [
                    f"raw {info.raw_x:0.0f}, {info.raw_y:0.0f}",
                    f"corrected {info.corrected_x:0.0f}, {info.corrected_y:0.0f}",
                    f"filtered {info.filtered_x:0.0f}, {info.filtered_y:0.0f}",
                    f"capture {info.capture_fps:0.1f} Hz  vision {info.fps:0.1f} Hz",
                    (
                        f"{info.latency_ms:0.1f} ms  dropped {info.dropped_frames}  "
                        f"{info.camera_resolution}"
                    ),
                    f"pose {info.yaw:+0.1f} / {info.pitch:+0.1f} / {info.roll:+0.1f} deg",
                    f"distance {info.face_distance_mm:0.0f} mm",
                ]
            )
        text = "\n".join(lines)
        font = QFont("Cascadia Mono", 9)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        width = max(metrics.horizontalAdvance(line) for line in lines) + 16
        height = metrics.height() * len(lines) + 10
        label = QRectF(point.x + 20.0, point.y + 17.0, width, height)
        if label.right() > painter.viewport().right():
            label.moveRight(point.x - 20.0)
        if label.bottom() > painter.viewport().bottom():
            label.moveBottom(point.y - 17.0)
        painter.setPen(QPen(QColor(71, 85, 105, 230), 1.0))
        painter.setBrush(QColor(15, 23, 42, 225))
        painter.drawRoundedRect(label, 6.0, 6.0)
        painter.setPen(QColor(248, 250, 252, 245))
        painter.drawText(label.adjusted(8, 5, -8, -5), Qt.AlignmentFlag.AlignLeft, text)
