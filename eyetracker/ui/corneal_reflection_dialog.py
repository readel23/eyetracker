from __future__ import annotations

import math
import time
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)

from eyetracker.calibration.corneal_reflection import (
    MARKER_POSITIONS,
    CornealReflectionReport,
    CornealReflectionRunStore,
    ReflectionSample,
    analyze_corneal_reflections,
)
from eyetracker.tracking.tracker import Tracker
from eyetracker.vision.models import EyeObservation, VisionResult


class CornealReflectionDialog(QDialog):
    """Non-invasive display/cornea observability experiment.

    It intentionally never writes to the calibration profile or pipeline.  Raw
    eye images remain in RAM; only numeric response metrics are persisted.
    """

    completed = Signal(object, object)
    _INSTRUCTION_SECONDS = 5.0
    _SETTLE_SECONDS = 0.42
    _COLLECT_SECONDS = 0.58
    _MAX_POSE_DELTA_DEG = 4.0
    _MAX_SAMPLES_PER_EYE_STATE = 9

    def __init__(
        self,
        tracker: Tracker,
        parent=None,
        *,
        language: str = "en",
        run_store: CornealReflectionRunStore | None = None,
    ) -> None:
        super().__init__(parent)
        self.tracker = tracker
        self.language = language
        self.run_store = run_store or CornealReflectionRunStore()
        self._trials = [
            (repetition, marker_key) for repetition in range(2) for marker_key in MARKER_POSITIONS
        ]
        self._state_index = 0
        self._state_started = 0.0
        self._instruction_until = 0.0
        self._last_sequence = -1
        self._samples: list[ReflectionSample] = []
        self._state_eye_counts: dict[tuple[int, str], int] = {}
        self._rejected_frames = 0
        self._reference_pose: tuple[float, float, float] | None = None
        self._source_size = (0, 0)
        self._finished = False
        self.setWindowTitle("OpenGaze — corneal reflection feasibility")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.BlankCursor)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    @property
    def instruction_active(self) -> bool:
        return time.monotonic() < self._instruction_until

    @property
    def trial_index(self) -> int:
        return self._state_index // 2

    @property
    def phase(self) -> str:
        return "baseline" if self._state_index % 2 == 0 else "stimulus"

    def start(self) -> None:
        now = time.monotonic()
        self._instruction_until = now + self._INSTRUCTION_SECONDS
        self._state_started = self._instruction_until
        self._timer.start()
        self.showFullScreen()

    def _tick(self) -> None:
        now = time.monotonic()
        if self.instruction_active:
            self.update()
            return
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
            height, width = result.source_bgr.shape[:2]
            self._source_size = (width, height)
            elapsed = now - self._state_started
            if elapsed >= self._SETTLE_SECONDS:
                self._collect(result)

        if now - self._state_started >= self._SETTLE_SECONDS + self._COLLECT_SECONDS:
            self._state_index += 1
            self._state_started = now
            if self._state_index >= len(self._trials) * 2:
                self._finish()
                return
        self.update()

    def _frame_is_stable(self, result: VisionResult) -> bool:
        pose = result.head_pose
        if result.face is None or result.blink or pose.confidence < 0.50:
            return False
        current = (float(pose.yaw), float(pose.pitch), float(pose.roll))
        if self._reference_pose is None:
            self._reference_pose = current
            return True
        return max(
            abs(value - reference) for value, reference in zip(current, self._reference_pose)
        ) <= (self._MAX_POSE_DELTA_DEG)

    def _collect(self, result: VisionResult) -> None:
        if not self._frame_is_stable(result):
            self._rejected_frames += 1
            return
        repetition, marker_key = self._trials[self.trial_index]
        accepted = False
        for eye_name, observation in (
            ("left", result.left_eye),
            ("right", result.right_eye),
        ):
            count_key = (self._state_index, eye_name)
            if self._state_eye_counts.get(count_key, 0) >= self._MAX_SAMPLES_PER_EYE_STATE:
                accepted = True
                continue
            if observation is None or observation.confidence < 0.55:
                continue
            self._samples.append(
                self._sample_from_observation(
                    result,
                    observation,
                    eye_name=eye_name,
                    repetition=repetition,
                    marker_key=marker_key,
                )
            )
            self._state_eye_counts[count_key] = self._state_eye_counts.get(count_key, 0) + 1
            accepted = True
        if not accepted:
            self._rejected_frames += 1

    def _sample_from_observation(
        self,
        result: VisionResult,
        observation: EyeObservation,
        *,
        eye_name: str,
        repetition: int,
        marker_key: str,
    ) -> ReflectionSample:
        x1, y1, x2, y2 = observation.bounding_box
        pose = result.head_pose
        return ReflectionSample(
            trial_index=self.trial_index,
            repetition=repetition,
            marker_key=marker_key,
            phase=self.phase,
            eye=eye_name,
            image_bgr=observation.image_bgr.copy(),
            source_eye_width_px=float(x2 - x1),
            source_eye_height_px=float(y2 - y1),
            yaw_deg=float(pose.yaw),
            pitch_deg=float(pose.pitch),
            roll_deg=float(pose.roll),
        )

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        report = analyze_corneal_reflections(
            self._samples,
            source_size_px=self._source_size,
            rejected_frames=self._rejected_frames,
        )
        path = self.run_store.save(report)
        self.accept()
        self.completed.emit(report, path)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(16, 16, 18))
        if self.instruction_active:
            self._paint_instruction(painter)
            return
        if self.phase == "stimulus":
            _, marker_key = self._trials[self.trial_index]
            x_normalized, y_normalized = MARKER_POSITIONS[marker_key]
            center = self.rect().topLeft()
            center.setX(round(x_normalized * self.width()))
            center.setY(round(y_normalized * self.height()))
            radius = round(min(self.width(), self.height()) * 0.13)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(232, 232, 232))
            painter.drawEllipse(center, radius, radius)

    def _paint_instruction(self, painter: QPainter) -> None:
        russian = self.language == "ru"
        title = "Проверка отражения экрана в роговице" if russian else "Corneal reflection test"
        body = (
            "Смотрите прямо в объектив камеры и держите голову неподвижно. "
            "На экране медленно появятся 5 светлых областей, два прохода. "
            "Тест не меняет калибровку и не сохраняет изображения глаз."
            if russian
            else "Look directly into the camera lens and keep your head still. "
            "Five bright screen regions will appear slowly, in two passes. "
            "This test does not modify calibration or save eye images."
        )
        warning = (
            "Переходы медленные, но при дискомфорте нажмите Esc."
            if russian
            else "Transitions are slow; press Esc if you feel discomfort."
        )
        card_width = min(940.0, max(520.0, self.width() - 120.0))
        card_height = min(430.0, max(320.0, self.height() - 160.0))
        card = QRectF(
            (self.width() - card_width) / 2.0,
            (self.height() - card_height) / 2.0,
            card_width,
            card_height,
        )
        painter.setPen(QPen(QColor("#334155"), 2))
        painter.setBrush(QColor("#101a2e"))
        painter.drawRoundedRect(card, 22, 22)
        font = painter.font()
        font.setPixelSize(27)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#67e8f9"))
        painter.drawText(
            card.adjusted(48, 36, -48, -card.height() + 96),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )
        font.setPixelSize(25)
        painter.setFont(font)
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(
            card.adjusted(64, 112, -64, -105),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            body,
        )
        remaining = max(1, math.ceil(self._instruction_until - time.monotonic()))
        font.setPixelSize(16)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#fbbf24"))
        painter.drawText(
            card.adjusted(48, card.height() - 105, -48, -28),
            Qt.AlignmentFlag.AlignCenter,
            f"{warning}\n{remaining}",
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._timer.stop()
            self.reject()
            return
        super().keyPressEvent(event)


def _format_metric(value: float, suffix: str = "") -> str:
    return "—" if not math.isfinite(value) else f"{value:.2f}{suffix}"


class CornealReflectionResultDialog(QDialog):
    def __init__(
        self,
        report: CornealReflectionReport,
        path: Path,
        parent=None,
        *,
        language: str = "en",
    ) -> None:
        super().__init__(parent)
        russian = language == "ru"
        self.setWindowTitle(
            "OpenGaze — результат проверки отражения"
            if russian
            else "OpenGaze — reflection test result"
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        title_by_verdict = {
            "observable": "МЕТОД НАБЛЮДАЕМ" if russian else "METHOD IS OBSERVABLE",
            "weak": "СИГНАЛ СЛАБЫЙ" if russian else "WEAK SIGNAL",
            "not-observable": "МЕТОД НЕ НАБЛЮДАЕМ" if russian else "METHOD NOT OBSERVABLE",
        }
        title = QLabel(title_by_verdict[report.verdict])
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        layout.addWidget(title)
        lines = [
            (
                f"Поток камеры: {report.source_width_px} × {report.source_height_px}; "
                f"принято eye-crops: {report.accepted_frames}; отклонено кадров: {report.rejected_frames}"
                if russian
                else f"Camera stream: {report.source_width_px} × {report.source_height_px}; "
                f"accepted eye crops: {report.accepted_frames}; rejected frames: {report.rejected_frames}"
            ),
            ("Размах позы yaw/pitch/roll: " if russian else "Pose span yaw/pitch/roll: ")
            + ", ".join(_format_metric(value, "°") for value in report.pose_span_deg),
            "",
        ]
        for eye in report.eyes:
            eye_label = ("Левый" if eye.eye == "left" else "Правый") if russian else eye.eye.title()
            lines.extend(
                [
                    f"{eye_label}:",
                    f"  detections {eye.detected_fraction:.0%}; median SNR {_format_metric(eye.median_snr)}",
                    "  "
                    + ("повторяемость" if russian else "repeatability")
                    + f" {_format_metric(eye.repeatability_source_px, ' source px')}; "
                    + f"affine holdout {_format_metric(eye.affine_holdout_px, ' crop px')}",
                    f"  2D span {_format_metric(eye.response_span_px, ' px')}; "
                    f"condition {_format_metric(eye.mapping_condition)}; "
                    + (
                        "НАБЛЮДАЕМ"
                        if eye.observable and russian
                        else "OBSERVABLE"
                        if eye.observable
                        else "нет"
                        if russian
                        else "no"
                    ),
                    "",
                ]
            )
        lines.extend(
            [
                (
                    "Вывод: метрики только диагностические; extrinsics не применялись."
                    if russian
                    else "Conclusion: metrics are diagnostic only; no extrinsics were applied."
                ),
                (
                    "Числовой отчёт (без изображений): "
                    if russian
                    else "Numeric report (no images): "
                )
                + str(path),
            ]
        )
        report_text = QPlainTextEdit("\n".join(lines))
        report_text.setReadOnly(True)
        report_text.setStyleSheet('font-family: "Cascadia Mono", "Consolas", monospace;')
        layout.addWidget(report_text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
