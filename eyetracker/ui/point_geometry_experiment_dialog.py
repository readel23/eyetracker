from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.calibration.point_geometry_experiment import (
    PointGeometryExperimentReport,
    PointGeometryExperimentStore,
    PointGeometrySample,
    run_point_geometry_experiment,
)
from eyetracker.calibration.points import geometry_foundation_targets
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.tracking.tracker import Tracker
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import VisionResult


@dataclass(frozen=True, slots=True)
class _CaptureState:
    repetition: int
    pose_key: str
    fixation: str
    target_index: int


_POSE_KEYS = (
    "neutral",
    "shift-left",
    "shift-right",
    "shift-up",
    "shift-down",
    "near",
    "far",
    "yaw-left",
    "yaw-right",
    "pitch-up",
    "pitch-down",
)


class _PointGeometrySession:
    MIN_SAMPLES_PER_STATE = 12
    STABLE_SECONDS = 0.38
    MIN_SAMPLE_INTERVAL_SECONDS = 0.025

    def __init__(self, monitor: MonitorGeometry, language: str = "en") -> None:
        self.monitor = monitor
        self.language = language
        self.targets = geometry_foundation_targets(monitor)
        self.states = tuple(
            state
            for repetition in range(2)
            for pose_index, pose_key in enumerate(_POSE_KEYS)
            for state in (
                *(
                    _CaptureState(
                        repetition,
                        pose_key,
                        "screen",
                        (target_index + pose_index + repetition * 2) % len(self.targets),
                    )
                    for target_index in range(len(self.targets))
                ),
                _CaptureState(repetition, pose_key, "lens", 0),
            )
        )
        self.samples: list[PointGeometrySample] = []
        self.state_index = 0
        self.complete = False
        self.failed = False
        self.failure_reason = ""
        self.last_retry_reason = ""
        self._last_sequence = -1
        self._stable_since: float | None = None
        self._last_sample_time = float("-inf")
        self._neutral_translation: np.ndarray | None = None
        self._neutral_angles: np.ndarray | None = None
        self._screen_pose_references: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    def start(self, now: float | None = None) -> None:
        """Arm collection only after the user explicitly confirms readiness."""
        del now
        self._stable_since = None
        self._last_sample_time = float("-inf")
        self.last_retry_reason = ""

    @property
    def state(self) -> _CaptureState:
        return self.states[min(self.state_index, len(self.states) - 1)]

    @property
    def target(self):
        return self.targets[self.state.target_index]

    @property
    def progress(self) -> float:
        if self.complete:
            return 1.0
        count = self._state_sample_count()
        partial = min(count / self.MIN_SAMPLES_PER_STATE, 1.0)
        return (self.state_index + partial) / len(self.states)

    def _state_sample_count(self) -> int:
        state = self.state
        return sum(
            sample.repetition == state.repetition
            and sample.pose_key == state.pose_key
            and sample.fixation == state.fixation
            and (
                state.fixation == "lens"
                or sample.target_key == self.targets[state.target_index].region
            )
            for sample in self.samples
        )

    @property
    def state_sample_count(self) -> int:
        return self._state_sample_count()

    def _pose_values(self, result: VisionResult) -> tuple[np.ndarray, np.ndarray] | None:
        rotation_vector = result.head_pose.rotation_vector
        translation_vector = result.head_pose.translation_vector
        if rotation_vector is None or translation_vector is None:
            return None
        vector = np.asarray(rotation_vector, dtype=np.float64).reshape(-1)
        translation = np.asarray(translation_vector, dtype=np.float64).reshape(-1)
        if vector.shape != (3,) or translation.shape != (3,):
            return None
        rotation, _ = cv2.Rodrigues(vector)
        angles = np.asarray(
            [result.head_pose.yaw, result.head_pose.pitch, result.head_pose.roll],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation + angles)):
            return None
        return translation, angles

    def _pose_reached(self, translation: np.ndarray, angles: np.ndarray) -> bool:
        state = self.state
        if self._neutral_translation is None or self._neutral_angles is None:
            return state.pose_key == "neutral" and state.fixation == "screen"
        delta_t = translation - self._neutral_translation
        delta_a = angles - self._neutral_angles
        if state.fixation == "lens":
            reference = self._screen_pose_references.get((state.repetition, state.pose_key))
            if reference is None:
                return False
            reference_t, reference_a = reference
            return bool(
                np.max(np.abs(translation - reference_t)) <= 15.0
                and np.max(np.abs(angles - reference_a)) <= 5.0
            )
        translation_pose = {
            "neutral": np.max(np.abs(delta_t)) <= 12.0 and np.max(np.abs(delta_a)) <= 6.0,
            "shift-left": delta_t[0] <= -18.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "shift-right": delta_t[0] >= 18.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "shift-up": delta_t[1] <= -14.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "shift-down": delta_t[1] >= 14.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "near": delta_t[2] <= -25.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "far": delta_t[2] >= 25.0 and np.max(np.abs(delta_a[:2])) <= 8.0,
            "yaw-left": delta_a[0] <= -12.0,
            "yaw-right": delta_a[0] >= 12.0,
            "pitch-up": delta_a[1] <= -10.0,
            "pitch-down": delta_a[1] >= 10.0,
        }
        return bool(translation_pose[state.pose_key])

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete or self.failed:
            return
        current = time.monotonic() if now is None else float(now)
        if result is None or result.sequence <= self._last_sequence:
            return
        self._last_sequence = result.sequence
        if (
            result.gaze is None
            or result.face is None
            or result.calibration_features is None
            or result.blink
            or result.confidence < 0.08
            or result.head_pose.confidence < 0.45
        ):
            self._stable_since = None
            return
        pose_values = self._pose_values(result)
        if pose_values is None:
            self._stable_since = None
            return
        translation, angles = pose_values
        if not self._pose_reached(translation, angles):
            self._stable_since = None
            return
        if self._stable_since is None:
            self._stable_since = current
            return
        if current - self._stable_since < self.STABLE_SECONDS:
            return
        if current - self._last_sample_time < self.MIN_SAMPLE_INTERVAL_SECONDS:
            return
        ray = result.gaze.raw_ray or result.gaze.ray
        direction = np.asarray(ray.direction, dtype=np.float64)
        origin = np.asarray(ray.origin, dtype=np.float64)
        if direction.shape != (3,) or origin.shape != (3,) or not np.all(np.isfinite(direction + origin)):
            return
        corners = result.face.landmarks_normalized[[33, 133, 362, 263], :2]
        face_center = np.mean(corners, axis=0) - 0.5
        state_vector = np.asarray(
            [*angles, float(face_center[0]), float(face_center[1])], dtype=np.float64
        )
        rotation_vector = np.asarray(result.head_pose.rotation_vector, dtype=np.float64)
        head_rotation, _ = cv2.Rodrigues(rotation_vector.reshape(3, 1))
        target = self.target
        self.samples.append(
            PointGeometrySample(
                repetition=self.state.repetition,
                pose_key=self.state.pose_key,
                fixation=self.state.fixation,
                target_key=target.region,
                target_x_px=float(target.x),
                target_y_px=float(target.y),
                state=state_vector,
                raw_origin=origin.copy(),
                raw_direction=direction.copy(),
                head_rotation=np.asarray(head_rotation, dtype=np.float64),
                head_translation=translation.copy(),
                confidence=float(result.confidence),
                timestamp_unix=float(result.timestamp_unix),
            )
        )
        self._last_sample_time = current
        if self._state_sample_count() >= self.MIN_SAMPLES_PER_STATE:
            self._finish_state(current)

    def _finish_state(self, current: float) -> None:
        state = self.state
        state_samples = [
            sample
            for sample in self.samples
            if sample.repetition == state.repetition
            and sample.pose_key == state.pose_key
            and sample.fixation == state.fixation
            and (
                state.fixation == "lens"
                or sample.target_key == self.targets[state.target_index].region
            )
        ]
        translations = np.asarray([sample.head_translation for sample in state_samples])
        angles = np.asarray([sample.state[:3] for sample in state_samples])
        directions = np.asarray([sample.raw_direction for sample in state_samples])
        median_t = np.median(translations, axis=0)
        median_a = np.median(angles, axis=0)
        median_direction = normalize_vector(np.median(directions, axis=0))
        gaze_spread = float(
            np.percentile(
                np.degrees(
                    np.arccos(
                        np.clip(directions @ median_direction, -1.0, 1.0)
                    )
                ),
                95.0,
            )
        )
        translation_spread = float(
            np.percentile(np.linalg.norm(translations - median_t, axis=1), 95.0)
        )
        rotation_spread = float(
            np.percentile(np.linalg.norm(angles - median_a, axis=1), 95.0)
        )
        if gaze_spread > 1.5 or translation_spread > 6.0 or rotation_spread > 1.0:
            self.last_retry_reason = (
                f"unstable capture: gaze {gaze_spread:.2f} deg, translation "
                f"{translation_spread:.1f} mm, pose {rotation_spread:.2f} deg"
            )
            state_ids = {id(sample) for sample in state_samples}
            self.samples = [
                sample for sample in self.samples if id(sample) not in state_ids
            ]
            self._stable_since = None
            self._last_sample_time = float("-inf")
            return
        if state.pose_key == "neutral" and state.fixation == "screen" and self._neutral_translation is None:
            self._neutral_translation = median_t
            self._neutral_angles = median_a
        if state.fixation == "screen":
            pose_screen_samples = [
                sample
                for sample in self.samples
                if sample.repetition == state.repetition
                and sample.pose_key == state.pose_key
                and sample.fixation == "screen"
            ]
            self._screen_pose_references[(state.repetition, state.pose_key)] = (
                np.median(
                    np.asarray(
                        [sample.head_translation for sample in pose_screen_samples]
                    ),
                    axis=0,
                ),
                np.median(
                    np.asarray([sample.state[:3] for sample in pose_screen_samples]),
                    axis=0,
                ),
            )
        self.state_index += 1
        self.last_retry_reason = ""
        if self.state_index >= len(self.states):
            self.complete = True
            return
        self._stable_since = None
        self._last_sample_time = float("-inf")

    @property
    def pose_instruction(self) -> str:
        if self.language != "ru":
            return {
                "neutral": "keep your head in a natural neutral pose",
                "shift-left": "translate your whole head left without turning",
                "shift-right": "translate your whole head right without turning",
                "shift-up": "raise your whole head without tilting",
                "shift-down": "lower your whole head without tilting",
                "near": "move your head closer to the camera",
                "far": "move your head away from the camera",
                "yaw-left": "turn your head left by about 15 degrees",
                "yaw-right": "turn your head right by about 15 degrees",
                "pitch-up": "aim your head upward by about 12 degrees",
                "pitch-down": "aim your head downward by about 12 degrees",
            }[self.state.pose_key]
        return {
            "neutral": "держите голову естественно",
            "shift-left": "сместите всю голову влево без поворота",
            "shift-right": "сместите всю голову вправо без поворота",
            "shift-up": "поднимите всю голову без наклона",
            "shift-down": "опустите всю голову без наклона",
            "near": "приблизьте голову к камере",
            "far": "отодвиньте голову от камеры",
            "yaw-left": "поверните голову влево примерно на 15°",
            "yaw-right": "поверните голову вправо примерно на 15°",
            "pitch-up": "поднимите направление головы примерно на 12°",
            "pitch-down": "опустите направление головы примерно на 12°",
        }[self.state.pose_key]

    @property
    def fixation_instruction(self) -> str:
        if self.language != "ru":
            return (
                "look directly into the camera lens"
                if self.state.fixation == "lens"
                else "look precisely at the center of the blue dot"
            )
        return (
            "смотрите прямо в объектив"
            if self.state.fixation == "lens"
            else "смотрите точно в центр синей точки"
        )

    @property
    def instruction(self) -> str:
        prefix = (
            f"Pass {self.state.repetition + 1}/2"
            if self.language != "ru"
            else f"Проход {self.state.repetition + 1}/2"
        )
        frames = (
            f"Frames {self._state_sample_count()}/{self.MIN_SAMPLES_PER_STATE}"
            if self.language != "ru"
            else f"Кадры {self._state_sample_count()}/{self.MIN_SAMPLES_PER_STATE}"
        )
        return (
            f"{prefix} · {self.pose_instruction}; {self.fixation_instruction}. {frames}"
        )


class PointGeometryExperimentDialog(QDialog):
    completed = Signal(object, object)
    failed = Signal(str, object)

    def __init__(
        self,
        tracker: Tracker,
        monitor: MonitorGeometry,
        parent=None,
        *,
        language: str = "en",
        store: PointGeometryExperimentStore | None = None,
    ) -> None:
        super().__init__(parent)
        self.tracker = tracker
        self.monitor = monitor
        self.language = language
        self.session = _PointGeometrySession(monitor, language)
        self.store = store or PointGeometryExperimentStore()
        self._showing_overview = True
        self._awaiting_state_confirmation = False
        self._awaiting_measurement_confirmation = False
        self._last_sequence = -1
        self._finished = False
        self.setWindowTitle("OpenGaze — point-only 3D geometry experiment")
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
        return (
            self._showing_overview
            or self._awaiting_state_confirmation
            or self._awaiting_measurement_confirmation
        )

    def start(self) -> None:
        self._showing_overview = True
        self._awaiting_state_confirmation = False
        self._awaiting_measurement_confirmation = False
        self._timer.start()
        self.showFullScreen()

    def _tick(self) -> None:
        if self.instruction_active:
            self.update()
            return
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
        previous_state_index = self.session.state_index
        previous_state = self.session.state
        self.session.update(result)
        if self.session.failed:
            self._fail(self.session.failure_reason)
            return
        if self.session.complete:
            self._finish()
            return
        if self.session.state_index != previous_state_index:
            next_state = self.session.state
            new_pose_block = (
                next_state.repetition != previous_state.repetition
                or next_state.pose_key != previous_state.pose_key
            )
            self._awaiting_state_confirmation = new_pose_block
            self._awaiting_measurement_confirmation = not new_pose_block
        elif self.session.last_retry_reason:
            self._awaiting_state_confirmation = False
            self._awaiting_measurement_confirmation = True
        self.update()

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        try:
            report = run_point_geometry_experiment(self.session.samples, self.monitor)
            path = self.store.save(
                report, self.session.samples, source_monitor=self.monitor
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self._fail(str(exc))
            return
        self.accept()
        self.completed.emit(report, path)

    def _fail(self, reason: str) -> None:
        if self._finished and not self.session.complete:
            return
        self._finished = True
        self._timer.stop()
        try:
            path = self.store.save(
                None,
                self.session.samples,
                failure_reason=reason,
                source_monitor=self.monitor,
            )
        except OSError as exc:
            reason = f"{reason}; could not save diagnostics: {exc}"
            path = self.store.directory
        self.reject()
        self.failed.emit(reason, path)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        if self._showing_overview:
            self._paint_instruction(painter)
            return
        if self._awaiting_state_confirmation:
            self._paint_state_instruction(painter)
            return
        state = self.session.state
        if state.fixation == "screen":
            target = self.session.target
            center = self.rect().topLeft()
            center.setX(round(target.x * self.width() / self.monitor.pixel_width))
            center.setY(round(target.y * self.height() / self.monitor.pixel_height))
            radius = round(19 + 3 * math.sin(time.monotonic() * 5.0))
            painter.setPen(QPen(QColor("#67e8f9"), 4))
            painter.setBrush(QColor("#0e7490"))
            painter.drawEllipse(center, radius, radius)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#f8fafc"))
            painter.drawEllipse(center, 5, 5)
        else:
            painter.setPen(QColor("#f8fafc"))
            font = painter.font()
            font.setPixelSize(32)
            font.setBold(True)
            painter.setFont(font)
            lens_instruction = (
                "СМОТРИТЕ В ОБЪЕКТИВ — ЗАМЕР ЕЩЁ НЕ ИДЁТ"
                if self._awaiting_measurement_confirmation and self.language == "ru"
                else "LOOK INTO THE LENS — MEASUREMENT HAS NOT STARTED"
                if self._awaiting_measurement_confirmation
                else "ИДЁТ ЗАМЕР — НЕ ДВИГАЙТЕ ГОЛОВОЙ"
                if self.language == "ru"
                else "MEASURING — KEEP YOUR HEAD STILL"
            )
            painter.drawText(
                QRectF(80, self.height() * 0.60, self.width() - 160, 130),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                lens_instruction,
            )
        painter.setPen(QColor("#cbd5e1"))
        font = painter.font()
        font.setPixelSize(18)
        font.setBold(False)
        painter.setFont(font)
        status = (
            f"Повторить: {self.session.last_retry_reason}. SPACE — начать замер"
            if self._awaiting_measurement_confirmation
            and self.session.last_retry_reason
            and self.language == "ru"
            else f"Retry: {self.session.last_retry_reason}. SPACE — start measurement"
            if self._awaiting_measurement_confirmation
            and self.session.last_retry_reason
            else "Наведите взгляд. Данные не собираются. SPACE — начать замер"
            if self._awaiting_measurement_confirmation and self.language == "ru"
            else "Aim your gaze. No data is being collected. SPACE — start measurement"
            if self._awaiting_measurement_confirmation
            else f"ЗАМЕР ИДЁТ · кадры {self.session.state_sample_count}/"
            f"{self.session.MIN_SAMPLES_PER_STATE}"
            if self.language == "ru"
            else f"MEASURING · frames {self.session.state_sample_count}/"
            f"{self.session.MIN_SAMPLES_PER_STATE}"
        )
        painter.drawText(
            QRectF(50, 30, self.width() - 100, 80),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            status,
        )
        painter.fillRect(
            0,
            self.height() - 8,
            round(self.width() * self.session.progress),
            8,
            QColor("#22d3ee"),
        )

    def _paint_instruction(self, painter: QPainter) -> None:
        russian = self.language == "ru"
        title = (
            "Экспериментальная point-only 3D-калибровка"
            if russian
            else "Experimental point-only 3D calibration"
        )
        body = (
            "Два независимых прохода. Приложение попросит перемещать и поворачивать голову, "
            "поочерёдно смотреть в экранную точку и прямо в объектив. Не двигайте монитор или камеру. "
            "Таймеров нет: каждый замер запускается только после подтверждения SPACE. "
            "Результат не будет записан в рабочий профиль; после расчёта откроется 3D-сцена."
            if russian
            else "Two independent passes. The app will guide head translations and rotations. "
            "At every pose it measures the center, four corners, then direct lens fixation. "
            "Do not move the monitor or camera. "
            "There are no countdowns: each measurement starts only after SPACE confirmation. "
            "The result will not overwrite the working profile; a 3D scene opens afterwards."
        )
        card = QRectF(
            max(60.0, self.width() * 0.12),
            max(80.0, self.height() * 0.18),
            min(1000.0, self.width() * 0.76),
            min(460.0, self.height() * 0.64),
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
            card.adjusted(45, 35, -45, -card.height() + 95),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )
        font.setPixelSize(24)
        painter.setFont(font)
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(
            card.adjusted(60, 110, -60, -95),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            body,
        )
        font.setPixelSize(16)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#94a3b8"))
        painter.drawText(
            card.adjusted(40, card.height() - 85, -40, -24),
            Qt.AlignmentFlag.AlignCenter,
            "SPACE — показать первый шаг · Esc — отмена"
            if russian
            else "SPACE — show the first step · Esc — cancel",
        )

    def _paint_state_instruction(self, painter: QPainter) -> None:
        russian = self.language == "ru"
        state = self.session.state
        title = (
            "СЛЕДУЮЩИЙ ЗАМЕР — СЕЙЧАС ДАННЫЕ НЕ СОБИРАЮТСЯ"
            if russian
            else "NEXT MEASUREMENT — NO DATA IS BEING COLLECTED YET"
        )
        if state.fixation == "screen":
            body = (
                f"1. {self.session.pose_instruction.capitalize()}.\n\n"
                "2. В этом положении последовательно будут измерены центр и четыре угла. "
                "Для каждой точки: наведите взгляд и нажмите SPACE. После них будет объектив.\n\n"
                "SPACE — показать первую точку без запуска замера."
                if russian
                else f"1. {self.session.pose_instruction.capitalize()}.\n\n"
                "2. The center and all four corners will be measured at this head pose. "
                "For each point, aim and press SPACE. Lens fixation follows the five points.\n\n"
                "SPACE — show the first point without starting measurement."
            )
        else:
            body = (
                "Не меняйте положение головы после предыдущей точки.\n\n"
                "Нажмите SPACE, переведите только взгляд прямо в объектив камеры, "
                "затем ещё раз нажмите SPACE, когда будете готовы к замеру."
                if russian
                else "Do not change the head pose used for the previous screen point.\n\n"
                "Press SPACE, move only your eyes directly to the camera lens, then press "
                "SPACE again when you are ready for measurement."
            )
        card = QRectF(
            max(60.0, self.width() * 0.10),
            max(70.0, self.height() * 0.14),
            min(1120.0, self.width() * 0.80),
            min(560.0, self.height() * 0.72),
        )
        painter.setPen(QPen(QColor("#334155"), 2))
        painter.setBrush(QColor("#101a2e"))
        painter.drawRoundedRect(card, 22, 22)
        font = painter.font()
        font.setPixelSize(24)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#fbbf24"))
        painter.drawText(
            card.adjusted(45, 30, -45, -card.height() + 105),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            title,
        )
        font.setPixelSize(30)
        painter.setFont(font)
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(
            card.adjusted(65, 125, -65, -115),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            body,
        )
        font.setPixelSize(20)
        painter.setFont(font)
        painter.setPen(QColor("#67e8f9"))
        footer = (
            f"Проход {state.repetition + 1}/2 · шаг {self.session.state_index + 1}/"
            f"{len(self.session.states)} · SPACE — перейти к наведению · Esc — отмена"
            if russian
            else f"Pass {state.repetition + 1}/2 · step {self.session.state_index + 1}/"
            f"{len(self.session.states)} · SPACE — continue to aiming · Esc — cancel"
        )
        painter.drawText(
            card.adjusted(40, card.height() - 95, -40, -28),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            footer,
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._timer.stop()
            self.reject()
            return
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.isAutoRepeat():
                return
            if self._showing_overview:
                self._showing_overview = False
                self._awaiting_state_confirmation = True
            elif self._awaiting_state_confirmation:
                self._awaiting_state_confirmation = False
                self._awaiting_measurement_confirmation = True
            elif self._awaiting_measurement_confirmation:
                self._awaiting_measurement_confirmation = False
                self.session.start()
            self.update()
            return
        super().keyPressEvent(event)


def point_geometry_report_text(
    report: PointGeometryExperimentReport, path: Path, *, language: str
) -> str:
    monitor = report.monitor
    russian = language == "ru"
    status = (
        "ЭКСПЕРИМЕНТ ПРОШЁЛ НЕЗАВИСИМЫЕ ПРОВЕРКИ"
        if report.accepted and russian
        else "EXPERIMENT PASSED INDEPENDENT CHECKS"
        if report.accepted
        else "ЭКСПЕРИМЕНТАЛЬНАЯ ГЕОМЕТРИЯ ОТКЛОНЕНА"
        if russian
        else "EXPERIMENTAL GEOMETRY REJECTED"
    )
    return (
        f"{status}\n\n"
        f"XYZ: {monitor.camera_offset_mm[0]:+.1f}, {monitor.camera_offset_mm[1]:+.1f}, "
        f"{monitor.camera_offset_mm[2]:+.1f} mm\n"
        f"yaw/pitch/roll: {monitor.camera_rotation_deg[0]:+.2f}, "
        f"{monitor.camera_rotation_deg[1]:+.2f}, {monitor.camera_rotation_deg[2]:+.2f} deg\n"
        f"scale: {monitor.camera_origin_scale:.4f}; eye origin: measured RAW ray origin "
        f"(not freely fitted)\n\n"
        f"grouped holdout median/P95: {report.median_holdout_mm:.1f}/"
        f"{report.p95_holdout_mm:.1f} mm\n"
        f"lens holdout P95: {report.lens_holdout_p95_deg:.2f} deg\n"
        f"split XYZ/rotation/scale: {report.split_translation_mm:.1f} mm / "
        f"{report.split_rotation_deg:.2f} deg / {report.split_scale_relative:.1%}\n"
        f"fit median/P95: {report.fit_median_mm:.1f}/{report.fit_p95_mm:.1f} mm; "
        f"condition {report.condition_number:.0f}\n\n"
        f"pose span yaw/pitch/roll: {report.pose_coverage[0]:.1f}/"
        f"{report.pose_coverage[1]:.1f}/{report.pose_coverage[2]:.1f} deg; "
        f"raw-origin span XYZ: {report.origin_coverage_mm[0]:.1f}/"
        f"{report.origin_coverage_mm[1]:.1f}/{report.origin_coverage_mm[2]:.1f} mm\n"
        f"observations: screen {report.screen_sample_count}, lens {report.lens_sample_count}\n\n"
        f"{report.reason}\n\nNumeric diagnostics: {path}"
    )


def point_geometry_live_ray(
    report: PointGeometryExperimentReport, result: VisionResult
) -> GazeRay | None:
    """Evaluate the isolated experiment without mutating the live pipeline."""
    if (
        result.gaze is None
        or result.face is None
        or result.head_pose.rotation_vector is None
        or result.head_pose.translation_vector is None
    ):
        return None
    raw_ray = result.gaze.raw_ray or result.gaze.ray
    corners = result.face.landmarks_normalized[[33, 133, 362, 263], :2]
    face_center = np.mean(corners, axis=0) - 0.5
    state = np.asarray(
        [
            result.head_pose.yaw,
            result.head_pose.pitch,
            result.head_pose.roll,
            float(face_center[0]),
            float(face_center[1]),
        ],
        dtype=np.float64,
    )
    direction = report.direction_model.correct(state, raw_ray.direction)
    return GazeRay(np.asarray(raw_ray.origin, dtype=np.float64), direction)
