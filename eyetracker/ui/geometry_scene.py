from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_direction_to_world,
    camera_point_to_world,
    euler_degrees_to_matrix,
    monitor_point_to_world,
)
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.tracking.tracker import Tracker
from eyetracker.ui.i18n import tr
from eyetracker.vision.face_model import (
    EYE_CENTER_MODEL_MM,
    FACE_CENTER_MODEL_MM,
    LEFT_EYE_CENTER_MODEL_MM,
    RIGHT_EYE_CENTER_MODEL_MM,
)
from eyetracker.vision.models import VisionResult


def _neural_raw_monitor(monitor: MonitorGeometry) -> MonitorGeometry:
    """Remove personal angular bias so the red ray is genuinely neural RAW."""
    return replace(monitor, gaze_bias_rotation=np.eye(3, dtype=np.float64))


def _has_physical_stabilization(monitor: MonitorGeometry, result: VisionResult) -> bool:
    del monitor
    # The orange ray is the neural ray expressed through the current physical
    # foundation. Draw it even when its correction is (correctly) near zero;
    # a thinner stroke leaves the red neural RAW outline visible underneath.
    return result.gaze is not None


def _fmt_vector(values: NDArray[np.float64] | None, decimals: int = 1) -> str:
    if values is None:
        return "—"
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        return "—"
    return "(" + ", ".join(f"{value:.{decimals}f}" for value in vector) + ")"


def _face_eye_points_world(
    result: VisionResult,
    monitor: MonitorGeometry,
    eye_center_model_mm: NDArray[np.float64] | None = None,
) -> (
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    pose = result.head_pose
    if pose.rotation_vector is None or pose.translation_vector is None:
        return None
    head_rotation, _ = cv2.Rodrigues(pose.rotation_vector)
    translation = pose.translation_vector.reshape(3)
    model_shift = (
        np.zeros(3, dtype=np.float64)
        if eye_center_model_mm is None
        else np.asarray(eye_center_model_mm, dtype=np.float64) - EYE_CENTER_MODEL_MM
    )
    return (
        camera_point_to_world(
            translation + head_rotation @ (FACE_CENTER_MODEL_MM + model_shift), monitor
        ),
        camera_point_to_world(
            translation + head_rotation @ (LEFT_EYE_CENTER_MODEL_MM + model_shift), monitor
        ),
        camera_point_to_world(
            translation + head_rotation @ (RIGHT_EYE_CENTER_MODEL_MM + model_shift), monitor
        ),
        camera_point_to_world(
            translation
            + head_rotation @ (FACE_CENTER_MODEL_MM + model_shift + np.asarray([0.0, 0.0, -70.0])),
            monitor,
        ),
    )


class GeometrySceneCanvas(QWidget):
    """Lightweight live 3D diagnostic renderer with no optional Qt3D dependency."""

    def __init__(
        self,
        monitor: MonitorGeometry,
        language: str = "en",
        parent: QWidget | None = None,
        *,
        eye_center_model_mm: NDArray[np.float64] | None = None,
        experimental_ray_provider: Callable[[VisionResult], GazeRay | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.monitor = monitor
        self.language = language
        self.result: VisionResult | None = None
        self.eye_center_model_mm = eye_center_model_mm
        self.experimental_ray_provider = experimental_ray_provider
        self.view_yaw = -34.0
        self.view_pitch = -18.0
        self.zoom = 1.0
        self._last_mouse: QPoint | None = None
        self.setMinimumSize(680, 540)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Live 3D gaze geometry")
        self.setStyleSheet("background: #080d18; border: 1px solid #334155; border-radius: 12px;")

    def _tr(self, text: str) -> str:
        return tr(self.language, text)

    def set_state(self, monitor: MonitorGeometry, result: VisionResult | None) -> None:
        self.monitor = monitor
        if result is not None:
            self.result = result
        self.update()

    def reset_view(self) -> None:
        self.view_yaw = -34.0
        self.view_pitch = -18.0
        self.zoom = 1.0
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_mouse = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None:
            return
        current = event.position().toPoint()
        delta = current - self._last_mouse
        self._last_mouse = current
        self.view_yaw += delta.x() * 0.35
        self.view_pitch = float(np.clip(self.view_pitch + delta.y() * 0.30, -85.0, 85.0))
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_mouse = None
            self.unsetCursor()

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = math.exp(event.angleDelta().y() / 1200.0)
        self.zoom = float(np.clip(self.zoom * factor, 0.35, 3.0))
        self.update()

    def _project(self, point_world: NDArray[np.float64]) -> QPointF:
        point = np.asarray(point_world, dtype=np.float64) - np.asarray([0.0, 0.0, 280.0])
        view = euler_degrees_to_matrix(
            np.asarray([self.view_yaw, self.view_pitch, 0.0], dtype=np.float64)
        )
        transformed = view @ point
        scale = min(self.width() / 900.0, self.height() / 760.0) * self.zoom
        return QPointF(
            self.width() * 0.50 + transformed[0] * scale,
            self.height() * 0.50 + transformed[1] * scale,
        )

    def _line(
        self,
        painter: QPainter,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        color: str,
        width: float = 2.0,
        style: Qt.PenStyle = Qt.PenStyle.SolidLine,
    ) -> None:
        painter.setPen(QPen(QColor(color), width, style))
        painter.drawLine(self._project(start), self._project(end))

    def _dot(
        self,
        painter: QPainter,
        point: NDArray[np.float64],
        color: str,
        radius: float,
    ) -> None:
        center = self._project(point)
        painter.setPen(QPen(QColor(color), 2.0))
        painter.setBrush(QColor(color))
        painter.drawEllipse(center, radius, radius)

    def _label(
        self,
        painter: QPainter,
        point: NDArray[np.float64],
        text: str,
        color: str = "#e2e8f0",
    ) -> None:
        location = self._project(point) + QPointF(8.0, -7.0)
        painter.setPen(QColor(color))
        painter.drawText(location, text)

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#080d18"))
        self._paint_grid(painter)
        self._paint_monitor(painter)
        self._paint_camera(painter)
        self._paint_live_geometry(painter)
        painter.setPen(QColor("#94a3b8"))
        painter.drawText(18, 28, self._tr("Drag: rotate · Wheel: zoom"))
        if self.monitor.camera_geometry_source.endswith("rejected"):
            banner = QRectF(18, 44, self.width() - 36, 58)
            painter.setPen(QPen(QColor("#ef4444"), 2.0))
            painter.setBrush(QColor(127, 29, 29, 220))
            painter.drawRoundedRect(banner, 10, 10)
            font = painter.font()
            font.setPixelSize(19)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#fee2e2"))
            painter.drawText(
                banner,
                Qt.AlignmentFlag.AlignCenter,
                "КАНДИДАТ ОТКЛОНЁН — ЭТО НЕ ПРИНЯТАЯ ГЕОМЕТРИЯ"
                if self.language == "ru"
                else "CANDIDATE REJECTED — THIS IS NOT ACCEPTED GEOMETRY",
            )

    def _paint_grid(self, painter: QPainter) -> None:
        monitor_rotation = euler_degrees_to_matrix(self.monitor.monitor_rotation_deg)
        for value in range(-400, 401, 100):
            self._line(
                painter,
                monitor_rotation @ np.asarray([-400.0, 220.0, float(value)]),
                monitor_rotation @ np.asarray([400.0, 220.0, float(value)]),
                "#17243a",
                1.0,
            )
            self._line(
                painter,
                monitor_rotation @ np.asarray([float(value), 220.0, -400.0]),
                monitor_rotation @ np.asarray([float(value), 220.0, 400.0]),
                "#17243a",
                1.0,
            )

    def _paint_monitor(self, painter: QPainter) -> None:
        half_width = self.monitor.physical_width_mm / 2.0
        half_height = self.monitor.physical_height_mm / 2.0
        local = [
            np.asarray([-half_width, -half_height, 0.0]),
            np.asarray([half_width, -half_height, 0.0]),
            np.asarray([half_width, half_height, 0.0]),
            np.asarray([-half_width, half_height, 0.0]),
        ]
        corners = [monitor_point_to_world(point, self.monitor) for point in local]
        polygon = QPolygonF([self._project(point) for point in corners])
        painter.setPen(QPen(QColor("#60a5fa"), 3.0))
        painter.setBrush(QColor(30, 64, 175, 48))
        painter.drawPolygon(polygon)
        center = monitor_point_to_world(np.zeros(3, dtype=np.float64), self.monitor)
        self._label(painter, corners[0], self._tr("MONITOR"), "#93c5fd")
        axes = (
            (np.asarray([80.0, 0.0, 0.0]), "#fb7185", "X"),
            (np.asarray([0.0, 80.0, 0.0]), "#4ade80", "Y"),
            (np.asarray([0.0, 0.0, 80.0]), "#60a5fa", "Z"),
        )
        for axis, color, label in axes:
            endpoint = monitor_point_to_world(axis, self.monitor)
            self._line(painter, center, endpoint, color, 2.0)
            self._label(painter, endpoint, label, color)

    def _paint_camera(self, painter: QPainter) -> None:
        camera = monitor_point_to_world(self.monitor.camera_offset_mm, self.monitor)
        rejected = self.monitor.camera_geometry_source.endswith("rejected")
        camera_color = "#ef4444" if rejected else "#fbbf24"
        label_color = "#fecaca" if rejected else "#fde68a"
        self._dot(painter, camera, camera_color, 7.0)
        self._label(
            painter,
            camera,
            self._tr("REJECTED CAMERA CANDIDATE") if rejected else self._tr("CAMERA"),
            label_color,
        )
        camera_world_rotation = euler_degrees_to_matrix(
            self.monitor.monitor_rotation_deg
        ) @ euler_degrees_to_matrix(self.monitor.camera_rotation_deg)
        forward = camera + camera_world_rotation @ np.asarray([0.0, 0.0, 110.0])
        self._line(painter, camera, forward, camera_color, 3.0)
        far_corners = [
            camera + camera_world_rotation @ np.asarray([x, y, 150.0])
            for x, y in ((-70.0, -42.0), (70.0, -42.0), (70.0, 42.0), (-70.0, 42.0))
        ]
        for corner in far_corners:
            self._line(painter, camera, corner, "#7f1d1d" if rejected else "#7c611d", 1.0)
        for start, end in zip(far_corners, far_corners[1:] + far_corners[:1], strict=True):
            self._line(painter, start, end, "#7f1d1d" if rejected else "#7c611d", 1.0)

    def _paint_live_geometry(self, painter: QPainter) -> None:
        result = self.result
        if result is None or result.gaze is None:
            painter.setPen(QColor("#fbbf24"))
            painter.drawText(
                18,
                self.height() - 22,
                self._tr("Start diagnostics to display face, eyes and gaze ray"),
            )
            return
        experimental_ray = (
            self.experimental_ray_provider(result)
            if self.experimental_ray_provider is not None
            else None
        )
        ray = experimental_ray or result.gaze.ray
        raw_ray = result.gaze.raw_ray or ray
        raw_monitor = _neural_raw_monitor(self.monitor)
        origin = camera_point_to_world(ray.origin, self.monitor)
        raw_origin = camera_point_to_world(raw_ray.origin, self.monitor)
        direction = camera_direction_to_world(ray.direction, self.monitor)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        raw_direction = camera_direction_to_world(raw_ray.direction, raw_monitor)
        raw_direction /= max(float(np.linalg.norm(raw_direction)), 1e-9)
        raw = intersect_gaze_ray_with_monitor(raw_ray, raw_monitor)
        if math.isfinite(raw.x_mm) and math.isfinite(raw.y_mm):
            hit = monitor_point_to_world(
                np.asarray([raw.x_mm, raw.y_mm, 0.0], dtype=np.float64), self.monitor
            )
            self._line(painter, raw_origin, hit, "#f43f5e", 5.0)
            self._dot(painter, hit, "#f43f5e", 6.0)
            self._label(painter, hit, self._tr("RAW HIT"), "#fda4af")
        else:
            self._line(
                painter,
                raw_origin,
                raw_origin + raw_direction * 900.0,
                "#f43f5e",
                5.0,
            )

        stabilized = intersect_gaze_ray_with_monitor(ray, self.monitor)
        if _has_physical_stabilization(self.monitor, result) and math.isfinite(stabilized.x_mm):
            stable_hit = monitor_point_to_world(
                np.asarray([stabilized.x_mm, stabilized.y_mm, 0.0], dtype=np.float64),
                self.monitor,
            )
            self._line(painter, origin, stable_hit, "#f59e0b", 2.0)
            self._dot(painter, stable_hit, "#f59e0b", 5.0)
            self._label(painter, stable_hit, self._tr("STABILIZED"), "#fcd34d")

        face_points = _face_eye_points_world(result, self.monitor, self.eye_center_model_mm)
        if face_points is not None:
            face, left_eye, right_eye, head_forward = face_points
            self._dot(painter, face, "#c4b5fd", 17.0)
            self._label(painter, face, self._tr("FACE"), "#ddd6fe")
            self._dot(painter, left_eye, "#22d3ee", 5.0)
            self._dot(painter, right_eye, "#22d3ee", 5.0)
            self._line(painter, left_eye, right_eye, "#22d3ee", 2.0)
            self._label(painter, right_eye, self._tr("EYES"), "#a5f3fc")
            self._line(painter, face, head_forward, "#c4b5fd", 3.0)
            self._label(painter, head_forward, self._tr("HEAD DIRECTION"), "#ddd6fe")

        for eye_ray, color, label in (
            (result.gaze.left_eye_ray, "#34d399", "LEFT EYE GAZE"),
            (result.gaze.right_eye_ray, "#a78bfa", "RIGHT EYE GAZE"),
        ):
            if eye_ray is None:
                continue
            eye_origin = camera_point_to_world(eye_ray.origin, self.monitor)
            eye_hit = intersect_gaze_ray_with_monitor(eye_ray, self.monitor)
            if math.isfinite(eye_hit.x_mm) and math.isfinite(eye_hit.y_mm):
                endpoint = monitor_point_to_world(
                    np.asarray([eye_hit.x_mm, eye_hit.y_mm, 0.0]), self.monitor
                )
            else:
                eye_direction = camera_direction_to_world(eye_ray.direction, self.monitor)
                eye_direction /= max(float(np.linalg.norm(eye_direction)), 1e-9)
                endpoint = eye_origin + eye_direction * 900.0
            self._line(
                painter,
                eye_origin,
                endpoint,
                color,
                1.5,
                Qt.PenStyle.DashLine,
            )
            self._label(painter, endpoint, self._tr(label), color)

        point = result.screen_point
        experimental = self.monitor.camera_geometry_source.startswith("experimental-point-bundle")
        if point is not None and point.calibrated and not experimental:
            corrected_x_mm, corrected_y_mm = self.monitor.pixels_to_millimeters(
                point.corrected_x, point.corrected_y
            )
            corrected = monitor_point_to_world(
                np.asarray([corrected_x_mm, corrected_y_mm, 0.0]), self.monitor
            )
            # The calibrated mapping is not itself a physical ray, but drawing
            # the segment from the same eye origin makes head-pose correction
            # failures immediately distinguishable from raw geometry errors.
            self._line(painter, origin, corrected, "#22d3ee", 3.0)
            self._dot(painter, corrected, "#22d3ee", 5.0)
            self._label(painter, corrected, self._tr("FINAL HIT"), "#67e8f9")
            if point.filtered_x is not None and point.filtered_y is not None:
                filtered_x_mm, filtered_y_mm = self.monitor.pixels_to_millimeters(
                    point.screen_x, point.screen_y
                )
                filtered = monitor_point_to_world(
                    np.asarray([filtered_x_mm, filtered_y_mm, 0.0]), self.monitor
                )
                self._dot(painter, filtered, "#f8fafc", 3.0)
                self._label(painter, filtered, self._tr("DISPLAY"), "#f8fafc")


class GeometrySceneDialog(QDialog):
    def __init__(
        self,
        monitor_provider: Callable[[], MonitorGeometry],
        tracker_provider: Callable[[], Tracker | None],
        language: str = "en",
        parent: QWidget | None = None,
        *,
        eye_center_model_mm: NDArray[np.float64] | None = None,
        experimental_ray_provider: Callable[[VisionResult], GazeRay | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.monitor_provider = monitor_provider
        self.tracker_provider = tracker_provider
        self.language = language
        self.eye_center_model_mm = eye_center_model_mm
        self.experimental_ray_provider = experimental_ray_provider
        self._last_sequence = -1
        monitor = monitor_provider()
        self.setWindowTitle("OpenGaze — " + self._tr("3D gaze geometry"))
        self.setMinimumSize(1040, 680)
        self.resize(1220, 780)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setStyleSheet(
            "QDialog, QWidget { background: #0f172a; color: #f8fafc; "
            'font-family: "Segoe UI", sans-serif; font-size: 14px; }'
            "QFrame#sidePanel { background: #172033; border: 1px solid #334155; "
            "border-radius: 12px; }"
            "QPushButton { min-height: 38px; padding: 0 14px; background: #1e40af; "
            "border: 1px solid #3b82f6; border-radius: 8px; font-weight: 600; }"
            "QPushButton:hover { background: #1d4ed8; }"
            "QPushButton:focus { border: 2px solid #67e8f9; }"
        )
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(16)
        self.canvas = GeometrySceneCanvas(
            monitor,
            language,
            eye_center_model_mm=eye_center_model_mm,
            experimental_ray_provider=experimental_ray_provider,
        )
        root.addWidget(self.canvas, 1)

        side = QFrame()
        side.setObjectName("sidePanel")
        side.setFixedWidth(350)
        panel = QVBoxLayout(side)
        panel.setContentsMargins(16, 16, 16, 16)
        panel.setSpacing(12)
        title = QLabel(self._tr("Live 3D geometry"))
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        panel.addWidget(title)
        subtitle = QLabel(
            self._tr(
                "Red is the neural RAW ray. Orange is the foundation/stabilized physical ray. "
                "Cyan is FINAL calibration; white is the displayed filtered point."
            )
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #a9b7ca;")
        panel.addWidget(subtitle)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info.setStyleSheet(
            'font-family: "Cascadia Mono", "Consolas", monospace; '
            "background: #0b1220; border: 1px solid #26364f; border-radius: 8px; "
            "padding: 12px; color: #dbeafe;"
        )
        panel.addWidget(self.info, 1)
        reset = QPushButton(self._tr("Reset view"))
        reset.setAccessibleName(self._tr("Reset 3D view"))
        reset.clicked.connect(self.canvas.reset_view)
        panel.addWidget(reset)
        close = QPushButton(self._tr("Close"))
        close.clicked.connect(self.close)
        panel.addWidget(close)
        root.addWidget(side)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        self._refresh()

    def _tr(self, text: str) -> str:
        return tr(self.language, text)

    def _refresh(self) -> None:
        monitor = self.monitor_provider()
        tracker = self.tracker_provider()
        result = tracker.latest_result(self._last_sequence) if tracker is not None else None
        if result is not None:
            self._last_sequence = result.sequence
        self.canvas.set_state(monitor, result)
        pipeline = getattr(tracker, "pipeline", None)
        gaze_estimator = getattr(pipeline, "gaze_estimator", None)
        intrinsics = getattr(gaze_estimator, "intrinsics", None)
        self._update_info(monitor, self.canvas.result, intrinsics)

    def _update_info(
        self,
        monitor: MonitorGeometry,
        result: VisionResult | None,
        intrinsics: object | None,
    ) -> None:
        calibrated_intrinsics = intrinsics is not None
        intrinsics_source = str(getattr(intrinsics, "source", "approximate-fallback"))
        intrinsics_confidence = float(getattr(intrinsics, "confidence", 0.0))
        intrinsics_rms = float(getattr(intrinsics, "rms_error", math.nan))
        camera_world = monitor_point_to_world(monitor.camera_offset_mm, monitor)
        lines = [
            f"{self._tr('Monitor center XYZ')}:\n  {_fmt_vector(np.zeros(3))} mm",
            (
                f"{self._tr('Monitor size')}:\n  {monitor.physical_width_mm:.1f} × "
                f"{monitor.physical_height_mm:.1f} mm"
            ),
            (
                f"{self._tr('Monitor yaw/pitch/roll')}:\n  "
                f"{_fmt_vector(monitor.monitor_rotation_deg)}°"
            ),
            (f"{self._tr('Camera position XYZ')}:\n  {_fmt_vector(camera_world)} mm"),
            f"{self._tr('Camera yaw/pitch/roll')}:\n  {_fmt_vector(monitor.camera_rotation_deg)}°",
            f"{self._tr('Camera geometry source')}: {monitor.camera_geometry_source}",
            (
                f"{self._tr('Extrinsics confidence / residual')}: "
                f"{monitor.camera_geometry_confidence:.2f} / "
                + (
                    f"{monitor.camera_geometry_residual_mm:.1f} mm"
                    if math.isfinite(monitor.camera_geometry_residual_mm)
                    else self._tr("not available")
                )
            ),
            (f"{self._tr('Extrinsics observations')}: {monitor.camera_geometry_observations}"),
            f"{self._tr('Monocular origin scale')}: {monitor.camera_origin_scale:.3f}",
            (
                f"{self._tr('Camera intrinsics')}: "
                f"{self._tr('calibrated' if calibrated_intrinsics else 'approximate')}\n"
                f"  source {intrinsics_source}; confidence {intrinsics_confidence:.2f}; "
                + (f"RMS {intrinsics_rms:.2f} px" if math.isfinite(intrinsics_rms) else "RMS n/a")
            ),
        ]
        if monitor.camera_geometry_source == "automatic-pending":
            lines.extend(
                [
                    self._tr(
                        "Automatic camera geometry has not passed calibration yet; the shown camera pose is provisional."
                    ),
                    self._tr(
                        "Manual XYZ is not treated as an automatic measurement. Complete calibration before evaluating absolute geometry."
                    ),
                ]
            )
        elif monitor.camera_geometry_source == "manual-measured-mount":
            lines.extend(
                [
                    self._tr("Observation basis: manually measured camera mount."),
                    self._tr(
                        "Manual camera XYZ and orientation are active; automatic extrinsics are not used."
                    ),
                ]
            )
        elif monitor.camera_geometry_source.startswith("measured-mount+"):
            lines.extend(
                [
                    self._tr(
                        "Observation basis: measured monitor mount, screen-facing head pose, "
                        "lens fixation and guided center rays."
                    ),
                    self._tr(
                        "Measured camera XYZ and automatic camera orientation are active; "
                        "a gaze-derived free XYZ candidate is diagnostic only."
                    ),
                ]
            )
        elif monitor.camera_geometry_source == "automatic-xyz-only":
            lines.extend(
                [
                    self._tr(
                        "Observation basis: known screen targets, lens fixation and measured eye-origin parallax."
                    ),
                    self._tr(
                        "Automatic camera XYZ/scale estimate is active; manual XYZ is not used."
                    ),
                    self._tr(
                        "Camera rotation/tilt is NOT observed by this candidate and was left at its "
                        "prior value. A real physical tilt will bias accuracy away from the screen "
                        "center/neutral pose even though this estimate was accepted; the "
                        "screen-facing-head-pose or measured-mount paths measure rotation directly "
                        "and are preferred when their gates pass."
                    ),
                ]
            )
        elif monitor.camera_geometry_source.startswith("automatic"):
            lines.extend(
                [
                    self._tr(
                        "Observation basis: known screen targets, lens fixation and measured eye-origin parallax."
                    ),
                    self._tr(
                        "Automatic camera-to-monitor estimate is active; manual XYZ/rotation are not used."
                    ),
                ]
            )
        elif monitor.camera_geometry_source.startswith("experimental-point-bundle"):
            verdict = (
                "accepted by independent split checks"
                if monitor.camera_geometry_source.endswith("accepted")
                else "rejected; shown for diagnosis only"
            )
            lines.extend(
                [
                    self._tr(
                        "Experimental point-only geometry: known screen targets and direct lens fixations across independent head poses."
                    ),
                    self._tr(f"Candidate is {verdict}; it has not replaced the working profile."),
                    self._tr(
                        "The cyan FINAL and white DISPLAY points are hidden because they belong to the working screen calibration, not this candidate."
                    ),
                ]
            )
        else:
            lines.append(
                self._tr(
                    "Fallback camera geometry is active; the source label above states why automatic estimation was unavailable or rejected."
                )
            )
        if not calibrated_intrinsics:
            lines.append(
                self._tr("Face distance is only an estimate until lens intrinsics are calibrated.")
            )
        if result is None or result.gaze is None:
            lines.append("\n" + self._tr("No live gaze ray"))
        else:
            experimental_ray = (
                self.experimental_ray_provider(result)
                if self.experimental_ray_provider is not None
                else None
            )
            evaluated_ray = experimental_ray or result.gaze.ray
            origin = camera_point_to_world(evaluated_ray.origin, monitor)
            direction = camera_direction_to_world(evaluated_ray.direction, monitor)
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
            raw_ray = result.gaze.raw_ray or result.gaze.ray
            raw_hit = intersect_gaze_ray_with_monitor(raw_ray, _neural_raw_monitor(monitor))
            hit = intersect_gaze_ray_with_monitor(evaluated_ray, monitor)
            face_confidence = result.face.confidence if result.face is not None else 0.0
            left_eye_confidence = result.left_eye.confidence if result.left_eye is not None else 0.0
            right_eye_confidence = (
                result.right_eye.confidence if result.right_eye is not None else 0.0
            )
            per_eye_lines: list[str]
            if result.gaze.left_eye_ray is not None or result.gaze.right_eye_ray is not None:
                left_direction = (
                    camera_direction_to_world(result.gaze.left_eye_ray.direction, monitor)
                    if result.gaze.left_eye_ray is not None
                    else None
                )
                right_direction = (
                    camera_direction_to_world(result.gaze.right_eye_ray.direction, monitor)
                    if result.gaze.right_eye_ray is not None
                    else None
                )
                per_eye_lines = [
                    (
                        f"{self._tr('Per-eye gaze directions')} "
                        f"[{result.gaze.per_eye_source}]:\n"
                        f"  left {_fmt_vector(left_direction, 4)} "
                        f"conf {result.gaze.left_eye_gaze_confidence:.2f};\n"
                        f"  right {_fmt_vector(right_direction, 4)} "
                        f"conf {result.gaze.right_eye_gaze_confidence:.2f}"
                    )
                ]
            else:
                per_eye_lines = [
                    (
                        f"{self._tr('Per-eye gaze directions')}:\n  "
                        + self._tr(
                            "not observable: the active backend outputs one fused face-gaze direction"
                        )
                    )
                ]
            lines.extend(
                [
                    f"{self._tr('Gaze-ray origin XYZ')}:\n  {_fmt_vector(origin)} mm",
                    f"{self._tr('Gaze direction')}:\n  {_fmt_vector(direction, 4)}",
                    (
                        f"{self._tr('Pipeline confidences')}:\n"
                        f"  face {face_confidence:.2f}; pose {result.head_pose.confidence:.2f};\n"
                        f"  left eye {left_eye_confidence:.2f}; "
                        f"right eye {right_eye_confidence:.2f};\n"
                        f"  gaze {result.gaze.confidence:.2f}; combined {result.confidence:.2f}"
                    ),
                    *per_eye_lines,
                ]
            )
            face_points = _face_eye_points_world(result, monitor, self.eye_center_model_mm)
            if face_points is not None:
                face, left_eye, right_eye, head_forward = face_points
                raw_translation = result.head_pose.translation_vector
                raw_distance = (
                    float(np.linalg.norm(raw_translation))
                    if raw_translation is not None
                    else math.nan
                )
                lines.extend(
                    [
                        f"{self._tr('Face center XYZ')}:\n  {_fmt_vector(face)} mm",
                        (
                            f"{self._tr('Geometry-scaled face distance')}:\n  "
                            f"{float(np.linalg.norm(face - camera_world)):.0f} mm"
                        ),
                        (
                            f"{self._tr('Raw solvePnP translation norm')}:\n  "
                            + (f"{raw_distance:.0f} mm" if math.isfinite(raw_distance) else "—")
                        ),
                        f"{self._tr('Left eye XYZ')}:\n  {_fmt_vector(left_eye)} mm",
                        f"{self._tr('Right eye XYZ')}:\n  {_fmt_vector(right_eye)} mm",
                        (
                            f"{self._tr('Eye Y relative to monitor center')}:\n  "
                            f"left {left_eye[1]:+.1f} mm; right {right_eye[1]:+.1f} mm"
                        ),
                        (
                            f"{self._tr('Head direction point XYZ')}:\n  "
                            f"{_fmt_vector(head_forward)} mm"
                        ),
                    ]
                )
                if self.eye_center_model_mm is not None:
                    lines.append(
                        f"Experimental cyclopean eye model XYZ:\n  "
                        f"{_fmt_vector(self.eye_center_model_mm)} mm"
                    )
            if math.isfinite(raw_hit.raw_x) and math.isfinite(raw_hit.raw_y):
                lines.append(
                    f"{self._tr('Neural RAW ray hit')}:\n  "
                    f"{raw_hit.raw_x:.0f}, {raw_hit.raw_y:.0f} px\n"
                    f"  {raw_hit.x_mm:.1f}, {raw_hit.y_mm:.1f} mm"
                )
            else:
                lines.append(f"{self._tr('Neural RAW ray hit')}:\n  {self._tr('No intersection')}")
            lines.append(
                f"{self._tr('Physical projection')}: "
                + self._tr("valid" if hit.valid else "invalid")
            )
            if _has_physical_stabilization(monitor, result) and math.isfinite(hit.raw_x):
                lines.append(
                    f"{self._tr('Pose-stabilized ray hit')}:\n  "
                    f"{hit.raw_x:.0f}, {hit.raw_y:.0f} px\n"
                    f"  RAW → STABLE: X {hit.raw_x - raw_hit.raw_x:+.0f}, "
                    f"Y {hit.raw_y - raw_hit.raw_y:+.0f} px"
                )
            point = result.screen_point
            if point is not None and point.calibrated:
                final_x_mm, final_y_mm = monitor.pixels_to_millimeters(
                    point.corrected_x, point.corrected_y
                )
                delta_x = point.corrected_x - hit.raw_x
                delta_y = point.corrected_y - hit.raw_y
                lines.append(
                    f"{self._tr('Final calibrated point')}:\n  "
                    f"{point.corrected_x:.0f}, {point.corrected_y:.0f} px\n"
                    f"  {final_x_mm:.1f}, {final_y_mm:.1f} mm"
                )
                lines.append(
                    f"{self._tr('RAW to FINAL correction')}:\n  "
                    f"X {delta_x:+.0f}, Y {delta_y:+.0f} px\n"
                    f"  X {delta_x * monitor.mm_per_pixel_x:+.1f}, "
                    f"Y {delta_y * monitor.mm_per_pixel_y:+.1f} mm"
                )
                if point.filtered_x is not None and point.filtered_y is not None:
                    lines.append(
                        f"{self._tr('Temporal filter offset')}:\n  "
                        f"X {point.screen_x - point.corrected_x:+.0f}, "
                        f"Y {point.screen_y - point.corrected_y:+.0f} px"
                    )
            lines.append(
                f"{self._tr('Head yaw/pitch/roll')}:\n  "
                f"{result.head_pose.yaw:+.1f}, {result.head_pose.pitch:+.1f}, "
                f"{result.head_pose.roll:+.1f}°"
            )
        self.info.setText("\n\n".join(lines))
