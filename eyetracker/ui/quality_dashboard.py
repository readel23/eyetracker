from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.i18n import tr


def calibration_quality_grade(metrics: CalibrationMetrics, monitor: MonitorGeometry) -> str:
    if metrics.yaw_coverage_deg < 10.0 or metrics.pitch_coverage_deg < 8.0:
        return "INSUFFICIENT POSE COVERAGE"
    diagonal = math.hypot(monitor.pixel_width, monitor.pixel_height)
    if metrics.median_error_px <= 20.0 and metrics.p95_error_px <= 45.0:
        grade = "GOOD"
    elif metrics.median_error_px <= 40.0 and metrics.p95_error_px <= 100.0:
        grade = "FAIR"
    else:
        grade = "NEEDS IMPROVEMENT"
    if math.isfinite(metrics.pose_max_drift_px):
        normalized_drift = metrics.pose_max_drift_px / diagonal
        if normalized_drift > 0.08:
            return "NEEDS IMPROVEMENT"
        if normalized_drift > 0.04 and grade == "GOOD":
            return "FAIR"
    expression_drifts = (
        metrics.expression_drift_px,
        metrics.mouth_expression_drift_px,
    )
    finite_expression_drifts = [value for value in expression_drifts if math.isfinite(value)]
    if finite_expression_drifts:
        normalized_expression_drift = max(finite_expression_drifts) / diagonal
        if normalized_expression_drift > 0.06:
            return "NEEDS IMPROVEMENT"
        if normalized_expression_drift > 0.03 and grade == "GOOD":
            return "FAIR"
    return grade


def passive_correction_allowed(
    metrics: CalibrationMetrics | None, monitor: MonitorGeometry | None
) -> bool:
    """Only adapt clicks after the base calibration is independently usable."""
    if metrics is None or monitor is None:
        return False
    return calibration_quality_grade(metrics, monitor) in {"GOOD", "FAIR"}


class _QualityCard(QFrame):
    def __init__(self, label: str, value: str) -> None:
        super().__init__()
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        caption = QLabel(label)
        caption.setObjectName("muted")
        number = QLabel(value)
        number.setObjectName("metricValue")
        number.setAccessibleName(f"{label}: {value}")
        layout.addWidget(caption)
        layout.addWidget(number)


class QualityDashboardDialog(QDialog):
    def __init__(
        self,
        metrics: CalibrationMetrics,
        monitor: MonitorGeometry,
        model_name: str,
        comparisons: list[dict[str, object]] | None = None,
        note: str = "",
        parent=None,
        language: str = "en",
    ) -> None:
        super().__init__(parent)
        translate = lambda text: tr(language, text)
        self.setWindowTitle("OpenGaze - " + translate("Calibration quality"))
        self.setMinimumSize(760, 650)
        self.resize(860, 740)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        heading = QHBoxLayout()
        title = QLabel(translate("Calibration quality"))
        title.setObjectName("title")
        heading.addWidget(title)
        heading.addStretch()
        grade = calibration_quality_grade(metrics, monitor)
        grade_label = QLabel(translate(grade))
        grade_label.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: "
            + ("#86efac;" if grade == "GOOD" else "#fde68a;" if grade == "FAIR" else "#fca5a5;")
        )
        grade_label.setAccessibleName(f"Calibration quality grade: {grade}")
        heading.addWidget(grade_label)
        root.addLayout(heading)

        subtitle = QLabel(
            f"{translate('Selected model')}: {model_name} · "
            f"{metrics.accepted_points} {translate('validation points')} · "
            f"{translate('goal')}: {translate('median')} <= 20 px"
        )
        subtitle.setObjectName("muted")
        root.addWidget(subtitle)

        grid = QGridLayout()
        grid.setSpacing(8)

        def pixels(value: float) -> str:
            return f"{value:.0f} px" if math.isfinite(value) else "—"

        cards = (
            (translate("RAW median before"), pixels(metrics.raw_baseline_median_error_px)),
            (translate("RAW P95 before"), pixels(metrics.raw_baseline_p95_error_px)),
            (translate("RAW median accepted"), pixels(metrics.raw_median_error_px)),
            (translate("RAW P95 accepted"), pixels(metrics.raw_p95_error_px)),
            (translate("Median error"), f"{metrics.median_error_px:.0f} px"),
            (translate("Mean error"), f"{metrics.mean_error_px:.0f} px"),
            (translate("P95 error"), f"{metrics.p95_error_px:.0f} px"),
            (translate("Median physical"), f"{metrics.median_error_mm:.1f} mm"),
            (translate("Mean angular"), f"{metrics.mean_angular_error_deg:.2f}°"),
            (translate("Max motion drift"), f"{metrics.pose_max_drift_px:.0f} px"),
            (translate("Center"), f"{metrics.center_error_px:.0f} px"),
            (translate("Edges"), f"{metrics.edge_error_px:.0f} px"),
            (translate("Corners"), f"{metrics.corner_error_px:.0f} px"),
            (
                translate("Normal-eye error"),
                f"{metrics.expression_normal_error_px:.0f} px",
            ),
            (translate("Wide-eye error"), pixels(metrics.expression_wide_error_px)),
            (translate("Expression drift"), pixels(metrics.expression_drift_px)),
            (translate("Neutral-mouth error"), f"{metrics.mouth_neutral_error_px:.0f} px"),
            (translate("Moving-mouth error"), pixels(metrics.mouth_move_error_px)),
            (translate("Mouth-expression drift"), pixels(metrics.mouth_expression_drift_px)),
        )
        for index, (label, value) in enumerate(cards):
            grid.addWidget(_QualityCard(label, value), index // 3, index % 3)
        root.addLayout(grid)

        coverage = QLabel(
            f"{translate('Pose coverage')}  yaw {metrics.yaw_coverage_deg:.1f}° · "
            f"pitch {metrics.pitch_coverage_deg:.1f}° · "
            f"roll {metrics.roll_coverage_deg:.1f}°"
        )
        coverage.setObjectName("muted")
        coverage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(coverage)
        pose_errors = QLabel(
            f"{translate('Pose error')}  "
            f"{translate('center')} {metrics.pose_center_error_px:.0f} px · "
            f"{translate('left')} {metrics.pose_left_error_px:.0f} px · "
            f"{translate('right')} {metrics.pose_right_error_px:.0f} px · "
            f"{translate('up')} {metrics.pose_up_error_px:.0f} px · "
            f"{translate('down')} {metrics.pose_down_error_px:.0f} px · "
            f"{translate('tilt left')} {metrics.pose_tilt_left_error_px:.0f} px · "
            f"{translate('tilt right')} {metrics.pose_tilt_right_error_px:.0f} px"
        )
        pose_errors.setObjectName("muted")
        pose_errors.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(pose_errors)
        translation_errors = QLabel(
            f"{translate('Translation error')}  "
            f"{translate('left')} {metrics.translation_left_error_px:.0f} px · "
            f"{translate('right')} {metrics.translation_right_error_px:.0f} px · "
            f"{translate('up')} {metrics.translation_up_error_px:.0f} px · "
            f"{translate('down')} {metrics.translation_down_error_px:.0f} px · "
            f"{translate('coverage')} X {metrics.translation_coverage_x_mm:.0f} / "
            f"Y {metrics.translation_coverage_y_mm:.0f} mm"
        )
        translation_errors.setObjectName("muted")
        translation_errors.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(translation_errors)

        if comparisons:
            comparison_title = QLabel(translate("Target-held-out model comparison"))
            comparison_title.setStyleSheet("font-weight: 600;")
            root.addWidget(comparison_title)
            table = QTableWidget(len(comparisons), 5)
            table.setHorizontalHeaderLabels(
                tuple(
                    translate(text)
                    for text in ("Model", "Median px", "P95 px", "Stability P90", "Fit ms")
                )
            )
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            table.verticalHeader().setVisible(False)
            for row, result in enumerate(comparisons):
                values = (
                    str(result.get("name", "-")),
                    f"{float(result.get('median_error_px', math.nan)):.1f}",
                    f"{float(result.get('p95_error_px', math.nan)):.1f}",
                    f"{float(result.get('stability_p90_px', math.nan)):.1f}",
                    f"{float(result.get('fit_ms', math.nan)):.1f}",
                )
                for column, value in enumerate(values):
                    table.setItem(row, column, QTableWidgetItem(value))
            table.horizontalHeader().setStretchLastSection(True)
            table.setMaximumHeight(170)
            root.addWidget(table)
        if note:
            note_label = QLabel(note)
            note_label.setObjectName("muted")
            note_label.setWordWrap(True)
            root.addWidget(note_label)
        close_button = QPushButton(translate("Close"))
        close_button.setAccessibleName("Close calibration quality dashboard")
        close_button.clicked.connect(self.accept)
        root.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignRight)
