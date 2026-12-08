from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class BenchmarkHistoryDialog(QDialog):
    def __init__(self, records: list[dict[str, object]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("OpenGaze - benchmark history")
        self.setMinimumSize(1160, 430)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        title = QLabel("25-point benchmark history")
        title.setObjectName("title")
        root.addWidget(title)
        description = QLabel(
            "Newest first. Compare runs only when monitor geometry, camera and setup are "
            "unchanged -- and only against runs with a comparable head-motion column: a "
            "still head and a head that follows the targets measure different things."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        root.addWidget(description)
        table = QTableWidget(len(records), 13)
        table.setHorizontalHeaderLabels(
            (
                "Recorded",
                "Model",
                "Test role",
                "Median px",
                "Mean px",
                "P90 px",
                "P95 px",
                "Angular deg",
                "Head yaw deg",
                "Total P95 ms",
                "Capture Hz",
                "Vision Hz",
                "Drops",
            )
        )
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.verticalHeader().setVisible(False)
        for row, record in enumerate(reversed(records)):
            metrics = record.get("metrics")
            metrics = metrics if isinstance(metrics, dict) else {}
            recorded_at = str(record.get("recorded_at", ""))
            try:
                recorded_at = datetime.fromisoformat(recorded_at).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                pass
            values = (
                recorded_at,
                str(record.get("model_label") or record.get("calibration_model", "-")),
                self._test_role(record.get("target_variant", "legacy")),
                self._number(metrics.get("median_error_px")),
                self._number(metrics.get("mean_error_px")),
                self._number(metrics.get("p90_error_px")),
                self._number(metrics.get("p95_error_px")),
                self._number(metrics.get("mean_angular_error_deg"), decimals=2),
                self._number(metrics.get("head_yaw_spread_deg")),
                self._number(metrics.get("p95_total_latency_ms")),
                self._number(metrics.get("median_capture_fps")),
                self._number(metrics.get("median_vision_fps")),
                self._number(metrics.get("dropped_frames"), decimals=0),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column >= 3:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                table.setItem(row, column, item)
        table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(table)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        root.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignRight)

    @staticmethod
    def _number(value: object, decimals: int = 1) -> str:
        try:
            return f"{float(value):.{decimals}f}"
        except (TypeError, ValueError):
            return "-"

    @staticmethod
    def _test_role(value: object) -> str:
        variant = str(value)
        if variant == "standard":
            return "measurement (standard grid)"
        if variant == "confirmation":
            return "candidate check (shifted grid)"
        if variant == "confirmation-restored":
            return "kept model, same frames"
        return variant
