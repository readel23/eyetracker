from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.benchmark_result_dialog import BenchmarkErrorMap


def test_benchmark_error_map_draws_target_hit_vectors_and_clips_outliers() -> None:
    app = QApplication.instance() or QApplication([])
    monitor = MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))
    observations = [
        ValidationObservation(
            CalibrationTarget(960.0, 540.0, "center"),
            1010.0,
            510.0,
            600.0,
        ),
        ValidationObservation(
            CalibrationTarget(100.0, 100.0, "corner"),
            -5000.0,
            100.0,
            600.0,
        ),
    ]
    widget = BenchmarkErrorMap(observations, monitor, language="ru")
    widget.resize(960, 540)

    center, center_clipped = widget.screen_to_canvas(960.0, 540.0)
    outlier, outlier_clipped = widget.screen_to_canvas(-5000.0, 100.0)
    assert not center_clipped
    assert widget._plot_rect().contains(center)
    assert outlier_clipped
    assert outlier.x() < widget._plot_rect().left()

    image = QImage(widget.size(), QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    widget.render(painter, QPoint())
    painter.end()
    assert not image.isNull()
    app.processEvents()
