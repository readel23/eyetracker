from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPENGAZE_LANGUAGE", "en")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QScrollArea

from eyetracker.calibration.benchmark import BenchmarkMetrics
from eyetracker.calibration.benchmark_refinement import should_accept_refinement_confirmation
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.camera.camera_manager import CameraManager
from eyetracker.config import AppConfig
from eyetracker.recording.benchmark_history import BenchmarkHistoryStore
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.main_window import MainWindow


class _ConstantModel:
    """Predicts every target with the same fixed offset, so error is known."""

    def __init__(self, offset: float) -> None:
        self.offset = offset

    @property
    def is_fitted(self) -> bool:
        return True

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        points = values[:, [0, 1]] + np.asarray([self.offset, 0.0])
        return points[0] if single else points

    def to_dict(self) -> dict[str, object]:
        return {"type": "constant-test-model"}


def _benchmark_samples(monitor: MonitorGeometry) -> list[GeometryValidationSample]:
    samples = []
    for index, (x, y) in enumerate(
        (float(x), float(y)) for y in (200.0, 720.0, 1240.0) for x in (300.0, 1280.0, 2260.0)
    ):
        for _ in range(4):
            features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            features[0], features[1] = x, y
            features[FEATURE_NAMES.index("head_yaw")] = (index % 5 - 2) * 4.0
            features[FEATURE_NAMES.index("head_pitch")] = (index % 3 - 1) * 2.0
            samples.append(
                GeometryValidationSample(
                    CalibrationTarget(x, y, f"benchmark-confirmation-{index}"),
                    features,
                    np.zeros(3, dtype=np.float64),
                    np.asarray([0.0, 0.0, -1.0]),
                    1.0,
                    700.0,
                )
            )
    return samples


def _benchmark_metrics(median: float, p95: float | None = None) -> BenchmarkMetrics:
    return BenchmarkMetrics(
        mean_error_px=median,
        median_error_px=median,
        p90_error_px=median,
        p95_error_px=median if p95 is None else p95,
        mean_error_mm=0.0,
        mean_angular_error_deg=0.0,
        point_count=9,
    )


def test_diagnostics_remain_scrollable_at_minimum_window_size() -> None:
    _app = QApplication.instance() or QApplication([])
    window = MainWindow(AppConfig())
    window.resize(window.minimumSize())
    window.show()
    _app.processEvents()

    scroll = window.findChild(QScrollArea, "diagnosticsScroll")
    assert scroll is not None
    assert scroll.verticalScrollBar().maximum() > 0
    assert scroll.horizontalScrollBarPolicy() is Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    window.close()


def test_camera_names_are_visible_before_stream_is_opened(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        CameraManager,
        "device_names",
        staticmethod(lambda: ["Camo", "OBS Virtual Camera"]),
    )

    window = MainWindow(AppConfig())

    assert window.camera_combo.itemText(0) == "Camo"
    assert window.camera_combo.itemText(1) == "OBS Virtual Camera"
    assert "Press Start diagnostics" in window.preview.text()
    assert window.tracker is None
    window.close()


def test_developer_menu_exposes_isolated_point_geometry_experiment(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())

    assert "point-only 3D calibration" in window.point_geometry_action.text()
    assert "does not" not in window.point_geometry_action.text()
    assert not window.point_geometry_action.isEnabled()
    assert window.point_geometry_action in window.developer_menu.actions()
    assert "without changing the working profile" in window.point_geometry_action.toolTip()

    window.close()


def test_automatic_geometry_is_default_and_manual_controls_are_progressive(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("OPENGAZE_AUTOMATIC_GEOMETRY", "1")
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))

    window = MainWindow(AppConfig())
    window.camera_placement.setCurrentIndex(window.camera_placement.findData("top-center"))

    assert window.automatic_geometry.isChecked()
    assert window.advanced_geometry_panel.isHidden()
    assert not window.camera_placement.isHidden()
    assert not window.camera_gap.isHidden()
    assert not window.camera_placement.isEnabled()
    assert not window.camera_gap.isEnabled()
    assert not window.camera_offset_x.isEnabled()
    original_placement = window.camera_placement.currentData()
    window.advanced_geometry_button.setChecked(True)
    assert not window.advanced_geometry_panel.isHidden()
    window.automatic_geometry.setChecked(False)
    assert window.camera_placement.isEnabled()
    assert window.camera_gap.isEnabled()
    window.camera_placement.setCurrentIndex(window.camera_placement.findData("custom"))
    assert window.camera_offset_x.isEnabled()
    window.automatic_geometry.setChecked(True)
    window.camera_placement.setCurrentIndex(window.camera_placement.findData(original_placement))
    window.close()


def test_saved_lens_calibration_can_be_disabled(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("OPENGAZE_USE_SAVED_INTRINSICS", "0")
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    loaded: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        window.camera_calibration_store,
        "load",
        lambda camera, width, height: loaded.append((camera, width, height)),
    )

    assert not window.use_saved_intrinsics.isChecked()
    assert window._selected_camera_intrinsics(0, 1280, 720) is None
    assert loaded == []

    window.use_saved_intrinsics.setChecked(True)
    window._selected_camera_intrinsics(0, 1280, 720)
    assert loaded == [(0, 1280, 720)]
    window.close()


def test_calibration_refreshes_saved_intrinsics_changed_after_tracker_start(
    monkeypatch,
) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    window.use_saved_intrinsics.setChecked(True)
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=1280,
        calibration_height=720,
        matrix=np.asarray([[1100.0, 0.0, 640.0], [0.0, 1090.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(5),
        rms_error=1.2,
        image_count=36,
        source="automatic-face-pinhole",
        confidence=0.5,
    )
    published: list[CameraIntrinsics] = []
    window.tracker = SimpleNamespace(
        pipeline=SimpleNamespace(set_camera_intrinsics=published.append)
    )
    window._camera_intrinsics = None
    monkeypatch.setattr(window.camera_calibration_store, "load", lambda *args: intrinsics)

    window._refresh_calibration_intrinsics_if_available()

    assert published == [intrinsics]
    assert window._camera_intrinsics is intrinsics
    assert window._profile_context["camera_intrinsics"] is not None
    window.tracker = None
    window.close()


def test_saved_validated_automatic_geometry_replaces_manual_preset(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    window.automatic_geometry.setChecked(True)
    window.camera_placement.setCurrentIndex(window.camera_placement.findData("bottom-center"))
    window.camera_gap.setValue(10.0)
    saved = SimpleNamespace(
        offset_mm=np.asarray([123.0, -456.0, 789.0]),
        camera_rotation_deg=np.asarray([1.0, 2.0, 3.0]),
        position_trusted=True,
    )
    monkeypatch.setattr(window.geometry_store, "load", lambda context: saved)

    config = window._screen_config_from_controls(
        camera_index=0,
        capture_width=1280,
        capture_height=720,
        camera_intrinsics=SimpleNamespace(fingerprint="test-lens"),
    )
    monitor = MonitorGeometry.from_config(config)

    np.testing.assert_allclose(monitor.camera_offset_mm, saved.offset_mm)
    np.testing.assert_allclose(monitor.camera_rotation_deg, [1.0, 2.0, 3.0])
    assert window._active_geometry_context is not None
    assert window._active_geometry_context.position_mode == "automatic"
    assert window._active_geometry_context.camera_anchor_mm == (0.0, 0.0, 0.0)
    window.close()


def test_saved_validated_measured_geometry_restores_derived_scale_and_bias(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    window.automatic_geometry.setChecked(False)
    window.camera_placement.setCurrentIndex(window.camera_placement.findData("bottom-center"))
    # Stated here rather than inherited: these controls start from saved
    # settings, so a test that leaves them alone is asserting something about
    # the machine. A 33.6 cm screen with a 10 mm gap puts the anchor at 178 mm.
    window.monitor_height.setValue(33.6)
    window.camera_gap.setValue(10.0)
    window.camera_offset_z.setValue(12.5)
    saved = SimpleNamespace(
        offset_mm=np.asarray([0.0, 178.0, 12.5]),
        camera_rotation_deg=np.asarray([-4.1, 13.2, -4.3]),
        origin_scale=1.46,
        gaze_bias_rotation=np.eye(3),
        geometry_confidence=0.5,
        geometry_residual_mm=13.0,
        geometry_observations=168,
        position_trusted=True,
    )
    observed_contexts = []

    def load_geometry(context):
        observed_contexts.append(context)
        return saved

    monkeypatch.setattr(window.geometry_store, "load", load_geometry)

    config = window._screen_config_from_controls(
        camera_index=0,
        capture_width=1280,
        capture_height=720,
        camera_intrinsics=SimpleNamespace(fingerprint="test-lens"),
    )
    monitor = MonitorGeometry.from_config(config)
    loaded = window.geometry_store.load(window._active_geometry_context)
    assert loaded is saved
    monitor = replace(
        monitor,
        camera_offset_mm=loaded.offset_mm,
        camera_rotation_deg=loaded.camera_rotation_deg,
        camera_origin_scale=loaded.origin_scale,
        gaze_bias_rotation=loaded.gaze_bias_rotation,
    )

    assert observed_contexts[0].position_mode == "manual"
    np.testing.assert_allclose(observed_contexts[0].camera_anchor_mm, [0.0, 178.0, 12.5])
    np.testing.assert_allclose(monitor.camera_offset_mm, saved.offset_mm)
    np.testing.assert_allclose(monitor.camera_rotation_deg, saved.camera_rotation_deg)
    assert monitor.camera_origin_scale == saved.origin_scale
    np.testing.assert_allclose(monitor.gaze_bias_rotation, saved.gaze_bias_rotation)
    window.close()


def test_untrusted_automatic_xyz_is_not_loaded(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    window.automatic_geometry.setChecked(True)
    saved = SimpleNamespace(
        offset_mm=np.asarray([123.0, -456.0, 789.0]),
        camera_rotation_deg=np.asarray([1.0, 2.0, 3.0]),
        position_trusted=False,
    )
    monkeypatch.setattr(window.geometry_store, "load", lambda context: saved)

    config = window._screen_config_from_controls(
        camera_index=0,
        capture_width=1280,
        capture_height=720,
        camera_intrinsics=SimpleNamespace(fingerprint="test-lens"),
    )
    monitor = MonitorGeometry.from_config(config)

    assert not np.allclose(monitor.camera_offset_mm, saved.offset_mm)
    assert not np.allclose(monitor.camera_rotation_deg, saved.camera_rotation_deg)
    window.close()


def test_russian_language_relabels_controls_and_explains_axes(monkeypatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())

    window.language_combo.setCurrentIndex(window.language_combo.findData("ru"))

    assert window.camera_source_label.text() == "Камера"
    assert window.start_button.text() == "Запустить камеру"
    assert window.monitor_width_label.text() == "Ширина экрана"
    assert "Положительный X" in window.camera_offset_x.toolTip()
    assert "Camo" in window.preview.text()
    window.language_combo.setCurrentIndex(window.language_combo.findData("en"))
    window.close()


def test_3d_geometry_scene_opens_without_camera(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    monkeypatch.setattr(CameraManager, "device_names", staticmethod(lambda: ["Camo"]))
    window = MainWindow(AppConfig())
    window.show()

    window.geometry_scene_button.click()
    app.processEvents()

    assert window._geometry_scene_dialog is not None
    assert window._geometry_scene_dialog.isVisible()
    assert "Monitor size" in window._geometry_scene_dialog.info.text()
    window._geometry_scene_dialog.close()
    window.close()
    app.processEvents()


def test_rejected_candidate_leaves_the_kept_model_scored_on_the_same_frames(
    tmp_path: Path,
) -> None:
    """The shifted run is the only one where the head moves.

    Measured across the recorded pairs, the standard run holds the head
    under 1 degree of yaw while the shifted confirmation covers 12-27
    (docs/RESEARCH_LOG.md). When the temporary refinement it exists to judge
    is rejected, that run has measured a model nobody keeps -- and the
    shipped model is left with no head-motion number at all. The frames are
    already captured, so re-scoring costs nothing.
    """
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.benchmark_history = BenchmarkHistoryStore(tmp_path / "history.jsonl")
    monitor = MonitorGeometry(2560, 1440, 598.0, 336.0, np.asarray([0.0, 168.0, 12.5]))
    restored = _ConstantModel(offset=12.0)
    samples = _benchmark_samples(monitor)

    scored = window._score_model_on_samples(restored, samples, monitor)
    assert scored is not None
    note = window._record_retained_model_score(restored, monitor, scored, _benchmark_metrics(90.0))

    assert "The model you keep" in note
    assert "the candidate scored 90.0" in note
    records = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [record["target_variant"] for record in records] == ["confirmation-restored"]
    assert records[0]["metrics"]["median_error_px"] == pytest.approx(12.0, abs=0.5)
    window.close()
    app.processEvents()


def test_confirmation_gate_compares_both_models_on_the_same_frames() -> None:
    """The two runs of a pair are not the same measurement.

    Across the recorded pairs the standard grid holds the head under 1 degree
    of yaw while the shifted confirmation covers 12-27, which alone lifts P95
    from 70-133 px to 140-378 px. Judging the candidate's moving-head P95
    against the standard run's still-head P95 fires the tail clause on the
    head moving, and rejected four of nine recorded candidates that the
    same-frames baseline accepts -- one of them scoring 54/143 px where the
    retained model scored 83/170 px on those very frames.
    """
    candidate = _benchmark_metrics(53.8, p95=143.3)
    still_head_baseline = _benchmark_metrics(44.1, p95=97.3)
    same_frames_baseline = _benchmark_metrics(82.9, p95=169.9)

    wrong, wrong_reason = should_accept_refinement_confirmation(still_head_baseline, candidate)
    right, _ = should_accept_refinement_confirmation(same_frames_baseline, candidate)

    assert not wrong
    assert wrong_reason == "shifted confirmation P95 regressed"
    assert right
