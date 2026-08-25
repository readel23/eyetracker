from __future__ import annotations

import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QLocale, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from eyetracker.calibration.auto_geometry import AutoGeometryEvaluation
from eyetracker.calibration.benchmark import (
    BenchmarkMetrics,
    benchmark_targets,
    calculate_benchmark_metrics,
    with_head_motion_metrics,
)
from eyetracker.calibration.benchmark_refinement import (
    BenchmarkRefinement,
    refine_from_benchmark,
    should_accept_refinement_confirmation,
)
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.passive import PassiveCalibrationManager
from eyetracker.calibration.point_geometry_experiment import PointGeometryExperimentReport
from eyetracker.calibration.profile import (
    CalibrationMetrics,
    CalibrationProfileStore,
    calibration_context_fingerprint,
)
from eyetracker.calibration.run_store import CalibrationRunStore
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationObservation,
    observations_for_model,
)
from eyetracker.camera.calibration import CameraCalibrationStore, CameraIntrinsics
from eyetracker.camera.camera_manager import CameraManager
from eyetracker.config import (
    AppConfig,
    personal_gaze_model_path,
)
from eyetracker.dataset.recorder import DatasetRecorder, create_dataset_session
from eyetracker.filtering.factory import create_temporal_filter
from eyetracker.gaze.factory import create_gaze_estimator
from eyetracker.input.mouse_listener import GlobalMouseListener
from eyetracker.overlay.gaze_overlay import GazeOverlay, OverlayDebugInfo, OverlayMode
from eyetracker.recording.benchmark_history import BenchmarkHistoryStore
from eyetracker.recording.csv_recorder import CsvRecorder
from eyetracker.recording.heatmap import export_heatmap
from eyetracker.recording.replay import ReplayTimeline, iter_recording
from eyetracker.screen.geometry import (
    CameraPlacement,
    MonitorGeometry,
    euler_degrees_to_matrix,
    head_rotation_camera_to_monitor,
)
from eyetracker.screen.geometry_store import AutomaticGeometryStore, GeometryContext
from eyetracker.screen.projector import ScreenProjector
from eyetracker.tracking.tracker import Tracker
from eyetracker.ui.benchmark_dialog import BenchmarkDialog, BenchmarkRunResult
from eyetracker.ui.benchmark_history_dialog import BenchmarkHistoryDialog
from eyetracker.ui.benchmark_result_dialog import BenchmarkResultDialog
from eyetracker.ui.calibration_dialog import CalibrationDialog
from eyetracker.ui.corneal_reflection_dialog import (
    CornealReflectionDialog,
    CornealReflectionResultDialog,
)
from eyetracker.ui.dataset_dialog import DatasetCaptureDialog, DatasetPhase
from eyetracker.ui.geometry_scene import GeometrySceneDialog
from eyetracker.ui.i18n import tr
from eyetracker.ui.point_geometry_experiment_dialog import (
    PointGeometryExperimentDialog,
    point_geometry_live_ray,
    point_geometry_report_text,
)
from eyetracker.ui.quality_dashboard import (
    QualityDashboardDialog,
    calibration_quality_grade,
    passive_correction_allowed,
)
from eyetracker.ui.replay_dialog import ReplayDialog
from eyetracker.vision.face_landmarks import MediaPipeFaceLandmarker
from eyetracker.vision.face_model_store import FaceModelStore
from eyetracker.vision.face_personalization import APPLY_MEASURED_FACE_MODEL
from eyetracker.vision.geometry import rotation_matrix_to_euler_degrees
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator
from eyetracker.vision.models import EyeObservation, HeadPose, VisionResult
from eyetracker.vision.pipeline import VisionPipeline

APP_STYLE = """
QWidget {
    background: #0f172a;
    color: #f8fafc;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 14px;
}
QFrame#panel, QFrame#metricCard {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 12px;
}
QLabel#title { font-size: 22px; font-weight: 700; }
QLabel#subtitle, QLabel#muted { color: #a9b7ca; }
QLabel#metricValue {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 18px;
    font-weight: 600;
}
QLabel#preview {
    background: #080d18;
    border: 1px solid #334155;
    border-radius: 10px;
    color: #94a3b8;
}
QComboBox, QDoubleSpinBox, QPushButton {
    min-height: 38px;
    padding: 0 12px;
    border: 1px solid #475569;
    border-radius: 8px;
    background: #1e293b;
}
QComboBox:focus, QPushButton:focus { border: 2px solid #60a5fa; }
QPushButton:hover { background: #29384f; }
QPushButton:pressed { background: #334155; }
QPushButton#primary {
    background: #22c55e;
    color: #052e16;
    border-color: #22c55e;
    font-weight: 700;
}
QPushButton#primary:hover { background: #4ade80; }
QPushButton#stop {
    background: #ef4444;
    color: white;
    border-color: #ef4444;
    font-weight: 700;
}
QPushButton:disabled { color: #64748b; background: #172033; }
"""


def _image_to_pixmap(image_bgr: NDArray[np.uint8]) -> QPixmap:
    contiguous = np.ascontiguousarray(image_bgr)
    height, width, channels = contiguous.shape
    image = QImage(
        contiguous.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_BGR888,
    ).copy()
    return QPixmap.fromImage(image)


def _calibration_model_label(model) -> str:
    if model is None:
        return "-"
    payload = model.to_dict()
    model_type = str(payload.get("type", "calibration"))
    if model_type == "head-pose-compensated":
        base = getattr(model, "base_model", None)
        return f"{_calibration_model_label(base)} + pose"
    if model_type == "eye-openness-compensated":
        return f"{_calibration_model_label(getattr(model, 'base_model', None))} + eyes"
    if model_type == "mouth-expression-compensated":
        return f"{_calibration_model_label(getattr(model, 'base_model', None))} + mouth"
    if model_type == "screen-bias-corrected":
        return f"{_calibration_model_label(getattr(model, 'base_model', None))} + recentered"
    if model_type == "robust-gaze-mapper":
        mode = str(payload.get("cue_mode", "neural"))
        suffix = "+local" if bool(payload.get("local_correction", False)) else ""
        return f"gaze-{mode}{suffix}"
    if model_type == "expression-robust":
        return f"gaze-{payload.get('primary_mode', 'neural')}+iris-guard"
    if model_type == "gaze-blend":
        weight = float(payload.get("appearance_weight", 0.40))
        return f"gaze-affine+appearance-{weight:.0%}"
    if model_type == "local-appearance-interpolator":
        return "gaze-local-appearance"
    if model_type == "physical-ray":
        if not bool(payload.get("local_correction", False)):
            return "ray-affine"
        alpha = float(payload.get("residual_alpha", 0.75))
        if alpha < 0.10:
            return "ray-local-dense"
        return "ray-local-flex" if alpha < 0.5 else "ray-local"
    if model_type == "dense-ray-appearance":
        return f"ray-appearance-{int(payload.get('component_count', 0))}"
    if model_type == "polynomial-ridge":
        return f"ridge-degree-{int(payload.get('degree', 1))}"
    if model_type == "mlp":
        return f"mlp-{int(payload.get('hidden_units', 0))}"
    return model_type


def _dataset_phases(monitor: MonitorGeometry) -> tuple[DatasetPhase, ...]:
    """Three passes, so an offline replay can fit on one and score on others.

    The live pipeline fits a calibration and then benchmarks it on a
    different grid, twice -- once still and once while the head follows the
    target. A dataset with a single pass cannot reproduce that: everything it
    can measure is in-sample. That is precisely how the earlier 143-frame
    recording came to endorse two changes that live sessions then contradicted
    (docs/RESEARCH_LOG.md, Findings 33 and 34).

    So the passes mirror the pipeline's own structure. `calibration` is the
    training set. `still` uses the shifted grid, so scoring it is never a
    memorised-position test. `motion` uses the same shifted grid with the head
    turning toward each target, which is the condition the whole head-motion
    investigation is about and the one no recording has yet captured densely.
    """
    return (
        DatasetPhase(
            name="calibration",
            targets=benchmark_targets(monitor, count=25, seed=20260811),
            title="Пасс 1 — калибровка",
            instruction=(
                "Смотрите в центр точки. "
                "Голову держите неподвижно и ровно, "
                "как при обычной калибровке."
            ),
        ),
        DatasetPhase(
            name="still",
            targets=benchmark_targets(monitor, count=25, variant="confirmation"),
            title="Пасс 2 — проверка, голова неподвижна",
            instruction=("Точки стоят в других местах. Снова только глазами, голова неподвижна."),
        ),
        DatasetPhase(
            name="motion",
            targets=benchmark_targets(monitor, count=25, variant="confirmation"),
            title="Пасс 3 — поворачивайте голову",
            instruction=(
                "Те же точки, но поворачивайте к каждой "
                "голову, а не только глаза. "
                "Доведите поворот до конца и замрите, "
                "пока точка не сменится."
            ),
        ),
    )


def _running_source_version() -> str:
    """Short git commit hash of the running source tree, with a "+" suffix
    if there are uncommitted changes -- displayed in the corner of the main
    window so the user can visually confirm which build is actually running
    instead of guessing from process-start timing, after several sessions
    this week where a stale, already-running process silently kept using
    pre-fix code after a restart the user believed was clean.
    """
    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "dev (version unknown)"
    if not commit:
        return "dev (version unknown)"
    return f"{commit}+" if status.strip() else commit


class MetricCard(QFrame):
    def __init__(self, label: str, value: str = "—") -> None:
        super().__init__()
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(3)
        self.caption = QLabel(label)
        self.caption.setObjectName("muted")
        self.value = QLabel(value)
        self.value.setObjectName("metricValue")
        layout.addWidget(self.caption)
        layout.addWidget(self.value)


def _median_band_line(metrics: BenchmarkMetrics) -> str:
    """Say how far the median could move if the run were simply repeated.

    Twenty-five targets is not many and their difficulty varies. Resampling
    a recorded head-following run's own targets put its median anywhere from
    40 to 117 px against a reported 69 px, and splitting that same run's
    frames into halves gave 50 px against 79 px (docs/RESEARCH_LOG.md).
    Without the band, two runs that differ only by that get read as progress
    or regression.
    """
    if not math.isfinite(metrics.median_error_low_px):
        return ""
    return (
        f"Repeat-run band for the median: {metrics.median_error_low_px:.0f}"
        f"-{metrics.median_error_high_px:.0f} px "
        f"(10-90%, resampling this run's own targets)\n"
    )


def _head_motion_line(metrics: BenchmarkMetrics) -> str:
    """Say how much the head moved, so the error number can be read honestly.

    A run measured with a still head and one measured while the user turns
    to follow the targets are different measurements: on recorded pairs the
    same model scored 41 px on the first and 110 px on the second
    (docs/RESEARCH_LOG.md). Reporting only the error hid which one happened.
    """
    if not math.isfinite(metrics.head_yaw_spread_deg):
        return ""
    moved = metrics.head_yaw_spread_deg >= 4.0 or metrics.head_pitch_spread_deg >= 4.0
    condition = "head followed the targets" if moved else "head held still"
    return (
        f"Head motion during the run: yaw {metrics.head_yaw_spread_deg:.1f} deg, "
        f"pitch {metrics.head_pitch_spread_deg:.1f} deg ({condition})\n"
    )


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self._settings = QSettings("OpenGaze", "OpenGaze Desktop")
        automatic_setting = os.getenv(
            "OPENGAZE_AUTOMATIC_GEOMETRY",
            str(self._settings.value("automatic_geometry", True)),
        )
        self._automatic_geometry_default = str(automatic_setting).lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        saved_intrinsics_setting = os.getenv(
            "OPENGAZE_USE_SAVED_INTRINSICS",
            str(self._settings.value("use_saved_intrinsics", False)),
        )
        self._use_saved_intrinsics_default = str(saved_intrinsics_setting).lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        system_language = "ru" if QLocale.system().language() == QLocale.Language.Russian else "en"
        self.language = os.getenv(
            "OPENGAZE_LANGUAGE",
            str(self._settings.value("language", system_language)),
        )
        if self.language not in {"ru", "en"}:
            self.language = system_language
        self.tracker: Tracker | None = None
        self._camera_intrinsics: CameraIntrinsics | None = None
        self._calibration_dialog: CalibrationDialog | None = None
        self._benchmark_dialog: BenchmarkDialog | None = None
        self._pending_benchmark_refinement: (
            tuple[BenchmarkRefinement, CalibrationModel, BenchmarkMetrics] | None
        ) = None
        self._dataset_dialog: DatasetCaptureDialog | None = None
        self._replay_dialog: ReplayDialog | None = None
        self._geometry_scene_dialog: GeometrySceneDialog | None = None
        self._corneal_reflection_dialog: CornealReflectionDialog | None = None
        self._point_geometry_dialog: PointGeometryExperimentDialog | None = None
        self._point_geometry_monitor: MonitorGeometry | None = None
        self._active_metrics: CalibrationMetrics | None = None
        self._quality_monitor: MonitorGeometry | None = None
        self._quality_model_name = "-"
        self._quality_comparisons: list[dict[str, object]] = []
        self._quality_note = ""
        self._geometry_result_note = ""
        self._profile_context: dict[str, object] = {}
        self._calibration_active = False
        self.profile_store = CalibrationProfileStore()
        self.calibration_run_store = CalibrationRunStore()
        self.geometry_store = AutomaticGeometryStore()
        self._migrate_v9_camera_rotation_contamination()
        self._active_geometry_context: GeometryContext | None = None
        self.camera_calibration_store = CameraCalibrationStore()
        self._face_model_store = FaceModelStore()
        self.benchmark_history = BenchmarkHistoryStore()
        self.recorder: CsvRecorder | None = None
        self._last_recording_path: Path | None = None
        self.mouse_listener = GlobalMouseListener()
        self.passive_calibration: PassiveCalibrationManager | None = None
        self._last_sequence = -1
        self._active_screen_config = self.config.screen
        self.setWindowTitle(f"OpenGaze Desktop — {self._tr('Vision Diagnostics')}")
        self.setMinimumSize(1080, 700)
        self.resize(1320, 820)
        self.setStyleSheet(APP_STYLE)
        self._build_ui()
        self.overlay = GazeOverlay(OverlayMode.OFF)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(15)
        self._poll_timer.timeout.connect(self._poll_tracker)
        self._populate_camera_fallbacks()
        self.camera_combo.currentIndexChanged.connect(self._update_preview_hint)
        self._update_preview_hint()
        self._update_model_status()
        self._retranslate_ui()

    def _tr(self, text: str) -> str:
        return tr(self.language, text)

    def _diagnostic_context(self) -> dict[str, object]:
        """Add runtime-only provenance without invalidating gaze profiles."""
        return {
            **self._profile_context,
            "temporal_filter": asdict(self.config.filtering),
        }

    def _saved_float(self, key: str, default: float) -> float:
        try:
            return float(self._settings.value(key, default))
        except (TypeError, ValueError):
            return float(default)

    def _migrate_v9_camera_rotation_contamination(self) -> None:
        """Restore manual fallback values overwritten by the old auto solver."""
        marker = "geometry_v10_manual_rotation_migrated"
        if bool(self._settings.value(marker, False, type=bool)):
            return
        keys = ("camera_yaw_deg", "camera_pitch_deg", "camera_roll_deg")
        try:
            saved = np.asarray([float(self._settings.value(key)) for key in keys])
        except (TypeError, ValueError):
            saved = np.full(3, np.nan)
        if any(
            np.allclose(saved, rotation, atol=0.051, rtol=0.0)
            for rotation in self.geometry_store.legacy_v9_rotations()
        ):
            for key in keys:
                self._settings.remove(key)
        self._settings.setValue(marker, True)

    def _change_language(self) -> None:
        language = str(self.language_combo.currentData())
        if language == self.language:
            return
        self.language = language
        self._settings.setValue("language", language)
        self._retranslate_ui()

    @staticmethod
    def _set_combo_text(combo: QComboBox, data: object, text: str) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setItemText(index, text)

    def _retranslate_ui(self) -> None:
        self.setWindowTitle(f"OpenGaze Desktop — {self._tr('Vision Diagnostics')}")
        self.developer_menu.setTitle(self._tr("Developer"))
        self.corneal_reflection_action.setText(
            "Проверить отражение экрана в роговице…"
            if self.language == "ru"
            else "Test corneal screen reflections…"
        )
        self.corneal_reflection_action.setToolTip(
            "Изолированный тест наблюдаемости; не меняет калибровку и не сохраняет изображения."
            if self.language == "ru"
            else "Isolated observability test; does not modify calibration or save images."
        )
        self.point_geometry_action.setText(
            "Экспериментальная point-only 3D-калибровка…"
            if self.language == "ru"
            else "Experimental point-only 3D calibration…"
        )
        self.point_geometry_action.setToolTip(
            "Два независимых прохода по известным точкам экрана и объективу; "
            "строит и проверяет 3D-геометрию, не меняя рабочий профиль."
            if self.language == "ru"
            else "Two independent passes over known screen points and the lens; "
            "fits and validates 3D geometry without changing the working profile."
        )
        self.results_menu.setTitle(self._tr("Results"))
        self.dataset_action.setText(self._tr("Collect gaze image dataset…"))
        self.replay_action.setText(self._tr("Replay gaze CSV…"))
        self.quality_action.setText(self._tr("Calibration quality…"))
        self.benchmark_history_action.setText(self._tr("Benchmark history…"))
        self.subtitle_label.setText(
            self._tr("Local 3D gaze tracking · calibration, validation and recording")
        )
        self.language_label.setText(self._tr("Language"))
        self.status_label.setText(
            self._tr("●  TRACKING" if self.tracker is not None else "●  READY")
        )
        self.camera_source_label.setText(self._tr("Camera"))
        self.resolution_label.setText(self._tr("Resolution"))
        self.fps_label.setText(self._tr("Frame rate"))
        self.rescan_button.setText(self._tr("Rescan cameras"))
        self.rescan_button.setToolTip(
            self._tr(
                "Explicitly opens each camera briefly to check its video signal and Windows backend."
            )
        )
        self.start_button.setText(
            self._tr("Stop diagnostics" if self.tracker is not None else "Start diagnostics")
        )
        self.calibrate_button.setText(self._tr("Calibrate gaze"))
        self.monitor_width_label.setText(self._tr("Screen width"))
        self.monitor_height_label.setText(self._tr("Screen height"))
        self.camera_placement_label.setText(self._tr("Camera position"))
        self.camera_gap_label.setText(self._tr("Lens-to-screen gap"))
        self.overlay_label.setText(self._tr("Gaze overlay"))
        self.camera_offset_x_label.setText(self._tr("Camera offset X"))
        self.camera_offset_y_label.setText(self._tr("Camera offset Y"))
        self.camera_offset_z_label.setText(self._tr("Lens depth Z"))
        self.monitor_rotation_label.setText(self._tr("Monitor yaw / pitch / roll"))
        self.camera_rotation_label.setText(self._tr("Camera yaw / pitch / roll"))
        self.geometry_scene_button.setText(self._tr("Open 3D scene"))
        self.automatic_geometry.setText(self._tr("Automatic validated 3D geometry"))
        self.automatic_geometry.setAccessibleName(self._tr("Automatic validated 3D geometry"))
        self.automatic_geometry.setToolTip(
            self._tr(
                "Checked: estimate camera XYZ and orientation automatically. "
                "Unchecked: use the measured manual mount values below."
            )
        )
        self.use_saved_intrinsics.setText(self._tr("Use saved lens calibration"))
        self.use_saved_intrinsics.setAccessibleName(self._tr("Use saved lens calibration"))
        self.use_saved_intrinsics.setToolTip(
            self._tr(
                "Turn this off after changing Camo lens, crop or zoom. OpenGaze will use "
                "approximate intrinsics instead of a stale lens matrix."
            )
        )
        self.advanced_geometry_button.setText(self._tr("Advanced XYZ and rotations"))
        self._set_combo_text(
            self.camera_placement,
            CameraPlacement.TOP_CENTER.value,
            self._tr("Top center"),
        )
        self._set_combo_text(
            self.camera_placement,
            CameraPlacement.BOTTOM_CENTER.value,
            self._tr("Bottom center"),
        )
        self._set_combo_text(
            self.camera_placement,
            CameraPlacement.CUSTOM.value,
            self._tr("Custom / lens overlaps screen"),
        )
        for source, mode in (
            ("Off", OverlayMode.OFF),
            ("Dot", OverlayMode.DOT),
            ("Trail", OverlayMode.TRAIL),
            ("Debug", OverlayMode.DEBUG),
        ):
            self._set_combo_text(self.overlay_mode, mode.value, self._tr(source))
        self.record_button.setText(
            self._tr("Stop recording" if self.recorder is not None else "Record CSV")
        )
        self.heatmap_button.setText(self._tr("Export heatmap"))
        self.passive_button.setText(
            self._tr(
                "Passive correction: on"
                if self.passive_calibration is not None
                else "Passive correction: off"
            )
        )
        self._refresh_passive_availability()
        self._update_geometry_hint()
        self.diagnostics_title.setText(self._tr("Live diagnostics"))
        self.fps_card.caption.setText(self._tr("Vision rate"))
        self.latency_card.caption.setText(self._tr("Total latency"))
        self.confidence_card.caption.setText(self._tr("Confidence"))
        self.face_card.caption.setText(self._tr("Face"))
        self.screen_card.caption.setText(self._tr("Final gaze point"))
        self.benchmark_button.setText(self._tr("Run 25-point benchmark"))
        self.eyes_title.setText(self._tr("Diagnostic eye crops"))
        self.privacy_label.setText(self._tr("Privacy: frames remain in RAM and are not recorded."))
        self.camera_combo.setAccessibleName(self._tr("Web camera"))
        self.resolution_combo.setAccessibleName(self._tr("Capture resolution"))
        self.fps_combo.setAccessibleName(self._tr("Requested frames per second"))
        self.camera_placement.setAccessibleName(self._tr("Camera position relative to monitor"))
        self.camera_gap.setToolTip(self._tr("Distance from the screen edge to the camera lens"))
        self.camera_offset_x.setToolTip(
            self._tr("Positive X is to the right; negative X is to the left.")
        )
        self.camera_offset_y.setToolTip(self._tr("Positive Y is down; negative Y is up."))
        self.camera_offset_z.setToolTip(
            self._tr("Positive Z is toward the user; negative Z is behind the screen.")
        )
        self.monitor_yaw.setAccessibleName(self._tr("Monitor yaw"))
        self.monitor_pitch.setAccessibleName(self._tr("Monitor pitch"))
        self.monitor_roll.setAccessibleName(self._tr("Monitor roll"))
        self.camera_yaw.setAccessibleName(self._tr("Camera yaw"))
        self.camera_pitch.setAccessibleName(self._tr("Camera pitch"))
        self.camera_roll.setAccessibleName(self._tr("Camera roll"))
        if self.tracker is None:
            self.calibration_status.setText(self._tr("Calibration: not loaded"))
            self.face_card.value.setText(self._tr("LOST"))
            if self.language == "ru":
                self.pose_label.setText(
                    "Голова ↔   —\nГолова ↕   —\nНаклон     —\n"
                    "Взгляд ↔   —\nВзгляд ↕   —\nДистанция  —"
                )
            else:
                self.pose_label.setText(
                    "Head yaw   —\nHead pitch —\nHead roll  —\n"
                    "Gaze yaw   —\nGaze pitch —\nDistance   —"
                )
            self.detail_label.setText(
                f"{self._tr('Capture')} — Hz · {self._tr('Processing')} — ms\n"
                f"{self._tr('Blink')}: —"
            )
            self._update_preview_hint()
        self._update_model_status()

    def _build_ui(self) -> None:
        self.developer_menu = self.menuBar().addMenu(self._tr("Developer"))
        self.dataset_action = QAction(self._tr("Collect gaze image dataset…"), self)
        self.dataset_action.setToolTip(
            "Explicitly saves camera frames, face/eye crops, landmarks and known gaze targets."
        )
        self.dataset_action.setEnabled(False)
        self.dataset_action.triggered.connect(self._start_dataset_capture)
        self.developer_menu.addAction(self.dataset_action)
        self.corneal_reflection_action = QAction(
            "Проверить отражение экрана в роговице…"
            if self.language == "ru"
            else "Test corneal screen reflections…",
            self,
        )
        self.corneal_reflection_action.setToolTip(
            "Изолированный тест наблюдаемости; не меняет калибровку и не сохраняет изображения."
            if self.language == "ru"
            else "Isolated observability test; does not modify calibration or save images."
        )
        self.corneal_reflection_action.setEnabled(False)
        self.corneal_reflection_action.triggered.connect(self._start_corneal_reflection_test)
        self.developer_menu.addAction(self.corneal_reflection_action)
        self.point_geometry_action = QAction(
            "Экспериментальная point-only 3D-калибровка…"
            if self.language == "ru"
            else "Experimental point-only 3D calibration…",
            self,
        )
        self.point_geometry_action.setToolTip(
            "Два независимых прохода по известным точкам экрана и объективу; "
            "строит и проверяет 3D-геометрию, не меняя рабочий профиль."
            if self.language == "ru"
            else "Two independent passes over known screen points and the lens; "
            "fits and validates 3D geometry without changing the working profile."
        )
        self.point_geometry_action.setEnabled(False)
        self.point_geometry_action.triggered.connect(self._start_point_geometry_experiment)
        self.developer_menu.addAction(self.point_geometry_action)
        self.replay_action = QAction(self._tr("Replay gaze CSV…"), self)
        self.replay_action.setToolTip("Full-screen replay; does not open the camera.")
        self.replay_action.triggered.connect(self._start_replay)
        self.developer_menu.addAction(self.replay_action)
        self.results_menu = self.menuBar().addMenu(self._tr("Results"))
        self.quality_action = QAction(self._tr("Calibration quality…"), self)
        self.quality_action.setEnabled(False)
        self.quality_action.triggered.connect(self._show_quality_dashboard)
        self.results_menu.addAction(self.quality_action)
        self.benchmark_history_action = QAction(self._tr("Benchmark history…"), self)
        self.benchmark_history_action.setEnabled(self.benchmark_history.path.is_file())
        self.benchmark_history_action.triggered.connect(self._show_benchmark_history)
        self.results_menu.addAction(self.benchmark_history_action)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(24, 20, 24, 20)
        root_layout.setSpacing(16)

        heading_row = QHBoxLayout()
        heading = QVBoxLayout()
        self.title_label = QLabel("OpenGaze Desktop")
        self.title_label.setObjectName("title")
        self.subtitle_label = QLabel(
            self._tr("Local 3D gaze tracking · calibration, validation and recording")
        )
        self.subtitle_label.setObjectName("subtitle")
        heading.addWidget(self.title_label)
        heading.addWidget(self.subtitle_label)
        heading_row.addLayout(heading)
        heading_row.addStretch()
        self.language_label = QLabel(self._tr("Language"))
        heading_row.addWidget(self.language_label)
        self.language_combo = QComboBox()
        self.language_combo.setMinimumWidth(116)
        self.language_combo.addItem("Русский", "ru")
        self.language_combo.addItem("English", "en")
        self.language_combo.setCurrentIndex(self.language_combo.findData(self.language))
        self.language_combo.currentIndexChanged.connect(self._change_language)
        heading_row.addWidget(self.language_combo)
        self.status_label = QLabel(self._tr("●  READY"))
        self.status_label.setStyleSheet("color: #93c5fd; font-weight: 700;")
        heading_row.addWidget(self.status_label)
        self.version_label = QLabel(_running_source_version())
        self.version_label.setObjectName("muted")
        self.version_label.setStyleSheet("color: #64748b; font-family: monospace;")
        self.version_label.setToolTip(self._tr("Git commit of the currently running source tree"))
        heading_row.addWidget(self.version_label)
        root_layout.addLayout(heading_row)

        controls = QFrame()
        controls.setObjectName("panel")
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(12, 10, 12, 10)
        controls_layout.setSpacing(8)
        self.camera_combo = QComboBox()
        self.camera_combo.setAccessibleName(self._tr("Web camera"))
        self.camera_combo.setMinimumWidth(190)
        self.resolution_combo = QComboBox()
        self.resolution_combo.setAccessibleName(self._tr("Capture resolution"))
        self.resolution_combo.addItem("1280 × 720", (1280, 720))
        self.resolution_combo.addItem("1920 × 1080", (1920, 1080))
        self.resolution_combo.addItem("640 × 480", (640, 480))
        self.fps_combo = QComboBox()
        self.fps_combo.setAccessibleName(self._tr("Requested frames per second"))
        self.fps_combo.addItem("60 FPS", 60)
        self.fps_combo.addItem("30 FPS", 30)
        self.rescan_button = QPushButton(self._tr("Rescan cameras"))
        self.rescan_button.setToolTip(
            self._tr(
                "Explicitly opens each camera briefly to check its video signal and Windows backend."
            )
        )
        self.rescan_button.clicked.connect(self._rescan_cameras)
        self.start_button = QPushButton(self._tr("Start diagnostics"))
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._toggle_tracking)
        self.calibrate_button = QPushButton(self._tr("Calibrate gaze"))
        self.calibrate_button.setEnabled(False)
        self.calibrate_button.clicked.connect(self._start_calibration)
        self.camera_source_label = QLabel(self._tr("Camera"))
        self.resolution_label = QLabel(self._tr("Resolution"))
        self.fps_label = QLabel(self._tr("Frame rate"))
        controls_layout.addWidget(self.camera_source_label)
        controls_layout.addWidget(self.camera_combo, 1)
        controls_layout.addWidget(self.resolution_label)
        controls_layout.addWidget(self.resolution_combo)
        controls_layout.addWidget(self.fps_label)
        controls_layout.addWidget(self.fps_combo)
        controls_layout.addWidget(self.rescan_button)
        controls_layout.addWidget(self.calibrate_button)
        controls_layout.addWidget(self.start_button)
        root_layout.addWidget(controls)

        geometry_panel = QFrame()
        geometry_panel.setObjectName("panel")
        geometry = QGridLayout(geometry_panel)
        geometry.setContentsMargins(12, 10, 12, 10)
        geometry.setHorizontalSpacing(8)
        geometry.setVerticalSpacing(6)
        self.monitor_width_label = QLabel(self._tr("Screen width"))
        geometry.addWidget(self.monitor_width_label, 0, 0)
        self.monitor_width = self._measurement_spinbox(
            self._saved_float("monitor_width_cm", self.config.screen.physical_width_mm / 10.0),
            20.0,
            200.0,
            " cm",
        )
        self.monitor_width.setAccessibleName(self._tr("Physical screen width"))
        geometry.addWidget(self.monitor_width, 0, 1)
        self.monitor_height_label = QLabel(self._tr("Screen height"))
        geometry.addWidget(self.monitor_height_label, 0, 2)
        self.monitor_height = self._measurement_spinbox(
            self._saved_float("monitor_height_cm", self.config.screen.physical_height_mm / 10.0),
            10.0,
            120.0,
            " cm",
        )
        self.monitor_height.setAccessibleName(self._tr("Physical screen height"))
        geometry.addWidget(self.monitor_height, 0, 3)
        self.automatic_geometry = QCheckBox(self._tr("Automatic validated 3D geometry"))
        self.automatic_geometry.setChecked(self._automatic_geometry_default)
        self.automatic_geometry.setAccessibleName(self._tr("Automatic validated 3D geometry"))
        self.automatic_geometry.setToolTip(
            self._tr(
                "Checked: estimate camera XYZ and orientation automatically. "
                "Unchecked: use the measured manual mount values below."
            )
        )
        geometry.addWidget(self.automatic_geometry, 0, 4, 1, 2)
        self.overlay_label = QLabel(self._tr("Gaze overlay"))
        geometry.addWidget(self.overlay_label, 0, 6)
        self.overlay_mode = QComboBox()
        self.overlay_mode.setAccessibleName(self._tr("Gaze overlay mode"))
        for label, mode in (
            (self._tr("Off"), OverlayMode.OFF),
            (self._tr("Dot"), OverlayMode.DOT),
            (self._tr("Trail"), OverlayMode.TRAIL),
            (self._tr("Debug"), OverlayMode.DEBUG),
        ):
            self.overlay_mode.addItem(label, mode.value)
        overlay_index = self.overlay_mode.findData(self.config.screen.overlay_mode)
        self.overlay_mode.setCurrentIndex(max(0, overlay_index))
        geometry.addWidget(self.overlay_mode, 0, 7)

        self.advanced_geometry_button = QPushButton(self._tr("Advanced XYZ and rotations"))
        self.advanced_geometry_button.setCheckable(True)
        geometry.addWidget(self.advanced_geometry_button, 2, 0, 1, 3)
        self.geometry_scene_button = QPushButton(self._tr("Open 3D scene"))
        self.geometry_scene_button.setAccessibleName(self._tr("Open live 3D gaze geometry"))
        self.geometry_scene_button.clicked.connect(self._show_geometry_scene)
        geometry.addWidget(self.geometry_scene_button, 2, 3, 1, 2)
        self.geometry_status = QLabel()
        self.geometry_status.setObjectName("muted")
        self.geometry_status.setWordWrap(True)
        geometry_status_layout = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        self.geometry_status.setAlignment(geometry_status_layout)
        geometry.addWidget(self.geometry_status, 2, 5, 1, 3)

        self.advanced_geometry_panel = QFrame()
        advanced = QGridLayout(self.advanced_geometry_panel)
        advanced.setContentsMargins(0, 4, 0, 4)
        advanced.setHorizontalSpacing(8)
        advanced.setVerticalSpacing(6)
        self.camera_placement_label = QLabel(self._tr("Camera position"))
        geometry.addWidget(self.camera_placement_label, 1, 0)
        self.camera_placement = QComboBox()
        self.camera_placement.setAccessibleName(self._tr("Camera position relative to monitor"))
        self.camera_placement.addItem(self._tr("Top center"), CameraPlacement.TOP_CENTER.value)
        self.camera_placement.addItem(
            self._tr("Bottom center"), CameraPlacement.BOTTOM_CENTER.value
        )
        self.camera_placement.addItem(
            self._tr("Custom / lens overlaps screen"), CameraPlacement.CUSTOM.value
        )
        saved_placement = str(
            self._settings.value("camera_placement", self.config.screen.camera_placement)
        )
        placement_index = self.camera_placement.findData(saved_placement)
        self.camera_placement.setCurrentIndex(max(0, placement_index))
        geometry.addWidget(self.camera_placement, 1, 1)
        self.camera_gap_label = QLabel(self._tr("Lens-to-screen gap"))
        geometry.addWidget(self.camera_gap_label, 1, 2)
        self.camera_gap = self._measurement_spinbox(
            self._saved_float("camera_gap_mm", self.config.screen.camera_gap_mm),
            0.0,
            500.0,
            " mm",
        )
        self.camera_gap.setAccessibleName(
            self._tr("Distance from the screen edge to the camera lens")
        )
        self.camera_gap.setToolTip(self._tr("Distance from the screen edge to the camera lens"))
        geometry.addWidget(self.camera_gap, 1, 3)

        self.camera_offset_x_label = QLabel(self._tr("Camera offset X"))
        advanced.addWidget(self.camera_offset_x_label, 0, 0)
        self.camera_offset_x = self._measurement_spinbox(
            self._saved_float("camera_offset_x_mm", self.config.screen.camera_offset_x_mm),
            -2000.0,
            2000.0,
            " mm",
        )
        self.camera_offset_x.setToolTip(
            self._tr("Positive X is to the right; negative X is to the left.")
        )
        advanced.addWidget(self.camera_offset_x, 0, 1)
        self.camera_offset_y_label = QLabel(self._tr("Camera offset Y"))
        advanced.addWidget(self.camera_offset_y_label, 0, 2)
        self.camera_offset_y = self._measurement_spinbox(
            self._saved_float("camera_offset_y_mm", self.config.screen.camera_offset_y_mm),
            -2000.0,
            2000.0,
            " mm",
        )
        self.camera_offset_y.setToolTip(self._tr("Positive Y is down; negative Y is up."))
        advanced.addWidget(self.camera_offset_y, 0, 3)
        self.camera_offset_z_label = QLabel(self._tr("Lens depth Z"))
        geometry.addWidget(self.camera_offset_z_label, 1, 4)
        self.camera_offset_z = self._measurement_spinbox(
            self._saved_float("camera_offset_z_mm", self.config.screen.camera_offset_z_mm),
            -500.0,
            500.0,
            " mm",
        )
        self.camera_offset_z.setToolTip(
            self._tr("Positive Z is toward the user; negative Z is behind the screen.")
        )
        geometry.addWidget(self.camera_offset_z, 1, 5)
        self.use_saved_intrinsics = QCheckBox(self._tr("Use saved lens calibration"))
        self.use_saved_intrinsics.setChecked(self._use_saved_intrinsics_default)
        self.use_saved_intrinsics.setAccessibleName(self._tr("Use saved lens calibration"))
        self.use_saved_intrinsics.setToolTip(
            self._tr(
                "Turn this off after changing Camo lens, crop or zoom. OpenGaze will use "
                "approximate intrinsics instead of a stale lens matrix."
            )
        )
        geometry.addWidget(self.use_saved_intrinsics, 1, 6, 1, 2)

        self.monitor_rotation_label = QLabel(self._tr("Monitor yaw / pitch / roll"))
        advanced.addWidget(self.monitor_rotation_label, 1, 0)
        self.monitor_yaw = self._angle_spinbox(
            self._saved_float("monitor_yaw_deg", self.config.screen.monitor_yaw_deg)
        )
        self.monitor_pitch = self._angle_spinbox(
            self._saved_float("monitor_pitch_deg", self.config.screen.monitor_pitch_deg)
        )
        self.monitor_roll = self._angle_spinbox(
            self._saved_float("monitor_roll_deg", self.config.screen.monitor_roll_deg)
        )
        advanced.addWidget(self.monitor_yaw, 1, 1)
        advanced.addWidget(self.monitor_pitch, 1, 2)
        advanced.addWidget(self.monitor_roll, 1, 3)
        self.camera_rotation_label = QLabel(self._tr("Camera yaw / pitch / roll"))
        advanced.addWidget(self.camera_rotation_label, 2, 0)
        self.camera_yaw = self._angle_spinbox(
            self._saved_float("camera_yaw_deg", self.config.screen.camera_yaw_deg)
        )
        self.camera_pitch = self._angle_spinbox(
            self._saved_float("camera_pitch_deg", self.config.screen.camera_pitch_deg)
        )
        self.camera_roll = self._angle_spinbox(
            self._saved_float("camera_roll_deg", self.config.screen.camera_roll_deg)
        )
        advanced.addWidget(self.camera_yaw, 2, 1)
        advanced.addWidget(self.camera_pitch, 2, 2)
        advanced.addWidget(self.camera_roll, 2, 3)
        self.advanced_geometry_panel.setVisible(False)
        geometry.addWidget(self.advanced_geometry_panel, 3, 0, 1, 8)
        self.record_button = QPushButton(self._tr("Record CSV"))
        self.record_button.setEnabled(False)
        self.record_button.clicked.connect(self._toggle_recording)
        geometry.addWidget(self.record_button, 4, 0, 1, 2)
        self.heatmap_button = QPushButton(self._tr("Export heatmap"))
        self.heatmap_button.setEnabled(False)
        self.heatmap_button.clicked.connect(self._export_heatmap)
        geometry.addWidget(self.heatmap_button, 4, 2, 1, 2)
        self.passive_button = QPushButton(self._tr("Passive correction: off"))
        self.passive_button.setEnabled(False)
        self.passive_button.clicked.connect(self._toggle_passive_calibration)
        geometry.addWidget(self.passive_button, 4, 4, 1, 4)
        self.geometry_hint = QLabel(
            self._tr(
                "Enter visible screen size. Offsets from center: X +right, Y +down, Z +toward you."
            )
        )
        self.geometry_hint.setObjectName("muted")
        self.geometry_hint.setWordWrap(True)
        geometry.addWidget(self.geometry_hint, 5, 0, 1, 8)
        root_layout.addWidget(geometry_panel)

        self._geometry_controls = [
            self.monitor_width,
            self.monitor_height,
            self.automatic_geometry,
            self.use_saved_intrinsics,
            self.advanced_geometry_button,
            self.camera_placement,
            self.camera_gap,
            self.camera_offset_x,
            self.camera_offset_y,
            self.camera_offset_z,
            self.monitor_yaw,
            self.monitor_pitch,
            self.monitor_roll,
            self.camera_yaw,
            self.camera_pitch,
            self.camera_roll,
            self.overlay_mode,
        ]
        self.camera_placement.currentIndexChanged.connect(self._refresh_camera_controls)
        self.monitor_height.valueChanged.connect(self._refresh_camera_controls)
        self.camera_gap.valueChanged.connect(self._refresh_camera_controls)
        self.automatic_geometry.toggled.connect(self._automatic_geometry_changed)
        self.use_saved_intrinsics.toggled.connect(self._saved_intrinsics_changed)
        self.advanced_geometry_button.toggled.connect(self.advanced_geometry_panel.setVisible)
        self._refresh_camera_controls()
        for control in (
            self.monitor_width,
            self.monitor_height,
            self.camera_gap,
            self.camera_offset_x,
            self.camera_offset_y,
            self.camera_offset_z,
            self.monitor_yaw,
            self.monitor_pitch,
            self.monitor_roll,
            self.camera_yaw,
            self.camera_pitch,
            self.camera_roll,
        ):
            control.valueChanged.connect(self._save_physical_geometry)
        self.camera_placement.currentIndexChanged.connect(self._save_physical_geometry)

        body = QHBoxLayout()
        body.setSpacing(16)
        preview_panel = QFrame()
        preview_panel.setObjectName("panel")
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(12, 12, 12, 12)
        self.preview = QLabel()
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(660, 430)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.preview)
        self.model_status = QLabel()
        self.model_status.setObjectName("muted")
        self.model_status.setWordWrap(True)
        preview_layout.addWidget(self.model_status)
        body.addWidget(preview_panel, 3)

        diagnostics = QFrame()
        diagnostics.setObjectName("panel")
        diagnostics.setMaximumWidth(410)
        diagnostics_layout = QVBoxLayout(diagnostics)
        diagnostics_layout.setContentsMargins(2, 2, 2, 2)
        diagnostics_scroll = QScrollArea()
        diagnostics_scroll.setObjectName("diagnosticsScroll")
        diagnostics_scroll.setWidgetResizable(True)
        diagnostics_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        diagnostics_scroll.setFrameShape(QFrame.Shape.NoFrame)
        diagnostics_scroll.setStyleSheet(
            "QScrollArea { border: none; background: transparent; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        diagnostics_content = QWidget()
        side = QVBoxLayout(diagnostics_content)
        side.setContentsMargins(12, 12, 12, 12)
        side.setSpacing(12)
        self.diagnostics_title = QLabel(self._tr("Live diagnostics"))
        self.diagnostics_title.setStyleSheet("font-size: 17px; font-weight: 700;")
        side.addWidget(self.diagnostics_title)
        metrics = QGridLayout()
        metrics.setSpacing(8)
        self.fps_card = MetricCard(self._tr("Vision rate"), "0.0 Hz")
        self.latency_card = MetricCard(self._tr("Total latency"), "0.0 ms")
        self.confidence_card = MetricCard(self._tr("Confidence"), "0.00")
        self.face_card = MetricCard(self._tr("Face"), self._tr("LOST"))
        self.screen_card = MetricCard(self._tr("Final gaze point"), "—")
        metrics.addWidget(self.fps_card, 0, 0)
        metrics.addWidget(self.latency_card, 0, 1)
        metrics.addWidget(self.confidence_card, 1, 0)
        metrics.addWidget(self.face_card, 1, 1)
        metrics.addWidget(self.screen_card, 2, 0, 1, 2)
        side.addLayout(metrics)
        self.calibration_status = QLabel(self._tr("Calibration: not loaded"))
        self.calibration_status.setObjectName("muted")
        self.calibration_status.setWordWrap(True)
        side.addWidget(self.calibration_status)
        self.benchmark_button = QPushButton(self._tr("Run 25-point benchmark"))
        self.benchmark_button.setEnabled(False)
        self.benchmark_button.clicked.connect(self._start_benchmark)
        side.addWidget(self.benchmark_button)
        self.pose_label = QLabel("Yaw       —\nPitch     —\nRoll      —\nDistance  —")
        self.pose_label.setStyleSheet(
            'font-family: "Cascadia Mono", "Consolas", monospace; '
            "background: #0b1220; border-radius: 8px; padding: 12px;"
        )
        self.pose_label.setMinimumHeight(126)
        side.addWidget(self.pose_label)
        self.eyes_title = QLabel(self._tr("Diagnostic eye crops"))
        self.eyes_title.setStyleSheet("font-weight: 600;")
        side.addWidget(self.eyes_title)
        eye_row = QHBoxLayout()
        self.left_eye = self._eye_label(self._tr("Left eye"))
        self.right_eye = self._eye_label(self._tr("Right eye"))
        eye_row.addWidget(self.left_eye)
        eye_row.addWidget(self.right_eye)
        side.addLayout(eye_row)
        self.detail_label = QLabel("Capture — ms · Processing — ms\nBlink: —")
        self.detail_label.setObjectName("muted")
        side.addWidget(self.detail_label)
        side.addStretch()
        self.privacy_label = QLabel(self._tr("Privacy: frames remain in RAM and are not recorded."))
        self.privacy_label.setObjectName("muted")
        self.privacy_label.setWordWrap(True)
        side.addWidget(self.privacy_label)
        diagnostics_scroll.setWidget(diagnostics_content)
        diagnostics_layout.addWidget(diagnostics_scroll)
        body.addWidget(diagnostics, 1)
        root_layout.addLayout(body, 1)
        self.setCentralWidget(root)

    @staticmethod
    def _eye_label(placeholder: str) -> QLabel:
        label = QLabel(placeholder)
        label.setObjectName("preview")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(150, 96)
        label.setAccessibleName(placeholder)
        return label

    @staticmethod
    def _measurement_spinbox(
        value: float, minimum: float, maximum: float, suffix: str
    ) -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setRange(minimum, maximum)
        field.setDecimals(1)
        field.setSingleStep(1.0)
        field.setSuffix(suffix)
        field.setValue(value)
        return field

    @staticmethod
    def _angle_spinbox(value: float) -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setRange(-45.0, 45.0)
        field.setDecimals(1)
        field.setSingleStep(0.5)
        field.setSuffix("°")
        field.setValue(value)
        return field

    def _refresh_camera_controls(self) -> None:
        placement = CameraPlacement(self.camera_placement.currentData())
        custom = placement is CameraPlacement.CUSTOM
        manual = not self.automatic_geometry.isChecked()
        self.camera_placement.setEnabled(manual)
        self.camera_gap.setEnabled(manual and not custom)
        self.camera_offset_x.setEnabled(manual and custom)
        self.camera_offset_y.setEnabled(manual and custom)
        self.camera_offset_z.setEnabled(manual)
        self.camera_yaw.setEnabled(manual)
        self.camera_pitch.setEnabled(manual)
        self.camera_roll.setEnabled(manual)
        if not custom:
            y = self.monitor_height.value() * 10.0 / 2.0 + self.camera_gap.value()
            if placement is CameraPlacement.TOP_CENTER:
                y = -y
            self.camera_offset_x.setValue(0.0)
            self.camera_offset_y.setValue(y)
        self._update_geometry_hint()

    def _save_physical_geometry(self, *args: object) -> None:
        del args
        self._settings.setValue("monitor_width_cm", self.monitor_width.value())
        self._settings.setValue("monitor_height_cm", self.monitor_height.value())
        self._settings.setValue("camera_placement", str(self.camera_placement.currentData()))
        self._settings.setValue("camera_gap_mm", self.camera_gap.value())
        self._settings.setValue("camera_offset_x_mm", self.camera_offset_x.value())
        self._settings.setValue("camera_offset_y_mm", self.camera_offset_y.value())
        self._settings.setValue("camera_offset_z_mm", self.camera_offset_z.value())
        self._settings.setValue("monitor_yaw_deg", self.monitor_yaw.value())
        self._settings.setValue("monitor_pitch_deg", self.monitor_pitch.value())
        self._settings.setValue("monitor_roll_deg", self.monitor_roll.value())
        self._settings.setValue("camera_yaw_deg", self.camera_yaw.value())
        self._settings.setValue("camera_pitch_deg", self.camera_pitch.value())
        self._settings.setValue("camera_roll_deg", self.camera_roll.value())

    def _automatic_geometry_changed(self, enabled: bool) -> None:
        self._settings.setValue("automatic_geometry", enabled)
        self._geometry_result_note = ""
        self._refresh_camera_controls()

    def _saved_intrinsics_changed(self, enabled: bool) -> None:
        self._settings.setValue("use_saved_intrinsics", enabled)
        self._geometry_result_note = ""
        self._update_geometry_hint()

    def _selected_camera_intrinsics(
        self, camera_index: int, width: int, height: int
    ) -> CameraIntrinsics | None:
        """Load a lens matrix only when the user says the optical setup still matches."""
        if not self.use_saved_intrinsics.isChecked():
            return None
        return self.camera_calibration_store.load(camera_index, width, height)

    def _refresh_calibration_intrinsics_if_available(self) -> None:
        """Publish a saved optical model selected after tracker startup.

        The lens checkbox can change while diagnostics are already running.
        Previously ``_camera_intrinsics`` remained the startup value, so the
        calibration dialog could report missing intrinsics even while an exact
        camera/resolution entry existed in the store.
        """
        if self.tracker is None or self._camera_intrinsics is not None:
            return
        camera_index = int(self.camera_combo.currentData())
        width, height = self.resolution_combo.currentData()
        intrinsics = self._selected_camera_intrinsics(camera_index, int(width), int(height))
        if intrinsics is None:
            return
        self.tracker.pipeline.set_camera_intrinsics(intrinsics)
        self._camera_intrinsics = intrinsics
        self._profile_context = calibration_context_fingerprint(
            camera_index,
            int(width),
            int(height),
            Path(self.config.gaze.model_path),
            intrinsics,
        )
        if self._active_geometry_context is not None:
            self._active_geometry_context = replace(
                self._active_geometry_context,
                camera_intrinsics_fingerprint=intrinsics.fingerprint,
            )

    def _update_geometry_hint(self) -> None:
        if not hasattr(self, "geometry_hint"):
            return
        if self.automatic_geometry.isChecked():
            self.geometry_hint.setText(
                self._tr(
                    "Automatic mode estimates camera XYZ and orientation from calibrated lens "
                    "geometry, the lens fixation, the screen-center fixation and guided head "
                    "motion. Manual camera fields are inactive and do not participate. The "
                    "estimate is accepted only after observability and independent RAW checks."
                )
            )
            self.geometry_status.setText(
                self._geometry_result_note
                or self._tr("Automatic XYZ/orientation: pending validated calibration")
            )
        else:
            self.geometry_hint.setText(
                self._tr(
                    "Manual mode uses the measured mount below. Offsets from center: "
                    "X +right, Y +down, Z +toward you. No automatic XYZ replaces them."
                )
            )
            self.geometry_status.setText(self._tr("Manual camera geometry"))

    def _screen_config_from_controls(
        self,
        camera_index: int | None = None,
        capture_width: int | None = None,
        capture_height: int | None = None,
        allow_saved_geometry: bool = True,
        camera_intrinsics: CameraIntrinsics | None = None,
    ):
        screen = QApplication.primaryScreen()
        if screen is None:
            raise RuntimeError("Windows did not report an active display")
        geometry = screen.geometry()
        screen_config = replace(
            self.config.screen,
            pixel_width=geometry.width(),
            pixel_height=geometry.height(),
            physical_width_mm=self.monitor_width.value() * 10.0,
            physical_height_mm=self.monitor_height.value() * 10.0,
            camera_placement=str(self.camera_placement.currentData()),
            camera_gap_mm=self.camera_gap.value(),
            camera_offset_x_mm=self.camera_offset_x.value(),
            camera_offset_y_mm=self.camera_offset_y.value(),
            camera_offset_z_mm=self.camera_offset_z.value(),
            monitor_yaw_deg=self.monitor_yaw.value(),
            monitor_pitch_deg=self.monitor_pitch.value(),
            monitor_roll_deg=self.monitor_roll.value(),
            camera_yaw_deg=self.camera_yaw.value(),
            camera_pitch_deg=self.camera_pitch.value(),
            camera_roll_deg=self.camera_roll.value(),
            overlay_mode=str(self.overlay_mode.currentData()),
        )
        physical_anchor = MonitorGeometry.from_config(screen_config).camera_offset_mm
        selected_camera = (
            int(self.camera_combo.currentData()) if camera_index is None else camera_index
        )
        selected_resolution = self.resolution_combo.currentData()
        selected_width = int(selected_resolution[0]) if capture_width is None else capture_width
        selected_height = int(selected_resolution[1]) if capture_height is None else capture_height
        automatic_position = self.automatic_geometry.isChecked()
        context = GeometryContext(
            camera_index=selected_camera,
            capture_width=selected_width,
            capture_height=selected_height,
            screen_pixel_width=geometry.width(),
            screen_pixel_height=geometry.height(),
            screen_physical_width_mm=screen_config.physical_width_mm,
            screen_physical_height_mm=screen_config.physical_height_mm,
            monitor_rotation_deg=(
                screen_config.monitor_yaw_deg,
                screen_config.monitor_pitch_deg,
                screen_config.monitor_roll_deg,
            ),
            camera_rotation_deg=(
                (0.0, 0.0, 0.0)
                if automatic_position
                else (
                    screen_config.camera_yaw_deg,
                    screen_config.camera_pitch_deg,
                    screen_config.camera_roll_deg,
                )
            ),
            camera_anchor_mm=(
                (0.0, 0.0, 0.0)
                if automatic_position
                else tuple(float(value) for value in physical_anchor)
            ),
            camera_intrinsics_fingerprint=(
                camera_intrinsics.fingerprint if camera_intrinsics is not None else ""
            ),
            position_mode="automatic" if automatic_position else "manual",
        )
        self._active_geometry_context = context
        if allow_saved_geometry:
            saved = self.geometry_store.load(context)
            if saved is not None and saved.position_trusted:
                camera_rotation = saved.camera_rotation_deg
                camera_offset = saved.offset_mm
                screen_config = replace(
                    screen_config,
                    camera_placement=CameraPlacement.CUSTOM.value,
                    camera_offset_x_mm=float(camera_offset[0]),
                    camera_offset_y_mm=float(camera_offset[1]),
                    camera_offset_z_mm=float(camera_offset[2]),
                    camera_yaw_deg=float(camera_rotation[0]),
                    camera_pitch_deg=float(camera_rotation[1]),
                    camera_roll_deg=float(camera_rotation[2]),
                )
                self._geometry_result_note = self._tr(
                    "Validated automatic camera XYZ and orientation loaded"
                    if automatic_position
                    else "Measured camera mount and validated orientation/scale loaded"
                )
            elif automatic_position:
                self._geometry_result_note = self._tr(
                    "No validated automatic camera geometry is available"
                )
            self._update_geometry_hint()
        return screen_config

    def _populate_camera_fallbacks(self) -> None:
        self.camera_combo.clear()
        names = CameraManager.device_names()
        if names:
            for index, name in enumerate(names):
                self.camera_combo.addItem(name, index)
            return
        for index in range(4):
            self.camera_combo.addItem(f"Camera {index}", index)

    def _update_preview_hint(self) -> None:
        if self.tracker is not None:
            return
        camera_name = self.camera_combo.currentText() or "camera"
        self.preview.setText(
            f"{self._tr('Selected')}: {camera_name}\n\n"
            + self._tr("Preview is off for privacy. Press Start diagnostics to open this camera.")
        )

    def _update_model_status(self) -> None:
        face_path = Path(self.config.vision.model_path)
        gaze_path = Path(self.config.gaze.model_path)
        if face_path.is_file() and (not self.config.gaze.enabled or gaze_path.is_file()):
            names = face_path.name
            if self.config.gaze.enabled:
                names += f" · {gaze_path.name}"
            self.model_status.setText(f"{self._tr('Models ready')} · {names}")
            self.model_status.setStyleSheet("color: #86efac;")
        else:
            self.model_status.setText(
                self._tr("One or more models are missing. Run: python scripts/download_models.py")
            )
            self.model_status.setStyleSheet("color: #fbbf24;")

    def _rescan_cameras(self) -> None:
        self.status_label.setText(self._tr("●  SCANNING"))
        self.rescan_button.setEnabled(False)
        try:
            devices = CameraManager.discover(self.config.camera.max_probe_index)
            self.camera_combo.clear()
            for device in devices:
                suffix = (
                    f" · {device.width}×{device.height} · {device.backend}"
                    if device.available
                    else f" · {self._tr('no video signal')}"
                )
                self.camera_combo.addItem(device.label + suffix, device.index)
            if not devices:
                self._populate_camera_fallbacks()
                QMessageBox.warning(
                    self,
                    self._tr("No camera detected"),
                    self._tr(
                        "No camera returned a frame. Check Windows camera permissions and try again."
                    ),
                )
            self._update_preview_hint()
        finally:
            self.rescan_button.setEnabled(True)
            self.status_label.setText(self._tr("●  READY"))

    def _toggle_tracking(self) -> None:
        if self.tracker is not None:
            self._stop_tracking()
        else:
            self._start_tracking()

    def _start_tracking(self) -> None:
        model_path = Path(self.config.vision.model_path)
        gaze_model_path = Path(self.config.gaze.model_path)
        if not model_path.is_file() or (self.config.gaze.enabled and not gaze_model_path.is_file()):
            QMessageBox.critical(
                self,
                self._tr("Models required"),
                self._tr(
                    "Download the MediaPipe and ETH-XGaze models first:\n\n"
                    "python scripts/download_models.py"
                ),
            )
            return
        camera_index = int(self.camera_combo.currentData())
        width, height = self.resolution_combo.currentData()
        fps = int(self.fps_combo.currentData())
        camera_config = replace(
            self.config.camera,
            index=camera_index,
            width=width,
            height=height,
            fps=fps,
        )
        pipeline: VisionPipeline | None = None
        try:
            camera_intrinsics = self._selected_camera_intrinsics(camera_index, width, height)
            screen_config = self._screen_config_from_controls(
                camera_index,
                width,
                height,
                # Fitted extrinsics are metric and only valid for the exact
                # optical model under which they were measured.
                allow_saved_geometry=camera_intrinsics is not None,
                camera_intrinsics=camera_intrinsics,
            )
            monitor = MonitorGeometry.from_config(screen_config)
            if self._active_geometry_context is not None:
                saved_geometry = self.geometry_store.load(self._active_geometry_context)
                if saved_geometry is not None and saved_geometry.position_trusted:
                    monitor = replace(
                        monitor,
                        camera_offset_mm=saved_geometry.offset_mm,
                        camera_rotation_deg=saved_geometry.camera_rotation_deg,
                        camera_origin_scale=saved_geometry.origin_scale,
                        gaze_bias_rotation=saved_geometry.gaze_bias_rotation,
                        camera_geometry_source=(
                            "automatic-saved-validated"
                            if self.automatic_geometry.isChecked()
                            else "measured-mount-saved-validated"
                        ),
                        camera_geometry_confidence=saved_geometry.geometry_confidence,
                        camera_geometry_residual_mm=saved_geometry.geometry_residual_mm,
                        camera_geometry_observations=saved_geometry.geometry_observations,
                    )
                elif self.automatic_geometry.isChecked():
                    monitor = replace(monitor, camera_geometry_source="automatic-pending")
                else:
                    monitor = replace(monitor, camera_geometry_source="manual-measured-mount")
            elif not self.automatic_geometry.isChecked():
                monitor = replace(monitor, camera_geometry_source="manual-measured-mount")
            screen_projector = ScreenProjector([monitor])
            if self.automatic_geometry.isChecked() and camera_intrinsics is None:
                self._geometry_result_note = self._tr(
                    "Automatic geometry needs calibrated camera intrinsics; safe geometry was kept"
                )
                self._update_geometry_hint()
            profile_context = calibration_context_fingerprint(
                camera_index,
                width,
                height,
                gaze_model_path,
                camera_intrinsics,
            )
            calibration_model = self.profile_store.load(monitor, profile_context)
            ray_corrector = self.profile_store.load_ray_corrector(monitor, profile_context)
            calibration_metrics = self.profile_store.load_metrics(monitor, profile_context)
            calibration_comparison = self.profile_store.load_model_comparison(
                monitor, profile_context
            )
            temporal_filter = create_temporal_filter(self.config.filtering, monitor)
            landmarker = MediaPipeFaceLandmarker(self.config.vision)
            gaze_estimator = create_gaze_estimator(self.config.gaze, camera_intrinsics)
            pipeline = VisionPipeline(
                landmarker,
                SolvePnPHeadPoseEstimator(camera_intrinsics),
                self.config.vision,
                gaze_estimator,
                screen_projector,
                calibration_model,
                temporal_filter,
                ray_corrector,
            )
            # The measured face model is published before the first frame is
            # ever processed, so every head pose this session -- and therefore
            # every gaze normalization crop and calibration feature -- comes
            # from one set of anchors. Applying it mid-session would leave a
            # calibration scoring features it was never fitted on.
            stored_face_model = self._face_model_store.load() if APPLY_MEASURED_FACE_MODEL else None
            if stored_face_model is not None:
                pipeline.set_personal_face_model(stored_face_model.model_points)
            tracker = Tracker(CameraManager(camera_config), pipeline)
            tracker.start()
        except Exception as exc:  # noqa: BLE001 - report native startup failures
            if pipeline is not None:
                pipeline.close()
            message = str(exc)
            if self.language == "ru":
                message += f"\n\n{self._tr('Camera startup help')}"
            QMessageBox.critical(self, self._tr("Cannot start diagnostics"), message)
            return
        self.tracker = tracker
        self._camera_intrinsics = camera_intrinsics
        self._profile_context = profile_context
        self._quality_monitor = monitor
        self._active_metrics = calibration_metrics
        self._quality_comparisons = calibration_comparison
        self._quality_model_name = _calibration_model_label(calibration_model)
        self.quality_action.setEnabled(calibration_metrics is not None)
        self._active_screen_config = screen_config
        target_screen = QApplication.primaryScreen()
        if target_screen is not None:
            self.overlay.attach_to_screen(target_screen)
        self.overlay.set_mode(screen_config.overlay_mode)
        self._last_sequence = -1
        self.start_button.setText(self._tr("Stop diagnostics"))
        self.start_button.setObjectName("stop")
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.camera_combo.setEnabled(False)
        self.resolution_combo.setEnabled(False)
        self.fps_combo.setEnabled(False)
        self.rescan_button.setEnabled(False)
        self.language_combo.setEnabled(False)
        self.calibrate_button.setEnabled(self.config.gaze.enabled)
        self.record_button.setEnabled(True)
        self._refresh_passive_availability()
        self.benchmark_button.setEnabled(calibration_model is not None)
        self.dataset_action.setEnabled(True)
        self.corneal_reflection_action.setEnabled(True)
        self.point_geometry_action.setEnabled(True)
        for control in self._geometry_controls:
            control.setEnabled(False)
        self.status_label.setText(self._tr("●  TRACKING"))
        self.status_label.setStyleSheet("color: #86efac; font-weight: 700;")
        self.calibration_status.setText(
            (
                self._tr("Calibration profile loaded")
                if calibration_model is not None
                else self._tr("Calibration required for accurate screen coordinates")
            )
            + (
                f" · camera RMS {camera_intrinsics.rms_error:.3f} px"
                if camera_intrinsics is not None
                else f" · {self._tr('approximate camera intrinsics')}"
            )
        )
        active_device = tracker.camera.active_device
        if active_device is not None and active_device.backend:
            self.model_status.setText(
                f"{self.model_status.text()} · {self._tr('Camera backend')}: "
                f"{active_device.backend}"
            )
        if active_device is not None and active_device.exposure_locked is not None:
            lock_label = self._tr("locked") if active_device.exposure_locked else self._tr("auto")
            self.model_status.setText(
                f"{self.model_status.text()} · {self._tr('Exposure')}: {lock_label}"
            )
            # Surface into saved run bundles too -- previously only shown live,
            # so whether exposure was actually locked could never be checked
            # against recorded sessions afterward (docs/RESEARCH_LOG.md).
            self._profile_context = {
                **self._profile_context,
                "exposure_locked": active_device.exposure_locked,
            }
        if calibration_metrics is not None:
            self.calibration_status.setText(
                f"{calibration_quality_grade(calibration_metrics, monitor)} · "
                f"median {calibration_metrics.median_error_px:.0f} px · "
                f"P95 {calibration_metrics.p95_error_px:.0f} px"
            )
        self._poll_timer.start()

    def _stop_tracking(self) -> None:
        self._poll_timer.stop()
        self._stop_recording(show_message=False)
        self._stop_passive_calibration()
        tracker, self.tracker = self.tracker, None
        self._camera_intrinsics = None
        if tracker is not None:
            tracker.stop()
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.start_button.setText(self._tr("Start diagnostics"))
        self.start_button.setObjectName("primary")
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.camera_combo.setEnabled(True)
        self.resolution_combo.setEnabled(True)
        self.fps_combo.setEnabled(True)
        self.rescan_button.setEnabled(True)
        self.language_combo.setEnabled(True)
        self.calibrate_button.setEnabled(False)
        self.record_button.setEnabled(False)
        self.passive_button.setEnabled(False)
        self.benchmark_button.setEnabled(False)
        self.dataset_action.setEnabled(False)
        self.corneal_reflection_action.setEnabled(False)
        self.point_geometry_action.setEnabled(False)
        for control in self._geometry_controls:
            control.setEnabled(True)
        self._refresh_camera_controls()
        self.status_label.setText(self._tr("●  READY"))
        self.status_label.setStyleSheet("color: #93c5fd; font-weight: 700;")
        self._update_preview_hint()
        self._update_model_status()

    def _start_calibration(self) -> None:
        if self.tracker is None or self.tracker.pipeline.screen_projector is None:
            return
        self._refresh_calibration_intrinsics_if_available()
        monitor = self.tracker.pipeline.screen_projector.monitors[0]
        self._calibration_active = True
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.calibrate_button.setEnabled(False)
        dialog = CalibrationDialog(
            self.tracker,
            monitor,
            self,
            language=self.language,
            auto_geometry=(self.automatic_geometry.isChecked()),
            auto_camera_aim=self.automatic_geometry.isChecked(),
            metric_intrinsics_available=getattr(self, "_camera_intrinsics", None) is not None,
            camera_index=int(self.camera_combo.currentData()),
            camera_calibration_store=self.camera_calibration_store,
            face_model_store=self._face_model_store,
            physical_camera_anchor_mm=(
                None
                if self.automatic_geometry.isChecked() or self._active_geometry_context is None
                else np.asarray(self._active_geometry_context.camera_anchor_mm, dtype=np.float64)
            ),
        )
        self._calibration_dialog = dialog
        dialog.completed.connect(self._finish_calibration)
        dialog.failed.connect(
            lambda message, source=dialog: self._calibration_failed(message, source)
        )
        dialog.finished.connect(self._calibration_closed)
        dialog.start()

    def _finish_calibration(
        self,
        model,
        metrics: CalibrationMetrics,
        sample_count: int,
        geometry_evaluation: AutoGeometryEvaluation | None,
    ) -> None:
        if self.tracker is None or self.tracker.pipeline.screen_projector is None:
            return
        monitor = self.tracker.pipeline.screen_projector.monitors[0]
        # Manual controls are a fallback measurement, not persistence for an
        # automatic runtime candidate. Copying a fitted value here previously
        # made a bad camera rotation permanent in QSettings.
        geometry_note = ""
        dialog = self._calibration_dialog
        extrinsics_estimate = (
            getattr(dialog, "extrinsics_estimate", None) if dialog is not None else None
        )
        intrinsics_note = str(getattr(dialog, "intrinsics_note", ""))
        automatic_intrinsics = getattr(dialog, "automatic_intrinsics_estimate", None)
        if automatic_intrinsics is not None:
            intrinsics = automatic_intrinsics.intrinsics
            # Intrinsics have their own multi-view, split and held-out quality
            # gates. Coupling their persistence to a later gaze/extrinsics
            # failure discards a valid lens measurement and makes the next
            # run fall back to approximate optics. Downstream geometry remains
            # independently gated and is still never persisted on rejection.
            try:
                self.camera_calibration_store.save(intrinsics)
            except OSError as exc:
                intrinsics_note += f"\n{self._tr('could not save camera intrinsics')}: {exc}"
            self._camera_intrinsics = intrinsics
            context = dict(self._profile_context)
            context["camera_intrinsics"] = {
                "calibration_width": intrinsics.calibration_width,
                "calibration_height": intrinsics.calibration_height,
                "matrix": np.round(intrinsics.matrix, 8).tolist(),
                "distortion": np.round(intrinsics.distortion, 8).tolist(),
                "source": intrinsics.source,
                "confidence": intrinsics.confidence,
                "face_scale": intrinsics.face_scale,
            }
            context["automatic_intrinsics_quality"] = {
                "observation_count": automatic_intrinsics.observation_count,
                "rejected_count": automatic_intrinsics.rejected_count,
                "rms_px": automatic_intrinsics.rms_px,
                "p95_view_rms_px": automatic_intrinsics.p95_view_rms_px,
                "cross_holdout_p95_px": automatic_intrinsics.cross_holdout_p95_px,
                "split_focal_difference_relative": (
                    automatic_intrinsics.split_focal_difference_relative
                ),
                "split_principal_point_difference_px": (
                    automatic_intrinsics.split_principal_point_difference_px
                ),
                "focal_uncertainty_relative": (automatic_intrinsics.focal_uncertainty_relative),
                "principal_point_uncertainty_px": (
                    automatic_intrinsics.principal_point_uncertainty_px
                ),
                "face_center_coverage_normalized": (
                    automatic_intrinsics.face_center_coverage_normalized.tolist()
                ),
                "rotation_agreement_median_deg": (
                    automatic_intrinsics.rotation_agreement_median_deg
                ),
                "rotation_agreement_p95_deg": (automatic_intrinsics.rotation_agreement_p95_deg),
                "confidence": automatic_intrinsics.confidence,
            }
            self._profile_context = context
            if self._active_geometry_context is not None:
                self._active_geometry_context = replace(
                    self._active_geometry_context,
                    camera_intrinsics_fingerprint=intrinsics.fingerprint,
                )
        if geometry_evaluation is not None:
            baseline = geometry_evaluation.baseline_metrics
            candidate = geometry_evaluation.candidate_metrics
            if geometry_evaluation.accepted:
                offset = monitor.camera_offset_mm
                geometry_note = (
                    f"{self._tr('Automatic geometry accepted')}: "
                    f"X {offset[0]:+.1f}, Y {offset[1]:+.1f}, Z {offset[2]:+.1f} mm; "
                    f"optical scale {geometry_evaluation.estimate.origin_scale:.3f}; "
                    f"ray bias {geometry_evaluation.estimate.bias_angle_deg:.1f}°; "
                    f"median {baseline.median_error_px:.0f} -> "
                    f"{candidate.median_error_px:.0f} px"
                )
            else:
                geometry_note = (
                    f"{self._tr('Previous geometry kept')}: "
                    f"median {baseline.median_error_px:.0f} vs "
                    f"{candidate.median_error_px:.0f} px; {geometry_evaluation.reason}"
                )
        elif extrinsics_estimate is not None:
            geometry_note = str(getattr(dialog, "camera_orientation_note", ""))
        elif self.automatic_geometry.isChecked():
            geometry_error = str(getattr(self._calibration_dialog, "geometry_error", ""))
            geometry_note = self._tr(
                "Automatic geometry was not accepted; no manual camera XYZ was substituted"
            )
            if geometry_error:
                geometry_note += f": {geometry_error}"
        orientation_note = str(getattr(dialog, "camera_orientation_note", ""))
        geometry_note = "\n".join(
            note for note in (intrinsics_note, geometry_note, orientation_note) if note
        )
        persist_automatic_geometry = self.automatic_geometry.isChecked() and (
            extrinsics_estimate is not None
            or (geometry_evaluation is not None and geometry_evaluation.accepted)
        )
        persist_measured_geometry = (
            not self.automatic_geometry.isChecked()
            and extrinsics_estimate is not None
            and extrinsics_estimate.position_source == "measured-monitor-mount"
        )
        if self._active_geometry_context is not None and (
            persist_automatic_geometry or persist_measured_geometry
        ):
            raw_baseline = getattr(dialog, "raw_baseline_metrics", None)
            raw_candidate = getattr(dialog, "raw_confirmation_metrics", None)
            if raw_baseline is not None and raw_candidate is not None:
                try:
                    self.geometry_store.save(
                        self._active_geometry_context,
                        monitor.camera_offset_mm,
                        camera_rotation_deg=monitor.camera_rotation_deg,
                        origin_scale=monitor.camera_origin_scale,
                        gaze_bias_rotation=monitor.gaze_bias_rotation,
                        position_trusted=(
                            extrinsics_estimate is not None
                            and extrinsics_estimate.position_source
                            in {
                                "automatic-ray-parallax",
                                "automatic-five-screen-anchor",
                                "measured-monitor-mount",
                            }
                        ),
                        baseline_median_error_px=raw_baseline.median_error_px,
                        candidate_median_error_px=raw_candidate.median_error_px,
                        baseline_p95_error_px=raw_baseline.p95_error_px,
                        candidate_p95_error_px=raw_candidate.p95_error_px,
                        geometry_confidence=monitor.camera_geometry_confidence,
                        geometry_residual_mm=monitor.camera_geometry_residual_mm,
                        geometry_observations=monitor.camera_geometry_observations,
                    )
                except OSError as exc:
                    geometry_note += f"\n{self._tr('could not save geometry')}: {exc}"
            else:
                geometry_note += "\n" + self._tr(
                    "Automatic geometry was not persisted because independent RAW metrics were unavailable."
                )
        self._geometry_result_note = geometry_note
        self._update_geometry_hint()
        try:
            self.profile_store.save(
                model,
                monitor,
                sample_count,
                metrics,
                context=self._profile_context,
                ray_corrector=(
                    self.tracker.pipeline.ray_corrector() if self.tracker is not None else None
                ),
            )
            profile_note = f"Profile saved to {self.profile_store.path}"
        except OSError as exc:
            profile_note = f"Profile could not be saved: {exc}"
        diagnostic_note = ""
        if dialog is not None and dialog.validation is not None:
            pose_frames = (
                [
                    *dialog.pose_benchmark.training_frames,
                    *dialog.pose_benchmark.held_out_frames,
                ]
                if dialog.pose_benchmark is not None
                else []
            )
            try:
                diagnostic_path = self.calibration_run_store.save(
                    training_samples=dialog.spatial_samples,
                    validation_samples=dialog.validation.geometry_samples,
                    validation_temporal_frames=dialog.validation.temporal_frames,
                    pose_frames=pose_frames,
                    model=model,
                    monitor=monitor,
                    metrics=metrics,
                    context=self._diagnostic_context(),
                    selected_model_name=str(dialog._selected_model_name or ""),
                    foundation_camera_frames=dialog.foundation_camera.frames,
                    foundation_center_frames=dialog.foundation_center.frames,
                    foundation_screen_samples=dialog.foundation_screen.samples,
                    intrinsics_observations=(
                        dialog.intrinsics_session.observations
                        if dialog.intrinsics_session is not None
                        else ()
                    ),
                    ray_corrector=(
                        self.tracker.pipeline.ray_corrector() if self.tracker is not None else None
                    ),
                    raw_foundation_monitor=dialog._raw_foundation_monitor,
                    raw_selection_samples=dialog.raw_selection_geometry_samples,
                    raw_confirmation_samples=dialog.raw_confirmation_geometry_samples,
                    rejected_raw_confirmation_samples=(
                        dialog.rejected_raw_confirmation_geometry_samples
                    ),
                    raw_baseline_metrics=dialog.raw_baseline_metrics,
                    raw_selection_metrics=dialog.raw_validation_metrics,
                    raw_confirmation_metrics=dialog.raw_confirmation_metrics,
                    camera_extrinsics_error=str(dialog.geometry_error),
                    camera_extrinsics_estimate=dialog.extrinsics_estimate,
                )
                diagnostic_note = f"Numeric calibration diagnostics saved to {diagnostic_path}"
            except (OSError, ValueError, TypeError) as exc:
                diagnostic_note = f"Calibration diagnostics could not be saved: {exc}"
        self.calibration_status.setText(
            f"{_calibration_model_label(model)} · "
            f"median {metrics.median_error_px:.0f} px / "
            f"{metrics.median_error_mm:.1f} mm · p95 {metrics.p95_error_px:.0f} px"
        )
        self._active_metrics = metrics
        self._quality_monitor = monitor
        self._refresh_passive_availability()
        self.benchmark_button.setEnabled(True)
        selected_name = str(getattr(self._calibration_dialog, "_selected_model_name", ""))
        self._quality_model_name = selected_name or _calibration_model_label(model)
        self._quality_comparisons = [
            asdict(result) for result in getattr(model, "comparison_results", [])
        ]
        self._quality_note = "\n".join(
            note for note in (geometry_note, profile_note, diagnostic_note) if note
        )
        pose_note = str(getattr(self._calibration_dialog, "pose_refinement_note", ""))
        pose_reuse_note = str(getattr(self._calibration_dialog, "pose_data_reuse_note", ""))
        ray_note = str(getattr(self._calibration_dialog, "ray_stabilization_note", ""))
        expression_note = str(getattr(self._calibration_dialog, "expression_refinement_note", ""))
        selection_note = str(getattr(self._calibration_dialog, "model_selection_note", ""))
        face_model_note = str(getattr(self._calibration_dialog, "face_model_note", ""))
        # Which gaze model produced this run. An A/B between the stock
        # checkpoint and a personally fine-tuned one is two sessions minutes
        # apart, and a report that does not say which is which is worth very
        # little afterwards.
        gaze_model_note = ""
        if self.config.gaze.model_path == personal_gaze_model_path():
            gaze_model_note = self._tr("Personally fine-tuned gaze model was active for this run.")
        self._quality_note = "\n".join(
            note
            for note in (
                selection_note,
                ray_note,
                expression_note,
                pose_reuse_note,
                pose_note,
                face_model_note,
                gaze_model_note,
                self._quality_note,
            )
            if note
        )
        self.quality_action.setEnabled(True)
        QTimer.singleShot(0, self._show_quality_dashboard)

    def _show_quality_dashboard(self, checked: bool = False) -> None:
        del checked
        if self._active_metrics is None or self._quality_monitor is None:
            return
        dialog = QualityDashboardDialog(
            self._active_metrics,
            self._quality_monitor,
            self._quality_model_name,
            self._quality_comparisons,
            self._quality_note,
            self,
            language=self.language,
        )
        dialog.exec()

    def _screen_relative_head_angles(self, pose: HeadPose) -> tuple[float, float, float]:
        """Return the head-angle readout in the frame the user judges it in.

        solvePnP measures head orientation against the lens. With the camera
        mounted below the panel and aimed at the face, an upright user reads
        as a large constant pitch (-14.8 deg on the measured 168 mm mount),
        which looks like a defect even though every internal consumer needs
        exactly that camera-frame value. Only this readout is converted.
        """
        if not pose.confidence:
            return pose.yaw, pose.pitch, pose.roll
        try:
            monitor = self._geometry_scene_monitor()
        except (ValueError, RuntimeError):
            return pose.yaw, pose.pitch, pose.roll
        rotation = head_rotation_camera_to_monitor(
            euler_degrees_to_matrix(
                np.asarray([pose.yaw, pose.pitch, pose.roll], dtype=np.float64)
            ),
            monitor,
        )
        return rotation_matrix_to_euler_degrees(rotation)

    def _geometry_scene_monitor(self) -> MonitorGeometry:
        if self.tracker is not None and self.tracker.pipeline.screen_projector is not None:
            return self.tracker.pipeline.screen_projector.monitors[0]
        # Before a camera profile has been loaded, a persisted automatic XYZ
        # estimate cannot be proven to match the active lens/crop.  Show the
        # user's physical anchor rather than an unverified saved override.
        return MonitorGeometry.from_config(
            self._screen_config_from_controls(allow_saved_geometry=False)
        )

    def _show_geometry_scene(self, checked: bool = False) -> None:
        del checked
        if self._geometry_scene_dialog is not None:
            self._geometry_scene_dialog.raise_()
            self._geometry_scene_dialog.activateWindow()
            return
        self._open_geometry_scene(self._geometry_scene_monitor)

    def _open_geometry_scene(
        self,
        monitor_provider,
        *,
        eye_center_model_mm=None,
        experimental_ray_provider=None,
    ) -> None:
        try:
            dialog = GeometrySceneDialog(
                monitor_provider,
                lambda: self.tracker,
                language=self.language,
                parent=self,
                eye_center_model_mm=eye_center_model_mm,
                experimental_ray_provider=experimental_ray_provider,
            )
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, self._tr("3D gaze geometry"), str(exc))
            return
        self._geometry_scene_dialog = dialog
        dialog.destroyed.connect(
            lambda _=None, current=dialog: self._geometry_scene_closed(current)
        )
        dialog.show()

    def _geometry_scene_closed(self, dialog: GeometrySceneDialog) -> None:
        if self._geometry_scene_dialog is dialog:
            self._geometry_scene_dialog = None

    def _calibration_failed(
        self,
        message: str,
        dialog: CalibrationDialog | None = None,
    ) -> None:
        diagnostic_note = ""
        if dialog is not None:
            validation = getattr(dialog, "validation", None)
            validation_samples = (
                list(getattr(validation, "geometry_samples", ())) if validation is not None else []
            )
            pose_frames = (
                [
                    *dialog.pose_benchmark.training_frames,
                    *dialog.pose_benchmark.held_out_frames,
                ]
                if dialog.pose_benchmark is not None
                else []
            )
            try:
                path = self.calibration_run_store.save(
                    training_samples=dialog.spatial_samples,
                    validation_samples=validation_samples,
                    validation_temporal_frames=(
                        list(getattr(validation, "temporal_frames", ()))
                        if validation is not None
                        else []
                    ),
                    pose_frames=pose_frames,
                    model=None,
                    monitor=dialog.monitor,
                    metrics=None,
                    context=self._diagnostic_context(),
                    selected_model_name=str(dialog._personal_ray_model_name or ""),
                    foundation_camera_frames=dialog.foundation_camera.frames,
                    foundation_center_frames=dialog.foundation_center.frames,
                    foundation_screen_samples=dialog.foundation_screen.samples,
                    intrinsics_observations=(
                        dialog.intrinsics_session.observations
                        if dialog.intrinsics_session is not None
                        else ()
                    ),
                    ray_corrector=dialog._personal_ray_corrector,
                    raw_foundation_monitor=dialog._raw_foundation_monitor,
                    raw_selection_samples=dialog.raw_selection_geometry_samples,
                    raw_confirmation_samples=dialog.raw_confirmation_geometry_samples,
                    rejected_raw_confirmation_samples=(
                        dialog.rejected_raw_confirmation_geometry_samples
                    ),
                    raw_baseline_metrics=dialog.raw_baseline_metrics,
                    raw_selection_metrics=dialog.raw_validation_metrics,
                    raw_confirmation_metrics=dialog.raw_confirmation_metrics,
                    status="failed",
                    failure_reason=message,
                    camera_extrinsics_error=str(dialog.geometry_error),
                    camera_extrinsics_estimate=dialog.extrinsics_estimate,
                )
                diagnostic_note = f"\nNumeric failure diagnostics saved to {path}"
            except (OSError, TypeError, ValueError) as exc:
                diagnostic_note = f"\nFailure diagnostics could not be saved: {exc}"
        QMessageBox.critical(self, "Calibration failed", message + diagnostic_note)

    def _calibration_closed(self) -> None:
        self._calibration_active = False
        self._calibration_dialog = None
        if self.tracker is not None:
            self.calibrate_button.setEnabled(True)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _start_benchmark(self) -> None:
        if (
            self.tracker is None
            or self.tracker.pipeline.screen_projector is None
            or not self.tracker.pipeline.has_calibration
        ):
            return
        self._calibration_active = True
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.calibrate_button.setEnabled(False)
        self.benchmark_button.setEnabled(False)
        dialog = BenchmarkDialog(
            self.tracker,
            self.tracker.pipeline.screen_projector.monitors[0],
            self,
            language=self.language,
            target_variant=(
                "confirmation" if self._pending_benchmark_refinement is not None else "standard"
            ),
        )
        self._benchmark_dialog = dialog
        dialog.completed.connect(self._benchmark_completed)
        dialog.finished.connect(self._benchmark_closed)
        dialog.start()

    @staticmethod
    def _score_model_on_samples(
        model: CalibrationModel,
        samples: list[GeometryValidationSample],
        monitor: MonitorGeometry,
    ) -> tuple[BenchmarkMetrics, list[ValidationObservation]] | None:
        """Re-score an arbitrary model on frames another model was measured on."""
        try:
            observations = observations_for_model(samples, model)
            if len(observations) < 5:
                return None
            metrics = with_head_motion_metrics(
                calculate_benchmark_metrics(observations, monitor), samples
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return None
        return metrics, observations

    def _record_retained_model_score(
        self,
        restored: CalibrationModel,
        monitor: MonitorGeometry,
        scored: tuple[BenchmarkMetrics, list[ValidationObservation]],
        candidate_metrics: BenchmarkMetrics,
    ) -> str:
        """Report and store the model the user keeps, on the frames just captured.

        The shifted confirmation run exists to judge a temporary refinement,
        and when that refinement is rejected the run has measured a model
        nobody keeps. That would be a footnote except this is also the only
        run where the head moves: measured across the recorded pairs, the
        standard run holds the head to under 1 degree of yaw while the
        confirmation run covers 12-27 degrees (docs/RESEARCH_LOG.md). So
        rejecting the candidate was leaving the shipped model with no
        head-motion measurement at all.

        The frames are already captured and stored, so re-scoring the
        restored model on them costs the user nothing and produces the
        number they actually care about.
        """
        restored_metrics, observations = scored
        try:
            self.benchmark_history.append(
                restored_metrics,
                monitor,
                restored,
                observations=observations,
                target_variant="confirmation-restored",
                model_label=_calibration_model_label(restored),
                context=self._diagnostic_context(),
            )
        except OSError:
            pass
        return (
            "The model you keep, scored on these same frames: median "
            f"{restored_metrics.median_error_px:.1f} px, P95 "
            f"{restored_metrics.p95_error_px:.1f} px "
            f"(the candidate scored {candidate_metrics.median_error_px:.1f} / "
            f"{candidate_metrics.p95_error_px:.1f} px).\n"
        )

    def _benchmark_completed(self, result: BenchmarkRunResult) -> None:
        metrics = result.metrics
        history_note = ""
        refinement_note = ""
        refinement_outcome = ""
        target_variant = result.target_variant
        if self.tracker is not None and self.tracker.pipeline.screen_projector is not None:
            observations = list(result.observations)
            samples = list(result.geometry_samples)
            monitor = self.tracker.pipeline.screen_projector.monitors[0]
            active_model = self.tracker.pipeline.calibration_model()
            try:
                numeric_path = self.benchmark_history.append(
                    metrics,
                    monitor,
                    active_model,
                    observations=observations,
                    samples=samples,
                    temporal_frames=list(result.temporal_frames),
                    target_variant=target_variant,
                    model_label=_calibration_model_label(active_model),
                    context=self._diagnostic_context(),
                )
                history_note = f"Saved to {self.benchmark_history.path}\n"
                if numeric_path is not None:
                    history_note += f"Numeric replay saved to {numeric_path}\n"
                self.benchmark_history_action.setEnabled(True)
            except OSError as exc:
                history_note = f"Could not save benchmark history: {exc}\n"
            if target_variant == "confirmation" and self._pending_benchmark_refinement:
                refinement, previous_model, baseline_metrics = self._pending_benchmark_refinement
                # The candidate and the retained model must be judged on the
                # same frames. The standard run's own metrics were captured
                # with the head still; this run's were not.
                retained = self._score_model_on_samples(previous_model, samples, monitor)
                if retained is not None:
                    baseline_metrics = retained[0]
                accepted, reason = should_accept_refinement_confirmation(baseline_metrics, metrics)
                if accepted:
                    try:
                        self.profile_store.save(
                            refinement.model,
                            monitor,
                            refinement.sample_count,
                            metrics=None,
                            context=self._profile_context,
                            ray_corrector=self.tracker.pipeline.ray_corrector(),
                        )
                    except OSError as exc:
                        accepted = False
                        reason = f"confirmed profile could not be saved: {exc}"
                if accepted:
                    refinement_outcome = "candidate accepted and saved"
                    refinement_note = (
                        "\nTemporary dense refinement passed the shifted confirmation "
                        f"and was persisted: {reason}.\n"
                    )
                else:
                    self.tracker.pipeline.set_calibration_model(previous_model)
                    self._quality_model_name = _calibration_model_label(previous_model)
                    refinement_outcome = "candidate rejected; previous model restored"
                    refinement_note = f"\nTemporary dense refinement was rolled back: {reason}.\n"
                    if retained is not None:
                        refinement_note += self._record_retained_model_score(
                            previous_model, monitor, retained, metrics
                        )
                self._pending_benchmark_refinement = None
                self._refresh_passive_availability()
            if (
                active_model is not None
                and target_variant == "standard"
                and (metrics.median_error_px > 20.0 or metrics.p95_error_px > 45.0)
            ):
                try:
                    refinement = refine_from_benchmark(active_model, samples, monitor)
                except (TypeError, ValueError, RuntimeError, np.linalg.LinAlgError):
                    refinement = None
                if refinement is not None:
                    self._pending_benchmark_refinement = (
                        refinement,
                        active_model,
                        metrics,
                    )
                    self.tracker.pipeline.set_calibration_model(refinement.model)
                    self._active_metrics = None
                    self._quality_model_name = _calibration_model_label(refinement.model)
                    self.quality_action.setEnabled(False)
                    self._refresh_passive_availability()
                    refinement_note = (
                        "\nTemporary dense 25-point refinement loaded "
                        f"({refinement.selected_name}; spatial CV median "
                        f"{refinement.holdout_median_px:.0f} px, P95 "
                        f"{refinement.holdout_p95_px:.0f} px).\n"
                        "It has not been saved. Run the shifted 25-point confirmation: "
                        "a median/P95 regression automatically restores the previous model.\n"
                    )
                    refinement_outcome = "temporary candidate loaded; confirmation required"
        acceptance = (
            "PASS"
            if metrics.median_error_px <= 20.0 and metrics.p95_error_px <= 45.0
            else "NOT YET"
        )
        grid_label = (
            "shifted independent grid (temporary candidate check)"
            if target_variant == "confirmation"
            else "standard measurement grid"
        )
        if self.tracker is not None and self.tracker.pipeline.screen_projector is not None:
            decision_line = f"Model decision: {refinement_outcome}\n" if refinement_outcome else ""
            details = (
                f"Model tested: {_calibration_model_label(active_model)}\n"
                f"Grid: {grid_label}\n"
                f"{decision_line}"
                f"Accuracy target: {acceptance} (median <= 20 px, P95 <= 45 px)\n"
                f"Processing P95: {metrics.p95_processing_ms:.1f} ms; "
                f"total latency P95: {metrics.p95_total_latency_ms:.1f} ms\n"
                f"Capture / vision: {metrics.median_capture_fps:.1f} / "
                f"{metrics.median_vision_fps:.1f} Hz; dropped {metrics.dropped_frames}\n"
                f"{_median_band_line(metrics)}"
                f"{_head_motion_line(metrics)}"
                f"{history_note}{refinement_note}"
                f"Mean angular error: {metrics.mean_angular_error_deg:.2f} deg"
            )
            self.overlay.set_mode(OverlayMode.OFF)
            try:
                BenchmarkResultDialog(
                    observations,
                    self.tracker.pipeline.screen_projector.monitors[0],
                    metrics,
                    details,
                    language=self.language,
                    parent=self,
                ).exec()
            finally:
                if self.tracker is not None:
                    self.overlay.set_mode(self._active_screen_config.overlay_mode)
            return
        QMessageBox.information(
            self,
            "Benchmark complete",
            f"25-point independent benchmark\n\n"
            f"Grid: {grid_label}\n"
            f"Accuracy target: {acceptance} (median <= 20 px, P95 <= 45 px)\n"
            f"Mean: {metrics.mean_error_px:.0f} px · {metrics.mean_error_mm:.1f} mm\n"
            f"Median: {metrics.median_error_px:.0f} px\n"
            f"P90 / P95: {metrics.p90_error_px:.0f} / {metrics.p95_error_px:.0f} px\n"
            f"Processing median / P95: {metrics.median_processing_ms:.1f} / "
            f"{metrics.p95_processing_ms:.1f} ms\n"
            f"Total latency median / P95: {metrics.median_total_latency_ms:.1f} / "
            f"{metrics.p95_total_latency_ms:.1f} ms\n"
            f"Capture / vision: {metrics.median_capture_fps:.1f} / "
            f"{metrics.median_vision_fps:.1f} Hz · dropped {metrics.dropped_frames}\n"
            f"{_median_band_line(metrics)}"
            f"{_head_motion_line(metrics)}"
            f"{history_note}"
            f"{refinement_note}"
            f"Mean angular error: {metrics.mean_angular_error_deg:.2f}°",
        )

    def _show_benchmark_history(self) -> None:
        try:
            records = self.benchmark_history.read_all()
        except OSError as exc:
            QMessageBox.critical(self, "Cannot read benchmark history", str(exc))
            return
        if not records:
            QMessageBox.information(self, "Benchmark history", "No benchmark runs are saved yet.")
            return
        BenchmarkHistoryDialog(records, self).exec()

    def _benchmark_closed(self) -> None:
        self._benchmark_dialog = None
        self._calibration_active = False
        if self.tracker is not None:
            self.calibrate_button.setEnabled(True)
            self.benchmark_button.setEnabled(self.tracker.pipeline.has_calibration)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _start_corneal_reflection_test(self) -> None:
        if self.tracker is None or self._calibration_active:
            return
        self._calibration_active = True
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.calibrate_button.setEnabled(False)
        self.benchmark_button.setEnabled(False)
        self.dataset_action.setEnabled(False)
        self.corneal_reflection_action.setEnabled(False)
        self.point_geometry_action.setEnabled(False)
        dialog = CornealReflectionDialog(
            self.tracker,
            self,
            language=self.language,
        )
        self._corneal_reflection_dialog = dialog
        dialog.completed.connect(self._corneal_reflection_completed)
        dialog.finished.connect(self._corneal_reflection_closed)
        dialog.start()

    def _corneal_reflection_completed(self, report, path) -> None:
        CornealReflectionResultDialog(
            report,
            path,
            self,
            language=self.language,
        ).exec()

    def _corneal_reflection_closed(self) -> None:
        self._corneal_reflection_dialog = None
        self._calibration_active = False
        if self.tracker is not None:
            self.calibrate_button.setEnabled(self.config.gaze.enabled)
            self.benchmark_button.setEnabled(self.tracker.pipeline.has_calibration)
            self.dataset_action.setEnabled(True)
            self.corneal_reflection_action.setEnabled(True)
            self.point_geometry_action.setEnabled(True)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _start_point_geometry_experiment(self) -> None:
        if (
            self.tracker is None
            or self.tracker.pipeline.screen_projector is None
            or self._calibration_active
        ):
            return
        self._calibration_active = True
        self._point_geometry_monitor = None
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.calibrate_button.setEnabled(False)
        self.benchmark_button.setEnabled(False)
        self.dataset_action.setEnabled(False)
        self.corneal_reflection_action.setEnabled(False)
        self.point_geometry_action.setEnabled(False)
        monitor = self.tracker.pipeline.screen_projector.monitors[0]
        dialog = PointGeometryExperimentDialog(
            self.tracker,
            monitor,
            self,
            language=self.language,
        )
        self._point_geometry_dialog = dialog
        dialog.completed.connect(self._point_geometry_completed)
        dialog.failed.connect(self._point_geometry_failed)
        dialog.finished.connect(self._point_geometry_closed)
        dialog.start()

    def _point_geometry_completed(self, report: PointGeometryExperimentReport, path: Path) -> None:
        self._point_geometry_monitor = report.monitor
        title = (
            "Point-only 3D: независимая проверка пройдена"
            if report.accepted and self.language == "ru"
            else "Point-only 3D: independent checks passed"
            if report.accepted
            else "Point-only 3D: кандидат отклонён"
            if self.language == "ru"
            else "Point-only 3D: candidate rejected"
        )
        icon = QMessageBox.Icon.Information if report.accepted else QMessageBox.Icon.Warning
        message = QMessageBox(
            icon,
            title,
            point_geometry_report_text(report, path, language=self.language),
            parent=self,
        )
        message.exec()
        if self._geometry_scene_dialog is not None:
            previous = self._geometry_scene_dialog
            self._geometry_scene_dialog = None
            previous.close()
        self._open_geometry_scene(
            lambda: report.monitor,
            experimental_ray_provider=lambda result: point_geometry_live_ray(report, result),
        )

    def _point_geometry_failed(self, reason: str, path: Path) -> None:
        title = (
            "Point-only 3D: расчёт не выполнен" if self.language == "ru" else "Point-only 3D failed"
        )
        details = (
            f"{reason}\n\nЧисловая диагностика: {path}"
            if self.language == "ru"
            else f"{reason}\n\nNumeric diagnostics: {path}"
        )
        QMessageBox.critical(self, title, details)

    def _point_geometry_closed(self) -> None:
        self._point_geometry_dialog = None
        self._calibration_active = False
        if self.tracker is not None:
            self.calibrate_button.setEnabled(self.config.gaze.enabled)
            self.benchmark_button.setEnabled(self.tracker.pipeline.has_calibration)
            self.dataset_action.setEnabled(True)
            self.corneal_reflection_action.setEnabled(True)
            self.point_geometry_action.setEnabled(True)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _start_dataset_capture(self) -> None:
        if self.tracker is None or self.tracker.pipeline.screen_projector is None:
            return
        confirmation = QMessageBox.warning(
            self,
            "Dataset capture stores camera images",
            "This developer mode writes identifiable camera frames, normalized face images, "
            "eye crops and landmarks to disk. Nothing is uploaded.\n\n"
            "Three passes of 25 targets, about four minutes and roughly 400 MB.\n\n"
            "Continue only if the person in view has consented.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirmation != QMessageBox.StandardButton.Ok:
            return
        base = QFileDialog.getExistingDirectory(
            self,
            "Choose a parent folder for the new dataset session",
            str(Path.cwd() / "datasets"),
        )
        if not base:
            return
        monitor = self.tracker.pipeline.screen_projector.monitors[0]
        phases = _dataset_phases(monitor)
        targets = tuple(target for phase in phases for target in phase.targets)
        try:
            session_directory = create_dataset_session(Path(base))
            recorder = DatasetRecorder(
                session_directory,
                monitor,
                targets,
                # Keep every usable frame. The previous defaults -- one sample
                # per 80 ms and a 0.2 confidence floor -- produced 4 to 6 frames
                # per target instead of the ~35 a 1.2 s window holds, because
                # head motion is exactly what drives confidence toward that
                # floor and this capture asks for head motion. A research
                # dataset can be filtered afterwards; frames never written
                # cannot be recovered.
                minimum_confidence=0.05,
                minimum_interval_seconds=0.0,
                capture_context={
                    "calibration": self._profile_context,
                    "gaze": {
                        "backend": self.config.gaze.backend,
                        "image_size": list(self.config.gaze.image_size),
                        "normalized_focal_length": self.config.gaze.normalized_focal_length,
                        "normalized_distance_mm": self.config.gaze.normalized_distance_mm,
                    },
                },
            )
        except OSError as exc:
            QMessageBox.critical(self, "Cannot create dataset", str(exc))
            return
        self._calibration_active = True
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        self.calibrate_button.setEnabled(False)
        self.benchmark_button.setEnabled(False)
        self.dataset_action.setEnabled(False)
        dialog = DatasetCaptureDialog(self.tracker, monitor, phases, recorder, self)
        self._dataset_dialog = dialog
        dialog.completed.connect(self._dataset_completed)
        dialog.finished.connect(self._dataset_closed)
        try:
            dialog.start()
        except OSError as exc:
            recorder.stop(complete=False)
            self._dataset_dialog = None
            self._calibration_active = False
            self.calibrate_button.setEnabled(True)
            self.benchmark_button.setEnabled(self.tracker.pipeline.has_calibration)
            self.dataset_action.setEnabled(True)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)
            QMessageBox.critical(self, "Cannot start dataset capture", str(exc))

    def _dataset_completed(
        self, session_directory: Path, written: int, dropped: int, error: str | None
    ) -> None:
        if error:
            QMessageBox.critical(
                self,
                "Dataset capture failed",
                f"The partial dataset was kept at:\n{session_directory}\n\n{error}",
            )
            return
        QMessageBox.information(
            self,
            "Dataset capture complete",
            f"Saved {written} samples; dropped {dropped}.\n\n{session_directory}",
        )

    def _dataset_closed(self) -> None:
        self._dataset_dialog = None
        self._calibration_active = False
        if self.tracker is not None:
            self.calibrate_button.setEnabled(True)
            self.benchmark_button.setEnabled(self.tracker.pipeline.has_calibration)
            self.dataset_action.setEnabled(True)
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _start_replay(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Replay gaze coordinates", str(Path.cwd()), "CSV files (*.csv)"
        )
        if not selected:
            return
        try:
            timeline = ReplayTimeline(list(iter_recording(Path(selected))))
            if not timeline.samples:
                raise ValueError("recording contains no valid gaze samples")
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot replay recording", str(exc))
            return
        self._calibration_active = True
        self.overlay.invalidate()
        self.overlay.set_mode(OverlayMode.OFF)
        dialog = ReplayDialog(timeline, self)
        self._replay_dialog = dialog
        dialog.finished.connect(self._replay_closed)
        dialog.start()

    def _replay_closed(self) -> None:
        self._replay_dialog = None
        self._calibration_active = False
        if self.tracker is not None:
            self.overlay.set_mode(self._active_screen_config.overlay_mode)

    def _toggle_passive_calibration(self) -> None:
        if self.passive_calibration is not None:
            self._stop_passive_calibration()
            return
        if self.tracker is None or not self.tracker.pipeline.has_calibration:
            QMessageBox.warning(
                self,
                "Calibration required",
                "Complete the 9-point calibration before enabling passive correction.",
            )
            return
        if not passive_correction_allowed(self._active_metrics, self._quality_monitor):
            QMessageBox.warning(
                self,
                self._tr("Reliable calibration required"),
                self._tr(
                    "Passive correction only fine-tunes a reliable calibration. Recalibrate until quality is GOOD or FAIR first."
                ),
            )
            return
        self.passive_calibration = PassiveCalibrationManager(self.tracker.pipeline)
        self.mouse_listener.start()
        self.passive_button.setText(self._tr("Passive correction: on"))
        self.passive_button.setStyleSheet("color: #86efac; font-weight: 700;")

    def _stop_passive_calibration(self) -> None:
        manager, self.passive_calibration = self.passive_calibration, None
        self.mouse_listener.stop()
        self.passive_button.setText(self._tr("Passive correction: off"))
        self.passive_button.setStyleSheet("")
        self._refresh_passive_availability()
        if manager is None or self.tracker is None:
            return
        model = self.tracker.pipeline.calibration_model()
        projector = self.tracker.pipeline.screen_projector
        if model is not None and projector is not None and manager.accepted_clicks:
            try:
                self.profile_store.update_adapted_model(
                    model,
                    projector.monitors[0],
                    manager.accepted_clicks,
                    context=self._profile_context,
                )
            except OSError:
                pass
        self.calibration_status.setText(
            f"Passive correction: {manager.accepted_clicks} accepted, "
            f"{manager.rejected_clicks} rejected clicks"
        )

    def _refresh_passive_availability(self) -> None:
        if not hasattr(self, "passive_button"):
            return
        quality_ok = passive_correction_allowed(
            getattr(self, "_active_metrics", None),
            getattr(self, "_quality_monitor", None),
        )
        enabled = bool(
            self.passive_calibration is not None
            or (self.tracker is not None and self.mouse_listener.supported and quality_ok)
        )
        self.passive_button.setEnabled(enabled)
        self.passive_button.setToolTip(
            self._tr(
                "Uses stable left clicks as weak reference points. It never moves the mouse pointer."
                if quality_ok
                else "Available after calibration quality reaches GOOD or FAIR."
            )
        )

    def _poll_passive_clicks(self) -> None:
        manager = self.passive_calibration
        if manager is None:
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geometry = screen.geometry()
        pixel_ratio = max(screen.devicePixelRatio(), 1.0)
        physical_left = geometry.left() * pixel_ratio
        physical_top = geometry.top() * pixel_ratio
        for click in self.mouse_listener.poll():
            local_x = (click.x - physical_left) / pixel_ratio
            local_y = (click.y - physical_top) / pixel_ratio
            if 0 <= local_x < geometry.width() and 0 <= local_y < geometry.height():
                manager.apply_click(local_x, local_y, click.timestamp)

    def _toggle_recording(self) -> None:
        if self.recorder is not None:
            self._stop_recording(show_message=True)
            return
        default_name = str(Path.home() / "Documents" / "opengaze-session.csv")
        selected, _ = QFileDialog.getSaveFileName(
            self, "Record gaze coordinates", default_name, "CSV files (*.csv)"
        )
        if not selected:
            return
        path = Path(selected)
        if path.suffix.lower() != ".csv":
            path = path.with_suffix(".csv")
        try:
            recorder = CsvRecorder(path)
            recorder.start()
        except OSError as exc:
            QMessageBox.critical(self, "Cannot record", str(exc))
            return
        self.recorder = recorder
        self.record_button.setText(self._tr("Stop recording"))
        self.record_button.setObjectName("stop")
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)

    def _stop_recording(self, show_message: bool) -> None:
        recorder, self.recorder = self.recorder, None
        if recorder is None:
            return
        recorder.stop()
        self._last_recording_path = recorder.path
        self.record_button.setText(self._tr("Record CSV"))
        self.record_button.setObjectName("")
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        self.heatmap_button.setEnabled(True)
        if recorder.last_error and show_message:
            QMessageBox.critical(
                self,
                "Recording failed",
                f"The recording may be incomplete.\n\n{recorder.last_error}",
            )
            return
        if show_message:
            QMessageBox.information(
                self,
                "Recording complete",
                f"Saved {recorder.written_samples} gaze samples.\n"
                f"Detected {len(recorder.fixations)} fixations.\n"
                f"Dropped samples: {recorder.dropped_samples}.\n\n{recorder.path}",
            )

    def _export_heatmap(self) -> None:
        if self._last_recording_path is None:
            return
        default_name = str(self._last_recording_path.with_suffix(".heatmap.png"))
        selected, _ = QFileDialog.getSaveFileName(
            self, "Export gaze heatmap", default_name, "PNG image (*.png)"
        )
        if not selected:
            return
        path = Path(selected)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            accepted = export_heatmap(
                self._last_recording_path,
                path,
                self._active_screen_config.pixel_width,
                self._active_screen_config.pixel_height,
            )
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot export heatmap", str(exc))
            return
        QMessageBox.information(
            self, "Heatmap exported", f"Used {accepted} valid gaze samples.\n\n{path}"
        )

    def _poll_tracker(self) -> None:
        if self.tracker is None:
            return
        self._poll_passive_clicks()
        error = self.tracker.last_error
        if error:
            self.status_label.setText(self._tr("●  ERROR"))
            self.status_label.setStyleSheet("color: #fca5a5; font-weight: 700;")
            self._poll_timer.stop()
            QMessageBox.critical(self, "Tracking stopped", error)
            self._stop_tracking()
            return
        result = self.tracker.latest_result(self._last_sequence)
        if result is None:
            return
        self._last_sequence = result.sequence
        self._render_result(result)

    def _render_result(self, result: VisionResult) -> None:
        if self.recorder is not None:
            self.recorder.submit(result)
        if self.passive_calibration is not None:
            self.passive_calibration.observe(result)
        preview = _image_to_pixmap(result.annotated_bgr)
        self.preview.setPixmap(
            preview.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self._set_eye(self.left_eye, result.left_eye, self._tr("Left eye"))
        self._set_eye(self.right_eye, result.right_eye, self._tr("Right eye"))
        self.fps_card.value.setText(f"{result.metrics.fps:0.1f} Hz")
        self.latency_card.value.setText(f"{result.metrics.total_latency_ms:0.1f} ms")
        self.confidence_card.value.setText(f"{result.confidence:0.2f}")
        self.face_card.value.setText(self._tr("LOCKED") if result.face else self._tr("LOST"))
        self.face_card.value.setStyleSheet("color: #86efac;" if result.face else "color: #fca5a5;")
        screen_point = result.screen_point
        if screen_point is not None and result.gaze_valid:
            self.screen_card.value.setText(
                f"{screen_point.screen_x:0.0f}, {screen_point.screen_y:0.0f} px"
            )
            self.screen_card.value.setStyleSheet("color: #67e8f9;")
        elif result.blink:
            self.screen_card.value.setText(self._tr("BLINK"))
            self.screen_card.value.setStyleSheet("color: #fbbf24;")
        elif screen_point is not None:
            self.screen_card.value.setText(
                self._tr("OUTSIDE") if not screen_point.valid else self._tr("LOW CONFIDENCE")
            )
            self.screen_card.value.setStyleSheet("color: #fbbf24;")
        else:
            self.screen_card.value.setText("—")
            self.screen_card.value.setStyleSheet("")
        if (
            screen_point is not None
            and result.gaze is not None
            and screen_point.valid
            and not result.blink
            and not self._calibration_active
        ):
            self.overlay.update_gaze(
                screen_point.screen_x,
                screen_point.screen_y,
                result.confidence,
                OverlayDebugInfo(
                    raw_x=screen_point.raw_x,
                    raw_y=screen_point.raw_y,
                    corrected_x=screen_point.corrected_x,
                    corrected_y=screen_point.corrected_y,
                    filtered_x=screen_point.screen_x,
                    filtered_y=screen_point.screen_y,
                    fps=result.metrics.fps,
                    capture_fps=result.metrics.capture_fps,
                    dropped_frames=result.metrics.dropped_frames,
                    latency_ms=result.metrics.total_latency_ms,
                    yaw=result.head_pose.yaw,
                    pitch=result.head_pose.pitch,
                    roll=result.head_pose.roll,
                    face_distance_mm=result.head_pose.tz,
                    camera_resolution=(
                        f"{result.annotated_bgr.shape[1]}x{result.annotated_bgr.shape[0]}"
                    ),
                ),
            )
        else:
            # One landmark/inference miss during a head turn should not make
            # the cursor flash off. Repeated misses still clear it after this
            # short, human-imperceptible continuity window.
            self.overlay.invalidate(grace_seconds=0.20)
        pose = result.head_pose
        gaze = result.gaze
        head_pose_estimator = (
            self.tracker.pipeline.head_pose_estimator if self.tracker is not None else None
        )
        distance_is_metric = getattr(head_pose_estimator, "intrinsics", None) is not None
        pose_yaw, pose_pitch, pose_roll = self._screen_relative_head_angles(pose)
        distance = (
            f"{' ' if distance_is_metric else '≈'}{pose.tz:0.0f} mm" if pose.confidence else "—"
        )
        gaze_yaw = f"{gaze.yaw:+6.1f}°" if gaze else "     —"
        gaze_pitch = f"{gaze.pitch:+6.1f}°" if gaze else "     —"
        if self.language == "ru":
            self.pose_label.setText(
                f"Голова ↔   {pose_yaw:+6.1f}°\n"
                f"Голова ↕   {pose_pitch:+6.1f}°\n"
                f"Наклон     {pose_roll:+6.1f}°\n"
                f"Взгляд ↔   {gaze_yaw}\n"
                f"Взгляд ↕   {gaze_pitch}\n"
                f"{'Дистанция' if distance_is_metric else 'Оценка дистанции'}  {distance}"
            )
        else:
            self.pose_label.setText(
                f"Head yaw   {pose_yaw:+6.1f}°\n"
                f"Head pitch {pose_pitch:+6.1f}°\n"
                f"Head roll  {pose_roll:+6.1f}°\n"
                f"Gaze yaw   {gaze_yaw}\n"
                f"Gaze pitch {gaze_pitch}\n"
                f"{'Distance' if distance_is_metric else 'Est. distance'}   {distance}"
            )
        blink_text = result.blink_state.upper()
        gaze_detail = (
            f" · Gaze {gaze.inference_ms:0.1f} ms\n{gaze.backend}"
            if gaze
            else f"\nGaze {self._tr('unavailable')}"
        )
        self.detail_label.setText(
            f"{self._tr('Capture')} {result.metrics.capture_fps:0.1f} Hz / "
            f"{result.metrics.camera_read_ms:0.1f} ms · "
            f"{self._tr('Processing')} {result.metrics.fps:0.1f} Hz / "
            f"{result.metrics.processing_ms:0.1f} ms · "
            f"{self._tr('Dropped')} {result.metrics.dropped_frames}"
            f"{gaze_detail}\n{self._tr('Blink')}: {blink_text}"
        )

    def _set_eye(self, label: QLabel, eye: EyeObservation | None, placeholder: str) -> None:
        if eye is None:
            label.clear()
            label.setText(placeholder + " " + self._tr("unavailable"))
            return
        pixmap = _image_to_pixmap(eye.image_bgr)
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._dataset_dialog is not None:
            self._dataset_dialog.reject()
        if self._replay_dialog is not None:
            self._replay_dialog.reject()
        if self.tracker is not None:
            self._stop_tracking()
        self.overlay.close()
        event.accept()
