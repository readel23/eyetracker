from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog

from eyetracker.calibration.adaptive import needs_precision_rescue, select_adaptive_targets
from eyetracker.calibration.auto_geometry import (
    AutoGeometryEvaluation,
    evaluate_auto_geometry,
    features_for_monitor,
)
from eyetracker.calibration.automatic_intrinsics import (
    AutomaticIntrinsicsEstimate,
    AutomaticIntrinsicsSession,
    estimate_automatic_intrinsics,
)
from eyetracker.calibration.bias_model import ScreenBiasCalibrationModel
from eyetracker.calibration.camera_extrinsics import (
    CameraExtrinsicsEstimate,
    estimate_camera_extrinsics,
)
from eyetracker.calibration.camera_orientation import (
    CameraOrientationEstimate,
    estimate_camera_aim_from_eye_origins,
)
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.geometry_motion import GeometryMotionSession
from eyetracker.calibration.holdout_selection import select_model_on_independent_holdout
from eyetracker.calibration.interfaces import stack_training_data
from eyetracker.calibration.mouth_model import MouthExpressionCompensatedCalibrationModel
from eyetracker.calibration.openness_model import EyeOpennessCompensatedCalibrationModel
from eyetracker.calibration.physical_foundation import (
    FoundationCaptureSession,
    FoundationFrame,
    PhysicalAnchorQualityError,
    PhysicalAnchorValidation,
    ScreenAnchorValidation,
    validate_physical_anchor_capture,
    validate_screen_anchor_capture,
)
from eyetracker.calibration.points import (
    CalibrationTarget,
    dense_calibration_targets,
    drift_confirmation_targets,
    final_validation_targets,
    geometry_foundation_targets,
    rescue_validation_targets,
    untouched_final_test_targets,
    validation_targets,
)
from eyetracker.calibration.pose_benchmark import (
    PoseRobustnessSession,
    expression_metrics_for_model,
    mouth_metrics_for_model,
    pose_coverage_degrees,
    pose_metrics_for_model,
    should_accept_expression_refinement,
    should_accept_pose_refinement,
    translation_coverage_mm,
)
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.calibration.session import CalibrationSample, CalibrationSession, CollectionPhase
from eyetracker.calibration.target_audit import suspect_fixation_targets
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    ValidationSession,
    calculate_validation_metrics,
    observations_for_model,
    paired_holdout_error_changes,
)
from eyetracker.camera.calibration import CameraCalibrationStore
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.gaze.models import GazeRay
from eyetracker.gaze.personal_selection import (
    RAW_CONFIRMATION_P95_RATIO,
    RAW_MEDIAN_LIMIT_PX,
    RAW_P95_LIMIT_PX,
    RAW_P95_SELECTION_TOLERANCE,
    RAW_REQUIRED_SCORE_GAIN,
    fit_personal_ray_candidates,
)
from eyetracker.gaze.pose_consistency import (
    PoseConsistentRayCorrector,
    stabilization_is_safe,
)
from eyetracker.gaze.ray_corrector import ChainedRayCorrector, RayCorrector
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor
from eyetracker.tracking.tracker import Tracker
from eyetracker.ui.i18n import tr
from eyetracker.vision.face_model_store import FaceModelStore
from eyetracker.vision.face_personalization import (
    APPLY_MEASURED_FACE_MODEL,
    PersonalizedAnchors,
    personalize_rigid_anchors,
)


class CalibrationDialog(QDialog):
    completed = Signal(object, object, int, object)
    failed = Signal(str)
    # These are explicit release-quality gates, not fitted offsets. They limit
    # how inaccurate the physical ray may be before a 2D residual is allowed.
    _RAW_MEDIAN_LIMIT_PX = RAW_MEDIAN_LIMIT_PX
    _RAW_P95_LIMIT_PX = RAW_P95_LIMIT_PX
    # Ceilings on how much pose-dependent spread the stabilized physical ray
    # may still carry, applied relative to the uncorrected ray by
    # `stabilization_is_safe` so they cannot refuse an improvement outright.
    _POSE_P95_LIMIT_PX = 180.0
    _POSE_STAGE_LIMIT_PX = 140.0
    _MODEL_REQUIRED_GAIN = 0.10
    _MODEL_REGRESSION_TOLERANCE = 0.05
    # Below this measured head-motion drift the correction has nothing worth
    # fitting and only adds its own variance. Measured against the recorded
    # head-following benchmark runs (docs/RESEARCH_LOG.md): the one session
    # whose uncorrected drift sat under this bar was also the one the fitted
    # correction made worse on both a still head and a moving one, while
    # every session above it improved. Thin evidence for the exact value --
    # it is a parameter to re-measure, like `shrinkage_px`, not a constant.
    _POSE_REFINEMENT_MIN_LEAK_MM = 35.0

    def __init__(
        self,
        tracker: Tracker,
        monitor: MonitorGeometry,
        parent=None,
        language: str = "en",
        auto_geometry: bool = True,
        auto_camera_aim: bool = True,
        metric_intrinsics_available: bool = False,
        camera_index: int = 0,
        physical_camera_anchor_mm: np.ndarray | None = None,
        camera_calibration_store: CameraCalibrationStore | None = None,
        face_model_store: FaceModelStore | None = None,
    ) -> None:
        super().__init__(parent)
        self.language = language
        self.tracker = tracker
        anchor = (
            (None if auto_geometry else np.asarray(monitor.camera_offset_mm, dtype=np.float64))
            if physical_camera_anchor_mm is None
            else np.asarray(physical_camera_anchor_mm, dtype=np.float64)
        )
        if anchor is not None and (anchor.shape != (3,) or not np.all(np.isfinite(anchor))):
            raise ValueError("physical camera anchor must contain finite XYZ millimeters")
        self.physical_camera_anchor_mm = None if anchor is None else anchor.copy()
        self.camera_calibration_store = camera_calibration_store or CameraCalibrationStore()
        self._face_model_store = face_model_store or FaceModelStore()
        # Measured at the end of this run, applied from the next one.
        self.personal_face_model: PersonalizedAnchors | None = None
        self._original_face_model: np.ndarray | None = None
        self.face_model_note = ""
        self.monitor = replace(
            monitor,
            camera_offset_mm=(monitor.camera_offset_mm if anchor is None else anchor),
            camera_origin_scale=1.0,
            gaze_bias_rotation=np.eye(3, dtype=np.float64),
            camera_geometry_source=(
                "automatic-pending" if auto_geometry else "manual-measured-mount"
            ),
        )
        self.auto_geometry = auto_geometry
        self.auto_camera_aim = auto_camera_aim
        self.metric_intrinsics_available = bool(metric_intrinsics_available)
        self.camera_index = int(camera_index)
        self.intrinsics_session: AutomaticIntrinsicsSession | None = None
        self.automatic_intrinsics_estimate: AutomaticIntrinsicsEstimate | None = None
        self.intrinsics_note = ""
        self.geometry_evaluation: AutoGeometryEvaluation | None = None
        self.extrinsics_estimate: CameraExtrinsicsEstimate | None = None
        self.geometry_error = ""
        self.calibration = CalibrationSession(
            dense_calibration_targets(monitor),
            settle_seconds=0.90,
            # Doubled from 0.45s: offline analysis of recorded live-camera data
            # (docs/RESEARCH_LOG.md, Finding 9) found the RAW gaze angle's noise
            # is temporally correlated over ~250-300ms, not independent, so a
            # 450ms collection window under-benefits from averaging -- P90
            # aggregate dispersion kept falling well past 450ms in the offline
            # test (~30px at 450ms vs ~22px at 1000ms on the one session
            # measured). 0.90s trades a moderate per-target time increase for
            # most of that available reduction before diminishing returns set
            # in further out. Needs end-to-end validation via a fresh
            # calibration + benchmarks.regression_suite comparison, not just
            # this jitter proxy, before treating the improvement as proven.
            collect_seconds=0.90,
            min_samples_per_target=12,
        )
        self._selected_model_name: str | None = None
        self.model_selection_note = ""
        self.adaptive: CalibrationSession | None = None
        self.adaptive_sessions: list[CalibrationSession] = []
        self._consumed_validation_samples: list[CalibrationSample] = []
        self.validation: ValidationSession | None = None
        self.raw_baseline_metrics: CalibrationMetrics | None = None
        self.raw_validation_metrics: CalibrationMetrics | None = None
        self.raw_confirmation_metrics: CalibrationMetrics | None = None
        self.raw_selection_geometry_samples: list[GeometryValidationSample] = []
        self.raw_confirmation_geometry_samples: list[GeometryValidationSample] = []
        self.rejected_raw_confirmation_geometry_samples: list[GeometryValidationSample] = []
        # RAW confirmation is independent of every downstream screen model.
        # Keep a separately transformed copy so the same user observations can
        # select the residual family without another seven-point capture.  The
        # original RAW copy above remains immutable diagnostic evidence.
        self._screen_selection_geometry_samples: list[GeometryValidationSample] = []
        self._raw_foundation_monitor: MonitorGeometry | None = None
        self._raw_confirmation_rollback_attempted = False
        self._rejected_raw_candidate_note = ""
        self._raw_validation_done = False
        self._personal_ray_corrector: RayCorrector | None = None
        self._personal_ray_model_name = ""
        self.geometry_motion: GeometryMotionSession | None = None
        self._automatic_extrinsics_attempted = False
        self._measured_mount_extrinsics_attempted = False
        self._geometry_motion_retry_attempts = 0
        self._geometry_motion_retry_reasons: list[str] = []
        self._automatic_extrinsics_initial_reason = ""
        self._geometry_motion_before_calibration = False
        self.pose_benchmark: PoseRobustnessSession | None = None
        self.pose_refinement_accepted: bool | None = None
        self.pose_refinement_gain = 0.0
        self.pose_refinement_note = ""
        self.pose_data_reuse_note = ""
        self.ray_stabilization_accepted: bool | None = None
        self.ray_stabilization_note = ""
        self._pose_base_model = None
        self._pose_base_metrics = None
        self._pose_base_observations = None
        self._motion_retry_done = False
        self.expression_refinement_accepted: bool | None = None
        self.expression_refinement_note = ""
        self.camera_orientation_estimate: CameraOrientationEstimate | None = None
        self.foundation_estimate: PhysicalAnchorValidation | None = None
        self.screen_foundation_estimate: ScreenAnchorValidation | None = None
        self.foundation_camera = FoundationCaptureSession()
        self.foundation_center = FoundationCaptureSession()
        self.foundation_screen = CalibrationSession(
            geometry_foundation_targets(monitor),
            settle_seconds=0.55,
            collect_seconds=0.45,
            min_samples_per_target=10,
            min_confidence=0.05,
        )
        self._foundation_screen_started = math.nan
        self._foundation_retry_attempts = {"camera": 0, "center": 0, "screen": 0}
        self.camera_orientation_note = ""
        self._last_sequence = -1
        self._mode = "calibration"
        self._adaptive_done = False
        self._rescue_done = False
        self._final_test_active = False
        self._late_drift_done = False
        self._pose_diagnostics: dict[str, object] = {}
        self._target_recheck_attempts: dict[tuple[float, float], int] = {}
        self._instruction_title = self._tr("25-point calibration")
        self._instruction_text = ""
        self._instruction_waiting_for_space = False
        self._instruction_resume_pending = False
        self._original_model = tracker.pipeline.calibration_model()
        get_ray_corrector = getattr(tracker.pipeline, "ray_corrector", None)
        self._original_ray_corrector = get_ray_corrector() if callable(get_ray_corrector) else None
        self._original_monitor = monitor
        self._committed = False
        self._message = self._tr(
            "Look at each target naturally. Small head movements are allowed; avoid only large deliberate turns."
        )
        self.setWindowTitle("OpenGaze - " + ("калибровка" if language == "ru" else "calibration"))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.setStyleSheet("background: #050914;")
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._guarded_tick)

    def _tr(self, text: str) -> str:
        return tr(self.language, text)

    def _geometry_motion_message(self) -> str:
        assert self.geometry_motion is not None
        coverage = self.geometry_motion.coverage_mm
        required = self.geometry_motion.required_extent_mm
        return (
            self._tr(self.geometry_motion.instruction)
            + "; "
            + self._tr("keep looking at the center")
            + (
                f". X {coverage[0]:.0f}/{required[0] * 2.0:.0f} mm, "
                f"Y {coverage[1]:.0f}/{required[1] * 2.0:.0f} mm, "
                f"Z {coverage[2]:.0f}/{required[2] * 2.0:.0f} mm; "
                f"step {self.geometry_motion.step_extent_fraction:.0%}, "
                f"frames {self.geometry_motion.step_sample_count}/"
                f"{self.geometry_motion.required_samples_per_step}; "
                f"status: {self.geometry_motion.status}."
            )
        )

    def _intrinsics_message(self) -> str:
        assert self.intrinsics_session is not None
        yaw, pitch = self.intrinsics_session.coverage_deg
        coverage_x, coverage_y = self.intrinsics_session.image_coverage
        depth = self.intrinsics_session.depth_coverage_mm
        # Two sequential, single-purpose instructions rather than one
        # combined sentence: a combined instruction let rotation alone
        # satisfy the depth requirement often enough (via incidental depth
        # change from rotating) that users completed the capture without
        # ever consciously leaning closer/farther, defeating its purpose.
        if self.intrinsics_session.phase == "rotate":
            instruction = self._tr(
                "Keep looking at the center dot and slowly trace one small circle with your head."
            )
        else:
            instruction = self._tr(
                "Now keep looking at the center dot and lean a little closer to the "
                "screen, then a little farther away."
            )
        return (
            instruction + f" Views {len(self.intrinsics_session.observations)}/"
            f"{self.intrinsics_session.min_samples}, yaw {yaw:.0f}/18 deg, "
            f"pitch {pitch:.0f}/12 deg, image X {coverage_x:.0%}/5%, "
            f"Y {coverage_y:.0%}/4%, depth {depth:.0f}/60 mm."
        )

    @property
    def adaptive_samples(self):
        return [sample for session in self.adaptive_sessions for sample in session.samples]

    @property
    def spatial_samples(self):
        return [
            *self.calibration.samples,
            *self.adaptive_samples,
            *(self.geometry_motion.samples if self.geometry_motion is not None else []),
            *self._consumed_validation_samples,
        ]

    @property
    def all_samples(self):
        pose_samples = (
            [
                *self.pose_benchmark.training_samples,
                *(frame.sample for frame in self.pose_benchmark.held_out_frames),
            ]
            if self.pose_benchmark is not None and self.pose_refinement_accepted is True
            else []
        )
        return [
            *self.spatial_samples,
            *pose_samples,
        ]

    def start(self) -> None:
        # A new calibration must measure the current neural RAW ray. Reusing a
        # previous pose corrector here would fit a second correction on top of
        # the first and make the diagnostic labels dishonest.
        set_ray_corrector = getattr(self.tracker.pipeline, "set_ray_corrector", None)
        if callable(set_ray_corrector):
            set_ray_corrector(None)
        # Never fit a 2D screen mapper on top of a stale mapper. The two
        # physical anchors below operate directly on the neural ray.
        self.tracker.pipeline.set_calibration_model(None)
        # Publish the face measured by a previous run here, before this one
        # captures a single feature, so the whole calibration is solved
        # against one set of anchors. Doing it any later would fit a model on
        # features from a pose that then changed underneath it. Restored in
        # `reject` if the user abandons the run, since the profile still in
        # memory belongs to the anchors that were active before.
        read_face_model = getattr(self.tracker.pipeline, "personal_face_model", None)
        set_face_model = getattr(self.tracker.pipeline, "set_personal_face_model", None)
        if callable(read_face_model) and callable(set_face_model):
            self._original_face_model = read_face_model()
            stored_face = (
                self._face_model_store.load()
                if self._face_model_store and APPLY_MEASURED_FACE_MODEL
                else None
            )
            if stored_face is not None:
                set_face_model(stored_face.model_points)
        # A previously saved candidate must not contaminate a new solve. In
        # automatic mode this is explicitly provisional geometry; in manual
        # mode it is the separately measured mount supplied by the user.
        self.tracker.pipeline.set_screen_geometry(self.monitor, None)
        # solvePnP and ETH-XGaze normalization must consume the same optical
        # model.  With no measured intrinsics both otherwise fall back to a
        # centred fx=fy=max(width, height) guess; that looks plausible at one
        # head pose but creates a large, pose-dependent parallax error.  Obtain
        # a short face-only pinhole estimate before collecting any gaze data.
        # This is deliberately optional: it needs no board or manual numbers,
        # and a rejected estimate leaves the existing approximation untouched.
        if not self.metric_intrinsics_available:
            self.intrinsics_session = AutomaticIntrinsicsSession(timeout_seconds=35.0)
            self._mode = "intrinsics"
            self._show_instruction(
                self._tr("Automatic optical self-calibration"),
                self._tr(
                    "Keep looking at the center dot and slowly trace one small circle "
                    "with your head. This estimates the camera matrix from face "
                    "motion; no calibration board is needed. A second card will ask "
                    "for a different motion partway through."
                ),
            )
        else:
            self._continue_after_intrinsics()
        self._timer.start()
        self.showFullScreen()

    def _continue_after_intrinsics(self) -> None:
        """Start physical anchors after either an accepted estimate or fallback."""
        # Fresh sessions guarantee that frames processed during an atomic
        # optical-model swap cannot leak into the physical anchors.
        self.foundation_camera = FoundationCaptureSession()
        self.foundation_center = FoundationCaptureSession()
        if self.auto_geometry:
            self.foundation_screen = CalibrationSession(
                geometry_foundation_targets(self.monitor),
                settle_seconds=0.55,
                collect_seconds=0.45,
                min_samples_per_target=10,
                min_confidence=0.05,
            )
            self._begin_foundation_screen()
        else:
            self._begin_foundation_camera()

    def _begin_foundation_camera(self) -> None:
        self._mode = "foundation-camera"
        self._show_instruction(
            self._tr("Physical gaze foundation"),
            self._tr(
                "Final physical anchor: when this card disappears, look directly into the camera lens and keep your head natural."
                if self.auto_geometry
                else "Step 1 of 2: when this card disappears, look directly into the camera lens and keep your head natural."
            ),
        )

    def _begin_foundation_screen(self) -> None:
        self._mode = "foundation-screen"
        self._foundation_screen_started = time.monotonic()
        self._show_instruction(
            self._tr("Five-point physical screen foundation"),
            self._tr(
                "Keep your head natural and look at the center and four edge markers. "
                "These five known monitor-plane directions estimate physical camera geometry; "
                "they do not train the residual screen mapper."
            ),
        )

    def _screen_center_foundation_frames(self) -> list[FoundationFrame]:
        center_x = self.monitor.pixel_width * 0.5
        center_y = self.monitor.pixel_height * 0.5
        frames = []
        for sample in self.foundation_screen.samples:
            if abs(sample.target_x - center_x) > 1.0 or abs(sample.target_y - center_y) > 1.0:
                continue
            frames.append(
                FoundationFrame(
                    np.asarray(
                        sample.neural_raw_gaze_origin
                        if sample.neural_raw_gaze_origin is not None
                        else sample.gaze_origin,
                        dtype=np.float64,
                    ).copy(),
                    np.asarray(
                        sample.neural_raw_gaze_direction
                        if sample.neural_raw_gaze_direction is not None
                        else sample.gaze_direction,
                        dtype=np.float64,
                    ).copy(),
                    float(sample.confidence),
                    sample.head_pose_evidence,
                )
            )
        return frames

    @property
    def instruction_active(self) -> bool:
        return self._instruction_waiting_for_space

    def _show_instruction(
        self, title: str, message: str, duration_seconds: float | None = None
    ) -> None:
        del duration_seconds
        self._instruction_title = title
        self._instruction_text = message
        self._instruction_waiting_for_space = True
        self._instruction_resume_pending = True
        self.update()

    def _guarded_tick(self) -> None:
        """Keep a calibration exception from becoming a silent modal freeze."""
        try:
            self._tick()
        except Exception as exc:  # noqa: BLE001 - Qt otherwise only logs callback failures
            self._abort_with_error(
                f"{self._tr('Calibration could not continue')} "
                f"[{self._mode}]: {type(exc).__name__}: {exc}"
            )

    def _tick(self) -> None:
        if self.instruction_active:
            # The camera stays live, but no result is consumed and no
            # calibration state advances while the instruction is visible.
            self.update()
            return
        if self._instruction_resume_pending:
            self._instruction_resume_pending = False
            self._restart_active_settle()
            self.update()
            return
        result = self.tracker.latest_result(self._last_sequence)
        if result is not None:
            self._last_sequence = result.sequence
        if self._mode == "intrinsics":
            assert self.intrinsics_session is not None
            previous_phase = self.intrinsics_session.phase
            self.intrinsics_session.update(result)
            self._message = self._intrinsics_message()
            if self.intrinsics_session.complete or self.intrinsics_session.timed_out:
                self._finish_automatic_intrinsics()
            elif self.intrinsics_session.phase != previous_phase:
                # A live text swap under a continuously-running capture was not
                # a clear enough signal that a distinct new motion was being
                # asked for -- the user reported completing the whole capture
                # by rotating alone, never consciously leaning, because the
                # instruction just kept counting up under their existing
                # motion. A dedicated card that pauses capture and requires
                # Space, matching how geometry-motion and the physical
                # foundation steps already announce each new required motion,
                # makes the two motions unmistakably separate actions.
                self._show_instruction(
                    self._tr("Automatic optical self-calibration"),
                    self._tr(
                        "Now keep looking at the center dot and lean a little closer to the "
                        "screen, then a little farther away."
                    ),
                )
        elif self._mode == "foundation-screen":
            self.foundation_screen.update(result)
            if (
                math.isfinite(self._foundation_screen_started)
                and time.monotonic() - self._foundation_screen_started > 45.0
            ):
                self._abort_with_error(
                    self._tr("Physical foundation failed")
                    + ": "
                    + self._tr(
                        "five-point screen capture timed out; gaze samples did not complete all markers"
                    )
                )
                return
            if self.foundation_screen.phase is CollectionPhase.COMPLETE:
                self.foundation_center.frames[:] = self._screen_center_foundation_frames()
                self.foundation_center.complete = True
                if self.foundation_camera.complete:
                    self._finish_physical_foundation()
                else:
                    self._begin_foundation_camera()
        elif self._mode == "foundation-camera":
            self.foundation_camera.update(result)
            if self.foundation_camera.timed_out:
                self._abort_with_error(
                    self._tr("Physical foundation failed")
                    + f": {self.foundation_camera.failure_reason}"
                )
                return
            if self.foundation_camera.complete:
                if (
                    self.auto_geometry
                    and self.foundation_screen.phase is CollectionPhase.COMPLETE
                    or self.foundation_center.complete
                ):
                    self._finish_physical_foundation()
                else:
                    self._mode = "foundation-center"
                    self._show_instruction(
                        self._tr("Physical gaze foundation"),
                        self._tr(
                            "Step 2 of 2: face the monitor straight, keep your head still, and look at the dot in the exact center of the screen."
                        ),
                    )
        elif self._mode == "foundation-center":
            self.foundation_center.update(result)
            if self.foundation_center.timed_out:
                self._abort_with_error(
                    self._tr("Physical foundation failed")
                    + f": {self.foundation_center.failure_reason}"
                )
                return
            if self.foundation_center.complete:
                self._finish_physical_foundation()
        elif self._mode in ("calibration", "adaptive"):
            session = self.calibration if self._mode == "calibration" else self.adaptive
            assert session is not None
            session.update(result)
            if session.phase is CollectionPhase.COMPLETE:
                self._fit_and_begin_validation()
        elif self._mode == "geometry-motion":
            assert self.geometry_motion is not None
            previous_step = self.geometry_motion.step_key
            self.geometry_motion.update(result)
            self._message = self._geometry_motion_message()
            if self.geometry_motion.complete or self.geometry_motion.timed_out:
                self._finish_automatic_extrinsics()
            elif self.geometry_motion.step_key != previous_step:
                self._show_instruction(
                    self._tr("Automatic camera geometry"),
                    self._tr(
                        "Return your head to a comfortable neutral position, read the next movement, then press Space."
                    )
                    + "\n\n"
                    + self._tr(self.geometry_motion.instruction),
                )
        elif self._mode in {
            "validation",
            "raw-validation-selection",
            "raw-validation-confirmation",
        }:
            assert self.validation is not None
            self.validation.update(result)
            if self.validation.complete:
                if self._mode.startswith("raw-validation-"):
                    self._finish_raw_validation()
                else:
                    self._finish_validation()
        elif self._mode == "pose":
            assert self.pose_benchmark is not None
            previous_step = self.pose_benchmark.step_index
            self.pose_benchmark.update(result)
            if self.language == "ru":
                instruction = self._tr(self.pose_benchmark.step.instruction)
                if result is None:
                    self._message = instruction
                else:
                    accepted = self.pose_benchmark.accepts_result(result)
                    if self.pose_benchmark.step.key == "eyes-wide" and not accepted:
                        state = self._tr("open your eyes wider")
                    elif self.pose_benchmark.step.key == "mouth-move" and not accepted:
                        state = self._tr("move your lips more clearly")
                    elif (
                        self.pose_benchmark.step.key
                        in {
                            "shift-left",
                            "shift-right",
                            "shift-up",
                            "shift-down",
                            "near",
                            "far",
                        }
                        and not accepted
                    ):
                        state = self._tr("move farther without turning")
                    elif (
                        self.pose_benchmark.step.key in {"tilt-left", "tilt-right"} and not accepted
                    ):
                        state = self._tr("tip farther without turning")
                    elif accepted and self.pose_benchmark._motion_extent_fraction() < 1.0:
                        state = self._tr("continue moving smoothly farther")
                    else:
                        state = self._tr("pose detected" if accepted else "move a little farther")
                    neutral_yaw, neutral_pitch = self.pose_benchmark.neutral_pose or (0.0, 0.0)
                    translation = ""
                    if self.pose_benchmark.step.key in {
                        "shift-left",
                        "shift-right",
                        "shift-up",
                        "shift-down",
                        "near",
                        "far",
                    }:
                        relative = self.pose_benchmark.relative_translation_mm(result)
                        translation = f", X {relative[0]:+.0f} мм, Y {relative[1]:+.0f} мм"
                    if translation:
                        translation += f", Z {relative[2]:+.0f} мм"
                    if self.pose_benchmark.step.key in {"tilt-left", "tilt-right"}:
                        neutral_roll = self.pose_benchmark.neutral_roll or 0.0
                        translation = f", крен {result.head_pose.roll - neutral_roll:+.1f}°"
                    self._message = (
                        f"{instruction} Относительный поворот "
                        f"{result.head_pose.yaw - neutral_yaw:+.1f}°, наклон "
                        f"{result.head_pose.pitch - neutral_pitch:+.1f}°{translation} — {state}. "
                        f"Кадры {len(self.pose_benchmark._points)}/{self.pose_benchmark.min_samples}, "
                        f"амплитуда {self.pose_benchmark._motion_extent_fraction():.0%}; "
                        f"статус: {self.pose_benchmark.capture_status}."
                    )
            else:
                self._message = self.pose_benchmark.feedback(result)
            if self.pose_benchmark.complete:
                self._finish_pose_benchmark()
            elif self.pose_benchmark.step_index != previous_step:
                # Every physical direction gets its own explicit Space-gated
                # card.  Advancing silently inside a multi-leg manoeuvre let a
                # returning head be interpreted as the opposite requested
                # direction and could lock the yaw convention backwards.
                self._message = self._tr(self.pose_benchmark.step.instruction)
                activity = (
                    self._tr("Eye-expression robustness")
                    if self.pose_benchmark.maneuver_key == "eyes"
                    else self._tr("Mouth-expression robustness")
                    if self.pose_benchmark.maneuver_key == "mouth"
                    else self._tr("Head-tilt robustness")
                    if self.pose_benchmark.maneuver_key == "roll"
                    else self._tr("Head-translation robustness")
                    if self.pose_benchmark.maneuver_key.startswith("translate-")
                    else self._tr("Neutral reference")
                    if self.pose_benchmark.maneuver_key == "neutral"
                    else self._tr("Head-pose robustness")
                )
                self._show_instruction(
                    activity,
                    self._message,
                )
        self.update()

    def _restart_active_settle(self) -> None:
        now = time.monotonic()
        if self._mode == "intrinsics" and self.intrinsics_session is not None:
            self.intrinsics_session.restart_settle(now)
        elif self._mode == "foundation-screen":
            self.foundation_screen.restart_settle(now)
            self._foundation_screen_started = now
        elif self._mode == "foundation-camera":
            self.foundation_camera.restart_settle(now)
        elif self._mode == "foundation-center":
            self.foundation_center.restart_settle(now)
        elif self._mode == "calibration":
            self.calibration.restart_settle(now)
        elif self._mode == "adaptive" and self.adaptive is not None:
            self.adaptive.restart_settle(now)
        elif self._mode == "geometry-motion" and self.geometry_motion is not None:
            self.geometry_motion.restart_settle(now)
        elif (
            self._mode in {"validation", "raw-validation-selection", "raw-validation-confirmation"}
            and self.validation is not None
        ):
            self.validation.restart_settle(now)
        elif self._mode == "pose" and self.pose_benchmark is not None:
            self.pose_benchmark.restart_settle(now)

    def _personal_face_scale_known(self) -> bool:
        """Whether a direct geometric face-scale measurement is already active.

        See camera_extrinsics.py:estimate_camera_extrinsics's
        personal_face_scale_known parameter: when this is true, that solver
        skips its own, strictly worse, gaze-residual-based scale refit.
        """
        intrinsics = self.tracker.pipeline.camera_intrinsics()
        return intrinsics is not None and intrinsics.face_scale != 1.0

    def _finish_automatic_intrinsics(self) -> None:
        assert self.intrinsics_session is not None
        try:
            if self.intrinsics_session.timed_out:
                raise ValueError(self.intrinsics_session.failure_reason)
            estimate = estimate_automatic_intrinsics(
                self.intrinsics_session.observations,
                self.camera_index,
            )
            # The lens is the same every calibration; the solver's answer is
            # not. Pool this camera's accepted estimates so a quantity that
            # scales the whole metric geometry stops moving 26% between
            # sittings (docs/RESEARCH_LOG.md).
            pooled = estimate.intrinsics
            try:
                self.camera_calibration_store.record_automatic_estimate(estimate.intrinsics)
                pooled = self.camera_calibration_store.pooled_automatic(estimate.intrinsics)
            except (OSError, ValueError, KeyError, TypeError):
                pooled = estimate.intrinsics
            estimate = replace(estimate, intrinsics=pooled)
            self.tracker.pipeline.set_camera_intrinsics(estimate.intrinsics)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.automatic_intrinsics_estimate = None
            self.metric_intrinsics_available = False
            self.intrinsics_note = (
                f"{self._tr('Automatic intrinsics rejected')}: {exc}. "
                f"{self._tr('The previous approximate optical model remains active; calibration continues and every RAW quality gate still applies.')}"
            )
        else:
            self.automatic_intrinsics_estimate = estimate
            self.metric_intrinsics_available = True
            matrix = estimate.intrinsics.matrix
            self.intrinsics_note = (
                f"{self._tr('Automatic pinhole intrinsics accepted')}: "
                f"fx/fy {matrix[0, 0]:.1f}/{matrix[1, 1]:.1f} px, "
                f"cx/cy {matrix[0, 2]:.1f}/{matrix[1, 2]:.1f} px, "
                f"RMS/P95 {estimate.rms_px:.2f}/{estimate.p95_view_rms_px:.2f} px, "
                f"holdout P95 {estimate.cross_holdout_p95_px:.2f} px, "
                f"split focal {estimate.split_focal_difference_relative:.1%}, "
                f"principal uncertainty {estimate.principal_point_uncertainty_px:.1f} px, "
                f"confidence {estimate.confidence:.2f}. "
                f"{self._pooled_focal_note(estimate.intrinsics)}"
                f"{self._tr('Lens distortion was not observable from the central face and remains explicitly zero.')}"
            )
        self._continue_after_intrinsics()

    def _pooled_focal_note(self, intrinsics) -> str:
        """Say when the reported focal length came from more than this sitting."""
        history = self.camera_calibration_store.automatic_history_length(intrinsics)
        if history < 3:
            return ""
        return (
            f"{self._tr('Focal length pooled across this camera')}: "
            f"{history} {self._tr('accepted estimates')}. "
        )

    def _finish_physical_foundation(self) -> None:
        try:
            screen_estimate = None
            if self.auto_geometry:
                screen_estimate = validate_screen_anchor_capture(self.foundation_screen.samples)
                self.foundation_screen.samples[:] = list(screen_estimate.samples)
                self.foundation_center.frames[:] = self._screen_center_foundation_frames()
            estimate = validate_physical_anchor_capture(
                self.foundation_camera.frames,
                self.foundation_center.frames,
            )
        except PhysicalAnchorQualityError as exc:
            anchor = "screen" if self.auto_geometry and exc.anchor == "center" else exc.anchor
            attempts = self._foundation_retry_attempts[anchor] + 1
            self._foundation_retry_attempts[anchor] = attempts
            if attempts > 2:
                self._abort_with_error(self._tr("Physical foundation failed") + f": {exc}")
                return
            if anchor == "camera":
                self.foundation_camera = FoundationCaptureSession()
                self._mode = "foundation-camera"
                instruction = self._tr(
                    "Repeat the camera anchor: look directly into the lens and keep your head still."
                )
            elif anchor == "screen":
                self.foundation_screen = CalibrationSession(
                    geometry_foundation_targets(self.monitor),
                    settle_seconds=0.55,
                    collect_seconds=0.45,
                    min_samples_per_target=10,
                    min_confidence=0.05,
                )
                self.foundation_center = FoundationCaptureSession()
                self._foundation_screen_started = time.monotonic()
                self._mode = "foundation-screen"
                instruction = self._tr(
                    "Repeat the five screen anchors; keep each fixation stable before following the next marker."
                )
            else:
                self.foundation_center = FoundationCaptureSession()
                self._mode = "foundation-center"
                instruction = self._tr(
                    "Repeat the screen-center anchor: face the monitor straight, look at the dot, and keep your head still."
                )
            self._message = f"{instruction}\n\n{exc}"
            self._show_instruction(self._tr("Anchor recheck"), self._message)
            return
        except ValueError as exc:
            self._abort_with_error(self._tr("Physical foundation failed") + f": {exc}")
            return
        self.foundation_estimate = estimate
        self.screen_foundation_estimate = screen_estimate
        # Keep only robust measured anchor frames. Camera pose and gaze bias
        # remain untouched until the later jointly observable solve.
        self.foundation_camera.frames[:] = list(estimate.camera_frames)
        self.foundation_center.frames[:] = list(estimate.center_frames)
        preliminary_note = ""
        if self.auto_geometry:
            try:
                preliminary = estimate_camera_extrinsics(
                    (),
                    self.foundation_camera.frames,
                    self.foundation_center.frames,
                    self.monitor,
                    camera_anchor_mm=None,
                    screen_anchor_samples=self.foundation_screen.samples,
                    personal_face_scale_known=self._personal_face_scale_known(),
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                self.geometry_error = str(exc)
                self._automatic_extrinsics_initial_reason = self.geometry_error
                preliminary_note = (
                    " Five-point angular foundation accepted, but absolute XYZ "
                    "needs measured head parallax before it can be trusted: "
                    f"{self.geometry_error}."
                )
            else:
                preliminary = self._with_optics_provenance(preliminary)
                self.extrinsics_estimate = preliminary
                self.monitor = preliminary.monitor
                self._reproject_captured_data_for_geometry()
                self.geometry_error = ""
                self._automatic_extrinsics_initial_reason = ""
                preliminary_note = (
                    f" Five-point preliminary camera solve: XYZ "
                    f"{self.monitor.camera_offset_mm[0]:+.1f}/"
                    f"{self.monitor.camera_offset_mm[1]:+.1f}/"
                    f"{self.monitor.camera_offset_mm[2]:+.1f} mm; residual "
                    f"{preliminary.residual_median_mm:.1f}/"
                    f"{preliminary.residual_p95_mm:.1f} mm; split translation "
                    f"{preliminary.split_translation_mm:.1f} mm; confidence "
                    f"{preliminary.confidence:.2f}. XYZ remains preliminary until "
                    "the independent parallax stage agrees."
                )
        self.tracker.pipeline.set_screen_geometry(self.monitor, None)
        screen_note = (
            ""
            if screen_estimate is None
            else (
                f" Five-screen-anchor field accepted: {screen_estimate.target_count} targets, "
                f"dispersion median/P95 {screen_estimate.median_dispersion_deg:.2f}/"
                f"{screen_estimate.p95_dispersion_deg:.2f} deg, temporal P95 "
                f"{screen_estimate.p95_temporal_drift_deg:.2f} deg."
            )
        )
        self.camera_orientation_note = (
            f"{self._tr('Two physical anchor captures accepted')}: "
            f"dispersion camera/center {estimate.camera_dispersion_deg:.2f}/"
            f"{estimate.center_dispersion_deg:.2f} deg; temporal drift "
            f"{estimate.camera_temporal_drift_deg:.2f}/"
            f"{estimate.center_temporal_drift_deg:.2f} deg; measured separation "
            f"{estimate.measured_separation_deg:.1f} deg. "
            f"{self._tr('Five-point physical geometry is active before residual calibration.' if self.auto_geometry else 'Bias and camera geometry are deferred to the joint observable solve.')}"
            f"{screen_note}"
            f"{preliminary_note}"
        )
        if self.auto_geometry:
            # Five stationary target directions constrain the angular field,
            # but they do not by themselves provide a repeatable metric camera
            # translation on real neural rays.  Collect labelled X/Y/Z eye-
            # origin parallax now, before any residual screen model exists, so
            # that screen calibration can never absorb an extrinsics error.
            self._geometry_motion_before_calibration = True
            if not self._begin_automatic_extrinsics_if_needed():
                self._abort_with_error(
                    self._tr("Automatic camera geometry was rejected")
                    + ": automatic parallax collection did not start"
                )
            return
        self.geometry_error = ""
        self._mode = "calibration"
        self._message = self._tr(
            "Look at each target naturally. The dot now waits before collecting samples."
        )
        self._show_instruction(self._tr("25-point calibration"), self._message)

    def _fit_and_begin_validation(self) -> None:
        if self._begin_target_recheck_if_needed():
            return
        if self._begin_automatic_extrinsics_if_needed():
            return
        if not self._fit_measured_mount_extrinsics_if_needed():
            return
        if not self._raw_validation_done:
            self.tracker.pipeline.set_calibration_model(None)
            self.validation = ValidationSession(
                validation_targets(self.monitor),
                settle_seconds=0.60,
                collect_seconds=0.45,
                min_samples_per_target=10,
                use_raw_projection=True,
            )
            self._mode = "raw-validation-selection"
            self._message = self._tr(
                "Independent RAW check: these points cannot train the screen residual."
            )
            self._show_instruction(self._tr("RAW physical-ray validation"), self._message)
            return
        try:
            samples = self.all_samples
            features, targets, weights = stack_training_data(samples)
            physical_factories = stabilized_screen_factories()
            model_name = (
                self._selected_model_name
                if self._selected_model_name in physical_factories
                else "ray-local"
            )
            self._model = physical_factories[model_name]()
            self._model.fit(features, targets, weights)
            self.tracker.pipeline.set_calibration_model(self._model)
            if not self._adaptive_done and self._reuse_raw_confirmation_for_screen_selection():
                return
            targets = (
                rescue_validation_targets(self.monitor)
                if self._rescue_done
                else (
                    final_validation_targets(self.monitor)
                    if self._adaptive_done
                    else rescue_validation_targets(self.monitor)
                )
            )
            self.validation = ValidationSession(
                targets,
                settle_seconds=0.60,
                collect_seconds=0.45,
                min_samples_per_target=10,
            )
            self._mode = "validation"
            self._message = self._tr("Accuracy check: keep looking at the center of each target.")
            self._show_instruction(self._tr("Independent validation"), self._message)
        except (ValueError, RuntimeError) as exc:
            self._abort_with_error(str(exc))

    def _fit_measured_mount_extrinsics_if_needed(self) -> bool:
        """Recover orientation, personal scale and bias around measured XYZ.

        Manual mode supplies a physical translation constraint, not a complete
        camera transform.  The previous state machine reset scale/bias at the
        start of calibration but never performed the promised joint solve,
        leaving later millimetre thresholds in raw solvePnP units.
        """
        if self.auto_geometry or self._measured_mount_extrinsics_attempted:
            return True
        self._measured_mount_extrinsics_attempted = True
        if self.physical_camera_anchor_mm is None:
            self.geometry_error = "measured camera mount XYZ is unavailable"
            self._abort_with_error(self.geometry_error)
            return False
        screen_samples = [
            *self.foundation_screen.samples,
            *self.calibration.samples,
            *self.adaptive_samples,
            *self._consumed_validation_samples,
        ]
        if not screen_samples:
            self.geometry_error = "measured-mount geometry has no physical screen observations"
            self._abort_with_error(self.geometry_error)
            return False
        try:
            estimate = estimate_camera_extrinsics(
                screen_samples,
                self.foundation_camera.frames,
                self.foundation_center.frames,
                self.monitor,
                camera_anchor_mm=self.physical_camera_anchor_mm,
                screen_anchor_samples=screen_samples,
                personal_face_scale_known=self._personal_face_scale_known(),
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.geometry_error = str(exc)
            self._abort_with_error(
                "Measured-mount camera geometry was rejected before RAW validation: "
                f"{self.geometry_error}"
            )
            return False
        estimate = self._with_optics_provenance(estimate)
        self._accept_automatic_extrinsics(estimate, reused_natural_motion=True)
        self.tracker.pipeline.set_screen_geometry(self.monitor, None)
        self.geometry_error = ""
        return True

    def _begin_automatic_extrinsics_if_needed(self) -> bool:
        if self._automatic_extrinsics_attempted or not self.auto_geometry:
            return False
        # Unlabelled calibration motion cannot separate physical camera pitch
        # from a systematic gaze error.  It remains useful for translation and
        # scale after the axes are measured, but it is never allowed to define
        # those axes.  Four short opposite translations provide the missing
        # physical constraints without assuming an eye height.
        self.geometry_motion = GeometryMotionSession(self.monitor)
        self._mode = "geometry-motion"
        self._message = self._geometry_motion_message()
        self._show_instruction(
            self._tr("Automatic camera geometry"),
            self._tr(
                "Keep looking at the center. The app will guide short X/Y/depth head translations without turning. Collection stops automatically when camera translation and scale are observable."
            )
            + "\n\n"
            + self._tr(self.geometry_motion.instruction),
        )
        return True

    def _with_optics_provenance(
        self, estimate: CameraExtrinsicsEstimate
    ) -> CameraExtrinsicsEstimate:
        """Mark geometry inferred from approximate rather than calibrated optics."""
        if self.metric_intrinsics_available:
            return estimate
        monitor = replace(
            estimate.monitor,
            camera_geometry_source=f"{estimate.monitor.camera_geometry_source}-approximate-optics",
        )
        return replace(
            estimate,
            monitor=monitor,
            position_source=f"{estimate.position_source}-approximate-optics",
        )

    def _accept_automatic_extrinsics(
        self,
        estimate: CameraExtrinsicsEstimate,
        *,
        reused_natural_motion: bool,
    ) -> None:
        self.extrinsics_estimate = estimate
        self.monitor = estimate.monitor
        # Calibration frames were captured under the fallback transform. Keep
        # their measured camera-space rays, but recompute every derived
        # raw-intersection feature in the newly measured frame.
        self._reproject_captured_data_for_geometry()
        yaw, pitch, roll = self.monitor.camera_rotation_deg
        center_distances = [
            float(np.linalg.norm(frame.origin))
            for frame in self.foundation_center.frames
            if np.asarray(frame.origin).shape == (3,) and np.all(np.isfinite(frame.origin))
        ]
        raw_eye_distance_mm = (
            float(np.median(center_distances)) if center_distances else float("nan")
        )
        metric_eye_distance_mm = raw_eye_distance_mm * self.monitor.camera_origin_scale
        reuse_note = (
            " Natural calibration motion was sufficient; the dedicated parallax step was skipped."
            if reused_natural_motion
            else ""
        )
        initial_note = (
            f" Initial natural-motion solve required more data: "
            f"{self._automatic_extrinsics_initial_reason}."
            if not reused_natural_motion and self._automatic_extrinsics_initial_reason
            else ""
        )
        position_note = f" Position source: {estimate.position_source}."
        if not self.metric_intrinsics_available:
            position_note += (
                " Lens intrinsics were not separately calibrated; the active pinhole model "
                "was used only as an initialization and absolute millimetre geometry is not "
                "claimed. Independent RAW gaze validation remains mandatory."
            )
        retry_note = (
            ""
            if not self._geometry_motion_retry_reasons
            else (
                f" Guided motion recaptured {len(self._geometry_motion_retry_reasons)} "
                "time(s) after an axis-quality rejection; only the accepted capture was fitted."
            )
        )
        if estimate.unconstrained_translation_mm is not None and math.isfinite(
            estimate.anchor_disagreement_mm
        ):
            candidate = estimate.unconstrained_translation_mm
            position_note += (
                " Free-XYZ diagnostic candidate "
                f"{candidate[0]:+.1f}/{candidate[1]:+.1f}/{candidate[2]:+.1f} mm "
                f"disagreed with the mount by {estimate.anchor_disagreement_mm:.1f} mm "
                "and was not applied."
            )
        acceptance_label = self._tr(
            "Automatic camera extrinsics accepted"
            if self.auto_geometry
            else "Measured-mount camera extrinsics accepted"
        )
        self.camera_orientation_note = (
            f"{acceptance_label}: "
            f"XYZ {self.monitor.camera_offset_mm[0]:+.1f}, "
            f"{self.monitor.camera_offset_mm[1]:+.1f}, "
            f"{self.monitor.camera_offset_mm[2]:+.1f} mm; "
            f"yaw/pitch/roll {yaw:+.1f}/{pitch:+.1f}/{roll:+.1f} deg; "
            f"personal metric scale {self.monitor.camera_origin_scale:.3f}; "
            f"camera-eye distance RAW/metric "
            f"{raw_eye_distance_mm:.0f}/{metric_eye_distance_mm:.0f} mm; "
            f"residual {estimate.residual_median_mm:.1f}/"
            f"{estimate.residual_p95_mm:.1f} mm; "
            f"split {estimate.split_translation_mm:.1f} mm/"
            f"{estimate.split_rotation_deg:.1f} deg/"
            f"{estimate.split_scale_relative:.1%} scale; "
            f"guided-axis check {estimate.guided_axis_disagreement_deg:.1f} deg; "
            f"confidence {estimate.confidence:.2f}; "
            f"observations {estimate.observation_count - estimate.center_observation_count - estimate.screen_anchor_observation_count} "
            f"guided-center + {estimate.screen_anchor_observation_count} five-anchor + "
            f"{estimate.center_observation_count} anchor-center + "
            f"{estimate.lens_observation_count} lens."
            f"{position_note}"
            f"{retry_note}{reuse_note}{initial_note}"
        )

    def _finish_automatic_extrinsics(self) -> None:
        assert self.geometry_motion is not None
        before_calibration = self._geometry_motion_before_calibration
        self._automatic_extrinsics_attempted = True
        try:
            if self.geometry_motion.timed_out:
                raise ValueError(self.geometry_motion.failure_reason)
            estimate = estimate_camera_extrinsics(
                self.spatial_samples,
                self.foundation_camera.frames,
                self.foundation_center.frames,
                self.monitor,
                camera_anchor_mm=self.physical_camera_anchor_mm,
                screen_anchor_samples=self.foundation_screen.samples,
                personal_face_scale_known=self._personal_face_scale_known(),
            )
            estimate = self._with_optics_provenance(estimate)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.geometry_error = str(exc)
            guided_capture_error = any(
                marker in self.geometry_error
                for marker in (
                    "guided head translations",
                    "guided camera-axis motion",
                    "guided camera axes",
                )
            )
            if (
                before_calibration
                and guided_capture_error
                and self._geometry_motion_retry_attempts < 2
            ):
                self._geometry_motion_retry_attempts += 1
                self._geometry_motion_retry_reasons.append(self.geometry_error)
                self._automatic_extrinsics_attempted = False
                self.geometry_motion = GeometryMotionSession(self.monitor)
                self._mode = "geometry-motion"
                self._message = self._geometry_motion_message()
                self._show_instruction(
                    self._tr("Automatic camera geometry"),
                    self._tr(
                        "The previous trajectory did not provide independent camera axes. "
                        "The guided movement will be collected again; no manual geometry was substituted."
                    )
                    + f"\n\n{self.geometry_error}\n\n"
                    + self._tr(
                        "Return your head to a comfortable neutral position, read the next movement, then press Space."
                    ),
                )
                return
            self._abort_with_error(
                self._tr("Automatic camera geometry was rejected")
                + f": {self.geometry_error}. "
                + self._tr(
                    "No manual XYZ was substituted. Retry the guided motion or select Manual mode."
                )
            )
            return
        else:
            self._accept_automatic_extrinsics(estimate, reused_natural_motion=False)
        self.tracker.pipeline.set_screen_geometry(self.monitor, None)
        self._geometry_motion_before_calibration = False
        if before_calibration:
            self._mode = "calibration"
            self._message = self._tr(
                "Look at each target naturally. The dot now waits before collecting samples."
            )
            self._show_instruction(self._tr("25-point calibration"), self._message)
            return
        self._mode = "calibration"
        self._fit_and_begin_validation()

    def _finish_raw_validation(self) -> None:
        assert self.validation is not None
        if self._mode == "raw-validation-selection":
            baseline = calculate_validation_metrics(
                self.validation.observations, self.monitor, self.all_samples
            )
            self.raw_selection_geometry_samples = list(self.validation.geometry_samples)
            self.raw_baseline_metrics = baseline
            # Preserve the independently validated physical foundation before
            # any personal camera-space candidate removes its bias rotation.
            # A fresh confirmation failure must be able to restore this exact
            # measured state rather than aborting or inventing a replacement.
            self._raw_foundation_monitor = self.monitor
            self._raw_confirmation_rollback_attempted = False
            self._rejected_raw_candidate_note = ""
            personal_monitor, fitted_candidates = fit_personal_ray_candidates(
                self.spatial_samples,
                self.validation.geometry_samples,
                self.foundation_camera.frames,
                self.foundation_center.frames,
                self.monitor,
            )
            candidates = []
            for fitted in fitted_candidates:
                metrics = calculate_validation_metrics(
                    fitted.validation.observations,
                    personal_monitor,
                    self.all_samples,
                )
                score = (
                    metrics.median_error_px
                    + 0.35 * metrics.p95_error_px
                    + 0.10 * metrics.mean_error_px
                )
                candidates.append((score, metrics, fitted.corrector, fitted.name))
            use_foundation = not candidates
            if candidates:
                _, selected_metrics, selected, selected_name = min(
                    candidates,
                    key=lambda item: (item[0], item[1].p95_error_px, item[1].median_error_px),
                )
                baseline_score = baseline.median_error_px + 0.35 * baseline.p95_error_px
                selected_score = (
                    selected_metrics.median_error_px + 0.35 * selected_metrics.p95_error_px
                )
                use_foundation = selected_score >= baseline_score * (
                    1.0 - RAW_REQUIRED_SCORE_GAIN
                ) or selected_metrics.p95_error_px > baseline.p95_error_px * (
                    1.0 + RAW_P95_SELECTION_TOLERANCE
                )
            if use_foundation:
                if (
                    baseline.median_error_px > self._RAW_MEDIAN_LIMIT_PX
                    or baseline.p95_error_px > self._RAW_P95_LIMIT_PX
                ):
                    self._fail_physical_calibration(
                        self._tr(
                            "Neither the two-anchor foundation nor personal camera-space calibration passed the independent RAW holdout."
                        )
                    )
                    return
                # Automatic rollback: retain the simpler two-anchor physical
                # foundation when the richer model does not generalize.
                self._personal_ray_corrector = None
                self._personal_ray_model_name = "two-anchor-foundation"
                self.raw_validation_metrics = baseline
            else:
                self._personal_ray_corrector = selected
                self._personal_ray_model_name = selected_name
                self.raw_validation_metrics = selected_metrics
                # The fitted corrector now owns personal angular calibration.
                # Leaving the two-anchor matrix in MonitorGeometry would apply
                # it twice and make the 3D labels dishonest.
                self.monitor = personal_monitor
                self.tracker.pipeline.set_screen_geometry(self.monitor, None)
                self.tracker.pipeline.set_ray_corrector(selected)
            self.validation = ValidationSession(
                final_validation_targets(self.monitor),
                settle_seconds=0.60,
                collect_seconds=0.45,
                min_samples_per_target=10,
                use_raw_projection=True,
                preserve_neural_raw_ray=True,
            )
            self._mode = "raw-validation-confirmation"
            self._message = self._tr(
                "Fresh RAW confirmation: failure here rolls the camera-space model back."
            )
            self._show_instruction(self._tr("RAW physical-ray confirmation"), self._message)
            return

        confirmation = calculate_validation_metrics(
            self.validation.observations, self.monitor, self.all_samples
        )
        self.raw_confirmation_geometry_samples = list(self.validation.geometry_samples)
        self.raw_confirmation_metrics = confirmation
        selection = self.raw_validation_metrics
        assert selection is not None
        if (
            confirmation.median_error_px > self._RAW_MEDIAN_LIMIT_PX
            or confirmation.p95_error_px > self._RAW_P95_LIMIT_PX
            or confirmation.p95_error_px > selection.p95_error_px * RAW_CONFIRMATION_P95_RATIO
        ):
            if (
                self._personal_ray_corrector is not None
                and not self._raw_confirmation_rollback_attempted
                and self._raw_foundation_monitor is not None
                and self.raw_baseline_metrics is not None
            ):
                rejected_name = self._personal_ray_model_name or "personal camera-space model"
                self._rejected_raw_candidate_note = (
                    f"{rejected_name} rejected by fresh RAW confirmation: "
                    f"selection {selection.median_error_px:.0f}/"
                    f"{selection.p95_error_px:.0f} px, confirmation "
                    f"{confirmation.median_error_px:.0f}/"
                    f"{confirmation.p95_error_px:.0f} px."
                )
                self.rejected_raw_confirmation_geometry_samples = (
                    self.raw_confirmation_geometry_samples
                )
                self.raw_confirmation_geometry_samples = []
                self._raw_confirmation_rollback_attempted = True
                self._personal_ray_corrector = None
                self._personal_ray_model_name = "two-anchor-foundation"
                self.raw_validation_metrics = self.raw_baseline_metrics
                self.monitor = self._raw_foundation_monitor
                self.tracker.pipeline.set_screen_geometry(self.monitor, None)
                self.tracker.pipeline.set_ray_corrector(None)
                self.validation = ValidationSession(
                    final_validation_targets(self.monitor),
                    settle_seconds=0.60,
                    collect_seconds=0.45,
                    min_samples_per_target=10,
                    use_raw_projection=True,
                    preserve_neural_raw_ray=True,
                )
                self._mode = "raw-validation-confirmation"
                self._message = self._tr(
                    "The personal RAW model was rejected. Confirm the restored two-anchor physical foundation."
                )
                self._show_instruction(self._tr("RAW physical-ray rollback check"), self._message)
                return
            reasons = []
            if confirmation.median_error_px > self._RAW_MEDIAN_LIMIT_PX:
                reasons.append(
                    f"median {confirmation.median_error_px:.0f} > "
                    f"{self._RAW_MEDIAN_LIMIT_PX:.0f} px"
                )
            if confirmation.p95_error_px > self._RAW_P95_LIMIT_PX:
                reasons.append(
                    f"P95 {confirmation.p95_error_px:.0f} > {self._RAW_P95_LIMIT_PX:.0f} px"
                )
            repeatability_limit = selection.p95_error_px * RAW_CONFIRMATION_P95_RATIO
            if confirmation.p95_error_px > repeatability_limit:
                reasons.append(
                    f"P95 repeatability {confirmation.p95_error_px:.0f} > "
                    f"{repeatability_limit:.0f} px (selection P95 "
                    f"{selection.p95_error_px:.0f} px)"
                )
            self._fail_physical_calibration(
                self._tr("RAW confirmation failed")
                + ": "
                + "; ".join(reasons)
                + ". "
                + self._tr(
                    "Residual screen calibration was not allowed to hide the geometry error."
                )
            )
            return
        if self._personal_ray_corrector is not None:
            self._apply_ray_corrector_to_captured_data(self._personal_ray_corrector)
        # `raw_confirmation_geometry_samples` intentionally retains the
        # measured neural RAW rays for replay.  The active validation session
        # has just been re-expressed through the accepted personal corrector
        # and is therefore the correct input to the downstream screen model.
        self._screen_selection_geometry_samples = list(self.validation.geometry_samples)
        self._raw_validation_done = True
        self.ray_stabilization_note = (
            (self._rejected_raw_candidate_note + " " if self._rejected_raw_candidate_note else "")
            + f"{self._tr('Independent RAW physical ray accepted')}: "
            f"{self._personal_ray_model_name or 'foundation'}; "
            f"selection {selection.median_error_px:.0f}/{selection.p95_error_px:.0f} px, "
            f"confirmation {confirmation.median_error_px:.0f}/"
            f"{confirmation.p95_error_px:.0f} px."
        )
        self._fit_and_begin_validation()

    def _reuse_raw_confirmation_for_screen_selection(self) -> bool:
        """Use accepted RAW confirmation as the downstream screen holdout.

        The physical-ray candidate has already been frozen before these frames
        are admitted here.  No screen model has fitted them, and the later
        nine-point report remains untouched, so this removes duplicate user
        work without weakening either validation boundary.
        """
        samples = list(self._screen_selection_geometry_samples)
        if self._model is None or not samples:
            return False
        targets_by_key: dict[tuple[float, float, str], CalibrationTarget] = {}
        for sample in samples:
            key = (float(sample.target.x), float(sample.target.y), sample.target.region)
            targets_by_key.setdefault(key, sample.target)
        if len(targets_by_key) < 5:
            return False
        observations = observations_for_model(samples, self._model)
        if len(observations) < 5:
            return False
        session = ValidationSession(tuple(targets_by_key.values()))
        session.geometry_samples = samples
        session.observations = observations
        session.target_index = len(session.targets)
        session.settling = False
        session.complete = True
        self.validation = session
        self._mode = "validation"
        self._finish_validation()
        self.model_selection_note += " " + self._tr(
            "Accepted RAW confirmation was reused as the independent screen-model holdout."
        )
        return True

    def _fail_physical_calibration(self, message: str) -> None:
        self._abort_with_error(message)

    def _abort_with_error(self, message: str) -> None:
        """Close the always-on-top modal before its parent shows the error."""
        self._timer.stop()
        self.hide()
        self.reject()
        self.failed.emit(message)

    def _begin_target_recheck_if_needed(self) -> bool:
        suspects = suspect_fixation_targets(self.all_samples, self.monitor)
        retryable = []
        for target in suspects:
            key = (round(target.x, 4), round(target.y, 4))
            if self._target_recheck_attempts.get(key, 0) < 2:
                retryable.append(target)
        if not retryable:
            return False
        keys = {(round(target.x, 4), round(target.y, 4)) for target in retryable}
        for session in (self.calibration, *self.adaptive_sessions):
            session.samples[:] = [
                sample
                for sample in session.samples
                if (round(sample.target_x, 4), round(sample.target_y, 4)) not in keys
            ]
        for key in keys:
            self._target_recheck_attempts[key] = self._target_recheck_attempts.get(key, 0) + 1
        self.adaptive = CalibrationSession(
            tuple(retryable),
            settle_seconds=0.55,
            collect_seconds=0.90,
            min_samples_per_target=12,
            neutral_pose=self.calibration.neutral_pose,
        )
        self.adaptive_sessions.append(self.adaptive)
        self._mode = "adaptive"
        self._message = self._tr(
            "One or more fixations were inconsistent and will be measured again."
        )
        self._show_instruction(self._tr("Fixation recheck"), self._message)
        return True

    def _finish_validation(self) -> None:
        assert self.validation is not None
        if self._final_test_active:
            self._finish_untouched_final_test()
            return
        if not self._adaptive_done:
            # Cross-validation screens candidates using only calibration dots.
            # Lock the actual family on the first untouched seven-point set;
            # only afterwards may its worst regions enter adaptive training.
            try:
                selection = select_model_on_independent_holdout(
                    self.all_samples,
                    self.validation.geometry_samples,
                    self.monitor,
                    factories=stabilized_screen_factories(),
                    comparisons=getattr(self._model, "comparison_results", ()),
                )
                self._selected_model_name = selection.name
                self._model = selection.model
                self.validation.observations = selection.observations
                self.tracker.pipeline.set_calibration_model(self._model)
                self.model_selection_note = (
                    f"Independent holdout selected {selection.name}: "
                    f"median {selection.metrics.median_error_px:.0f} px, "
                    f"P95 {selection.metrics.p95_error_px:.0f} px."
                )
            except (ValueError, RuntimeError):
                self._selected_model_name = "ray-local"
            # The former 9-point + adaptive + rescue chain repeatedly showed
            # different dots for almost a minute and still left large holes
            # between anchors. The primary pass is now a dense 25-point grid;
            # this seven-point holdout only locks the family. A final grid
            # remains untouched for the accuracy report.
            self._adaptive_done = True
            self._validation_metrics = calculate_validation_metrics(
                self.validation.observations, self.monitor, self.all_samples
            )
            self._apply_global_bias_refinement()
            adaptive_targets = select_adaptive_targets(
                self.validation.observations,
                self.monitor,
                max_points=7,
            )
            if adaptive_targets:
                self.adaptive = CalibrationSession(
                    adaptive_targets,
                    settle_seconds=0.45,
                    collect_seconds=0.75,
                    min_samples_per_target=12,
                    neutral_pose=self.calibration.neutral_pose,
                )
                self.adaptive_sessions.append(self.adaptive)
                self._mode = "adaptive"
                self._message = self._tr(
                    "Independent validation found weak regions. Re-measure only these points before the fresh holdout."
                )
                self._show_instruction(self._tr("Adaptive precision pass"), self._message)
                return
            self._begin_pose_benchmark()
            return
        # The first holdout chooses a family before adaptive points exist. Once
        # those weak regions have been collected, choose again on the second
        # holdout. A later final pass remains untouched for reporting.
        geometry_samples = getattr(self.validation, "geometry_samples", None)
        if not self._rescue_done and geometry_samples:
            try:
                selection = select_model_on_independent_holdout(
                    self.all_samples,
                    geometry_samples,
                    self.monitor,
                    factories=stabilized_screen_factories(),
                    comparisons=getattr(self._model, "comparison_results", ()),
                )
                previous_name = self._selected_model_name
                self._selected_model_name = selection.name
                self._model = selection.model
                self.validation.observations = selection.observations
                self.tracker.pipeline.set_calibration_model(self._model)
                self.model_selection_note += (
                    f" Adaptive holdout selected {selection.name}"
                    f" (was {previous_name or 'unset'}): median "
                    f"{selection.metrics.median_error_px:.0f} px, "
                    f"P95 {selection.metrics.p95_error_px:.0f} px."
                )
            except (ValueError, RuntimeError):
                pass
        current_metrics = calculate_validation_metrics(
            self.validation.observations, self.monitor, self.all_samples
        )
        if (
            self._adaptive_done
            and not self._rescue_done
            and needs_precision_rescue(current_metrics)
        ):
            targets = select_adaptive_targets(
                self.validation.observations, self.monitor, max_points=5
            )
            if targets:
                self._rescue_done = True
                self.adaptive = CalibrationSession(
                    targets,
                    settle_seconds=0.30,
                    collect_seconds=0.80,
                    min_samples_per_target=10,
                    neutral_pose=self.calibration.neutral_pose,
                )
                self.adaptive_sessions.append(self.adaptive)
                self._mode = "adaptive"
                self._message = self._tr(
                    "One extra static pass will refine the remaining inaccurate regions."
                )
                self._show_instruction(self._tr("Precision rescue"), self._message)
                return
        self._validation_metrics = current_metrics
        self._apply_global_bias_refinement()
        self._begin_pose_benchmark()

    def _begin_pose_benchmark(self) -> None:
        # Head-pose leakage is a separate physical failure mode. Keep its
        # correction and bidirectional rollback gate; the collection UX is
        # optimized independently from the algorithm.
        reusable_translation = (
            self.geometry_motion.samples
            if self.geometry_motion is not None and self.geometry_motion.complete
            else ()
        )
        self.pose_benchmark = PoseRobustnessSession(
            self.monitor,
            prior_center_motion_samples=reusable_translation,
        )
        if self.pose_benchmark.reused_center_motion_count:
            self.pose_data_reuse_note = (
                f"{self._tr('Reused prior center-motion frames for pose training')}: "
                f"{self.pose_benchmark.reused_center_motion_count}. "
                f"{self._tr('Reverse translation passes remain independent validation.')}"
            )
        self._mode = "pose"
        self._message = self._tr(self.pose_benchmark.maneuver_instruction)
        self._show_instruction(
            self._tr("Neutral reference"),
            self._message,
        )

    def _cross_validated_screen_bias(
        self,
        geometry_samples,
        base_model,
        *,
        min_offset_px: float,
        max_offset_px: float,
        max_dispersion_px: float,
    ):
        """Fit a rigid screen-space offset from a held-out split of one
        capture, so its reported improvement is never measured on the same
        data the offset was derived from.

        Both call sites below used to fit the offset from `validation.
        observations` and then "confirm" it improved `validation.
        geometry_samples` -- the same underlying capture reprojected through
        the candidate model, not independent data (docs/RESEARCH_LOG.md).
        Mirrors the bidirectional fit-on-one-half/confirm-on-the-other
        pattern already used for ray stabilization and head-pose refinement
        in this file: only returns an offset (fit on the full sample set,
        for the most data-efficient final estimate) once each half's own
        offset demonstrably improves the *other* half's held-out data.
        """

        def fit_offset(observations):
            if len(observations) < 4:
                return None
            residuals = np.asarray(
                [
                    [obs.target.x - obs.predicted_x, obs.target.y - obs.predicted_y]
                    for obs in observations
                ],
                dtype=np.float64,
            )
            offset = np.median(residuals, axis=0)
            dispersion = float(np.median(np.linalg.norm(residuals - offset, axis=1)))
            size = float(np.linalg.norm(offset))
            if not min_offset_px <= size <= max_offset_px or dispersion > max_dispersion_px:
                return None
            return offset

        def improves(offset, eval_samples, baseline_observations):
            if not baseline_observations:
                return False
            baseline_metrics = calculate_validation_metrics(
                baseline_observations, self.monitor, self.all_samples
            )
            candidate = ScreenBiasCalibrationModel(base_model, offset)
            candidate_observations = observations_for_model(eval_samples, candidate)
            if not candidate_observations:
                return False
            candidate_metrics = calculate_validation_metrics(
                candidate_observations, self.monitor, self.all_samples
            )
            baseline_score = baseline_metrics.median_error_px + 0.25 * baseline_metrics.p95_error_px
            candidate_score = (
                candidate_metrics.median_error_px + 0.25 * candidate_metrics.p95_error_px
            )
            return not (
                candidate_score > baseline_score * 0.82
                or candidate_metrics.p95_error_px > baseline_metrics.p95_error_px
            )

        fold_a = geometry_samples[0::2]
        fold_b = geometry_samples[1::2]
        obs_a = observations_for_model(fold_a, base_model)
        obs_b = observations_for_model(fold_b, base_model)
        offset_a = fit_offset(obs_a)
        offset_b = fit_offset(obs_b)
        if offset_a is None or offset_b is None:
            return None
        if not (improves(offset_a, fold_b, obs_b) and improves(offset_b, fold_a, obs_a)):
            return None
        return fit_offset(observations_for_model(geometry_samples, base_model))

    def _apply_global_bias_refinement(self) -> None:
        """Remove a repeatable session-wide offset, cross-validated on a
        held-out split of the same capture."""
        assert self.validation is not None
        if not hasattr(self._model, "predict"):
            return
        offset = self._cross_validated_screen_bias(
            self.validation.geometry_samples,
            self._model,
            min_offset_px=8.0,
            max_offset_px=180.0,
            max_dispersion_px=85.0,
        )
        if offset is None:
            return
        candidate = ScreenBiasCalibrationModel(self._model, offset)
        candidate_observations = observations_for_model(self.validation.geometry_samples, candidate)
        if not candidate_observations:
            return
        candidate_metrics = calculate_validation_metrics(
            candidate_observations,
            self.monitor,
            self.all_samples,
        )
        baseline_score = (
            self._validation_metrics.median_error_px + 0.25 * self._validation_metrics.p95_error_px
        )
        candidate_score = candidate_metrics.median_error_px + 0.25 * candidate_metrics.p95_error_px
        if (
            candidate_score > baseline_score * 0.82
            or candidate_metrics.p95_error_px > self._validation_metrics.p95_error_px
        ):
            return
        self._model = candidate
        self.validation.observations = candidate_observations
        self._validation_metrics = candidate_metrics
        self.tracker.pipeline.set_calibration_model(candidate)
        self.model_selection_note += (
            f" {self._tr('Systematic held-out bias corrected')}: "
            f"X {offset[0]:+.0f}, Y {offset[1]:+.0f} px."
        )

    def _finish_pose_benchmark(self) -> None:
        assert self.pose_benchmark is not None
        assert self.validation is not None
        if self._pose_base_model is None:
            self._estimate_camera_orientation()
            self._decide_ray_stabilization()
            if self.ray_stabilization_accepted:
                geometry_before_position_fit = self.monitor
                self._evaluate_camera_offset()
                if (
                    self.geometry_evaluation is not None
                    and self.geometry_evaluation.accepted
                    and not self._refit_ray_stabilization_after_geometry()
                ):
                    # Geometry and ray stabilization are one coupled system.
                    # Never retain a new lens pose with a ray correction fitted
                    # in the old coordinate frame.
                    self.monitor = geometry_before_position_fit
                    self.tracker.pipeline.set_screen_geometry(self.monitor, self._model)
                    self.geometry_evaluation = None
                    self.geometry_error = self._tr(
                        "Camera position was rejected because physical ray stabilization was not repeatable after the change."
                    )
            self._decide_expression_refinement()
            self._decide_mouth_refinement()
            self._pose_base_model = self._model
            self._pose_base_metrics = self._validation_metrics
            self._pose_base_observations = list(self.validation.observations)
        else:
            self._model = self._pose_base_model
            self._validation_metrics = self._pose_base_metrics
            self.validation.observations = list(self._pose_base_observations)
            self.pose_refinement_accepted = None
            self.tracker.pipeline.set_calibration_model(self._model)
        # Ray stabilization and screen-space head correction used to be
        # either/or: accepting the physical-ray fix skipped this step entirely,
        # to avoid stacking two corrections for one physical cause. Measurement
        # on a real session (docs/RESEARCH_LOG.md) shows the ray fix leaves a
        # large pose-dependent residual behind -- 459 -> 59 px on its own
        # centre metric, yet still +50/+33 px of yaw-driven drift on the
        # left/right pose steps -- so the skip was leaving a real error
        # unaddressed rather than preventing a redundant one.
        #
        # Running both is safe here specifically because
        # _apply_ray_corrector_to_captured_data re-projects the pose-benchmark
        # frames through the accepted corrector, so _decide_pose_refinement
        # fits the post-stabilization *residual* rather than stale
        # pre-correction features. Its own bidirectional gate
        # (should_accept_pose_refinement) then rejects the candidate unless it
        # improves both passes without a spatial regression, so a genuinely
        # redundant second correction still cannot reach the model.
        errors, pose_drifts = self._decide_pose_refinement()
        retry_candidates = {
            key: error
            for key, error in errors.items()
            if key not in {"center", "eyes-wide", "mouth-move"} and math.isfinite(error)
        }
        if not self.ray_stabilization_accepted and not self._motion_retry_done and retry_candidates:
            worst_key, worst_error = max(retry_candidates.items(), key=lambda item: item[1])
            if worst_error > 45.0:
                self._motion_retry_done = True
                self.pose_benchmark.schedule_retry(worst_key)
                self._message = self._tr(
                    "One motion direction remained inaccurate. Repeat only this direction."
                )
                self._show_instruction(
                    self._tr("Motion precision rescue"),
                    f"{self._message}\n\n{self._tr(self.pose_benchmark.step.instruction)}",
                )
                return
        if not self.ray_stabilization_accepted:
            self._evaluate_camera_offset()
        pose_frames = [
            *self.pose_benchmark.training_frames,
            *self.pose_benchmark.held_out_frames,
        ]
        yaw_coverage, pitch_coverage, roll_coverage = pose_coverage_degrees(pose_frames)
        translation_x, translation_y, translation_z = translation_coverage_mm(
            pose_frames, self.monitor.camera_origin_scale
        )
        expression_errors, expression_drift = expression_metrics_for_model(
            self.pose_benchmark.held_out_frames,
            self._model,
            self.pose_benchmark.target,
        )
        mouth_errors, mouth_drift = mouth_metrics_for_model(
            self.pose_benchmark.held_out_frames,
            self._model,
            self.pose_benchmark.target,
        )
        self._pose_diagnostics = {
            "yaw_coverage_deg": max(self._validation_metrics.yaw_coverage_deg, yaw_coverage),
            "pitch_coverage_deg": max(self._validation_metrics.pitch_coverage_deg, pitch_coverage),
            "roll_coverage_deg": max(self._validation_metrics.roll_coverage_deg, roll_coverage),
            "pose_center_error_px": errors.get("center", math.nan),
            "pose_left_error_px": errors.get("left", math.nan),
            "pose_right_error_px": errors.get("right", math.nan),
            "pose_up_error_px": errors.get("up", math.nan),
            "pose_down_error_px": errors.get("down", math.nan),
            "pose_tilt_left_error_px": errors.get("tilt-left", math.nan),
            "pose_tilt_right_error_px": errors.get("tilt-right", math.nan),
            "translation_left_error_px": errors.get("shift-left", math.nan),
            "translation_right_error_px": errors.get("shift-right", math.nan),
            "translation_up_error_px": errors.get("shift-up", math.nan),
            "translation_down_error_px": errors.get("shift-down", math.nan),
            "translation_near_error_px": errors.get("near", math.nan),
            "translation_far_error_px": errors.get("far", math.nan),
            "translation_max_drift_px": max(
                (
                    value
                    for key, value in pose_drifts.items()
                    if key.startswith("shift-") or key in {"near", "far"}
                ),
                default=math.nan,
            ),
            "translation_coverage_x_mm": translation_x,
            "translation_coverage_y_mm": translation_y,
            "translation_coverage_z_mm": translation_z,
            "pose_max_drift_px": max(pose_drifts.values()) if pose_drifts else math.nan,
            "expression_normal_error_px": expression_errors.get("center", math.nan),
            "expression_wide_error_px": expression_errors.get("eyes-wide", math.nan),
            "expression_drift_px": expression_drift,
            "mouth_neutral_error_px": mouth_errors.get("center", math.nan),
            "mouth_move_error_px": mouth_errors.get("mouth-move", math.nan),
            "mouth_expression_drift_px": mouth_drift,
        }
        self._measure_personal_face_model()
        self.validation = ValidationSession(
            untouched_final_test_targets(self.monitor),
            settle_seconds=0.60,
            collect_seconds=0.45,
            min_samples_per_target=10,
        )
        self._final_test_active = True
        self._mode = "validation"
        self._message = self._tr(
            "Final untouched accuracy test: no result from this pass will tune the model."
        )
        self._show_instruction(self._tr("Final accuracy test"), self._message)

    def _measure_personal_face_model(self) -> None:
        """Fit this user's rigid solvePnP anchors from the pose stage's frames.

        The measurement is stored but deliberately *not* applied to this
        session. Changing the anchors changes every head pose, so it changes
        every gaze normalization crop and every calibration feature derived
        from one -- and this session's model was fitted under the old anchors.
        Publishing here would leave the model scoring features it was never
        trained on, which is exactly the mismatch the benchmark would then
        report as a regression. It takes effect at the next calibration, which
        captures its features under the new anchors from the start.

        The pose stage is the right source: it is the only part of the
        protocol that deliberately swings every axis, and anchors are only
        separable from pose when the head actually turns. Landmark pixels do
        not depend on the anchors, so the fit always solves from the canonical
        mesh regardless of which anchors are currently active.
        """
        assert self.pose_benchmark is not None
        if self._face_model_store is None:
            return
        intrinsics = self.tracker.pipeline.camera_intrinsics()
        if intrinsics is None:
            return
        evidence = [
            frame.sample.head_pose_evidence
            for frame in (
                *self.pose_benchmark.training_frames,
                *self.pose_benchmark.held_out_frames,
            )
            if frame.sample.head_pose_evidence is not None
        ]
        if not evidence:
            return
        width, height = evidence[0].frame_size_px
        scaled = intrinsics.scaled(int(width), int(height))
        points = np.asarray([item.landmark_points_px for item in evidence], dtype=np.float64)
        try:
            measured = personalize_rigid_anchors(points, scaled.matrix, scaled.distortion)
        except ValueError:
            measured = None
        if measured is None:
            return
        self._face_model_store.save(measured)
        self.personal_face_model = measured
        self.face_model_note = (
            self._tr("Your face was measured for head-pose solving.")
            + f" {self._tr('Landmark fit error')}: "
            + f"{measured.reprojection_before_px:.2f} -> {measured.reprojection_after_px:.2f} px."
            + f" {self._tr('Measured for diagnostics only; head-pose solving still uses the standard face.')}"
        )

    def _correct_sample_features(
        self,
        features: np.ndarray,
        origin: np.ndarray,
        direction: np.ndarray,
        corrector: RayCorrector,
        previous: PoseConsistentRayCorrector | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if previous is None:
            corrected_ray = corrector.correct_feature_ray(
                features,
                GazeRay(np.asarray(origin, dtype=np.float64), direction),
            )
            corrected_origin = np.asarray(corrected_ray.origin, dtype=np.float64)
            corrected_direction = np.asarray(corrected_ray.direction, dtype=np.float64)
        else:
            if not isinstance(corrector, PoseConsistentRayCorrector):
                raise TypeError("only a pose corrector can replace a pose correction")
            state = np.asarray(features, dtype=np.float64)[
                [
                    FEATURE_NAMES.index("head_yaw"),
                    FEATURE_NAMES.index("head_pitch"),
                    FEATURE_NAMES.index("face_center_x_normalized"),
                    FEATURE_NAMES.index("face_center_y_normalized"),
                ]
            ]
            corrected_origin = np.asarray(origin, dtype=np.float64)
            corrected_direction = corrector.replace_correction(direction, state, previous)
        corrected_features = np.asarray(features, dtype=np.float64).copy()
        pitch, yaw = gaze_vector_to_angles(corrected_direction)
        corrected_features[FEATURE_NAMES.index("gaze_yaw")] = math.degrees(yaw)
        corrected_features[FEATURE_NAMES.index("gaze_pitch")] = math.degrees(pitch)
        for name, value in zip(
            ("gaze_vector_x", "gaze_vector_y", "gaze_vector_z"),
            corrected_direction,
            strict=True,
        ):
            corrected_features[FEATURE_NAMES.index(name)] = float(value)
        hit = intersect_gaze_ray_with_monitor(
            GazeRay(corrected_origin, corrected_direction), self.monitor
        )
        corrected_features[FEATURE_NAMES.index("raw_screen_x_normalized")] = (
            hit.raw_x / self.monitor.pixel_width
        )
        corrected_features[FEATURE_NAMES.index("raw_screen_y_normalized")] = (
            hit.raw_y / self.monitor.pixel_height
        )
        return corrected_features, corrected_origin, corrected_direction

    def _apply_ray_corrector_to_captured_data(
        self,
        corrector: RayCorrector,
        previous: PoseConsistentRayCorrector | None = None,
    ) -> None:
        def calibration_sample(sample):
            features, origin, direction = self._correct_sample_features(
                sample.features,
                sample.gaze_origin,
                sample.gaze_direction,
                corrector,
                previous,
            )
            return replace(
                sample,
                features=features,
                gaze_origin=origin,
                gaze_direction=direction,
            )

        def pose_frame(frame):
            return replace(frame, sample=calibration_sample(frame.sample))

        self.calibration.samples[:] = [
            calibration_sample(sample) for sample in self.calibration.samples
        ]
        for session in self.adaptive_sessions:
            session.samples[:] = [calibration_sample(sample) for sample in session.samples]
        if self.geometry_motion is not None:
            self.geometry_motion.samples[:] = [
                calibration_sample(sample) for sample in self.geometry_motion.samples
            ]
        self._consumed_validation_samples[:] = [
            calibration_sample(sample) for sample in self._consumed_validation_samples
        ]
        if self.validation is not None:
            self.validation.geometry_samples[:] = [
                replace(
                    sample,
                    features=values[0],
                    gaze_origin=values[1],
                    gaze_direction=values[2],
                )
                for sample in self.validation.geometry_samples
                for values in [
                    self._correct_sample_features(
                        sample.features,
                        sample.gaze_origin,
                        sample.gaze_direction,
                        corrector,
                        previous,
                    )
                ]
            ]
        if self.pose_benchmark is not None:
            self.pose_benchmark.training_frames[:] = [
                pose_frame(frame) for frame in self.pose_benchmark.training_frames
            ]
            self.pose_benchmark.held_out_frames[:] = [
                pose_frame(frame) for frame in self.pose_benchmark.held_out_frames
            ]
            self.pose_benchmark.training_samples[:] = [
                frame.sample for frame in self.pose_benchmark.training_frames
            ]

    def _reproject_captured_data_for_geometry(self) -> None:
        """Re-express raw-intersection features after a geometry update."""

        def calibration_sample(sample):
            return replace(
                sample,
                features=features_for_monitor(
                    sample.features,
                    sample.gaze_origin,
                    sample.gaze_direction,
                    self.monitor,
                ),
            )

        def pose_frame(frame):
            return replace(frame, sample=calibration_sample(frame.sample))

        self.calibration.samples[:] = [
            calibration_sample(sample) for sample in self.calibration.samples
        ]
        for session in self.adaptive_sessions:
            session.samples[:] = [calibration_sample(sample) for sample in session.samples]
        if self.geometry_motion is not None:
            self.geometry_motion.samples[:] = [
                calibration_sample(sample) for sample in self.geometry_motion.samples
            ]
        self._consumed_validation_samples[:] = [
            calibration_sample(sample) for sample in self._consumed_validation_samples
        ]
        if self.validation is not None:
            self.validation.geometry_samples[:] = [
                replace(
                    sample,
                    features=features_for_monitor(
                        sample.features,
                        sample.gaze_origin,
                        sample.gaze_direction,
                        self.monitor,
                    ),
                )
                for sample in self.validation.geometry_samples
            ]
        if self.pose_benchmark is not None:
            self.pose_benchmark.training_frames[:] = [
                pose_frame(frame) for frame in self.pose_benchmark.training_frames
            ]
            self.pose_benchmark.held_out_frames[:] = [
                pose_frame(frame) for frame in self.pose_benchmark.held_out_frames
            ]
            self.pose_benchmark.training_samples[:] = [
                frame.sample for frame in self.pose_benchmark.training_frames
            ]

    def _stabilized_holdout_regression_px(self, corrector: RayCorrector) -> float | None:
        """How much static accuracy the stabilization would cost, per target.

        `_decide_ray_stabilization` judges a candidate only on how much
        pose-dependent spread it removes from the held-centre motion frames.
        That says nothing about ordinary static accuracy, which the stage can
        move because every spatial sample is re-expressed through the
        corrected ray and the screen mapper is refitted on the result.
        Replaying that refit here, against the holdout the mapper has not yet
        consumed, makes the trade visible before it is committed.

        The comparison is *paired*: both models score the same 7-9 targets, so
        the answer is the median per-target change rather than the difference
        of two separately summarized scores. On this holdout size that matters
        -- bootstrapping the recorded sessions puts the 10-90% sampling band
        of an unpaired median ratio at 0.22 against 0.09 paired, and the P95
        of nine points moves by a factor of 1.45 on resampling alone, so a
        5% unpaired P95 tolerance was rejecting good candidates at random
        (docs/RESEARCH_LOG.md).

        Returns None when there is nothing independent left to measure
        against, in which case the caller keeps the motion-only decision.
        """
        if self.validation is None or self._consumed_validation_samples:
            return None

        def corrected(sample):
            features, origin, direction = self._correct_sample_features(
                sample.features, sample.gaze_origin, sample.gaze_direction, corrector
            )
            return replace(sample, features=features, gaze_origin=origin, gaze_direction=direction)

        spatial = [corrected(sample) for sample in self.spatial_samples]
        holdout = [corrected(sample) for sample in self.validation.geometry_samples]
        if len(spatial) < 20 or len(holdout) < 15:
            return None
        candidates = stabilized_screen_factories()
        name = (
            self._selected_model_name if self._selected_model_name in candidates else "ray-affine"
        )
        features, targets, weights = stack_training_data(spatial)
        model = candidates[name]()
        try:
            model.fit(features, targets, weights)
            observations = observations_for_model(holdout, model)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return None
        if len(observations) < 5:
            return None
        changes = paired_holdout_error_changes(self.validation.observations, observations)
        if changes.size < 5:
            return None
        return float(np.median(changes))

    def _reselect_screen_model_after_ray_update(self) -> None:
        """Select the 2D mapper again after its physical inputs have changed."""
        assert self.validation is not None
        spatial_samples = self.spatial_samples
        candidates = stabilized_screen_factories()
        # A coupled camera-geometry update may call this method again. By that
        # point the selection holdout has already been consumed, so only refit
        # the locked family; never pretend to select on training data.
        if self._consumed_validation_samples:
            selected_name = (
                self._selected_model_name
                if self._selected_model_name in candidates
                else "ray-affine"
            )
            features, targets, weights = stack_training_data(spatial_samples)
            self._selected_model_name = selected_name
            self._model = candidates[selected_name]()
            self._model.fit(features, targets, weights)
            self.tracker.pipeline.set_calibration_model(self._model)
            return
        selected_metrics = None
        try:
            selection = select_model_on_independent_holdout(
                spatial_samples,
                self.validation.geometry_samples,
                self.monitor,
                factories=candidates,
                comparisons=getattr(self._model, "comparison_results", ()),
            )
            previous_name = self._selected_model_name
            self._selected_model_name = selection.name
            # This holdout has completed its only model-selection job. Consume
            # it only after the family is locked, then refit that family on all
            # labeled spatial points. The later nine-point final test remains
            # untouched and is the only accuracy number reported to the user.
            consumed = self._validation_as_calibration_samples(self.validation.geometry_samples)
            self._consumed_validation_samples.extend(consumed)
            finalized_samples = [*spatial_samples, *consumed]
            features, targets, weights = stack_training_data(finalized_samples)
            self._model = candidates[selection.name]()
            self._model.fit(features, targets, weights)
            self.validation.observations = selection.observations
            selected_metrics = selection.metrics
            self.model_selection_note += (
                f" {self._tr('Screen model reselected after physical-ray stabilization')}: "
                f"{selection.name} (was {previous_name or 'unset'}), "
                f"median {selection.metrics.median_error_px:.0f} px, "
                f"P95 {selection.metrics.p95_error_px:.0f} px, "
                f"stability P90 {selection.stability_p90_px:.0f} px."
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            features, targets, weights = stack_training_data(spatial_samples)
            self._selected_model_name = "ray-affine"
            self._model = candidates[self._selected_model_name]()
            self._model.fit(features, targets, weights)
            self.validation.observations = observations_for_model(
                self.validation.geometry_samples, self._model
            )
        if selected_metrics is not None:
            # Keep the pre-consumption holdout score as the safety baseline.
            # Rescoring a model on points it now fits would be optimistic.
            self._validation_metrics = selected_metrics
        else:
            self._validation_metrics = calculate_validation_metrics(
                self.validation.observations,
                self.monitor,
                spatial_samples,
            )
        self.tracker.pipeline.set_calibration_model(self._model)

    @staticmethod
    def _validation_as_calibration_samples(
        samples: list[GeometryValidationSample],
    ) -> list[CalibrationSample]:
        converted: list[CalibrationSample] = []
        yaw = FEATURE_NAMES.index("head_yaw")
        pitch = FEATURE_NAMES.index("head_pitch")
        roll = FEATURE_NAMES.index("head_roll")
        distance = FEATURE_NAMES.index("head_z")
        for sample in samples:
            features = np.asarray(sample.features, dtype=np.float64)
            if features.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(features)):
                continue
            converted.append(
                CalibrationSample(
                    features.copy(),
                    float(sample.target.x),
                    float(sample.target.y),
                    max(float(sample.confidence), 0.05),
                    float(sample.confidence),
                    float(features[yaw]),
                    float(features[pitch]),
                    float(features[roll]),
                    float(features[distance]),
                    np.asarray(sample.gaze_origin, dtype=np.float64).copy(),
                    np.asarray(sample.gaze_direction, dtype=np.float64).copy(),
                    (
                        None
                        if sample.neural_raw_gaze_origin is None
                        else np.asarray(sample.neural_raw_gaze_origin, dtype=np.float64).copy()
                    ),
                    (
                        None
                        if sample.neural_raw_gaze_direction is None
                        else np.asarray(sample.neural_raw_gaze_direction, dtype=np.float64).copy()
                    ),
                    sample.head_pose_evidence,
                )
            )
        return converted

    def _refit_ray_stabilization_after_geometry(self) -> bool:
        """Re-solve the physical ray after an accepted lens-geometry change."""
        assert self.pose_benchmark is not None
        assert self.validation is not None
        previous = self.tracker.pipeline.ray_corrector()
        if previous is None:
            return False
        session = self.pose_benchmark
        try:
            forward = PoseConsistentRayCorrector.fit_from_frames(
                session.training_frames, self.monitor
            )
            reverse = PoseConsistentRayCorrector.fit_from_frames(
                session.held_out_frames, self.monitor
            )
            previous_training = PoseConsistentRayCorrector.center_error_metrics(
                session.training_frames, self.monitor, previous
            )
            previous_selection = PoseConsistentRayCorrector.center_error_metrics(
                session.held_out_frames, self.monitor, previous
            )
            forward_selection = PoseConsistentRayCorrector.center_error_metrics(
                session.held_out_frames, self.monitor, forward
            )
            reverse_training = PoseConsistentRayCorrector.center_error_metrics(
                session.training_frames, self.monitor, reverse
            )
            if any(
                candidate[0] > max(120.0, baseline[0] * 1.05)
                or candidate[1] > max(240.0, baseline[1] * 1.05)
                or candidate[2] > max(190.0, baseline[2] * 1.05)
                or candidate[1] > 180.0
                or candidate[2] > 140.0
                for baseline, candidate in (
                    (previous_selection, forward_selection),
                    (previous_training, reverse_training),
                )
            ):
                return False
            combined = PoseConsistentRayCorrector.fit_from_frames(
                [*session.training_frames, *session.held_out_frames], self.monitor
            )
            combined_training = PoseConsistentRayCorrector.center_error_metrics(
                session.training_frames, self.monitor, combined
            )
            combined_selection = PoseConsistentRayCorrector.center_error_metrics(
                session.held_out_frames, self.monitor, combined
            )
            cross_max = max(forward_selection[2], reverse_training[2])
            if (
                max(combined_training[2], combined_selection[2]) > cross_max * 1.05
                or max(combined_training[1], combined_selection[1])
                > max(forward_selection[1], reverse_training[1]) * 1.10
            ):
                return False
            self._apply_ray_corrector_to_captured_data(combined, previous)
            self.tracker.pipeline.set_ray_corrector(combined)
            self._reselect_screen_model_after_ray_update()
            self.ray_stabilization_note += " " + self._tr(
                "Physical ray was refitted after the accepted camera-position update."
            )
            return True
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return False

    def _decide_ray_stabilization(self) -> None:
        assert self.pose_benchmark is not None
        assert self.validation is not None
        session = self.pose_benchmark
        try:
            baseline_training = PoseConsistentRayCorrector.center_error_metrics(
                session.training_frames, self.monitor, use_preserved_raw=False
            )
            baseline_selection = PoseConsistentRayCorrector.center_error_metrics(
                session.held_out_frames, self.monitor, use_preserved_raw=False
            )
            accepted_gains = []
            for gain in (1.0, 0.75, 0.50, 0.25):
                forward = PoseConsistentRayCorrector.fit_from_frames(
                    session.training_frames,
                    self.monitor,
                    gain=gain,
                    use_preserved_raw=False,
                )
                reverse = PoseConsistentRayCorrector.fit_from_frames(
                    session.held_out_frames,
                    self.monitor,
                    gain=gain,
                    use_preserved_raw=False,
                )
                forward_metrics = PoseConsistentRayCorrector.center_error_metrics(
                    session.held_out_frames,
                    self.monitor,
                    forward,
                    use_preserved_raw=False,
                )
                reverse_metrics = PoseConsistentRayCorrector.center_error_metrics(
                    session.training_frames,
                    self.monitor,
                    reverse,
                    use_preserved_raw=False,
                )
                cross_safe = all(
                    stabilization_is_safe(
                        baseline[:3],
                        candidate[:3],
                        required_gain=self._MODEL_REQUIRED_GAIN,
                        regression_tolerance=self._MODEL_REGRESSION_TOLERANCE,
                        p95_limit_px=self._POSE_P95_LIMIT_PX,
                        stage_limit_px=self._POSE_STAGE_LIMIT_PX,
                    )
                    for baseline, candidate in (
                        (baseline_selection, forward_metrics),
                        (baseline_training, reverse_metrics),
                    )
                )
                if cross_safe:
                    score = max(forward_metrics[2], reverse_metrics[2]) + 0.35 * max(
                        forward_metrics[1], reverse_metrics[1]
                    )
                    # Prefer the weaker correction when cross-pass scores are
                    # effectively tied; it extrapolates more conservatively.
                    accepted_gains.append((score, gain, forward_metrics, reverse_metrics))
            if not accepted_gains:
                raise ValueError("ray correction did not generalize in both directions")
            best_score = min(item[0] for item in accepted_gains)
            _, selected_gain, forward_selection, reverse_training = min(
                (item for item in accepted_gains if item[0] <= best_score * 1.03 + 1.0),
                key=lambda item: item[1],
            )
            combined = PoseConsistentRayCorrector.fit_from_frames(
                [*session.training_frames, *session.held_out_frames],
                self.monitor,
                gain=selected_gain,
                use_preserved_raw=False,
            )
            combined_training = PoseConsistentRayCorrector.center_error_metrics(
                session.training_frames,
                self.monitor,
                combined,
                use_preserved_raw=False,
            )
            combined_selection = PoseConsistentRayCorrector.center_error_metrics(
                session.held_out_frames,
                self.monitor,
                combined,
                use_preserved_raw=False,
            )
            cross_max = max(forward_selection[2], reverse_training[2])
            if (
                max(combined_training[2], combined_selection[2]) > cross_max * 1.05
                or max(combined_training[1], combined_selection[1])
                > max(forward_selection[1], reverse_training[1]) * 1.10
            ):
                raise ValueError("combined ray correction failed the cross-pass bound")
            spatial_cost = self._stabilized_holdout_regression_px(combined)
            if spatial_cost is not None and self._validation_metrics is not None:
                # A robustness gain may cost a small, bounded amount of static
                # accuracy, never an unbounded one. The bar has to clear the
                # holdout's own sampling noise or it rejects at random: the
                # paired per-target median has a measured 10-90% bootstrap
                # band of about 0.09 of the baseline median on 7-9 points,
                # so roughly +-3 px on a typical 35 px holdout. 20%/8 px sits
                # comfortably outside that while still refusing the
                # regressions actually observed (a recorded 28 -> 48 px case
                # is refused by a wide margin). Thin evidence for the exact
                # value; a parameter to re-measure, not a constant.
                allowed = max(self._validation_metrics.median_error_px * 0.20, 8.0)
                if not math.isfinite(spatial_cost) or spatial_cost > allowed:
                    raise ValueError("ray stabilization regressed the spatial holdout")
            self._apply_ray_corrector_to_captured_data(combined)
            stages: tuple[RayCorrector, ...] = (
                (self._personal_ray_corrector, combined)
                if self._personal_ray_corrector is not None
                else (combined,)
            )
            self.tracker.pipeline.set_ray_corrector(
                stages[0] if len(stages) == 1 else ChainedRayCorrector(stages)
            )
            # All spatial targets are numeric and can be exactly re-expressed
            # with the stabilized direction. Refit the personal mapper so it
            # never has to learn around the old pose-leaking gaze angles.
            self._reselect_screen_model_after_ray_update()
            self.ray_stabilization_accepted = True
            before = max(baseline_training[2], baseline_selection[2])
            after = max(combined_training[2], combined_selection[2])
            self.ray_stabilization_note = (
                f"{self._tr('Physical RAW gaze ray was stabilized before screen calibration')}: "
                f"{before:.0f} → {after:.0f} px. "
                f"{self._tr('Correction strength')}: {selected_gain:.0%}."
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            self.ray_stabilization_accepted = False
            self.ray_stabilization_note = self._tr(
                "Physical ray stabilization was rejected because it was not repeatable across both passes."
            )

    def _finish_untouched_final_test(self) -> None:
        assert self.validation is not None
        metrics = calculate_validation_metrics(
            self.validation.observations,
            self.monitor,
            self.all_samples,
        )
        if not self._late_drift_done and self._apply_late_session_recenter(metrics):
            self._late_drift_done = True
            self.validation = ValidationSession(
                drift_confirmation_targets(self.monitor),
                settle_seconds=0.60,
                collect_seconds=0.45,
                min_samples_per_target=10,
            )
            self._mode = "validation"
            self._message = self._tr(
                "A repeatable late-session offset was corrected. This fresh pass only reports accuracy."
            )
            self._show_instruction(self._tr("Final drift confirmation"), self._message)
            return
        metrics = replace(
            metrics,
            raw_baseline_median_error_px=(
                self.raw_baseline_metrics.median_error_px
                if self.raw_baseline_metrics is not None
                else math.nan
            ),
            raw_baseline_p95_error_px=(
                self.raw_baseline_metrics.p95_error_px
                if self.raw_baseline_metrics is not None
                else math.nan
            ),
            raw_median_error_px=(
                self.raw_confirmation_metrics.median_error_px
                if self.raw_confirmation_metrics is not None
                else math.nan
            ),
            raw_p95_error_px=(
                self.raw_confirmation_metrics.p95_error_px
                if self.raw_confirmation_metrics is not None
                else math.nan
            ),
            **self._pose_diagnostics,
        )
        self._validation_metrics = metrics
        self._timer.stop()
        self.completed.emit(
            self._model,
            metrics,
            len(self.all_samples),
            self.geometry_evaluation,
        )
        self.accept()

    def _apply_late_session_recenter(self, baseline_metrics: CalibrationMetrics) -> bool:
        assert self.validation is not None
        offset = self._cross_validated_screen_bias(
            self.validation.geometry_samples,
            self._model,
            min_offset_px=10.0,
            max_offset_px=450.0,
            max_dispersion_px=100.0,
        )
        if offset is None:
            return False
        candidate = ScreenBiasCalibrationModel(self._model, offset)
        candidate_observations = observations_for_model(self.validation.geometry_samples, candidate)
        if not candidate_observations:
            return False
        candidate_metrics = calculate_validation_metrics(
            candidate_observations,
            self.monitor,
            self.all_samples,
        )
        baseline_score = baseline_metrics.median_error_px + 0.25 * baseline_metrics.p95_error_px
        candidate_score = candidate_metrics.median_error_px + 0.25 * candidate_metrics.p95_error_px
        if (
            candidate_score > baseline_score * 0.82
            or candidate_metrics.p95_error_px > baseline_metrics.p95_error_px
        ):
            return False
        self._model = candidate
        self.tracker.pipeline.set_calibration_model(candidate)
        self.model_selection_note += (
            f" {self._tr('Late-session drift corrected')}: "
            f"X {offset[0]:+.0f}, Y {offset[1]:+.0f} px."
        )
        return True

    def _evaluate_camera_offset(self) -> None:
        if (
            not self.auto_geometry
            or not self.metric_intrinsics_available
            or self.extrinsics_estimate is not None
        ):
            return
        assert self.pose_benchmark is not None
        assert self.validation is not None
        translation_frames = [
            frame
            for frame in (
                *self.pose_benchmark.training_frames,
                *self.pose_benchmark.held_out_frames,
            )
            if frame.step_key.startswith("shift-")
        ]
        coverage_x, coverage_y, _ = translation_coverage_mm(
            translation_frames, self.monitor.camera_origin_scale
        )
        if coverage_x < 40.0 or coverage_y < 30.0:
            self.geometry_error = (
                "camera position was not applied because deliberate head-translation "
                f"coverage was only X {coverage_x:.0f} / Y {coverage_y:.0f} mm"
            )
            return
        geometry_samples = [
            *self.calibration.samples,
            *self.adaptive_samples,
            *(frame.sample for frame in self.pose_benchmark.training_frames),
        ]
        try:
            evaluation = evaluate_auto_geometry(
                geometry_samples,
                self.validation.geometry_samples,
                self.validation.observations,
                self.monitor,
                self._model,
                translation_probe_samples=[frame.sample for frame in translation_frames],
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.geometry_error = str(exc)
            return
        self.geometry_evaluation = evaluation
        if not evaluation.accepted:
            self.geometry_error = evaluation.reason
            return
        self.monitor = evaluation.monitor
        self.tracker.pipeline.set_screen_geometry(self.monitor, self._model)
        if not self.ray_stabilization_accepted:
            # The physical candidate was judged on RAW holdout intersections,
            # but the residual mapper's raw-X/Y inputs still belong to the old
            # geometry. Re-express and independently reselect them before use.
            self._reproject_captured_data_for_geometry()
            self._reselect_screen_model_after_ray_update()

    def _estimate_camera_orientation(self) -> None:
        assert self.pose_benchmark is not None
        if not self.auto_camera_aim or self.extrinsics_estimate is not None:
            return
        try:
            estimate = estimate_camera_aim_from_eye_origins(
                [
                    *self.pose_benchmark.training_frames,
                    *self.pose_benchmark.held_out_frames,
                ],
                self.monitor,
            )
        except ValueError:
            self.camera_orientation_note = self._tr(
                "Automatic camera aim was not stable enough; the entered rotation was kept."
            )
            return
        self.camera_orientation_estimate = estimate
        yaw, pitch, roll = estimate.rotation_deg
        # A stable eye-origin vector does not reveal the user's physical eye
        # location relative to the panel. Applying this one-vector solution
        # confounds eye position with camera pitch/yaw; that produced the
        # former physically impossible -28 degree camera estimate.
        self.camera_orientation_note = (
            f"{self._tr('Camera-aim candidate kept as a diagnostic only')}: "
            f"yaw {yaw:+.1f}°, pitch {pitch:+.1f}°, roll {roll:+.1f}°; "
            f"{self._tr('neutral-eye dispersion')} {estimate.median_dispersion_deg:.1f}°. "
            f"{self._tr('The entered or independently validated rotation was kept.')}"
        )

    def _decide_pose_refinement(self) -> tuple[dict[str, float], dict[str, float]]:
        assert self.pose_benchmark is not None
        self.pose_refinement_gain = 0.0
        session = self.pose_benchmark

        def worst_by_key(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:
            return {
                key: max(
                    value
                    for value in (first.get(key, math.nan), second.get(key, math.nan))
                    if math.isfinite(value)
                )
                for key in first.keys() | second.keys()
                if any(
                    math.isfinite(value)
                    for value in (first.get(key, math.nan), second.get(key, math.nan))
                )
            }

        training_baseline_errors, training_baseline_drifts = pose_metrics_for_model(
            session.training_frames, self._model, session.target
        )
        selection_baseline_errors, selection_baseline_drifts = pose_metrics_for_model(
            session.held_out_frames, self._model, session.target
        )
        baseline_errors = worst_by_key(training_baseline_errors, selection_baseline_errors)
        baseline_drifts = worst_by_key(training_baseline_drifts, selection_baseline_drifts)
        millimetres_per_pixel = (self.monitor.mm_per_pixel_x + self.monitor.mm_per_pixel_y) / 2.0
        measured_leak_mm = (
            max(baseline_errors.values()) * millimetres_per_pixel if baseline_errors else 0.0
        )
        if measured_leak_mm < self._POSE_REFINEMENT_MIN_LEAK_MM:
            self.pose_refinement_accepted = False
            self.pose_refinement_note = self._tr(
                "Head movement already moved the gaze point very little, so no correction "
                "was fitted."
            )
            return baseline_errors, baseline_drifts
        if len(session.training_samples) < 20 or len(session.held_out_frames) < 20:
            self.pose_refinement_accepted = False
            self.pose_refinement_note = self._tr(
                "Head-movement refinement skipped because too few reliable frames were captured."
            )
            return baseline_errors, baseline_drifts
        if (
            session.yaw_convention_conflict
            or session.pitch_convention_conflict
            or session.roll_convention_conflict
        ):
            # "left"/"up" infer the sign of a positive excursion from
            # whatever the user did during that specific instruction, since
            # there is no independent way to confirm they moved the
            # physically correct direction. "right"/"down" cross-check: if
            # their own measured excursion is not the opposite sign, the two
            # legs of that axis measured the same physical direction, and
            # every canonical yaw/pitch value derived from the locked
            # convention for this session is unreliable, not just that one
            # leg's.
            self.pose_refinement_accepted = False
            self.pose_refinement_note = self._tr(
                "Head-movement refinement skipped because the up/down or left/right motion "
                "direction could not be confirmed."
            )
            return baseline_errors, baseline_drifts
        try:
            candidate_samples = [
                *self.all_samples,
                *session.training_samples,
                *(frame.sample for frame in session.held_out_frames),
            ]
            # 1 is the piecewise-linear basis. 3 adds the three
            # rotation-by-rotation products on top of it, which the tilt legs
            # make identifiable and which nothing else can express: those legs
            # deliberately refuse a tilt taken while the head also turns, so
            # roll is fitted in isolation while natural head-following mixes
            # it with yaw. Measured on the two sessions that have a roll leg,
            # it took the head-following benchmark from 84 to 60 px and from
            # 76 to 68 px with the still-head number unchanged.
            #
            # Order 2, which adds *every* pairwise product plus squares, stays
            # out: it was worse than either here, and the 2026-08-14 numeric
            # replay showed its quadratic terms producing a 90 px sign-changing
            # overshoot only 4 degrees from neutral.
            directional_candidates = []
            for basis_order in (1, 3):
                try:
                    directional_candidates.append(
                        (
                            basis_order,
                            HeadPoseCompensatedCalibrationModel.fit_from_frames(
                                self._model,
                                session.training_frames,
                                np.asarray([session.target.x, session.target.y], dtype=np.float64),
                                basis_order=basis_order,
                            ),
                            HeadPoseCompensatedCalibrationModel.fit_from_frames(
                                self._model,
                                session.held_out_frames,
                                np.asarray([session.target.x, session.target.y], dtype=np.float64),
                                basis_order=basis_order,
                            ),
                        )
                    )
                except (ValueError, np.linalg.LinAlgError):
                    # Order 3 needs a measured roll axis; a session captured
                    # before the tilt legs existed simply has one candidate.
                    continue
            if not directional_candidates:
                raise ValueError("no pose correction basis could be fitted")
            assert self.validation is not None
            accepted_candidates = []
            for basis_order, forward_full, reverse_full in directional_candidates:
                for gain in (1.0, 0.75, 0.50, 0.375, 0.25, 0.125):
                    forward = forward_full.scaled(gain)
                    reverse = reverse_full.scaled(gain)
                    forward_errors, forward_drifts = pose_metrics_for_model(
                        session.held_out_frames, forward, session.target
                    )
                    reverse_errors, reverse_drifts = pose_metrics_for_model(
                        session.training_frames, reverse, session.target
                    )
                    forward_observations = observations_for_model(
                        self.validation.geometry_samples, forward
                    )
                    reverse_observations = observations_for_model(
                        self.validation.geometry_samples, reverse
                    )
                    if len(forward_observations) < 5 or len(reverse_observations) < 5:
                        continue
                    forward_metrics = calculate_validation_metrics(
                        forward_observations,
                        self.monitor,
                        candidate_samples,
                    )
                    reverse_metrics = calculate_validation_metrics(
                        reverse_observations,
                        self.monitor,
                        candidate_samples,
                    )
                    forward_safe = should_accept_pose_refinement(
                        self._validation_metrics,
                        forward_metrics,
                        selection_baseline_errors,
                        selection_baseline_drifts,
                        forward_errors,
                        forward_drifts,
                    )
                    reverse_safe = should_accept_pose_refinement(
                        self._validation_metrics,
                        reverse_metrics,
                        training_baseline_errors,
                        training_baseline_drifts,
                        reverse_errors,
                        reverse_drifts,
                    )
                    if forward_safe and reverse_safe:
                        cross_max_error = max(
                            max(forward_errors.values()), max(reverse_errors.values())
                        )
                        cross_max_drift = max(
                            max(forward_drifts.values()), max(reverse_drifts.values())
                        )
                        accepted_candidates.append(
                            (
                                cross_max_error + cross_max_drift,
                                -gain,
                                basis_order,
                                cross_max_error,
                                cross_max_drift,
                                reverse,
                            )
                        )
            if not accepted_candidates:
                raise ValueError("no pose correction improved both physical passes")
            (
                _,
                negative_gain,
                selected_basis_order,
                cross_max_error,
                cross_max_drift,
                latest_pass_model,
            ) = min(accepted_candidates, key=lambda item: (item[0], item[1]))
            self.pose_refinement_gain = -negative_gain
            # Which gain to use, and whether to correct at all, were decided
            # entirely cross-pass above: each candidate was fitted on one pass
            # and scored on the other. With that settled, refitting the
            # coefficients on both passes is the same "lock the choice on the
            # holdout, then refit on every labelled point" step
            # `_reselect_screen_model_after_ray_update` already takes for the
            # screen model, and it halves the variance of a correction that
            # otherwise sees only ~150 frames. Measured against the recorded
            # head-following benchmark runs (docs/RESEARCH_LOG.md), refitting
            # improved both axes: 81 -> 68 px median with head motion and
            # 53 -> 48 px on a still head.
            #
            # The pose part of the re-check below is then partly in-sample for
            # this model, which is why the single-pass model, whose reverse
            # test was fully independent, remains the fallback whenever the
            # refit fails to reproduce the cross-pass result. The spatial
            # holdout check stays fully independent either way.
            try:
                candidate_model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                    self._model,
                    [*session.training_frames, *session.held_out_frames],
                    np.asarray([session.target.x, session.target.y], dtype=np.float64),
                    basis_order=selected_basis_order,
                ).scaled(self.pose_refinement_gain)
                refit_errors, refit_drifts = pose_metrics_for_model(
                    [*session.training_frames, *session.held_out_frames],
                    candidate_model,
                    session.target,
                )
                if (
                    max(refit_errors.values()) > cross_max_error * 1.05
                    or max(refit_drifts.values()) > cross_max_drift * 1.05
                ):
                    candidate_model = latest_pass_model
            except (ValueError, np.linalg.LinAlgError):
                candidate_model = latest_pass_model
            candidate_observations = observations_for_model(
                self.validation.geometry_samples, candidate_model
            )
            candidate_metrics = calculate_validation_metrics(
                candidate_observations,
                self.monitor,
                candidate_samples,
            )
            training_errors, training_drifts = pose_metrics_for_model(
                session.training_frames, candidate_model, session.target
            )
            selection_errors, selection_drifts = pose_metrics_for_model(
                session.held_out_frames, candidate_model, session.target
            )
            candidate_errors = worst_by_key(training_errors, selection_errors)
            candidate_drifts = worst_by_key(training_drifts, selection_drifts)
            if (
                max(candidate_errors.values()) > cross_max_error * 1.05
                or max(candidate_drifts.values()) > cross_max_drift * 1.05
                or not should_accept_pose_refinement(
                    self._validation_metrics,
                    candidate_metrics,
                    baseline_errors,
                    baseline_drifts,
                    candidate_errors,
                    candidate_drifts,
                )
            ):
                raise ValueError("combined correction failed the bidirectional safety gate")
            accepted = True
        except (AssertionError, ValueError, RuntimeError, np.linalg.LinAlgError):
            accepted = False
            self.pose_refinement_gain = 0.0
            candidate_errors = baseline_errors
            candidate_drifts = baseline_drifts
        self.pose_refinement_accepted = accepted
        if not accepted:
            self.pose_refinement_note = self._tr(
                "Head-movement refinement was rejected; the safer previous model was kept."
            )
            return candidate_errors, candidate_drifts
        self._model = candidate_model
        self.tracker.pipeline.set_calibration_model(self._model)
        self.validation.observations = candidate_observations
        self._validation_metrics = candidate_metrics
        self.pose_refinement_note = (
            self._tr(
                "Head-movement refinement passed bidirectional two-pass validation and was applied."
            )
            + f" {self._tr('Correction strength')}: {self.pose_refinement_gain:.0%}."
            + (
                f" {self._tr('Rotation interaction terms were included.')}"
                if selected_basis_order == 3
                else ""
            )
        )
        return candidate_errors, candidate_drifts

    def _decide_expression_refinement(self) -> None:
        assert self.pose_benchmark is not None
        session = self.pose_benchmark
        training_frames = [
            frame for frame in session.training_frames if frame.step_key in {"center", "eyes-wide"}
        ]
        held_out_frames = [
            frame for frame in session.held_out_frames if frame.step_key in {"center", "eyes-wide"}
        ]
        if len(training_frames) < 8 or len(held_out_frames) < 8:
            self.expression_refinement_accepted = False
            self.expression_refinement_note = self._tr(
                "Wide-eye refinement skipped because too few reliable frames were captured."
            )
            return
        try:
            baseline_errors, baseline_drift = expression_metrics_for_model(
                held_out_frames, self._model, session.target
            )
            candidate_model = EyeOpennessCompensatedCalibrationModel.fit_from_frames(
                self._model,
                training_frames,
                np.asarray([session.target.x, session.target.y], dtype=np.float64),
            )
            candidate_errors, candidate_drift = expression_metrics_for_model(
                held_out_frames, candidate_model, session.target
            )
            assert self.validation is not None
            candidate_observations = observations_for_model(
                self.validation.geometry_samples, candidate_model
            )
            if len(candidate_observations) < 5:
                raise ValueError("not enough independent spatial validation frames")
            candidate_metrics = calculate_validation_metrics(
                candidate_observations,
                self.monitor,
                self.all_samples,
            )
            accepted = should_accept_expression_refinement(
                self._validation_metrics,
                candidate_metrics,
                baseline_errors,
                baseline_drift,
                candidate_errors,
                candidate_drift,
            )
        except (AssertionError, ValueError, RuntimeError, np.linalg.LinAlgError):
            accepted = False
        self.expression_refinement_accepted = accepted
        if not accepted:
            self.expression_refinement_note = self._tr(
                "Wide-eye refinement was rejected; the neutral model was kept."
            )
            return
        self._model = candidate_model
        self.validation.observations = candidate_observations
        self._validation_metrics = candidate_metrics
        self.tracker.pipeline.set_calibration_model(self._model)
        self.expression_refinement_note = self._tr(
            "Wide-eye refinement reduced held-out expression drift and was applied."
        )

    def _decide_mouth_refinement(self) -> None:
        assert self.pose_benchmark is not None
        assert self.validation is not None
        session = self.pose_benchmark
        training = [
            frame for frame in session.training_frames if frame.step_key in {"center", "mouth-move"}
        ]
        held_out = [
            frame for frame in session.held_out_frames if frame.step_key in {"center", "mouth-move"}
        ]
        separator = "\n" if self.expression_refinement_note else ""
        if len(training) < 8 or len(held_out) < 8:
            self.expression_refinement_note += separator + self._tr(
                "Mouth-expression refinement skipped because too few reliable frames were captured."
            )
            return
        baseline_errors, baseline_drift = mouth_metrics_for_model(
            held_out, self._model, session.target
        )
        try:
            candidate = MouthExpressionCompensatedCalibrationModel.fit_from_frames(
                self._model,
                training,
                np.asarray([session.target.x, session.target.y], dtype=np.float64),
            )
            candidate_errors, candidate_drift = mouth_metrics_for_model(
                held_out, candidate, session.target
            )
            observations = observations_for_model(self.validation.geometry_samples, candidate)
            metrics = calculate_validation_metrics(observations, self.monitor, self.all_samples)
            accepted = should_accept_expression_refinement(
                self._validation_metrics,
                metrics,
                {
                    "center": baseline_errors.get("center", math.nan),
                    "eyes-wide": baseline_errors.get("mouth-move", math.nan),
                },
                baseline_drift,
                {
                    "center": candidate_errors.get("center", math.nan),
                    "eyes-wide": candidate_errors.get("mouth-move", math.nan),
                },
                candidate_drift,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            accepted = False
        if not accepted:
            self.expression_refinement_note += separator + self._tr(
                "Mouth-expression refinement was rejected; the safer model was kept."
            )
            return
        self._model = candidate
        self.validation.observations = observations
        self._validation_metrics = metrics
        self.tracker.pipeline.set_calibration_model(candidate)
        self.expression_refinement_note += separator + self._tr(
            "Mouth-expression refinement reduced held-out drift and was applied."
        )

    def _active_target(self):
        if self._mode == "foundation-screen":
            return self.foundation_screen.target, self.foundation_screen.progress
        if self._mode in {"intrinsics", "foundation-camera", "foundation-center"}:
            target = self.calibration.targets[0]
            target = replace(
                target,
                x=self.monitor.pixel_width / 2.0,
                y=self.monitor.pixel_height / 2.0,
            )
            if self._mode == "intrinsics":
                assert self.intrinsics_session is not None
                session = self.intrinsics_session
            else:
                session = (
                    self.foundation_camera
                    if self._mode == "foundation-camera"
                    else self.foundation_center
                )
            return target, session.progress
        if self._mode == "calibration":
            return self.calibration.target, self.calibration.progress
        if self._mode == "adaptive":
            assert self.adaptive is not None
            return self.adaptive.target, self.adaptive.progress
        if self._mode == "geometry-motion":
            assert self.geometry_motion is not None
            return self.geometry_motion.target, self.geometry_motion.progress
        if self._mode in {
            "validation",
            "raw-validation-selection",
            "raw-validation-confirmation",
        }:
            assert self.validation is not None
            return self.validation.target, self.validation.progress
        assert self.pose_benchmark is not None
        return self.pose_benchmark.target, self.pose_benchmark.progress

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050914"))
        if self.instruction_active:
            self._paint_instruction(painter)
            return
        target, progress = self._active_target()
        if self._mode == "foundation-camera":
            self._paint_camera_fixation(painter, progress)
            return
        pulse = 3.0 * math.sin(time.monotonic() * 5.0)
        center_x = target.x * self.width() / self.monitor.pixel_width
        center_y = target.y * self.height() / self.monitor.pixel_height
        center = self.rect().topLeft()
        center.setX(round(center_x))
        center.setY(round(center_y))
        painter.setPen(QPen(QColor("#67e8f9"), 4))
        painter.setBrush(QColor("#0e7490"))
        painter.drawEllipse(center, round(19 + pulse), round(19 + pulse))
        painter.setPen(QPen(QColor("#f8fafc"), 3))
        painter.setBrush(QColor("#f8fafc"))
        painter.drawEllipse(center, 5, 5)

        painter.fillRect(0, self.height() - 8, round(self.width() * progress), 8, QColor("#22d3ee"))

    def _paint_camera_fixation(self, painter: QPainter, progress: float) -> None:
        painter.setPen(QColor("#f8fafc"))
        font = painter.font()
        font.setPixelSize(34)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(80, self.height() * 0.68, self.width() - 160, 100),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._tr("Look into the camera lens now. Keep your head comfortable and still."),
        )
        painter.setPen(QColor("#94a3b8"))
        font.setPixelSize(18)
        font.setBold(False)
        painter.setFont(font)
        painter.drawText(
            QRectF(80, self.height() * 0.82, self.width() - 160, 60),
            Qt.AlignmentFlag.AlignCenter,
            self._tr("The screen has no target during this step."),
        )
        painter.fillRect(
            0,
            self.height() - 8,
            round(self.width() * progress),
            8,
            QColor("#f59e0b"),
        )

    def _paint_instruction(self, painter: QPainter) -> None:
        card_width = min(920.0, max(480.0, self.width() - 120.0))
        card_height = min(420.0, max(300.0, self.height() - 160.0))
        card = QRectF(
            (self.width() - card_width) / 2.0,
            (self.height() - card_height) / 2.0,
            card_width,
            card_height,
        )
        painter.setPen(QPen(QColor("#334155"), 2))
        painter.setBrush(QColor("#101a2e"))
        painter.drawRoundedRect(card, 22, 22)

        painter.setPen(QColor("#67e8f9"))
        font = painter.font()
        font.setPixelSize(24)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            card.adjusted(48, 38, -48, -card.height() + 92),
            Qt.AlignmentFlag.AlignCenter,
            self._instruction_title,
        )

        painter.setPen(QColor("#f8fafc"))
        font.setPixelSize(29)
        painter.setFont(font)
        painter.drawText(
            card.adjusted(64, 105, -64, -105),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._instruction_text,
        )

        painter.setPen(QColor("#94a3b8"))
        font.setPixelSize(16)
        font.setBold(False)
        painter.setFont(font)
        footer = (
            "Нажмите Space, когда будете готовы. Автоматического отсчёта нет."
            if self.language == "ru"
            else "Press Space when you are ready. There is no automatic countdown."
        )
        painter.drawText(
            card.adjusted(48, card.height() - 92, -48, -28),
            Qt.AlignmentFlag.AlignCenter,
            footer,
        )
        painter.drawText(
            0,
            self.height() - 46,
            self.width(),
            28,
            Qt.AlignmentFlag.AlignHCenter,
            self._tr("Esc to cancel"),
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.isAutoRepeat():
                return
            if self.instruction_active:
                self._instruction_waiting_for_space = False
                self.update()
                return
        super().keyPressEvent(event)

    def accept(self) -> None:
        self._committed = True
        super().accept()

    def reject(self) -> None:
        self._timer.stop()
        if not self._committed:
            set_geometry = getattr(self.tracker.pipeline, "set_screen_geometry", None)
            if callable(set_geometry):
                set_geometry(self._original_monitor, self._original_model)
            else:
                self.tracker.pipeline.set_calibration_model(self._original_model)
            set_ray_corrector = getattr(self.tracker.pipeline, "set_ray_corrector", None)
            if callable(set_ray_corrector):
                set_ray_corrector(self._original_ray_corrector)
            set_face_model = getattr(self.tracker.pipeline, "set_personal_face_model", None)
            if callable(set_face_model):
                set_face_model(self._original_face_model)
        super().reject()
