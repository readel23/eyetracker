from __future__ import annotations

import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from eyetracker.calibration.camera_extrinsics import CameraExtrinsicsEstimate
from eyetracker.calibration.physical_foundation import PhysicalAnchorQualityError
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import CollectionPhase
from eyetracker.calibration.validation import GeometryValidationSample, ValidationObservation
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.calibration_dialog import CalibrationDialog


class _FakePipeline:
    def __init__(self, model: object) -> None:
        self.model = model
        self.ray_model = None
        self.intrinsics = None

    def calibration_model(self) -> object:
        return self.model

    def set_calibration_model(self, model: object) -> None:
        self.model = model

    def set_screen_geometry(self, monitor: MonitorGeometry, model: object) -> None:
        self.monitor = monitor
        self.model = model

    def ray_corrector(self):
        return self.ray_model

    def set_ray_corrector(self, model: object) -> None:
        self.ray_model = model

    def camera_intrinsics(self) -> object:
        return self.intrinsics

    def set_camera_intrinsics(self, intrinsics: object) -> None:
        self.intrinsics = intrinsics


class _FakeTracker:
    def __init__(self, pipeline: _FakePipeline) -> None:
        self.pipeline = pipeline

    def latest_result(self, after_sequence: int = -1):
        del after_sequence


def _monitor() -> MonitorGeometry:
    return MonitorGeometry(1920, 1080, 531.0, 299.0, np.zeros(3))


def _metrics(median: float = 20.0, p95: float = 40.0) -> CalibrationMetrics:
    return CalibrationMetrics(
        mean_error_px=median,
        median_error_px=median,
        p95_error_px=p95,
        mean_error_mm=0.0,
        median_error_mm=0.0,
        p95_error_mm=0.0,
        mean_angular_error_deg=0.0,
        accepted_points=7,
    )


def _press_space(dialog: CalibrationDialog) -> None:
    dialog.keyPressEvent(
        QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Space,
            Qt.KeyboardModifier.NoModifier,
        )
    )


def test_cancelled_calibration_restores_previous_model() -> None:
    app = QApplication.instance() or QApplication([])
    original = object()
    replacement = object()
    pipeline = _FakePipeline(original)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    pipeline.set_calibration_model(replacement)

    dialog.reject()
    app.processEvents()

    assert pipeline.model is original


def test_accepted_calibration_keeps_replacement_model() -> None:
    app = QApplication.instance() or QApplication([])
    original = object()
    replacement = object()
    pipeline = _FakePipeline(original)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    pipeline.set_calibration_model(replacement)

    dialog.accept()
    app.processEvents()

    assert pipeline.model is replacement


def test_start_collects_five_screen_anchors_before_lens_anchor() -> None:
    app = QApplication.instance() or QApplication([])
    original = object()
    pipeline = _FakePipeline(original)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor(), metric_intrinsics_available=True)  # type: ignore[arg-type]

    dialog.start()

    assert dialog._mode == "foundation-screen"
    assert pipeline.model is None
    assert dialog._instruction_title == dialog._tr("Five-point physical screen foundation")
    dialog.reject()
    app.processEvents()
    assert pipeline.model is original


def test_completed_five_screen_foundation_advances_to_lens_anchor() -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),
        _monitor(),
        metric_intrinsics_available=True,
    )  # type: ignore[arg-type]
    dialog._mode = "foundation-screen"
    dialog.foundation_screen.phase = CollectionPhase.COMPLETE
    dialog._instruction_waiting_for_space = False
    dialog._instruction_resume_pending = False

    dialog._tick()

    assert dialog._mode == "foundation-camera"
    assert dialog.foundation_center.complete
    assert dialog._instruction_title == dialog._tr("Physical gaze foundation")
    dialog.reject()
    app.processEvents()


def test_start_uses_optional_face_only_intrinsics_when_metric_optics_are_missing() -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]

    dialog.start()

    assert dialog._mode == "intrinsics"
    assert dialog.intrinsics_session is not None
    assert dialog._instruction_title == dialog._tr("Automatic optical self-calibration")
    dialog.reject()
    app.processEvents()


def test_manual_mount_also_self_calibrates_optics_without_a_board() -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),
        _monitor(),
        auto_geometry=False,
        metric_intrinsics_available=False,
    )  # type: ignore[arg-type]

    dialog.start()

    assert dialog._mode == "intrinsics"
    assert dialog.intrinsics_session is not None
    assert dialog.foundation_camera.frames == []
    assert dialog.calibration.samples == []
    dialog.reject()
    app.processEvents()


def test_rejected_face_only_intrinsics_falls_back_without_aborting(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog.intrinsics_session = SimpleNamespace(timed_out=False, observations=[object()])
    dialog._mode = "intrinsics"
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_automatic_intrinsics",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("held-out failure")),
    )

    dialog._finish_automatic_intrinsics()

    assert failures == []
    assert dialog._mode == "foundation-screen"
    assert dialog.automatic_intrinsics_estimate is None
    assert not dialog.metric_intrinsics_available
    assert "held-out failure" in dialog.intrinsics_note
    dialog.reject()
    app.processEvents()


def test_instruction_card_waits_for_explicit_space_without_countdown() -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor(), language="ru")  # type: ignore[arg-type]
    dialog.calibration._phase_started = time.monotonic() - 10.0

    dialog._show_instruction(dialog._tr("25-point calibration"), dialog._message)
    dialog._tick()

    assert dialog.instruction_active
    assert dialog.calibration.phase.value == "settling"

    # Elapsed wall time no longer advances an instruction card.
    dialog._instruction_until = 0.0
    dialog._tick()
    assert dialog.instruction_active

    _press_space(dialog)
    assert not dialog.instruction_active
    assert dialog.calibration.phase.value == "settling"
    dialog._tick()
    assert time.monotonic() - dialog.calibration._phase_started < 0.1

    dialog.calibration._phase_started -= dialog.calibration.settle_seconds + 0.01
    dialog._tick()
    assert dialog.calibration.phase.value == "collecting"
    dialog.reject()
    app.processEvents()


def test_physical_foundation_failure_closes_modal_before_emitting_error(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor(), auto_geometry=False)  # type: ignore[arg-type]
    visible_when_emitted: list[bool] = []
    messages: list[str] = []
    dialog.failed.connect(
        lambda message: (
            visible_when_emitted.append(dialog.isVisible()),
            messages.append(message),
        )
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.validate_physical_anchor_capture",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("anchor residual")),
    )
    dialog.show()
    app.processEvents()
    assert dialog.isVisible()

    dialog._finish_physical_foundation()

    assert visible_when_emitted == [False]
    assert messages == ["Physical foundation failed: anchor residual"]
    assert pipeline.model is dialog._original_model


def test_successful_second_anchor_enters_spatial_calibration_without_applying_geometry(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor(), auto_geometry=False)  # type: ignore[arg-type]
    camera_frames = [object()] * 10
    center_frames = [object()] * 11
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.validate_physical_anchor_capture",
        lambda *args, **kwargs: SimpleNamespace(
            camera_frames=camera_frames,
            center_frames=center_frames,
            camera_dispersion_deg=0.2,
            center_dispersion_deg=0.3,
            camera_temporal_drift_deg=0.1,
            center_temporal_drift_deg=0.2,
            measured_separation_deg=12.0,
        ),
    )

    dialog._finish_physical_foundation()

    assert dialog._mode == "calibration"
    assert dialog.instruction_active
    assert dialog._instruction_title == dialog._tr("25-point calibration")
    assert pipeline.monitor is dialog.monitor
    assert dialog.monitor.camera_geometry_source == "manual-measured-mount"
    assert "joint observable solve" in dialog.camera_orientation_note
    dialog.reject()
    app.processEvents()


def test_camera_position_mode_is_explicit_in_calibration_dialog() -> None:
    app = QApplication.instance() or QApplication([])
    monitor = _monitor()
    automatic = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())), monitor, physical_camera_anchor_mm=None
    )  # type: ignore[arg-type]
    manual_anchor = np.asarray([11.0, 172.0, 9.0])
    manual = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),
        monitor,
        auto_geometry=False,
        physical_camera_anchor_mm=manual_anchor,
    )  # type: ignore[arg-type]

    assert automatic.physical_camera_anchor_mm is None
    assert automatic.monitor.camera_geometry_source == "automatic-pending"
    np.testing.assert_allclose(manual.physical_camera_anchor_mm, manual_anchor)
    np.testing.assert_allclose(manual.monitor.camera_offset_mm, manual_anchor)
    assert manual.monitor.camera_geometry_source == "manual-measured-mount"

    automatic.reject()
    manual.reject()
    app.processEvents()


def test_measured_mount_still_fits_orientation_scale_and_bias_before_raw_validation(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    anchor = np.asarray([8.0, 158.0, 14.0], dtype=np.float64)
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=False,
        metric_intrinsics_available=True,
        physical_camera_anchor_mm=anchor,
    )
    screen_samples = [object(), object(), object()]
    dialog.foundation_screen.samples[:] = screen_samples[:1]  # type: ignore[list-item]
    dialog.calibration.samples[:] = screen_samples[1:]  # type: ignore[list-item]
    dialog.foundation_camera.frames[:] = [object()]  # type: ignore[list-item]
    dialog.foundation_center.frames[:] = [object()]  # type: ignore[list-item]
    estimate = object()
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_estimator(*args, **kwargs):
        calls.append((args, kwargs))
        return estimate

    accepted: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics", fake_estimator
    )
    monkeypatch.setattr(
        dialog,
        "_accept_automatic_extrinsics",
        lambda value, *, reused_natural_motion: accepted.append((value, reused_natural_motion)),
    )

    assert dialog._fit_measured_mount_extrinsics_if_needed()
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert list(args[0]) == screen_samples
    assert list(kwargs["screen_anchor_samples"]) == screen_samples
    np.testing.assert_allclose(kwargs["camera_anchor_mm"], anchor)
    assert accepted == [(estimate, True)]
    assert pipeline.monitor is dialog.monitor

    # The state transition may be re-entered by RAW confirmation; geometry
    # must not be fitted twice to progressively transformed observations.
    assert dialog._fit_measured_mount_extrinsics_if_needed()
    assert len(calls) == 1
    dialog.reject()
    app.processEvents()


def test_geometry_without_lens_calibration_is_marked_as_approximate_optics() -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),
        _monitor(),
        auto_geometry=False,
        metric_intrinsics_available=False,
    )  # type: ignore[arg-type]
    estimate = CameraExtrinsicsEstimate(
        monitor=dialog.monitor,
        observation_count=60,
        lens_observation_count=10,
        center_observation_count=10,
        residual_median_mm=8.0,
        residual_p95_mm=18.0,
        condition_number=2.0,
        split_translation_mm=4.0,
        split_rotation_deg=0.4,
        origin_coverage_mm=np.asarray([60.0, 40.0, 70.0]),
        confidence=0.7,
        position_source="measured-monitor-mount",
        screen_anchor_observation_count=40,
    )

    marked = dialog._with_optics_provenance(estimate)

    assert marked.position_source == "measured-monitor-mount-approximate-optics"
    assert marked.monitor.camera_geometry_source.endswith("-approximate-optics")
    np.testing.assert_allclose(marked.monitor.camera_offset_mm, estimate.monitor.camera_offset_mm)
    np.testing.assert_allclose(
        marked.monitor.camera_rotation_deg, estimate.monitor.camera_rotation_deg
    )
    dialog.reject()
    app.processEvents()


def test_unstable_anchor_retries_only_that_capture_instead_of_aborting(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())), _monitor(), auto_geometry=False
    )  # type: ignore[arg-type]
    original_camera = dialog.foundation_camera
    original_center = dialog.foundation_center
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.validate_physical_anchor_capture",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            PhysicalAnchorQualityError("center", "screen-center fixation drifted")
        ),
    )

    dialog._finish_physical_foundation()

    assert failures == []
    assert dialog._mode == "foundation-center"
    assert dialog.foundation_camera is original_camera
    assert dialog.foundation_center is not original_center
    assert dialog._foundation_retry_attempts == {"camera": 0, "center": 1, "screen": 0}
    assert dialog._instruction_title == dialog._tr("Anchor recheck")
    dialog.reject()
    app.processEvents()


def test_timer_exception_aborts_instead_of_leaving_modal_dialog_open(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(_FakeTracker(_FakePipeline(object())), _monitor())  # type: ignore[arg-type]
    messages: list[str] = []
    dialog.failed.connect(messages.append)
    monkeypatch.setattr(dialog, "_tick", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    dialog.show()
    app.processEvents()

    dialog._guarded_tick()

    assert not dialog.isVisible()
    assert len(messages) == 1
    assert "[calibration]: RuntimeError: boom" in messages[0]


def test_legacy_geometry_solver_is_not_run_without_metric_intrinsics(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=False,
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.evaluate_auto_geometry",
        lambda *args, **kwargs: pytest.fail("legacy geometry solver must not run"),
    )

    dialog._evaluate_camera_offset()

    dialog.reject()
    app.processEvents()


def test_unlabelled_natural_motion_cannot_replace_guided_camera_axes(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics",
        lambda *args, **kwargs: pytest.fail("solver must wait for measured camera axes"),
    )

    needs_motion = dialog._begin_automatic_extrinsics_if_needed()

    assert needs_motion
    assert not dialog._automatic_extrinsics_attempted
    assert dialog.geometry_motion is not None
    assert not hasattr(pipeline, "monitor")
    dialog.reject()
    app.processEvents()


def test_automatic_geometry_starts_guided_axis_stage(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
    )
    needs_motion = dialog._begin_automatic_extrinsics_if_needed()

    assert needs_motion
    assert not dialog._automatic_extrinsics_attempted
    assert dialog.geometry_motion is not None
    assert dialog._mode == "geometry-motion"
    assert dialog._automatic_extrinsics_initial_reason == ""
    dialog.reject()
    app.processEvents()


def test_unrepeatable_five_point_xyz_collects_parallax_instead_of_aborting(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
    )
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.validate_screen_anchor_capture",
        lambda samples: SimpleNamespace(
            samples=samples,
            target_count=5,
            median_dispersion_deg=0.2,
            p95_dispersion_deg=0.4,
            p95_temporal_drift_deg=0.3,
        ),
    )
    monkeypatch.setattr(dialog, "_screen_center_foundation_frames", list)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.validate_physical_anchor_capture",
        lambda *args: SimpleNamespace(
            camera_frames=[object()] * 10,
            center_frames=[object()] * 10,
            camera_dispersion_deg=0.2,
            center_dispersion_deg=0.3,
            camera_temporal_drift_deg=0.1,
            center_temporal_drift_deg=0.2,
            measured_separation_deg=12.0,
        ),
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("automatic extrinsics were not repeatable across interleaved observations")
        ),
    )

    dialog._finish_physical_foundation()

    assert failures == []
    assert dialog._mode == "geometry-motion"
    assert dialog.geometry_motion is not None
    assert dialog._geometry_motion_before_calibration
    assert "not repeatable" in dialog._automatic_extrinsics_initial_reason
    assert dialog._instruction_title == dialog._tr("Automatic camera geometry")
    dialog.reject()
    app.processEvents()


def test_precalibration_parallax_solution_resumes_25_point_capture(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
    )
    dialog.geometry_motion = SimpleNamespace(timed_out=False, samples=[])
    dialog._geometry_motion_before_calibration = True
    estimate = CameraExtrinsicsEstimate(
        monitor=dialog.monitor,
        observation_count=60,
        lens_observation_count=10,
        center_observation_count=10,
        residual_median_mm=4.0,
        residual_p95_mm=8.0,
        condition_number=2.0,
        split_translation_mm=3.0,
        split_rotation_deg=0.2,
        origin_coverage_mm=np.asarray([60.0, 40.0, 70.0]),
        confidence=0.8,
        screen_anchor_observation_count=20,
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics",
        lambda *args, **kwargs: estimate,
    )
    monkeypatch.setattr(dialog, "_reproject_captured_data_for_geometry", lambda: None)
    monkeypatch.setattr(
        dialog,
        "_fit_and_begin_validation",
        lambda: pytest.fail("screen fitting must wait for the 25-point capture"),
    )

    dialog._finish_automatic_extrinsics()

    assert dialog._automatic_extrinsics_attempted
    assert not dialog._geometry_motion_before_calibration
    assert dialog._mode == "calibration"
    assert dialog._instruction_title == dialog._tr("25-point calibration")
    assert pipeline.monitor is dialog.monitor
    dialog.reject()
    app.processEvents()


def test_rejected_automatic_xyz_never_substitutes_manual_mount(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
        physical_camera_anchor_mm=None,
    )
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    assert dialog._begin_automatic_extrinsics_if_needed()
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("translation unobservable")),
    )

    dialog._finish_automatic_extrinsics()

    assert failures
    assert "translation unobservable" in failures[0]
    assert "No manual XYZ was substituted" in failures[0]
    assert dialog.extrinsics_estimate is None
    app.processEvents()


def test_axis_separation_failure_recaptures_guided_motion_instead_of_aborting(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(
        _FakeTracker(pipeline),  # type: ignore[arg-type]
        _monitor(),
        auto_geometry=True,
        metric_intrinsics_available=True,
    )
    dialog.geometry_motion = SimpleNamespace(timed_out=False, samples=[])
    dialog._geometry_motion_before_calibration = True
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.estimate_camera_extrinsics",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("guided head translations were not axis-separated (axis cosine 0.99)")
        ),
    )

    dialog._finish_automatic_extrinsics()

    assert failures == []
    assert dialog._geometry_motion_retry_attempts == 1
    assert dialog._geometry_motion_retry_reasons == [
        "guided head translations were not axis-separated (axis cosine 0.99)"
    ]
    assert not dialog._automatic_extrinsics_attempted
    assert dialog._mode == "geometry-motion"
    assert dialog.instruction_active
    assert "axis cosine 0.99" in dialog._instruction_text
    dialog.reject()
    app.processEvents()


def test_each_guided_geometry_direction_waits_for_space() -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(
        _FakeTracker(_FakePipeline(object())),  # type: ignore[arg-type]
        _monitor(),
        metric_intrinsics_available=True,
    )

    class TransitioningMotion:
        step_key = "neutral"
        complete = False
        timed_out = False
        instruction = "Hold your head naturally"
        coverage_mm = np.zeros(3)
        required_extent_mm = np.asarray([18.0, 14.0, 25.0])
        step_extent_fraction = 0.0
        step_sample_count = 0
        required_samples_per_step = 6
        status = "frame accepted"
        target = CalibrationTarget(960.0, 540.0, "geometry-center")
        progress = 0.1

        def update(self, result) -> None:
            del result
            self.step_key = "left"
            self.instruction = "Slide your whole head toward the screen's left edge"

        def restart_settle(self, now) -> None:
            del now

    dialog.geometry_motion = TransitioningMotion()  # type: ignore[assignment]
    dialog._mode = "geometry-motion"
    dialog._instruction_waiting_for_space = False
    dialog._instruction_resume_pending = False

    dialog._tick()

    assert dialog.instruction_active
    assert dialog._instruction_title == dialog._tr("Automatic camera geometry")
    assert dialog._tr(dialog.geometry_motion.instruction) in dialog._instruction_text
    _press_space(dialog)
    assert not dialog.instruction_active
    dialog.reject()
    app.processEvents()


def test_raw_validation_mode_exposes_its_own_target() -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(_FakeTracker(_FakePipeline(object())), _monitor())  # type: ignore[arg-type]
    target = CalibrationTarget(321.0, 456.0, "raw-holdout")
    dialog.validation = SimpleNamespace(target=target, progress=0.4)
    dialog._mode = "raw-validation-confirmation"

    active_target, progress = dialog._active_target()

    assert active_target is target
    assert progress == pytest.approx(0.4)
    dialog.reject()
    app.processEvents()


def test_failed_personal_raw_confirmation_rolls_back_and_rechecks_foundation(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    foundation = _monitor()
    personal = MonitorGeometry(
        1920,
        1080,
        531.0,
        299.0,
        np.zeros(3),
        gaze_bias_rotation=np.eye(3),
    )
    dialog = CalibrationDialog(_FakeTracker(pipeline), foundation)  # type: ignore[arg-type]
    candidate = object()
    dialog.monitor = personal
    dialog._raw_foundation_monitor = foundation
    dialog._personal_ray_corrector = candidate  # type: ignore[assignment]
    dialog._personal_ray_model_name = "candidate-ray"
    dialog.raw_baseline_metrics = _metrics(45.0, 80.0)
    dialog.raw_validation_metrics = _metrics(20.0, 35.0)
    dialog.validation = SimpleNamespace(observations=[object()], geometry_samples=[object()])
    dialog._mode = "raw-validation-confirmation"
    pipeline.set_ray_corrector(candidate)
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.calculate_validation_metrics",
        lambda *args, **kwargs: _metrics(90.0, 160.0),
    )

    dialog._finish_raw_validation()

    assert failures == []
    assert dialog._raw_confirmation_rollback_attempted
    assert dialog._personal_ray_corrector is None
    assert dialog._personal_ray_model_name == "two-anchor-foundation"
    assert dialog.monitor is foundation
    assert pipeline.monitor is foundation
    assert pipeline.ray_model is None
    assert dialog.raw_validation_metrics is dialog.raw_baseline_metrics
    assert dialog._mode == "raw-validation-confirmation"
    assert "candidate-ray rejected" in dialog._rejected_raw_candidate_note
    dialog.reject()
    app.processEvents()


def test_valid_foundation_continues_when_no_personal_candidate_is_observable(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog.validation = SimpleNamespace(
        observations=[object()],
        geometry_samples=[object()],
    )
    dialog._mode = "raw-validation-selection"
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.calculate_validation_metrics",
        lambda *args, **kwargs: _metrics(40.0, 70.0),
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.fit_personal_ray_candidates",
        lambda *args, **kwargs: (dialog.monitor, []),
    )
    failures: list[str] = []
    dialog.failed.connect(failures.append)

    dialog._finish_raw_validation()

    assert failures == []
    assert dialog._personal_ray_corrector is None
    assert dialog._personal_ray_model_name == "two-anchor-foundation"
    assert dialog._mode == "raw-validation-confirmation"
    dialog.reject()
    app.processEvents()


def test_failed_foundation_raw_confirmation_reports_failed_numeric_gates(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(_FakeTracker(_FakePipeline(object())), _monitor())  # type: ignore[arg-type]
    dialog._personal_ray_corrector = None
    dialog.raw_validation_metrics = _metrics(30.0, 50.0)
    dialog.validation = SimpleNamespace(observations=[object()], geometry_samples=[object()])
    dialog._mode = "raw-validation-confirmation"
    failures: list[str] = []
    dialog.failed.connect(failures.append)
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.calculate_validation_metrics",
        lambda *args, **kwargs: _metrics(120.0, 200.0),
    )

    dialog._finish_raw_validation()

    assert len(failures) == 1
    assert "median 120 > 100 px" in failures[0]
    assert "P95 200 > 180 px" in failures[0]
    assert "P95 repeatability 200 > 68 px" in failures[0]
    app.processEvents()


def test_accepted_raw_confirmation_keeps_raw_evidence_and_prepares_screen_holdout(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    raw_sample = object()
    corrected_sample = object()
    corrector = object()
    dialog._personal_ray_corrector = corrector  # type: ignore[assignment]
    dialog._personal_ray_model_name = "accepted-ray"
    dialog.raw_validation_metrics = _metrics(20.0, 35.0)
    dialog.validation = SimpleNamespace(
        observations=[object()],
        geometry_samples=[raw_sample],
    )
    dialog._mode = "raw-validation-confirmation"
    continued: list[bool] = []
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.calculate_validation_metrics",
        lambda *args, **kwargs: _metrics(22.0, 40.0),
    )

    def apply_corrector(*args, **kwargs) -> None:
        del args, kwargs
        dialog.validation.geometry_samples[:] = [corrected_sample]

    monkeypatch.setattr(dialog, "_apply_ray_corrector_to_captured_data", apply_corrector)
    monkeypatch.setattr(dialog, "_fit_and_begin_validation", lambda: continued.append(True))

    dialog._finish_raw_validation()

    assert continued == [True]
    assert dialog.raw_confirmation_geometry_samples == [raw_sample]
    assert dialog._screen_selection_geometry_samples == [corrected_sample]
    assert raw_sample not in dialog._screen_selection_geometry_samples
    dialog.reject()
    app.processEvents()


def test_raw_confirmation_is_reused_without_entering_screen_training(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = CalibrationDialog(_FakeTracker(_FakePipeline(object())), _monitor())  # type: ignore[arg-type]
    dialog._model = object()
    targets = [
        CalibrationTarget(300.0 + index * 200.0, 400.0, f"raw-{index}") for index in range(5)
    ]
    samples = [SimpleNamespace(target=target) for target in targets]
    observations = [ValidationObservation(target, target.x, target.y, 600.0) for target in targets]
    dialog._screen_selection_geometry_samples = samples  # type: ignore[assignment]
    finished: list[bool] = []
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.observations_for_model",
        lambda *args, **kwargs: observations,
    )
    monkeypatch.setattr(dialog, "_finish_validation", lambda: finished.append(True))

    reused = dialog._reuse_raw_confirmation_for_screen_selection()

    assert reused
    assert finished == [True]
    assert dialog._mode == "validation"
    assert dialog.validation is not None
    assert dialog.validation.complete
    assert dialog.validation.geometry_samples == samples
    assert dialog._consumed_validation_samples == []
    assert dialog.adaptive_samples == []
    assert "reused as the independent screen-model holdout" in dialog.model_selection_note
    dialog.reject()
    app.processEvents()


def test_static_calibration_completion_starts_validation_without_moving_stage(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._instruction_waiting_for_space = False
    dialog._instruction_resume_pending = False
    dialog.calibration.phase = CollectionPhase.COMPLETE
    calls: list[bool] = []
    monkeypatch.setattr(dialog, "_fit_and_begin_validation", lambda: calls.append(True))

    dialog._tick()

    assert calls == [True]
    assert not hasattr(dialog, "pursuit")
    dialog.reject()
    app.processEvents()


def test_inconsistent_fixation_is_removed_and_remeasured(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    bad_target = CalibrationTarget(1700.0, 900.0, "fixation-recheck")
    bad_sample = SimpleNamespace(target_x=bad_target.x, target_y=bad_target.y)
    dialog.calibration.samples.append(bad_sample)  # type: ignore[arg-type]
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.suspect_fixation_targets",
        lambda *args, **kwargs: (bad_target,),
    )

    dialog._fit_and_begin_validation()

    assert dialog._mode == "adaptive"
    assert dialog.adaptive is not None
    assert dialog.adaptive.targets == (bad_target,)
    assert bad_sample not in dialog.calibration.samples
    assert dialog._target_recheck_attempts[(1700.0, 900.0)] == 1
    assert dialog._instruction_title == dialog._tr("Fixation recheck")
    dialog.reject()
    app.processEvents()


def test_dense_model_selection_moves_to_pose_validation_before_final_report(
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    model = SimpleNamespace(comparison_results=[])
    pipeline = _FakePipeline(model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = model
    target = CalibrationTarget(900.0, 500.0, "center")
    observations = [ValidationObservation(target, 905.0, 504.0, 600.0)]
    dialog.validation = SimpleNamespace(geometry_samples=[], observations=observations)
    selection = SimpleNamespace(
        name="gaze-affine",
        model=model,
        observations=observations,
        metrics=_metrics(),
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.select_model_on_independent_holdout",
        lambda *args, **kwargs: selection,
    )
    dialog._finish_validation()

    assert dialog._adaptive_done
    assert dialog._mode == "pose"
    assert not dialog._final_test_active
    assert dialog.pose_benchmark is not None
    dialog.reject()
    app.processEvents()


def test_failed_final_holdout_starts_one_bounded_precision_rescue(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    pipeline = _FakePipeline(object())
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._adaptive_done = True
    target = CalibrationTarget(500.0, 400.0, "edge")
    dialog.validation = SimpleNamespace(
        observations=[ValidationObservation(target, 700.0, 500.0, 600.0)]
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.calculate_validation_metrics",
        lambda *args, **kwargs: _metrics(70.0, 120.0),
    )

    dialog._finish_validation()

    assert dialog._rescue_done
    assert dialog._mode == "adaptive"
    assert len(dialog.adaptive_sessions) == 1
    assert len(dialog.adaptive.targets) == 1
    dialog.reject()
    app.processEvents()


def test_adaptive_holdout_reselects_family_before_final_rescue(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    old_model = SimpleNamespace(comparison_results=[])
    new_model = SimpleNamespace(comparison_results=[])
    pipeline = _FakePipeline(old_model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = old_model
    dialog._selected_model_name = "old-family"
    dialog._adaptive_done = True
    target = CalibrationTarget(960.0, 540.0, "center")
    observations = [ValidationObservation(target, target.x, target.y, 600.0)]
    dialog.validation = SimpleNamespace(
        geometry_samples=[object()],
        observations=observations,
    )
    selection = SimpleNamespace(
        name="new-family",
        model=new_model,
        observations=observations,
        metrics=_metrics(10.0, 20.0),
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.select_model_on_independent_holdout",
        lambda *args, **kwargs: selection,
    )

    dialog._finish_validation()

    assert dialog._selected_model_name == "new-family"
    assert pipeline.model is new_model
    assert "Adaptive holdout selected new-family" in dialog.model_selection_note
    assert dialog._mode == "pose"
    dialog.reject()
    app.processEvents()


def test_late_recenter_accepts_large_uniform_vertical_drift_with_confirmation() -> None:
    """The offset must be cross-validated on a held-out split of the same
    capture (docs/RESEARCH_LOG.md: an earlier version fit the offset from
    `validation.observations` and then "confirmed" it improved `validation.
    geometry_samples` -- the same underlying capture, not independent data).
    Uses real (unmocked) observations_for_model/calculate_validation_metrics
    so the test actually exercises the fold split, not a mock that cannot
    tell the two folds apart.
    """
    app = QApplication.instance() or QApplication([])

    def _predict(features: np.ndarray) -> np.ndarray:
        # A repeatable session-wide drift: every sample's raw prediction is
        # offset (-80, +190) from its own target, regardless of which target
        # or which half of the capture it falls in.
        return np.asarray([features[0] - 80.0, features[1] + 190.0])

    base_model = SimpleNamespace(comparison_results=[], predict=_predict, is_fitted=True)
    pipeline = _FakePipeline(base_model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = base_model
    samples = []
    for index in range(7):
        target = CalibrationTarget(300.0 + index * 180.0, 500.0, f"late-{index}")
        for _ in range(6):
            samples.append(
                GeometryValidationSample(
                    target=target,
                    features=np.asarray([target.x, target.y]),
                    gaze_origin=np.zeros(3),
                    gaze_direction=np.asarray([0.0, 0.0, -1.0]),
                    confidence=1.0,
                    distance_mm=600.0,
                )
            )
    dialog.validation = SimpleNamespace(observations=[], geometry_samples=samples)

    accepted = dialog._apply_late_session_recenter(_metrics(200.0, 260.0))

    assert accepted
    assert pipeline.model is dialog._model
    assert np.asarray(dialog._model.offset_px) == pytest.approx([80.0, -190.0])
    dialog.reject()
    app.processEvents()


def test_late_recenter_rejects_an_offset_that_does_not_cross_validate() -> None:
    """Half the capture shows one drift, the other half a different, larger
    one -- not a repeatable session-wide offset. Each half's own fit should
    fail to improve the *other* half's held-out data, so the correction
    must be rejected even though it would have looked fine fit and checked
    against its own data (the leak this cross-validation replaced).
    """
    app = QApplication.instance() or QApplication([])
    call_count = {"n": 0}

    def _predict(features: np.ndarray) -> np.ndarray:
        call_count["n"] += 1
        # Alternate between two very different "drifts" per call, so the
        # two interleaved folds (even/odd sample index) see systematically
        # different biases and cannot validate each other.
        drift = (-80.0, 190.0) if call_count["n"] % 2 == 0 else (60.0, -30.0)
        return np.asarray([features[0] + drift[0], features[1] + drift[1]])

    base_model = SimpleNamespace(comparison_results=[], predict=_predict, is_fitted=True)
    pipeline = _FakePipeline(base_model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = base_model
    samples = []
    for index in range(7):
        target = CalibrationTarget(300.0 + index * 180.0, 500.0, f"late-{index}")
        for _ in range(6):
            samples.append(
                GeometryValidationSample(
                    target=target,
                    features=np.asarray([target.x, target.y]),
                    gaze_origin=np.zeros(3),
                    gaze_direction=np.asarray([0.0, 0.0, -1.0]),
                    confidence=1.0,
                    distance_mm=600.0,
                )
            )
    dialog.validation = SimpleNamespace(observations=[], geometry_samples=samples)

    accepted = dialog._apply_late_session_recenter(_metrics(200.0, 260.0))

    assert not accepted
    assert pipeline.model is base_model
    dialog.reject()
    app.processEvents()


def test_global_bias_refinement_cross_validates_before_applying() -> None:
    """_apply_global_bias_refinement shares _cross_validated_screen_bias
    with _apply_late_session_recenter; this just confirms the wiring at
    this call site (baseline sourced from self._validation_metrics, not a
    parameter) applies a repeatable offset that survives the held-out split.
    """
    app = QApplication.instance() or QApplication([])

    def _predict(features: np.ndarray) -> np.ndarray:
        return np.asarray([features[0] - 40.0, features[1] + 25.0])

    base_model = SimpleNamespace(comparison_results=[], predict=_predict, is_fitted=True)
    pipeline = _FakePipeline(base_model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = base_model
    dialog._validation_metrics = _metrics(200.0, 260.0)
    samples = []
    for index in range(7):
        target = CalibrationTarget(300.0 + index * 180.0, 500.0, f"bias-{index}")
        for _ in range(6):
            samples.append(
                GeometryValidationSample(
                    target=target,
                    features=np.asarray([target.x, target.y]),
                    gaze_origin=np.zeros(3),
                    gaze_direction=np.asarray([0.0, 0.0, -1.0]),
                    confidence=1.0,
                    distance_mm=600.0,
                )
            )
    dialog.validation = SimpleNamespace(observations=[], geometry_samples=samples)

    dialog._apply_global_bias_refinement()

    assert pipeline.model is dialog._model
    assert np.asarray(dialog._model.offset_px) == pytest.approx([40.0, -25.0])
    dialog.reject()
    app.processEvents()


def test_head_correction_still_runs_after_the_physical_ray_was_stabilized(
    monkeypatch,
) -> None:
    """Accepting the physical-ray fix used to skip screen-space head
    correction outright, on the reasoning that two corrections for one
    physical cause should not stack. A real session showed the ray fix
    leaves a large pose-dependent residual behind (459 -> 59 px on its own
    centre metric, yet still +50/+33 px of yaw-driven drift on the
    left/right pose steps), so the skip suppressed a correction that had
    real remaining error to remove. _apply_ray_corrector_to_captured_data
    re-projects the pose-benchmark frames through the accepted corrector,
    so the refinement fits the residual rather than stale features, and
    should_accept_pose_refinement still gates it bidirectionally.
    """
    app = QApplication.instance() or QApplication([])
    model = SimpleNamespace(comparison_results=[])
    pipeline = _FakePipeline(model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = model
    dialog._validation_metrics = _metrics()
    target = CalibrationTarget(900.0, 500.0, "center")
    observations = [ValidationObservation(target, 905.0, 504.0, 600.0)]
    dialog.validation = SimpleNamespace(geometry_samples=[], observations=observations)
    dialog.pose_benchmark = SimpleNamespace(
        training_frames=[],
        held_out_frames=[],
        training_samples=[],
        target=target,
        errors={},
    )
    # Skip the one-time stabilization/geometry block: this test is about what
    # happens *after* a ray correction was already accepted.
    dialog._pose_base_model = model
    dialog._pose_base_metrics = dialog._validation_metrics
    dialog._pose_base_observations = list(observations)
    dialog.ray_stabilization_accepted = True

    calls: list[bool] = []

    def _record() -> tuple[dict[str, float], dict[str, float]]:
        calls.append(True)
        return {}, {}

    monkeypatch.setattr(dialog, "_decide_pose_refinement", _record)

    dialog._finish_pose_benchmark()

    assert calls == [True]
    dialog.reject()
    app.processEvents()


def _pose_refinement_dialog(monkeypatch, errors: dict[str, float]) -> CalibrationDialog:
    model = SimpleNamespace(comparison_results=[])
    pipeline = _FakePipeline(model)
    dialog = CalibrationDialog(_FakeTracker(pipeline), _monitor())  # type: ignore[arg-type]
    dialog._model = model
    dialog._validation_metrics = _metrics()
    target = CalibrationTarget(960.0, 540.0, "pose-center")
    dialog.validation = SimpleNamespace(geometry_samples=[], observations=[])
    dialog.pose_benchmark = SimpleNamespace(
        training_frames=[object()] * 40,
        held_out_frames=[object()] * 40,
        training_samples=[object()] * 40,
        target=target,
        errors={},
        yaw_convention_conflict=False,
        pitch_convention_conflict=False,
    )
    monkeypatch.setattr(
        "eyetracker.ui.calibration_dialog.pose_metrics_for_model",
        lambda frames, model, target: (dict(errors), {"left": errors.get("left", 0.0)}),
    )
    return dialog


def test_head_movement_refinement_is_skipped_when_head_motion_barely_moved_the_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Correcting a leak this small costs more variance than it removes.

    Measured against the recorded head-following benchmark runs: the one
    session whose uncorrected drift sat under the bar was also the only one
    the fitted correction made worse, on a still head *and* a moving one.
    """
    app = QApplication.instance() or QApplication([])
    # 531 mm across 1920 px: 60 px is about 17 mm, half the 35 mm bar.
    dialog = _pose_refinement_dialog(monkeypatch, {"center": 10.0, "left": 60.0})

    errors, _ = dialog._decide_pose_refinement()

    assert dialog.pose_refinement_accepted is False
    assert dialog.pose_refinement_gain == 0.0
    assert "very little" in dialog.pose_refinement_note
    assert errors == {"center": 10.0, "left": 60.0}
    dialog.reject()
    app.processEvents()


def test_a_large_head_motion_leak_still_reaches_the_refinement_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    # 400 px is about 111 mm, comfortably past the bar. The motion-direction
    # conflict is the next gate in line, so seeing *its* note proves the leak
    # bar let this session through rather than stopping it first.
    dialog = _pose_refinement_dialog(monkeypatch, {"center": 10.0, "left": 400.0})
    dialog.pose_benchmark.yaw_convention_conflict = True

    dialog._decide_pose_refinement()

    assert "very little" not in dialog.pose_refinement_note
    assert "direction could not be confirmed" in dialog.pose_refinement_note
    dialog.reject()
    app.processEvents()
