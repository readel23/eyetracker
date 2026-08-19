from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from eyetracker.config import ScreenConfig
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.ui.geometry_scene import GeometrySceneDialog
from eyetracker.vision.models import HeadPose
from tests.test_calibration import _vision_result


class _FakeTracker:
    def __init__(self) -> None:
        result = _vision_result(1)
        self.result = replace(
            result,
            gaze=replace(result.gaze, raw_ray=result.gaze.ray),
            head_pose=HeadPose(
                tz=600.0,
                confidence=1.0,
                rotation_vector=np.zeros((3, 1), dtype=np.float64),
                translation_vector=np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64),
            ),
        )

    def latest_result(self, after_sequence: int):
        return self.result if after_sequence < self.result.sequence else None


def test_live_3d_scene_reports_face_eyes_ray_and_intersection() -> None:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    monitor = MonitorGeometry.from_config(
        ScreenConfig(
            pixel_width=1920,
            pixel_height=1080,
            physical_width_mm=531.0,
            physical_height_mm=299.0,
        )
    )
    tracker = _FakeTracker()
    dialog = GeometrySceneDialog(lambda: monitor, lambda: tracker, language="en")
    dialog.show()
    app.processEvents()

    info = dialog.info.text()
    assert "Monitor center XYZ" in info
    assert "Camera position XYZ" in info
    assert "Fallback camera geometry is active" in info
    assert "Face distance is only an estimate" in info
    assert "Camera yaw/pitch/roll" in info
    assert "Face center XYZ" in info
    assert "Geometry-scaled face distance" in info
    assert "Raw solvePnP translation norm" in info
    assert "Left eye XYZ" in info
    assert "Right eye XYZ" in info
    assert "Eye Y relative to monitor center" in info
    assert "Gaze direction" in info
    assert "Pipeline confidences" in info
    assert "face 1.00; pose 1.00" in info
    assert "left eye 0.00; right eye 0.00" in info
    assert "Per-eye gaze directions" in info
    assert "active backend outputs one fused face-gaze direction" in info
    assert "Physical projection: invalid" in info
    assert "Neural RAW ray hit" in info
    assert "Pose-stabilized ray hit" in info
    assert "Final calibrated point" in info
    assert "RAW to FINAL correction" in info
    assert "Head yaw/pitch/roll" in info

    dialog.close()
    app.processEvents()


def test_live_3d_scene_identifies_automatic_extrinsics_observations() -> None:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    monitor = replace(
        MonitorGeometry.from_config(ScreenConfig()),
        camera_geometry_source="automatic-gaze-parallax",
        camera_geometry_confidence=0.73,
        camera_geometry_residual_mm=8.5,
        camera_geometry_observations=240,
    )
    dialog = GeometrySceneDialog(lambda: monitor, lambda: _FakeTracker(), language="en")
    dialog.show()
    app.processEvents()

    info = dialog.info.text()
    assert "automatic-gaze-parallax" in info
    assert "0.73 / 8.5 mm" in info
    assert "known screen targets, lens fixation and measured eye-origin parallax" in info
    assert "manual XYZ/rotation are not used" in info

    dialog.close()
    app.processEvents()


def test_live_3d_scene_discloses_unobserved_rotation_for_xyz_only_geometry() -> None:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    monitor = replace(
        MonitorGeometry.from_config(ScreenConfig()),
        camera_geometry_source="automatic-xyz-only",
        camera_geometry_confidence=0.0,
        camera_geometry_residual_mm=6.2,
        camera_geometry_observations=180,
    )
    dialog = GeometrySceneDialog(lambda: monitor, lambda: _FakeTracker(), language="en")
    dialog.show()
    app.processEvents()

    info = dialog.info.text()
    assert "automatic-xyz-only" in info
    # The whole point of this source label is that it must not read like the
    # rotation-observed automatic paths: the scene must say plainly that
    # camera rotation/tilt is not measured here.
    assert "rotation" in info.lower() and "not observed" in info.lower()

    dialog.close()
    app.processEvents()


def test_experimental_scene_labels_candidate_and_personal_eye_model() -> None:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    monitor = replace(
        MonitorGeometry.from_config(ScreenConfig()),
        camera_geometry_source="experimental-point-bundle-rejected",
        camera_geometry_observations=176,
    )
    eye_model = np.asarray([1.5, -42.0, 43.0])
    dialog = GeometrySceneDialog(
        lambda: monitor,
        lambda: _FakeTracker(),
        language="en",
        eye_center_model_mm=eye_model,
    )
    dialog.show()
    app.processEvents()

    info = dialog.info.text()
    assert "Experimental point-only geometry" in info
    assert "rejected; shown for diagnosis only" in info
    assert "has not replaced the working profile" in info
    assert "Experimental cyclopean eye model XYZ" in info

    dialog.close()
    app.processEvents()
