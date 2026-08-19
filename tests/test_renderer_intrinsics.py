from __future__ import annotations

import numpy as np

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.vision.renderer import _project_camera_point


def test_debug_projection_uses_calibrated_camera_matrix() -> None:
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=640,
        calibration_height=480,
        matrix=np.asarray([[800.0, 0.0, 300.0], [0.0, 780.0, 250.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(5),
        rms_error=0.2,
        image_count=20,
    )
    point = np.asarray([100.0, 50.0, 1000.0])
    assert _project_camera_point(point, (640, 480), intrinsics) == (380, 289)
