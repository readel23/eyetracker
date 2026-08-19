from __future__ import annotations

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.interfaces import GazeEstimator


def create_gaze_estimator(
    config: GazeConfig, intrinsics: CameraIntrinsics | None = None
) -> GazeEstimator | None:
    if not config.enabled:
        return None
    if config.backend == "eth-xgaze":
        return ETHXGazeEstimator(config, intrinsics)
    raise ValueError(f"unsupported gaze backend: {config.backend}")
