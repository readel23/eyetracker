from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.calibration.face_shape_refinement import (
    fit_rigid_shape_scales,
)
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

_RIGID_POSITIONS = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
_RIGID_MODEL_MM = SolvePnPHeadPoseEstimator.MODEL_POINTS[_RIGID_POSITIONS]


def _synthetic_landmarks(
    true_width_scale: float,
    true_depth_scale: float,
    *,
    n_frames: int = 200,
    noise_px: float = 0.3,
    seed: int = 0,
) -> list[np.ndarray]:
    """Realistic pose diversity (yaw/pitch spanning what pose-benchmark
    sessions actually cover this week, not just a narrow range) with a
    known ground-truth rigid-subset shape to recover.
    """
    matrix = np.asarray([[1500.0, 0.0, 640.0], [0.0, 1500.0, 360.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    true_model = _RIGID_MODEL_MM * np.asarray([true_width_scale, 1.0, true_depth_scale])
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_frames):
        yaw = rng.uniform(-25.0, 25.0)
        pitch = rng.uniform(-20.0, 20.0)
        roll = rng.uniform(-8.0, 8.0)
        rotation = np.radians([pitch, yaw, roll])
        translation = np.asarray(
            [rng.uniform(-60.0, 60.0), rng.uniform(-40.0, 40.0), rng.uniform(550.0, 750.0)]
        )
        points, _ = cv2.projectPoints(true_model, rotation, translation, matrix, distortion)
        points = points.reshape(-1, 2) + rng.normal(0.0, noise_px, (len(true_model), 2))
        full = np.zeros((11, 2))
        full[_RIGID_POSITIONS] = points
        frames.append(full)
    return frames, matrix, distortion


def test_recovers_known_width_and_depth_scale() -> None:
    frames, matrix, distortion = _synthetic_landmarks(1.10, 0.92)

    fit = fit_rigid_shape_scales(frames, matrix, distortion)

    assert fit.converged
    assert fit.width_scale == pytest.approx(1.10, abs=0.02)
    assert fit.depth_scale == pytest.approx(0.92, abs=0.02)
    assert fit.rigid_rms_after_px < fit.rigid_rms_before_px
    assert fit.rigid_rms_after_px < 1.0


def test_recovers_a_second_different_ground_truth() -> None:
    """One recovery proves the solver can hit a target; a different one
    rules out a coincidence at a single value.
    """
    frames, matrix, distortion = _synthetic_landmarks(0.88, 1.15, seed=11)

    fit = fit_rigid_shape_scales(frames, matrix, distortion)

    assert fit.width_scale == pytest.approx(0.88, abs=0.02)
    assert fit.depth_scale == pytest.approx(1.15, abs=0.02)


def test_canonical_ground_truth_recovers_scales_near_one() -> None:
    """A user whose rigid-subset proportions genuinely match canonical
    should not have the fit invent a correction from noise alone.
    """
    frames, matrix, distortion = _synthetic_landmarks(1.0, 1.0, seed=3)

    fit = fit_rigid_shape_scales(frames, matrix, distortion)

    assert fit.width_scale == pytest.approx(1.0, abs=0.02)
    assert fit.depth_scale == pytest.approx(1.0, abs=0.02)


def test_width_only_mode_recovers_width_and_leaves_depth_at_one() -> None:
    """Real-session comparison (scripts/compare_face_shape_refinement.py)
    found depth_scale unstable across sessions (~28% spread) against
    width_scale's tight ~5.5% -- fit_depth=False is the mode actually
    worth trusting. True depth here is 1.0 so this cannot also be read as
    "depth doesn't matter"; it only checks width recovery is unaffected by
    turning depth fitting off.
    """
    frames, matrix, distortion = _synthetic_landmarks(1.08, 1.0, seed=5)

    fit = fit_rigid_shape_scales(frames, matrix, distortion, fit_depth=False)

    assert fit.width_scale == pytest.approx(1.08, abs=0.02)
    assert fit.depth_scale == 1.0
    assert fit.rigid_rms_after_px < fit.rigid_rms_before_px


def test_rejects_too_few_frames() -> None:
    frames, matrix, distortion = _synthetic_landmarks(1.0, 1.0, n_frames=10)

    with pytest.raises(ValueError, match="too few"):
        fit_rigid_shape_scales(frames, matrix, distortion)
