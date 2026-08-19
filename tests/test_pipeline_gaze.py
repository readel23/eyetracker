from __future__ import annotations

import time

import numpy as np
import pytest

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.model import PolynomialRidgeCalibrationModel
from eyetracker.camera.frame import CameraFrame
from eyetracker.config import ScreenConfig, VisionConfig
from eyetracker.filtering.one_euro import OneEuroGazeFilter
from eyetracker.gaze.interfaces import GazeEstimator
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.projector import ScreenProjector
from eyetracker.vision.eye_cropper import LEFT_EYE_POINTS, RIGHT_EYE_POINTS
from eyetracker.vision.interfaces import FaceLandmarker, HeadPoseEstimator
from eyetracker.vision.models import EyeObservation, FaceObservation, HeadPose
from eyetracker.vision.pipeline import VisionPipeline


class FakeLandmarker(FaceLandmarker):
    def __init__(self, face: FaceObservation) -> None:
        self.face = face

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int) -> FaceObservation:
        del image_bgr, timestamp_ms
        return self.face

    def close(self) -> None:
        return None


class FakeHeadPoseEstimator(HeadPoseEstimator):
    def estimate(self, face: FaceObservation, image_size: tuple[int, int]) -> HeadPose:
        del face, image_size
        return HeadPose(
            confidence=1.0,
            rotation_vector=np.zeros((3, 1), dtype=np.float64),
            translation_vector=np.asarray([[0.0], [0.0], [600.0]]),
        )


class InvalidHeadPoseEstimator(HeadPoseEstimator):
    def estimate(self, face: FaceObservation, image_size: tuple[int, int]) -> HeadPose:
        del face, image_size
        return HeadPose()


class FakeGazeEstimator(GazeEstimator):
    def predict(
        self,
        image_bgr: np.ndarray,
        face: FaceObservation,
        left_eye: EyeObservation | None,
        right_eye: EyeObservation | None,
        head_pose: HeadPose,
    ) -> GazePrediction:
        del image_bgr, face, head_pose
        assert left_eye is not None
        assert right_eye is not None
        vector = np.asarray([0.0, -161.5, -600.0], dtype=np.float64)
        vector /= np.linalg.norm(vector)
        return GazePrediction(
            yaw=5.0,
            pitch=-5.0,
            vector_3d=vector,
            confidence=0.8,
            ray=GazeRay(np.asarray([0.0, 0.0, 600.0]), vector),
            inference_ms=4.0,
            backend="fake",
            appearance_embedding=np.linspace(0.0, 1.0, 512, dtype=np.float64),
        )

    def close(self) -> None:
        return None


def _face() -> FaceObservation:
    pixels = np.full((478, 3), [320.0, 240.0, 0.0], dtype=np.float64)
    left = np.asarray(
        [[220, 200], [235, 190], [250, 190], [270, 200], [250, 210], [235, 210]],
        dtype=np.float64,
    )
    right = left + np.asarray([150.0, 0.0])
    pixels[LEFT_EYE_POINTS, :2] = left
    pixels[RIGHT_EYE_POINTS, :2] = right
    normalized = pixels.copy()
    normalized[:, 0] /= 640.0
    normalized[:, 1] /= 480.0
    return FaceObservation(normalized, pixels, 1.0)


def test_pipeline_forwards_valid_sample_to_gaze_backend() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    now = time.perf_counter()
    frame = CameraFrame(1, now, time.time(), 2.0, image, capture_fps=59.5)
    pipeline = VisionPipeline(
        FakeLandmarker(_face()),
        FakeHeadPoseEstimator(),
        VisionConfig(),
        FakeGazeEstimator(),
        ScreenProjector([MonitorGeometry.from_config(ScreenConfig())]),
    )
    result = pipeline.process(frame)

    assert result.gaze is not None
    assert result.gaze.backend == "fake"
    assert result.screen_point is not None
    assert result.screen_point.valid
    assert result.screen_point.raw_x == pytest.approx(960.0)
    assert result.screen_point.raw_y == pytest.approx(540.0)
    assert result.calibration_features is not None
    assert result.calibration_features.shape == (len(FEATURE_NAMES),)
    appearance_start = FEATURE_NAMES.index("appearance_000")
    assert result.calibration_features[appearance_start:] == pytest.approx(
        np.linspace(0.0, 1.0, 512)
    )
    assert result.confidence == 0.8
    assert result.blink is False
    assert result.gaze_valid
    assert result.annotated_bgr.shape == image.shape
    assert result.metrics.total_latency_ms >= result.metrics.processing_ms + 2.0
    assert result.metrics.capture_fps == 59.5
    assert result.metrics.dropped_frames == 0

    next_result = pipeline.process(
        CameraFrame(4, time.perf_counter(), time.time(), 2.0, image, capture_fps=58.0)
    )
    assert next_result.metrics.capture_fps == 58.0
    assert next_result.metrics.dropped_frames == 2
    pipeline.close()


def test_pipeline_marks_below_threshold_prediction_invalid() -> None:
    image = np.random.default_rng(8).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    pipeline = VisionPipeline(
        FakeLandmarker(_face()),
        FakeHeadPoseEstimator(),
        VisionConfig(minimum_gaze_confidence=0.9),
        FakeGazeEstimator(),
        ScreenProjector([MonitorGeometry.from_config(ScreenConfig())]),
    )
    result = pipeline.process(CameraFrame(1, time.perf_counter(), time.time(), 1.0, image))
    pipeline.close()

    assert result.screen_point is not None and result.screen_point.valid
    assert result.confidence == pytest.approx(0.8)
    assert not result.gaze_valid


def test_pipeline_stabilizes_before_projection_and_preserves_neural_raw_ray() -> None:
    image = np.random.default_rng(81).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    coefficients = np.zeros((9, 2), dtype=np.float64)
    coefficients[0] = [2.0, -3.0]
    corrector = PoseConsistentRayCorrector(
        np.zeros(4),
        np.ones(4),
        np.full(4, -2.0),
        np.full(4, 2.0),
        coefficients,
    )
    pipeline = VisionPipeline(
        FakeLandmarker(_face()),
        FakeHeadPoseEstimator(),
        VisionConfig(),
        FakeGazeEstimator(),
        ScreenProjector([MonitorGeometry.from_config(ScreenConfig())]),
        ray_corrector=corrector,
    )
    result = pipeline.process(CameraFrame(1, time.perf_counter(), time.time(), 1.0, image))
    pipeline.close()

    assert result.gaze is not None
    assert result.gaze.raw_ray is not None
    np.testing.assert_allclose(
        result.gaze.raw_ray.direction,
        FakeGazeEstimator()
        .predict(
            image,
            _face(),
            result.left_eye,
            result.right_eye,
            result.head_pose,
        )
        .ray.direction,
    )
    assert not np.allclose(result.gaze.ray.direction, result.gaze.raw_ray.direction)


def test_pipeline_does_not_call_gaze_backend_when_head_pose_is_invalid() -> None:
    image = np.random.default_rng(9).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    pipeline = VisionPipeline(
        FakeLandmarker(_face()),
        InvalidHeadPoseEstimator(),
        VisionConfig(),
        FakeGazeEstimator(),
        ScreenProjector([MonitorGeometry.from_config(ScreenConfig())]),
    )
    result = pipeline.process(CameraFrame(1, time.perf_counter(), time.time(), 1.0, image))
    pipeline.close()

    assert result.face is not None
    assert result.head_pose.confidence == 0.0
    assert result.gaze is None
    assert result.screen_point is None
    assert result.confidence == 0.0
    assert not result.gaze_valid


def test_pipeline_resets_temporal_filter_after_tracking_gap() -> None:
    image = np.random.default_rng(91).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    landmarker = FakeLandmarker(_face())
    gaze_filter = OneEuroGazeFilter()
    pipeline = VisionPipeline(
        landmarker,
        FakeHeadPoseEstimator(),
        VisionConfig(),
        FakeGazeEstimator(),
        ScreenProjector([MonitorGeometry.from_config(ScreenConfig())]),
        temporal_filter=gaze_filter,
    )
    started = time.perf_counter()
    first = pipeline.process(CameraFrame(1, started, time.time(), 1.0, image))
    assert first.gaze_valid
    assert gaze_filter._last_timestamp is not None

    landmarker.face = None  # type: ignore[assignment]
    missing = pipeline.process(CameraFrame(2, started + 0.5, time.time(), 1.0, image))
    assert not missing.gaze_valid
    assert gaze_filter._last_timestamp is None
    pipeline.close()


def test_passive_adaptation_is_transactional_and_bounded() -> None:
    rng = np.random.default_rng(101)
    features = rng.normal(size=(30, len(FEATURE_NAMES)))
    targets = np.column_stack((960.0 + features[:, 0] * 120.0, 540.0 + features[:, 1] * 90.0))
    model = PolynomialRidgeCalibrationModel(alpha=1.0)
    model.fit(features, targets)
    pipeline = VisionPipeline(
        FakeLandmarker(_face()),
        FakeHeadPoseEstimator(),
        VisionConfig(),
        calibration_model=model,
    )
    probe = features[0]
    before = model.predict(probe)
    modest_target = before + np.asarray([100.0, 0.0])

    assert pipeline.adapt_calibration(
        probe, float(modest_target[0]), float(modest_target[1]), weight=0.03
    )
    adapted_model = pipeline.calibration_model()
    assert adapted_model is not None
    adapted = adapted_model.predict(probe)
    assert np.linalg.norm(adapted - modest_target) < np.linalg.norm(before - modest_target)
    checkpoint = adapted.copy()

    huge_target = checkpoint + np.asarray([500.0, 0.0])
    assert not pipeline.adapt_calibration(
        probe, float(huge_target[0]), float(huge_target[1]), weight=1.0
    )
    restored = pipeline.calibration_model()
    assert restored is not None
    np.testing.assert_allclose(restored.predict(probe), checkpoint)
    pipeline.close()
