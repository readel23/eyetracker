from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from eyetracker.gaze.models import GazePrediction
    from eyetracker.screen.geometry import ScreenPoint

FloatArray = NDArray[np.float64]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class FaceObservation:
    landmarks_normalized: FloatArray
    landmarks_pixels: FloatArray
    confidence: float
    transformation_matrix: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class HeadPose:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    confidence: float = 0.0
    rotation_vector: FloatArray | None = None
    translation_vector: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class EyeObservation:
    image_bgr: ImageArray
    bounding_box: tuple[int, int, int, int]
    aspect_ratio: float
    confidence: float


@dataclass(frozen=True, slots=True)
class PipelineMetrics:
    camera_read_ms: float
    processing_ms: float
    total_latency_ms: float
    fps: float
    capture_fps: float = 0.0
    dropped_frames: int = 0


@dataclass(frozen=True, slots=True)
class VisionResult:
    sequence: int
    timestamp_unix: float
    source_bgr: ImageArray
    annotated_bgr: ImageArray
    face: FaceObservation | None
    head_pose: HeadPose
    left_eye: EyeObservation | None
    right_eye: EyeObservation | None
    gaze: GazePrediction | None
    screen_point: ScreenPoint | None
    calibration_features: FloatArray | None
    blink: bool
    blink_state: str
    confidence: float
    gaze_valid: bool
    metrics: PipelineMetrics
