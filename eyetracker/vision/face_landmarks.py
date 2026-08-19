from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.config import VisionConfig
from eyetracker.vision.geometry import normalized_to_pixels
from eyetracker.vision.interfaces import FaceLandmarker
from eyetracker.vision.models import FaceObservation


class MediaPipeFaceLandmarker(FaceLandmarker):
    """MediaPipe Tasks backend in VIDEO mode.

    The application already performs latest-frame scheduling, so VIDEO mode
    keeps native temporal tracking while the Python worker controls dropping.
    """

    def __init__(self, config: VisionConfig) -> None:
        model_path = Path(config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}. Run `python scripts/download_models.py`."
            )
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("MediaPipe is not installed; run `pip install -e .`") from exc

        self._mp = mp
        self._input_max_width = config.landmarker_input_max_width
        if self._input_max_width <= 0:
            raise ValueError("landmarker input maximum width must be positive")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=config.min_face_detection_confidence,
            min_face_presence_confidence=config.min_face_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, image_bgr: NDArray[np.uint8], timestamp_ms: int) -> FaceObservation | None:
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        height, width = image_bgr.shape[:2]
        inference_image = image_bgr
        if width > self._input_max_width:
            scale = self._input_max_width / width
            inference_image = cv2.resize(
                image_bgr,
                (self._input_max_width, max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        image_rgb = cv2.cvtColor(inference_image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None

        landmarks = np.asarray(
            [[point.x, point.y, point.z] for point in result.face_landmarks[0]],
            dtype=np.float64,
        )
        pixels = normalized_to_pixels(landmarks, width, height)
        pixels[:, 2] *= width
        inside = (
            (landmarks[:, 0] >= 0.0)
            & (landmarks[:, 0] <= 1.0)
            & (landmarks[:, 1] >= 0.0)
            & (landmarks[:, 1] <= 1.0)
        )
        landmark_visibility = float(np.mean(inside))
        transformation = None
        matrices = getattr(result, "facial_transformation_matrixes", None)
        if matrices:
            transformation = np.asarray(matrices[0], dtype=np.float64)
        return FaceObservation(landmarks, pixels, landmark_visibility, transformation)

    def close(self) -> None:
        self._landmarker.close()
