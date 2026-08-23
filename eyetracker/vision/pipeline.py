from __future__ import annotations

import threading
import time

import numpy as np

from eyetracker.calibration.features import extract_calibration_features
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.camera.frame import CameraFrame
from eyetracker.config import VisionConfig
from eyetracker.filtering.interfaces import TemporalFilter
from eyetracker.gaze.interfaces import GazeEstimator
from eyetracker.gaze.ray_corrector import RayCorrector
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.projector import ScreenProjector
from eyetracker.vision.blink_detector import BlinkDetector
from eyetracker.vision.eye_cropper import EyeCropper
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator
from eyetracker.vision.interfaces import FaceLandmarker, HeadPoseEstimator
from eyetracker.vision.models import HeadPose, PipelineMetrics, VisionResult
from eyetracker.vision.quality_estimator import face_image_quality_confidence, pose_confidence
from eyetracker.vision.renderer import render_debug_frame


class VisionPipeline:
    def __init__(
        self,
        landmarker: FaceLandmarker,
        head_pose_estimator: HeadPoseEstimator,
        config: VisionConfig,
        gaze_estimator: GazeEstimator | None = None,
        screen_projector: ScreenProjector | None = None,
        calibration_model: CalibrationModel | None = None,
        temporal_filter: TemporalFilter | None = None,
        ray_corrector: RayCorrector | None = None,
    ) -> None:
        self.landmarker = landmarker
        self.head_pose_estimator = head_pose_estimator
        self.config = config
        self.gaze_estimator = gaze_estimator
        self.screen_projector = screen_projector
        self._calibration_model = calibration_model
        self._ray_corrector = ray_corrector
        self._calibration_lock = threading.Lock()
        self.temporal_filter = temporal_filter
        self.eye_cropper = EyeCropper(config.eye_crop_size)
        self.blink_detector = BlinkDetector()
        self._fps_ema = 0.0
        self._last_completed: float | None = None
        self._last_frame_sequence: int | None = None
        self._dropped_frames = 0
        self._last_filter_update: float | None = None

    def process(self, frame: CameraFrame) -> VisionResult:
        started = time.perf_counter()
        if self._last_frame_sequence is not None:
            self._dropped_frames += max(0, frame.sequence - self._last_frame_sequence - 1)
        self._last_frame_sequence = frame.sequence
        timestamp_ms = int(frame.captured_monotonic * 1000)
        face = self.landmarker.detect(frame.image_bgr, timestamp_ms)
        height, width = frame.image_bgr.shape[:2]
        pose = HeadPose()
        left_eye = right_eye = None
        gaze = None
        screen_point = None
        calibration_features = None
        blink = False
        confidence = 0.0
        if face is not None:
            pose = self.head_pose_estimator.estimate(face, (width, height))
            left_eye, right_eye = self.eye_cropper.crop_pair(frame.image_bgr, face)
            eye_confidences = [eye.confidence for eye in (left_eye, right_eye) if eye is not None]
            eye_confidence = float(np.mean(eye_confidences)) if eye_confidences else 0.0
            self.blink_detector.update(left_eye, right_eye)
            blink = self.blink_detector.gaze_blocked
            frame_quality = face_image_quality_confidence(
                frame.image_bgr,
                face.landmarks_pixels,
                self.config.blur_reference_variance,
            )
            confidence = float(
                np.clip(
                    face.confidence
                    * pose.confidence
                    * eye_confidence
                    * frame_quality
                    * pose_confidence(pose.yaw, pose.pitch, pose.roll),
                    0.0,
                    1.0,
                )
            )
            if blink:
                confidence = 0.0
            elif (
                self.gaze_estimator is not None
                and pose.rotation_vector is not None
                and pose.translation_vector is not None
                and pose.confidence > 0.0
            ):
                gaze = self.gaze_estimator.predict(frame.image_bgr, face, left_eye, right_eye, pose)
                with self._calibration_lock:
                    ray_corrector = self._ray_corrector
                if ray_corrector is not None:
                    gaze = ray_corrector.correct_prediction(gaze, pose, face)
                confidence = min(confidence, gaze.confidence)
                with self._calibration_lock:
                    screen_projector = self.screen_projector
                    calibration_model = self._calibration_model
                if screen_projector is not None:
                    screen_point = screen_projector.project(gaze.ray)
                    try:
                        calibration_features = extract_calibration_features(
                            gaze,
                            pose,
                            face,
                            left_eye,
                            right_eye,
                            screen_point,
                            screen_projector.monitors[0],
                        )
                    except ValueError:
                        calibration_features = None
                    if calibration_features is not None:
                        with self._calibration_lock:
                            calibrated = (
                                calibration_model.predict(calibration_features)
                                if calibration_model is not None and calibration_model.is_fitted
                                else None
                            )
                        if calibrated is not None:
                            screen_point = screen_point.with_calibration(
                                float(calibrated[0]),
                                float(calibrated[1]),
                                screen_projector.monitors[0],
                            )
                    if (
                        self.temporal_filter is not None
                        and screen_point.valid
                        and confidence >= self.config.minimum_gaze_confidence
                    ):
                        filtered_x, filtered_y = self.temporal_filter.filter(
                            screen_point.corrected_x,
                            screen_point.corrected_y,
                            frame.captured_monotonic,
                        )
                        screen_point = screen_point.with_filter(
                            filtered_x,
                            filtered_y,
                            screen_projector.monitors[0],
                        )
                        self._last_filter_update = frame.captured_monotonic

        # Do not drag a stale filtered point back into view after the user
        # looked away, left the frame, or kept their eyes closed. Short blinks
        # retain continuity; a real tracking gap starts from the fresh point.
        if (
            self.temporal_filter is not None
            and self._last_filter_update is not None
            and frame.captured_monotonic - self._last_filter_update >= 0.35
        ):
            self.temporal_filter.reset()
            self._last_filter_update = None

        annotated = render_debug_frame(
            frame.image_bgr,
            face,
            pose,
            left_eye,
            right_eye,
            gaze,
            getattr(self.head_pose_estimator, "intrinsics", None),
        )
        completed = time.perf_counter()
        if self._last_completed is not None:
            instant_fps = 1.0 / max(completed - self._last_completed, 1e-9)
            self._fps_ema = (
                instant_fps if self._fps_ema == 0 else 0.15 * instant_fps + 0.85 * self._fps_ema
            )
        self._last_completed = completed
        metrics = PipelineMetrics(
            camera_read_ms=frame.read_latency_ms,
            processing_ms=(completed - started) * 1000.0,
            total_latency_ms=(
                frame.read_latency_ms + (completed - frame.captured_monotonic) * 1000.0
            ),
            fps=self._fps_ema,
            capture_fps=frame.capture_fps,
            dropped_frames=self._dropped_frames,
        )
        gaze_valid = bool(
            screen_point is not None
            and screen_point.valid
            and not blink
            and confidence >= self.config.minimum_gaze_confidence
        )
        return VisionResult(
            sequence=frame.sequence,
            timestamp_unix=frame.timestamp_unix,
            source_bgr=frame.image_bgr,
            annotated_bgr=annotated,
            face=face,
            head_pose=pose,
            left_eye=left_eye,
            right_eye=right_eye,
            gaze=gaze,
            screen_point=screen_point,
            calibration_features=calibration_features,
            blink=blink,
            blink_state=self.blink_detector.state.value if face is not None else "closed",
            confidence=confidence,
            gaze_valid=gaze_valid,
            metrics=metrics,
        )

    def set_calibration_model(self, model: CalibrationModel | None) -> None:
        with self._calibration_lock:
            self._calibration_model = model
        if self.temporal_filter is not None:
            self.temporal_filter.reset()
            self._last_filter_update = None

    def set_ray_corrector(self, corrector: RayCorrector | None) -> None:
        with self._calibration_lock:
            self._ray_corrector = corrector
        if self.temporal_filter is not None:
            self.temporal_filter.reset()
            self._last_filter_update = None

    def ray_corrector(self) -> RayCorrector | None:
        with self._calibration_lock:
            return self._ray_corrector

    def set_screen_geometry(
        self, monitor: MonitorGeometry, model: CalibrationModel | None = None
    ) -> None:
        """Atomically replace geometry and its matching calibration model."""
        if not isinstance(monitor, MonitorGeometry):
            raise TypeError("monitor must be a MonitorGeometry")
        with self._calibration_lock:
            self.screen_projector = ScreenProjector([monitor])
            self._calibration_model = model
        if self.temporal_filter is not None:
            self.temporal_filter.reset()
            self._last_filter_update = None

    def camera_intrinsics(self) -> CameraIntrinsics | None:
        with self._calibration_lock:
            return getattr(self.head_pose_estimator, "intrinsics", None)

    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """Atomically publish one optical model to pose and gaze normalization.

        Both consumers must use the same camera matrix; updating only solvePnP
        would create a geometrically inconsistent eye origin and gaze vector.
        Calibration inserts a settling interval after this call, so the one
        frame that could already be in flight is never collected.
        """
        if not isinstance(intrinsics, CameraIntrinsics):
            raise TypeError("intrinsics must be CameraIntrinsics")
        if not hasattr(self.head_pose_estimator, "intrinsics"):
            raise RuntimeError("active head-pose estimator cannot accept camera intrinsics")
        if self.gaze_estimator is not None and not hasattr(self.gaze_estimator, "intrinsics"):
            raise RuntimeError("active gaze estimator cannot accept camera intrinsics")
        with self._calibration_lock:
            self.head_pose_estimator.intrinsics = intrinsics
            if self.gaze_estimator is not None:
                self.gaze_estimator.intrinsics = intrinsics
                maps = getattr(self.gaze_estimator, "_undistort_maps", None)
                if isinstance(maps, dict):
                    maps.clear()

    def personal_face_model(self) -> np.ndarray | None:
        with self._calibration_lock:
            return getattr(self.head_pose_estimator, "personal_model_points", None)

    def set_personal_face_model(self, model_points: np.ndarray | None) -> None:
        """Publish this user's measured rigid anchors to head-pose solving.

        Changing these changes every head pose, and therefore every gaze
        normalization crop and every calibration feature derived from one, so
        a model fitted under the old anchors does not transfer. Callers must
        treat this the way `set_camera_intrinsics` is treated: publish it
        before a calibration captures features, never between a calibration
        and the benchmark that scores it.
        """
        if not hasattr(self.head_pose_estimator, "personal_model_points"):
            raise RuntimeError("active head-pose estimator cannot accept a personal face model")
        if model_points is not None:
            points = np.asarray(model_points, dtype=np.float64)
            expected = (len(SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS), 3)
            if points.shape != expected or not np.all(np.isfinite(points)):
                raise ValueError(f"personal face model must be a finite {expected} array")
            model_points = points
        with self._calibration_lock:
            self.head_pose_estimator.personal_model_points = model_points

    @property
    def has_calibration(self) -> bool:
        with self._calibration_lock:
            return bool(self._calibration_model and self._calibration_model.is_fitted)

    def adapt_calibration(
        self, features: np.ndarray, target_x: float, target_y: float, weight: float = 0.15
    ) -> bool:
        target = np.asarray([target_x, target_y], dtype=np.float64)
        values = np.asarray(features, dtype=np.float64)
        if (
            target.shape != (2,)
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(values))
        ):
            return False
        with self._calibration_lock:
            model = self._calibration_model
            if model is None or not model.is_fitted:
                return False
            snapshot = model.to_dict()
            before = np.asarray(model.predict(values), dtype=np.float64)
            try:
                model.adapt(values, target, weight)
                after = np.asarray(model.predict(values), dtype=np.float64)
                before_error = float(np.linalg.norm(before - target))
                after_error = float(np.linalg.norm(after - target))
                update_size = float(np.linalg.norm(after - before))
                if (
                    after.shape != (2,)
                    or not np.all(np.isfinite(after))
                    or after_error >= before_error - 0.05
                    or update_size > 12.0
                ):
                    self._calibration_model = calibration_model_from_dict(snapshot)
                    return False
            except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
                self._calibration_model = calibration_model_from_dict(snapshot)
                return False
        if self.temporal_filter is not None:
            self.temporal_filter.reset()
            self._last_filter_update = None
        return True

    def calibration_model(self) -> CalibrationModel | None:
        with self._calibration_lock:
            return self._calibration_model

    def close(self) -> None:
        self.landmarker.close()
        if self.gaze_estimator is not None:
            self.gaze_estimator.close()
