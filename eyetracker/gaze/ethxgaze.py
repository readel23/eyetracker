from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.geometry import (
    camera_matrix,
    compute_normalizing_rotation,
    denormalize_gaze_vector,
    gaze_angles_to_vector,
    gaze_vector_to_angles,
    normalized_camera_matrix,
    perspective_normalization_matrix,
)
from eyetracker.gaze.interfaces import GazeEstimator
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.vision.face_model import EYE_CENTER_MODEL_MM, FACE_CENTER_MODEL_MM
from eyetracker.vision.geometry import normalize_vector
from eyetracker.vision.models import EyeObservation, FaceObservation, HeadPose


class ETHXGazeEstimator(GazeEstimator):
    """ETH-XGaze ResNet-18 inference with head-pose-aware face normalization.

    The architecture and normalization conventions match the MIT-licensed
    `hysts/pytorch_mpiigaze_demo` ETH-XGaze backend. Face detection and head
    pose remain owned by OpenGaze so the components are independently swappable.
    """

    _RGB_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    _RGB_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    # ETH-XGaze normalizes around the mean of both eye corners and the two
    # nose-side points in ptgaze's MediaPipe metric face model. The ray starts
    # at the midpoint of the two eye centers. Keep these in the same OpenCV
    # camera-coordinate convention and millimeter unit as solvePnP.
    _FACE_CENTER_MODEL_MM = FACE_CENTER_MODEL_MM
    _EYE_CENTER_MODEL_MM = EYE_CENTER_MODEL_MM
    _EMBEDDING_SIZE = 512
    _ONNX_EXPORT_VERSION = "appearance-v1"

    def __init__(self, config: GazeConfig, intrinsics: CameraIntrinsics | None = None) -> None:
        model_path = Path(config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"ETH-XGaze model not found: {model_path}. Run `python scripts/download_models.py`."
            )
        try:
            import onnxruntime as ort
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch gaze dependencies are missing; run `pip install -e .`"
            ) from exc

        self.config = config
        self.intrinsics = intrinsics
        self._undistort_maps: dict[
            tuple[int, int], tuple[NDArray[np.float32], NDArray[np.float32]]
        ] = {}
        self._torch = torch
        self._ort_session: Any | None = None
        self._ort_backend_name: str | None = None
        self.model: Any | None = None
        available_providers = set(ort.get_available_providers())
        ort_provider: str | None = None
        device_name = "cpu"
        if config.device == "auto":
            if "CUDAExecutionProvider" in available_providers:
                ort_provider = "CUDAExecutionProvider"
            elif "DmlExecutionProvider" in available_providers:
                ort_provider = "DmlExecutionProvider"
            elif torch.cuda.is_available():
                device_name = "cuda"
            else:
                ort_provider = "CPUExecutionProvider"
        elif config.device == "cpu":
            ort_provider = "CPUExecutionProvider"
        elif config.device == "directml":
            if "DmlExecutionProvider" not in available_providers:
                raise RuntimeError(
                    "DirectML gaze inference was requested, but the DirectML provider "
                    "is not installed"
                )
            ort_provider = "DmlExecutionProvider"
        elif config.device == "cuda":
            if "CUDAExecutionProvider" in available_providers:
                ort_provider = "CUDAExecutionProvider"
            elif torch.cuda.is_available():
                device_name = "cuda"
            else:
                raise RuntimeError("CUDA gaze inference was requested, but CUDA is not available")
        else:
            raise ValueError(f"unsupported gaze device: {config.device}")
        self.device = torch.device(device_name)
        if ort_provider is not None:
            onnx_path: Path | None = None
            try:
                onnx_path = self._ensure_onnx_model(model_path)
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                if ort_provider == "CPUExecutionProvider":
                    session_options.intra_op_num_threads = 0
                    session_options.inter_op_num_threads = 1
                    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    session_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                elif ort_provider == "DmlExecutionProvider":
                    # DirectML requires sequential execution and memory-pattern
                    # optimization disabled. VisionPipeline invokes Run from a
                    # single worker thread as required by the provider.
                    session_options.enable_mem_pattern = False
                providers = [ort_provider]
                if ort_provider != "CPUExecutionProvider":
                    providers.append("CPUExecutionProvider")
                self._ort_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=session_options,
                    providers=providers,
                )
                self._ort_backend_name = {
                    "CPUExecutionProvider": "onnx-cpu",
                    "CUDAExecutionProvider": "onnx-cuda",
                    "DmlExecutionProvider": "onnx-directml",
                }[ort_provider]
                self.model = None
            except Exception as exc:
                if ort_provider != "CPUExecutionProvider":
                    if (
                        config.device == "auto"
                        and onnx_path is not None
                        and "CPUExecutionProvider" in available_providers
                    ):
                        cpu_options = ort.SessionOptions()
                        cpu_options.graph_optimization_level = (
                            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        )
                        cpu_options.intra_op_num_threads = 0
                        cpu_options.inter_op_num_threads = 1
                        cpu_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                        cpu_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        cpu_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                        try:
                            self._ort_session = ort.InferenceSession(
                                str(onnx_path),
                                sess_options=cpu_options,
                                providers=["CPUExecutionProvider"],
                            )
                        except Exception as fallback_exc:
                            raise RuntimeError(
                                f"{ort_provider} failed and the automatic CPU fallback "
                                f"also failed: {fallback_exc}"
                            ) from fallback_exc
                        else:
                            self._ort_backend_name = "onnx-cpu"
                            self.model = None
                            return
                    raise RuntimeError(f"{ort_provider} gaze initialization failed: {exc}") from exc
                # Read-only model directories and unsupported ONNX installations
                # retain a fully local, numerically equivalent PyTorch fallback.
                if onnx_path is not None:
                    onnx_path.unlink(missing_ok=True)
                if self.model is None:
                    self.model = self._load_torch_model(model_path)
                self.model.to(memory_format=torch.channels_last)
                input_width, input_height = config.image_size
                example = torch.zeros(
                    (1, 3, input_height, input_width),
                    dtype=torch.float32,
                    device=self.device,
                ).contiguous(memory_format=torch.channels_last)
                traced = torch.jit.trace(self.model, example)
                self.model = torch.jit.optimize_for_inference(torch.jit.freeze(traced))
        else:
            self.model = self._load_torch_model(model_path)

    def _load_torch_model(self, model_path: Path) -> Any:
        try:
            import timm
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch gaze model dependencies are missing; run `pip install -e .`"
            ) from exc
        model = timm.create_model("resnet18", pretrained=False, num_classes=2)
        state = load_file(str(model_path), device="cpu")
        model.load_state_dict(state, strict=True)

        torch = self._torch

        class AnglesAndEmbedding(torch.nn.Module):
            def __init__(self, backbone: Any) -> None:
                super().__init__()
                self.backbone = backbone

            def forward(self, image: Any) -> tuple[Any, Any]:
                feature_map = self.backbone.forward_features(image)
                embedding = self.backbone.forward_head(feature_map, pre_logits=True)
                angles = self.backbone.fc(embedding)
                return angles, embedding

        wrapped = AnglesAndEmbedding(model)
        wrapped.to(self.device)
        wrapped.eval()
        return wrapped

    @staticmethod
    def _onnx_cache_path(source_path: Path, image_size: tuple[int, int]) -> Path:
        digest = hashlib.sha256()
        with source_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        input_width, input_height = image_size
        return source_path.with_name(
            f"{source_path.stem}.{digest.hexdigest()[:16]}."
            f"{ETHXGazeEstimator._ONNX_EXPORT_VERSION}."
            f"{input_width}x{input_height}.onnx"
        )

    def _ensure_onnx_model(self, source_path: Path) -> Path:
        input_width, input_height = self.config.image_size
        destination = self._onnx_cache_path(source_path, self.config.image_size)
        if (
            destination.is_file()
            and destination.stat().st_size >= 1_000_000
            and destination.stat().st_mtime >= source_path.stat().st_mtime
        ):
            return destination
        if self.model is None:
            self.model = self._load_torch_model(source_path)
        temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
        example = self._torch.zeros(
            (1, 3, input_height, input_width), dtype=self._torch.float32, device=self.device
        )
        try:
            self._torch.onnx.export(
                self.model,
                (example,),
                str(temporary),
                input_names=["input"],
                output_names=["angles", "embedding"],
                opset_version=17,
                dynamo=False,
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def predict(
        self,
        image_bgr: NDArray[np.uint8],
        face: FaceObservation,
        left_eye: EyeObservation | None,
        right_eye: EyeObservation | None,
        head_pose: HeadPose,
    ) -> GazePrediction:
        del face  # Appearance comes from the normalized full face.
        if head_pose.rotation_vector is None or head_pose.translation_vector is None:
            raise ValueError("valid head pose is required for ETH-XGaze normalization")

        started = time.perf_counter()
        head_rotation, _ = cv2.Rodrigues(head_pose.rotation_vector)
        translation = head_pose.translation_vector.reshape(3).astype(np.float64)
        # `translation` already reflects this user's personal face scale: it
        # came from a solvePnP solve (vision/head_pose.py) fitted against the
        # same scaled rigid model points, so a bigger/smaller assumed object
        # naturally yields a proportionally bigger/smaller fitted distance.
        # FACE_CENTER_MODEL_MM/EYE_CENTER_MODEL_MM are offsets from that same
        # solvePnP origin in the same canonical model's units, and must be
        # scaled by the same factor to stay geometrically consistent with the
        # now-scaled translation -- otherwise the eye-ray origin would combine
        # a correctly-scaled position with a residually wrong-scale offset,
        # reintroducing exactly the kind of error this was meant to fix.
        face_scale = self.intrinsics.face_scale if self.intrinsics is not None else 1.0
        face_center = translation + head_rotation @ (self._FACE_CENTER_MODEL_MM * face_scale)
        eye_center = translation + head_rotation @ (self._EYE_CENTER_MODEL_MM * face_scale)
        normalizing_rotation = compute_normalizing_rotation(face_center, head_rotation)

        height, width = image_bgr.shape[:2]
        source_image = image_bgr
        if self.intrinsics is None:
            source_camera = camera_matrix((width, height))
        else:
            scaled = self.intrinsics.scaled(width, height)
            source_camera = scaled.matrix
            maps = self._undistort_maps.get((width, height))
            if maps is None:
                maps = cv2.initUndistortRectifyMap(
                    source_camera,
                    scaled.distortion,
                    None,
                    source_camera,
                    (width, height),
                    cv2.CV_32FC1,
                )
                self._undistort_maps[(width, height)] = maps
            source_image = cv2.remap(
                image_bgr,
                maps[0],
                maps[1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        target_camera = normalized_camera_matrix(
            self.config.image_size, self.config.normalized_focal_length
        )
        projection = perspective_normalization_matrix(
            source_camera,
            target_camera,
            normalizing_rotation,
            float(np.linalg.norm(face_center)),
            self.config.normalized_distance_mm,
        )
        normalized_face = cv2.warpPerspective(
            source_image,
            projection,
            self.config.image_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pitch_rad, yaw_rad, embedding = self.infer_normalized_angles(normalized_face)
        normalized_vector = gaze_angles_to_vector(pitch_rad, yaw_rad)
        neural_vector = denormalize_gaze_vector(normalized_vector, normalizing_rotation)
        camera_vector = self._correct_face_angle_response(neural_vector, face_center)
        pitch_camera, yaw_camera = gaze_vector_to_angles(camera_vector)
        max_model_angle = max(abs(pitch_rad), abs(yaw_rad))
        angular_confidence = float(
            np.clip((math.radians(95.0) - max_model_angle) / math.radians(35.0), 0.0, 1.0)
        )
        confidence = float(np.clip(head_pose.confidence * angular_confidence, 0.0, 1.0))
        return GazePrediction(
            yaw=math.degrees(yaw_camera),
            pitch=math.degrees(pitch_camera),
            vector_3d=camera_vector,
            confidence=confidence,
            ray=GazeRay(origin=eye_center, direction=normalize_vector(camera_vector)),
            # Keep the untouched network output addressable so recordings and
            # diagnostics keep measuring the model itself. Without this the
            # first downstream corrector would capture the already-corrected
            # ray as `raw_ray` and silently redefine what "RAW" means in every
            # saved bundle.
            raw_ray=GazeRay(origin=eye_center, direction=normalize_vector(neural_vector)),
            raw_vector_3d=neural_vector,
            inference_ms=(time.perf_counter() - started) * 1000.0,
            backend=(
                f"eth-xgaze/resnet18/{self._ort_backend_name}"
                if self._ort_session is not None
                else f"eth-xgaze/resnet18/torch-{self.device.type}"
            ),
            normalized_face_bgr=normalized_face,
            appearance_embedding=embedding,
            left_eye_input_confidence=(left_eye.confidence if left_eye is not None else 0.0),
            right_eye_input_confidence=(right_eye.confidence if right_eye is not None else 0.0),
        )

    def _correct_face_angle_response(
        self, camera_vector: NDArray[np.float64], face_center: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Cancel a spurious response of the checkpoint to head position.

        Normalization exists to make the network's output independent of
        where the head sits. Measured on real sessions, it very nearly
        succeeds in the geometric sense: when the head translates sideways
        while the eyes hold one fixed target, the normalized-frame gaze yaw
        that geometry *requires* changes by only -0.00008 deg/mm, i.e. it
        should be invariant. The checkpoint instead swings -0.019 deg/mm.
        That residual is not a scaled version of a real signal (there is no
        real signal to scale), it is sensitivity the network should not have.

        Left alone it lands almost entirely in camera-space gaze yaw, where
        it accounts for the measured ~26% over-response to head translation
        and drags the predicted screen point against the head at ~1.19 px/mm
        (same sign in 14/14 recorded sessions).

        `beta_yaw`, the camera->face-centre yaw, is an exact geometric proxy
        for lateral head position: it advances at deg(1/distance) per mm of
        travel (measured +0.079 deg/mm) and is computed from head pose alone,
        never from the network. Subtracting a multiple of it therefore
        cancels the spurious term while touching nothing else. Because it is
        an absolute camera-space angle rather than a difference from some
        reference pose, no per-session anchor is needed. A static head holds
        beta_yaw almost fixed (0.12 deg spread, vs 1.48 deg under deliberate
        motion), so this reduces to a constant offset there -- which the
        personal screen calibration absorbs -- and only acts when the head
        actually moves.

        The pitch axis carries the same defect, in the direct pitch analog
        `beta_pitch = atan2(-face_y, face_z)`. Vertical translation and
        depth translation could not be cleanly separated from each other in
        recorded pose-benchmark captures (both guided-motion steps turned
        out to move the head along both axes at once, |corr| > 0.5 in most
        sessions), but `beta_pitch` alone -- the geometrically exact
        combination of the two -- explains the residual with a single
        coefficient, same sign in 14/14 sessions, pooled R^2 = 0.91. This
        both confirms it is the same mechanism as yaw and makes the
        combination the correction actually needs, without requiring the
        two axes to be untangled first. A static head holds beta_pitch to a
        smaller (4.4x, vs yaw's 12.7x) but still real motion/static ratio,
        so this correction has a less comfortable safety margin than yaw's;
        watch static accuracy specifically after enabling it live.
        """
        yaw_gain = float(self.config.face_angle_correction_gain)
        pitch_gain = float(self.config.face_pitch_correction_gain)
        if yaw_gain == 0.0 and pitch_gain == 0.0:
            return camera_vector
        depth = float(face_center[2])
        if not math.isfinite(depth) or depth <= 0.0:
            return camera_vector
        vector = camera_vector
        if yaw_gain != 0.0:
            beta_yaw = math.atan2(float(face_center[0]), depth)
            angle = yaw_gain * beta_yaw
            cos_angle, sin_angle = math.cos(angle), math.sin(angle)
            x, y, z = (float(value) for value in vector)
            vector = np.asarray(
                [cos_angle * x + sin_angle * z, y, -sin_angle * x + cos_angle * z],
                dtype=np.float64,
            )
        if pitch_gain != 0.0:
            beta_pitch = math.atan2(-float(face_center[1]), depth)
            angle = pitch_gain * beta_pitch
            cos_angle, sin_angle = math.cos(angle), math.sin(angle)
            x, y, z = (float(value) for value in vector)
            vector = np.asarray(
                [x, cos_angle * y - sin_angle * z, sin_angle * y + cos_angle * z],
                dtype=np.float64,
            )
        return vector

    def infer_normalized_angles(
        self, normalized_face_bgr: NDArray[np.uint8]
    ) -> tuple[float, float, NDArray[np.float64]]:
        """Run the CNN on an already head-pose-normalized face crop.

        Returns `(pitch_rad, yaw_rad, embedding)` in the ETH-XGaze normalized
        frame, before camera-space denormalization. Exposed publicly (as
        opposed to inlined in `predict`) so research tooling can feed it a
        crop that was not produced by the normal per-frame `predict` path --
        for example an average of several consecutive normalized crops, to
        study the model's sensitivity to input-level noise (see
        scripts/experiment_input_averaging.py and docs/RESEARCH_LOG.md).
        """
        model_input = self._prepare_input(normalized_face_bgr)
        if self._ort_session is not None:
            angles_output, embedding_output = self._ort_session.run(
                ["angles", "embedding"], {"input": model_input}
            )
            output = angles_output[0]
            embedding = embedding_output[0]
        else:
            assert self.model is not None
            tensor = self._torch.from_numpy(model_input).to(self.device)
            if self.device.type == "cpu":
                tensor = tensor.contiguous(memory_format=self._torch.channels_last)
            with self._torch.inference_mode():
                angles_tensor, embedding_tensor = self.model(tensor)
                output = angles_tensor.detach().cpu().numpy()[0]
                embedding = embedding_tensor.detach().cpu().numpy()[0]
        embedding = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if embedding.shape != (self._EMBEDDING_SIZE,) or not np.all(np.isfinite(embedding)):
            raise RuntimeError("ETH-XGaze produced an invalid appearance embedding")
        return float(output[0]), float(output[1]), embedding

    def _prepare_input(self, image_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self._RGB_MEAN) / self._RGB_STD
        chw = np.ascontiguousarray(normalized.transpose(2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def close(self) -> None:
        self._ort_session = None
        self._ort_backend_name = None
        if self.model is not None:
            self.model.to("cpu")
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()
