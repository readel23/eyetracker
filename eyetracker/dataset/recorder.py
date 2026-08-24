from __future__ import annotations

import csv
import json
import queue
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import geometry_fingerprint
from eyetracker.compat import UTC, write_image
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.models import VisionResult

DATASET_VERSION = 4


def create_dataset_session(base_directory: Path, now: datetime | None = None) -> Path:
    created = now or datetime.now(UTC)
    stem = f"session_{created:%Y%m%d_%H%M%S}"
    candidate = base_directory / stem
    suffix = 1
    while candidate.exists():
        candidate = base_directory / f"{stem}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


@dataclass(frozen=True, slots=True)
class DatasetPacket:
    timestamp: float
    phase: str
    target_x: float
    target_y: float
    confidence: float
    gaze_yaw: float
    gaze_pitch: float
    gaze_vector: NDArray[np.float64]
    head_yaw: float
    head_pitch: float
    head_roll: float
    head_x: float
    head_y: float
    head_z: float
    head_rotation_vector: NDArray[np.float64]
    head_translation_vector: NDArray[np.float64]
    raw_x: float
    raw_y: float
    source_bgr: NDArray[np.uint8]
    normalized_face_bgr: NDArray[np.uint8] | None
    left_eye_bgr: NDArray[np.uint8] | None
    right_eye_bgr: NDArray[np.uint8] | None
    landmarks_normalized: NDArray[np.float64]
    landmarks_pixels: NDArray[np.float64]
    calibration_features: NDArray[np.float64]


class DatasetRecorder:
    """Opt-in writer for gaze research data, including identifiable camera images."""

    FIELDNAMES = (
        "sample_id",
        # Which pass of the capture this frame belongs to. Offline replay
        # needs to fit on one pass and score on another, exactly as the
        # live pipeline fits a calibration and then benchmarks it; without
        # this column every frame looks alike and only an in-sample score
        # is possible, which is what made the earlier proxy misleading.
        "phase",
        "timestamp",
        "target_x",
        "target_y",
        "confidence",
        "gaze_yaw",
        "gaze_pitch",
        "gaze_vector_x",
        "gaze_vector_y",
        "gaze_vector_z",
        "head_yaw",
        "head_pitch",
        "head_roll",
        "head_x",
        "head_y",
        "head_z",
        "raw_x",
        "raw_y",
        "frame_path",
        "face_path",
        "left_eye_path",
        "right_eye_path",
        "features_path",
    )

    def __init__(
        self,
        session_directory: Path,
        monitor: MonitorGeometry,
        targets: tuple[CalibrationTarget, ...],
        minimum_confidence: float = 0.2,
        minimum_interval_seconds: float = 0.08,
        capture_context: dict[str, object] | None = None,
    ) -> None:
        self.session_directory = session_directory
        self.monitor = monitor
        self.targets = targets
        self.minimum_confidence = minimum_confidence
        self.phase_counts: dict[str, int] = {}
        self.minimum_interval_seconds = minimum_interval_seconds
        self.capture_context = capture_context or {}
        # Four JPEGs and a compressed npz per sample, at up to 30 samples a
        # second once the interval throttle is off. 32 slots was about one
        # second of slack and would drop frames non-uniformly, biasing the
        # dataset toward whatever the writer happened to keep up with.
        self._queue: queue.Queue[DatasetPacket | None] = queue.Queue(maxsize=192)
        self._thread: threading.Thread | None = None
        self._last_submitted_timestamp = float("-inf")
        self.written_samples = 0
        self.dropped_samples = 0
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if self.is_running:
            return
        self._prepare_directories()
        self._write_metadata(complete=False)
        self._thread = threading.Thread(
            target=self._write_loop, name="gaze-dataset-writer", daemon=True
        )
        self._thread.start()

    def submit(
        self, result: VisionResult, target: CalibrationTarget, phase: str = "capture"
    ) -> bool:
        if not self.is_running or not self._is_acceptable(result):
            return False
        if result.timestamp_unix - self._last_submitted_timestamp < self.minimum_interval_seconds:
            return False
        assert result.face is not None
        assert result.gaze is not None
        assert result.screen_point is not None
        assert result.calibration_features is not None
        packet = DatasetPacket(
            timestamp=result.timestamp_unix,
            phase=phase,
            target_x=target.x,
            target_y=target.y,
            confidence=result.confidence,
            gaze_yaw=result.gaze.yaw,
            gaze_pitch=result.gaze.pitch,
            gaze_vector=result.gaze.vector_3d.copy(),
            head_yaw=result.head_pose.yaw,
            head_pitch=result.head_pose.pitch,
            head_roll=result.head_pose.roll,
            head_x=result.head_pose.tx,
            head_y=result.head_pose.ty,
            head_z=result.head_pose.tz,
            head_rotation_vector=(
                result.head_pose.rotation_vector.copy()
                if result.head_pose.rotation_vector is not None
                else np.asarray([], dtype=np.float64)
            ),
            head_translation_vector=(
                result.head_pose.translation_vector.copy()
                if result.head_pose.translation_vector is not None
                else np.asarray([], dtype=np.float64)
            ),
            raw_x=result.screen_point.raw_x,
            raw_y=result.screen_point.raw_y,
            source_bgr=result.source_bgr.copy(),
            normalized_face_bgr=(
                result.gaze.normalized_face_bgr.copy()
                if result.gaze.normalized_face_bgr is not None
                else None
            ),
            left_eye_bgr=(
                result.left_eye.image_bgr.copy() if result.left_eye is not None else None
            ),
            right_eye_bgr=(
                result.right_eye.image_bgr.copy() if result.right_eye is not None else None
            ),
            landmarks_normalized=result.face.landmarks_normalized.copy(),
            landmarks_pixels=result.face.landmarks_pixels.copy(),
            calibration_features=result.calibration_features.copy(),
        )
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self.dropped_samples += 1
            return False
        self._last_submitted_timestamp = result.timestamp_unix
        return True

    def stop(self, complete: bool = True) -> None:
        thread = self._thread
        if thread is None:
            return
        if thread.is_alive():
            try:
                self._queue.put(None, timeout=1.0)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped_samples += 1
                    self._queue.put_nowait(None)
                except (queue.Empty, queue.Full):
                    self.last_error = "dataset writer queue did not drain"
            thread.join(timeout=10.0)
        if thread.is_alive():
            self.last_error = "dataset writer did not stop within 10 seconds"
        self._thread = None
        self._write_metadata(complete=complete and self.last_error is None)

    def _is_acceptable(self, result: VisionResult) -> bool:
        point = result.screen_point
        return bool(
            result.face is not None
            and result.gaze is not None
            and point is not None
            and result.calibration_features is not None
            and result.confidence >= self.minimum_confidence
            and not result.blink
        )

    def _prepare_directories(self) -> None:
        for name in ("frames", "face", "left_eye", "right_eye", "features"):
            (self.session_directory / name).mkdir(parents=True, exist_ok=True)

    def _write_metadata(self, complete: bool) -> None:
        payload = {
            "dataset_version": DATASET_VERSION,
            "calibration_feature_names": list(FEATURE_NAMES),
            "created_at": datetime.now(UTC).isoformat(),
            "complete": complete,
            "contains_identifiable_camera_images": True,
            "monitor": geometry_fingerprint(self.monitor),
            "capture_context": self.capture_context,
            "targets": [asdict(target) for target in self.targets],
            "phase_counts": dict(self.phase_counts),
            "written_samples": self.written_samples,
            "dropped_samples": self.dropped_samples,
            "error": self.last_error,
        }
        path = self.session_directory / "metadata.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _write_loop(self) -> None:
        samples_path = self.session_directory / "samples.csv"
        try:
            with samples_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=self.FIELDNAMES)
                writer.writeheader()
                while True:
                    packet = self._queue.get()
                    if packet is None:
                        break
                    sample_id = self.written_samples
                    writer.writerow(self._write_packet(packet, sample_id))
                    self.phase_counts[packet.phase] = self.phase_counts.get(packet.phase, 0) + 1
                    output.flush()
                    self.written_samples += 1
        except (OSError, ValueError, cv2.error) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _write_packet(self, packet: DatasetPacket, sample_id: int) -> dict[str, object]:
        stem = f"{sample_id:06d}"
        frame_path = Path("frames") / f"{stem}.jpg"
        face_path = Path("face") / f"{stem}.jpg"
        left_path = Path("left_eye") / f"{stem}.jpg"
        right_path = Path("right_eye") / f"{stem}.jpg"
        features_path = Path("features") / f"{stem}.npz"
        self._write_image(frame_path, packet.source_bgr)
        if packet.normalized_face_bgr is not None:
            self._write_image(face_path, packet.normalized_face_bgr)
        if packet.left_eye_bgr is not None:
            self._write_image(left_path, packet.left_eye_bgr)
        if packet.right_eye_bgr is not None:
            self._write_image(right_path, packet.right_eye_bgr)
        np.savez_compressed(
            self.session_directory / features_path,
            landmarks_normalized=packet.landmarks_normalized,
            landmarks_pixels=packet.landmarks_pixels,
            calibration_features=packet.calibration_features,
            head_rotation_vector=packet.head_rotation_vector,
            head_translation_vector=packet.head_translation_vector,
        )
        vector = packet.gaze_vector
        return {
            "sample_id": sample_id,
            "phase": packet.phase,
            "timestamp": packet.timestamp,
            "target_x": packet.target_x,
            "target_y": packet.target_y,
            "confidence": packet.confidence,
            "gaze_yaw": packet.gaze_yaw,
            "gaze_pitch": packet.gaze_pitch,
            "gaze_vector_x": vector[0],
            "gaze_vector_y": vector[1],
            "gaze_vector_z": vector[2],
            "head_yaw": packet.head_yaw,
            "head_pitch": packet.head_pitch,
            "head_roll": packet.head_roll,
            "head_x": packet.head_x,
            "head_y": packet.head_y,
            "head_z": packet.head_z,
            "raw_x": packet.raw_x,
            "raw_y": packet.raw_y,
            "frame_path": frame_path.as_posix(),
            "face_path": face_path.as_posix() if packet.normalized_face_bgr is not None else "",
            "left_eye_path": left_path.as_posix() if packet.left_eye_bgr is not None else "",
            "right_eye_path": right_path.as_posix() if packet.right_eye_bgr is not None else "",
            "features_path": features_path.as_posix(),
        }

    def _write_image(self, relative_path: Path, image: NDArray[np.uint8]) -> None:
        write_image(self.session_directory / relative_path, image, (cv2.IMWRITE_JPEG_QUALITY, 90))
