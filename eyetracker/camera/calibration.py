from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.compat import UTC


def _default_calibration_path() -> Path:
    override = os.environ.get("OPENGAZE_CAMERA_CALIBRATION")
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "cameras" / "intrinsics.json"


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    camera_index: int
    calibration_width: int
    calibration_height: int
    matrix: NDArray[np.float64]
    distortion: NDArray[np.float64]
    rms_error: float
    image_count: int
    per_view_errors: tuple[float, ...] = ()
    rejected_image_count: int = 0
    source: str = "checkerboard"
    confidence: float = 1.0
    # This user's face/eye scale relative to the canonical MediaPipe model
    # (eyetracker.calibration.automatic_intrinsics.personal_face_scale), applied
    # to the same rigid model points used for live solvePnP head-pose tracking
    # and to the eye/face-centre offsets used for the gaze-ray origin -- see
    # vision/head_pose.py and gaze/ethxgaze.py. 1.0 (the canonical, unscaled
    # model) for checkerboard-sourced intrinsics, which measure the lens, not
    # the face, and for any automatic-intrinsics run with too little iris
    # evidence to estimate it. Carried on this object (rather than a separate
    # store) because it must always travel and be applied atomically together
    # with the camera matrix it was fitted alongside -- see
    # VisionPipeline.set_camera_intrinsics.
    face_scale: float = 1.0

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        distortion = np.asarray(self.distortion, dtype=np.float64).reshape(-1)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("camera matrix must be finite and 3x3")
        if distortion.size < 4 or not np.all(np.isfinite(distortion)):
            raise ValueError("camera distortion must contain at least four finite coefficients")
        if self.calibration_width <= 0 or self.calibration_height <= 0:
            raise ValueError("camera calibration resolution must be positive")
        if self.rms_error < 0 or self.image_count <= 0:
            raise ValueError("camera calibration quality metadata is invalid")
        errors = tuple(float(value) for value in self.per_view_errors)
        if errors and (len(errors) != self.image_count or not np.all(np.isfinite(errors))):
            raise ValueError("per-view reprojection errors are invalid")
        if self.rejected_image_count < 0:
            raise ValueError("rejected camera image count cannot be negative")
        if not self.source or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("camera calibration provenance is invalid")
        if not math.isfinite(self.face_scale) or not 0.5 <= self.face_scale <= 2.0:
            raise ValueError("camera calibration face scale is invalid")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "distortion", distortion)
        object.__setattr__(self, "per_view_errors", errors)

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        if width <= 0 or height <= 0:
            raise ValueError("target camera resolution must be positive")
        scale_x = width / self.calibration_width
        scale_y = height / self.calibration_height
        matrix = self.matrix.copy()
        matrix[0, 0] *= scale_x
        matrix[0, 2] *= scale_x
        matrix[1, 1] *= scale_y
        matrix[1, 2] *= scale_y
        return CameraIntrinsics(
            camera_index=self.camera_index,
            calibration_width=width,
            calibration_height=height,
            matrix=matrix,
            distortion=self.distortion.copy(),
            rms_error=self.rms_error,
            image_count=self.image_count,
            per_view_errors=self.per_view_errors,
            rejected_image_count=self.rejected_image_count,
            source=self.source,
            confidence=self.confidence,
            face_scale=self.face_scale,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "camera_index": self.camera_index,
            "calibration_width": self.calibration_width,
            "calibration_height": self.calibration_height,
            "matrix": self.matrix.tolist(),
            "distortion": self.distortion.tolist(),
            "rms_error": self.rms_error,
            "image_count": self.image_count,
            "per_view_errors": list(self.per_view_errors),
            "rejected_image_count": self.rejected_image_count,
            "source": self.source,
            "confidence": self.confidence,
            "face_scale": self.face_scale,
        }

    @property
    def fingerprint(self) -> str:
        """Identify the optical/face model used by metric camera geometry.

        Includes face_scale: it changes the eye-origin and head-pose distance
        computed from this camera matrix just as much as the matrix itself
        does, so a calibration profile fitted against one face_scale must not
        be silently reused after a recalibration changes it.
        """
        payload = {
            "camera_index": self.camera_index,
            "width": self.calibration_width,
            "height": self.calibration_height,
            "matrix": np.round(self.matrix, 10).tolist(),
            "distortion": np.round(self.distortion, 10).tolist(),
            "face_scale": round(self.face_scale, 10),
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CameraIntrinsics:
        return cls(
            camera_index=int(data["camera_index"]),
            calibration_width=int(data["calibration_width"]),
            calibration_height=int(data["calibration_height"]),
            matrix=np.asarray(data["matrix"], dtype=np.float64),
            distortion=np.asarray(data["distortion"], dtype=np.float64),
            rms_error=float(data["rms_error"]),
            image_count=int(data["image_count"]),
            per_view_errors=tuple(float(value) for value in data.get("per_view_errors", [])),
            rejected_image_count=int(data.get("rejected_image_count", 0)),
            source=str(data.get("source", "checkerboard")),
            confidence=float(data.get("confidence", 1.0)),
            face_scale=float(data.get("face_scale", 1.0)),
        )


class CameraCalibrationStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_calibration_path()

    def save(self, intrinsics: CameraIntrinsics) -> None:
        payload = self._read_payload()
        entries = payload.setdefault("entries", {})
        if not isinstance(entries, dict):
            entries = {}
            payload["entries"] = entries
        entries[
            self._key(
                intrinsics.camera_index, intrinsics.calibration_width, intrinsics.calibration_height
            )
        ] = intrinsics.to_dict()
        payload["version"] = 1
        payload["updated_at"] = datetime.now(UTC).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def load(self, camera_index: int, width: int, height: int) -> CameraIntrinsics | None:
        payload = self._read_payload()
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return None
        exact = entries.get(self._key(camera_index, width, height))
        if isinstance(exact, dict):
            return CameraIntrinsics.from_dict(exact)
        candidates: list[CameraIntrinsics] = []
        target_aspect_ratio = width / height
        for entry in entries.values():
            if isinstance(entry, dict):
                try:
                    intrinsics = CameraIntrinsics.from_dict(entry)
                except (KeyError, TypeError, ValueError):
                    continue
                source_aspect_ratio = intrinsics.calibration_width / intrinsics.calibration_height
                aspect_ratio_error = abs(source_aspect_ratio - target_aspect_ratio) / (
                    target_aspect_ratio
                )
                # Scaling focal length and principal point is valid when the camera
                # mode is resized uniformly. A different aspect ratio commonly means
                # sensor cropping, whose principal point cannot be inferred safely.
                if intrinsics.camera_index == camera_index and aspect_ratio_error <= 0.01:
                    candidates.append(intrinsics)
        if not candidates:
            return None
        closest = min(
            candidates,
            key=lambda value: (
                abs(value.calibration_width - width) + abs(value.calibration_height - height)
            ),
        )
        return closest.scaled(width, height)

    # A lens does not change between calibrations, but the automatic
    # face-pinhole solver re-estimates it from scratch every time and, on 24
    # recorded sessions of one fixed camera, returned focal lengths spanning
    # 1375-1790 px -- a 26% spread that scales the whole metric geometry, and
    # that the reported eye distance tracks almost exactly. Reprojecting each
    # session's own observations with the median from the *other* sessions
    # costs only 2.1% more error than its own bespoke fit
    # (scripts/check_focal_stability.py), so that spread is estimation noise
    # and pooling removes it for free.
    #
    # Short, so a genuinely changed lens or camera migrates the median within
    # a few calibrations instead of being outvoted forever.
    _AUTOMATIC_HISTORY_LENGTH = 9

    def record_automatic_estimate(self, intrinsics: CameraIntrinsics) -> None:
        """Append one accepted automatic estimate to this camera's history."""
        payload = self._read_payload()
        history = payload.setdefault("automatic_history", {})
        if not isinstance(history, dict):
            history = {}
            payload["automatic_history"] = history
        key = self._key(
            intrinsics.camera_index, intrinsics.calibration_width, intrinsics.calibration_height
        )
        entries = history.get(key)
        entries = entries if isinstance(entries, list) else []
        entries.append(
            {
                "fx": float(intrinsics.matrix[0, 0]),
                "fy": float(intrinsics.matrix[1, 1]),
                "recorded_at": datetime.now(UTC).isoformat(),
            }
        )
        history[key] = entries[-self._AUTOMATIC_HISTORY_LENGTH :]
        payload["version"] = 1
        payload["updated_at"] = datetime.now(UTC).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def pooled_automatic(self, intrinsics: CameraIntrinsics) -> CameraIntrinsics:
        """Return `intrinsics` with its focal length replaced by the pooled one.

        The principal point is already constrained to the image centre and the
        fx/fy ratio is stable across sessions (1.038-1.062 measured), so only
        the overall focal scale is pooled; the ratio comes from this session,
        which keeps a per-user face-shape effect where it belongs.
        """
        payload = self._read_payload()
        history = payload.get("automatic_history")
        if not isinstance(history, dict):
            return intrinsics
        key = self._key(
            intrinsics.camera_index, intrinsics.calibration_width, intrinsics.calibration_height
        )
        entries = history.get(key)
        if not isinstance(entries, list) or len(entries) < 3:
            return intrinsics
        focals = [
            float(entry["fx"])
            for entry in entries
            if isinstance(entry, dict) and math.isfinite(float(entry.get("fx", math.nan)))
        ]
        if len(focals) < 3:
            return intrinsics
        pooled = float(np.median(focals))
        own = float(intrinsics.matrix[0, 0])
        if not math.isfinite(pooled) or pooled <= 0.0 or not math.isfinite(own) or own <= 0.0:
            return intrinsics
        matrix = intrinsics.matrix.copy()
        matrix[0, 0] = pooled
        matrix[1, 1] = intrinsics.matrix[1, 1] * pooled / own
        return replace(intrinsics, matrix=matrix)

    def automatic_history_length(self, intrinsics: CameraIntrinsics) -> int:
        payload = self._read_payload()
        history = payload.get("automatic_history")
        if not isinstance(history, dict):
            return 0
        entries = history.get(
            self._key(
                intrinsics.camera_index,
                intrinsics.calibration_width,
                intrinsics.calibration_height,
            )
        )
        return len(entries) if isinstance(entries, list) else 0

    @staticmethod
    def _key(camera_index: int, width: int, height: int) -> str:
        return f"camera-{camera_index}:{width}x{height}"

    def _read_payload(self) -> dict[str, object]:
        if not self.path.is_file():
            return {"version": 1, "entries": {}}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {"version": 1, "entries": {}}
        except (OSError, json.JSONDecodeError):
            return {"version": 1, "entries": {}}


def calibrate_camera_from_points(
    object_points: list[NDArray[np.float32]],
    image_points: list[NDArray[np.float32]],
    image_size: tuple[int, int],
    camera_index: int,
) -> CameraIntrinsics:
    if len(object_points) != len(image_points) or len(object_points) < 8:
        raise ValueError("camera calibration requires at least eight matched chessboard views")
    width, height = image_size
    active = list(range(len(object_points)))
    result = None
    # Allow at most five removals, then always perform one final solve on the
    # retained views. Without that final solve, five consecutive rejections
    # left `image_count` and `per_view_errors` describing different datasets.
    for iteration in range(6):
        selected_object = [object_points[index] for index in active]
        selected_image = [image_points[index] for index in active]
        result = cv2.calibrateCameraExtended(
            selected_object,
            selected_image,
            (width, height),
            None,
            None,
        )
        per_view = np.asarray(result[-1], dtype=np.float64).reshape(-1)
        if len(active) <= 8 or iteration == 5:
            break
        median = float(np.median(per_view))
        mad = float(np.median(np.abs(per_view - median))) * 1.4826
        threshold = max(median * 2.25, median + 3.5 * max(mad, 0.02), 0.65)
        worst = int(np.argmax(per_view))
        if float(per_view[worst]) <= threshold:
            break
        active.pop(worst)
    assert result is not None
    rms, matrix, distortion = result[:3]
    per_view = np.asarray(result[-1], dtype=np.float64).reshape(-1)
    return CameraIntrinsics(
        camera_index=camera_index,
        calibration_width=width,
        calibration_height=height,
        matrix=matrix,
        distortion=distortion,
        rms_error=float(rms),
        image_count=len(active),
        per_view_errors=tuple(float(value) for value in per_view),
        rejected_image_count=len(object_points) - len(active),
    )


def chessboard_observation(
    image_bgr: NDArray[np.uint8],
    board_size: tuple[int, int],
    square_size_mm: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
    if square_size_mm <= 0:
        raise ValueError("chessboard square size must be positive")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, board_size)
    if not found:
        return None
    columns, rows = board_size
    object_points = np.zeros((columns * rows, 3), dtype=np.float32)
    object_points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_mm
    return object_points, corners.astype(np.float32)
