from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.compat import UTC
from eyetracker.gaze.ray_corrector import RayCorrector, ray_corrector_from_dict
from eyetracker.screen.geometry import MonitorGeometry

# Version 10 uses image-normalized face translation for movement compensation
# and aligns the camera from the metric eye origin. Earlier correction layers
# used camera-axis tx/ty and must not be reused.
PROFILE_VERSION = 16


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_profile_path() -> Path:
    override = os.environ.get("OPENGAZE_PROFILE_PATH")
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "profiles" / "default.json"


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    mean_error_px: float
    median_error_px: float
    p95_error_px: float
    mean_error_mm: float
    median_error_mm: float
    p95_error_mm: float
    mean_angular_error_deg: float
    accepted_points: int
    raw_baseline_median_error_px: float = float("nan")
    raw_baseline_p95_error_px: float = float("nan")
    raw_median_error_px: float = float("nan")
    raw_p95_error_px: float = float("nan")
    center_error_px: float = float("nan")
    edge_error_px: float = float("nan")
    corner_error_px: float = float("nan")
    yaw_coverage_deg: float = 0.0
    pitch_coverage_deg: float = 0.0
    roll_coverage_deg: float = 0.0
    pose_center_error_px: float = float("nan")
    pose_left_error_px: float = float("nan")
    pose_right_error_px: float = float("nan")
    pose_up_error_px: float = float("nan")
    pose_down_error_px: float = float("nan")
    pose_tilt_left_error_px: float = float("nan")
    pose_tilt_right_error_px: float = float("nan")
    translation_left_error_px: float = float("nan")
    translation_right_error_px: float = float("nan")
    translation_up_error_px: float = float("nan")
    translation_down_error_px: float = float("nan")
    translation_near_error_px: float = float("nan")
    translation_far_error_px: float = float("nan")
    translation_max_drift_px: float = float("nan")
    translation_coverage_x_mm: float = 0.0
    translation_coverage_y_mm: float = 0.0
    translation_coverage_z_mm: float = 0.0
    pose_max_drift_px: float = float("nan")
    expression_normal_error_px: float = float("nan")
    expression_wide_error_px: float = float("nan")
    expression_drift_px: float = float("nan")
    mouth_neutral_error_px: float = float("nan")
    mouth_move_error_px: float = float("nan")
    mouth_expression_drift_px: float = float("nan")


def geometry_fingerprint(monitor: MonitorGeometry) -> dict[str, object]:
    return {
        "pixel_width": monitor.pixel_width,
        "pixel_height": monitor.pixel_height,
        "physical_width_mm": round(monitor.physical_width_mm, 3),
        "physical_height_mm": round(monitor.physical_height_mm, 3),
        "camera_offset_mm": [round(float(value), 3) for value in monitor.camera_offset_mm],
        "monitor_rotation_deg": [round(float(value), 3) for value in monitor.monitor_rotation_deg],
        "camera_rotation_deg": [round(float(value), 3) for value in monitor.camera_rotation_deg],
        "camera_origin_scale": round(float(monitor.camera_origin_scale), 6),
        "gaze_bias_rotation": np.round(monitor.gaze_bias_rotation, 8).tolist(),
    }


def calibration_context_fingerprint(
    camera_index: int,
    width: int,
    height: int,
    gaze_model_path: Path,
    intrinsics: CameraIntrinsics | None,
) -> dict[str, object]:
    model_path = Path(gaze_model_path)
    model_signature: dict[str, object] = {"name": model_path.name}
    try:
        stat = model_path.stat()
        model_signature.update(
            {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": _sha256_file(model_path),
            }
        )
    except OSError:
        model_signature["missing"] = True
    intrinsics_signature: dict[str, object] | None = None
    if intrinsics is not None:
        intrinsics_signature = {
            "calibration_width": intrinsics.calibration_width,
            "calibration_height": intrinsics.calibration_height,
            "matrix": np.round(intrinsics.matrix, 8).tolist(),
            "distortion": np.round(intrinsics.distortion, 8).tolist(),
            "source": intrinsics.source,
            "confidence": intrinsics.confidence,
        }
    return {
        "camera_index": int(camera_index),
        "capture_width": int(width),
        "capture_height": int(height),
        "gaze_model": model_signature,
        "camera_intrinsics": intrinsics_signature,
    }


class CalibrationProfileStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_profile_path()

    def save(
        self,
        model: CalibrationModel,
        monitor: MonitorGeometry,
        sample_count: int,
        metrics: CalibrationMetrics | None = None,
        context: dict[str, object] | None = None,
        ray_corrector: RayCorrector | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "profile_version": PROFILE_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "feature_names": list(FEATURE_NAMES),
            "geometry": geometry_fingerprint(monitor),
            "context": context or {},
            "sample_count": int(sample_count),
            "model": model.to_dict(),
            "ray_corrector": None if ray_corrector is None else ray_corrector.to_dict(),
            "metrics": asdict(metrics) if metrics is not None else None,
            "model_comparison": [
                asdict(result) for result in getattr(model, "comparison_results", [])
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def load(
        self, monitor: MonitorGeometry, context: dict[str, object] | None = None
    ) -> CalibrationModel | None:
        payload = self._load_compatible_payload(monitor, context)
        if payload is None:
            return None
        try:
            model_data = payload.get("model")
            if not isinstance(model_data, dict):
                return None
            return calibration_model_from_dict(model_data)
        except (ValueError, TypeError):
            return None

    def load_metrics(
        self, monitor: MonitorGeometry, context: dict[str, object] | None = None
    ) -> CalibrationMetrics | None:
        payload = self._load_compatible_payload(monitor, context)
        if payload is None:
            return None
        raw_metrics = payload.get("metrics")
        if not isinstance(raw_metrics, dict):
            return None
        allowed = {field.name for field in fields(CalibrationMetrics)}
        try:
            return CalibrationMetrics(
                **{key: value for key, value in raw_metrics.items() if key in allowed}
            )
        except (TypeError, ValueError):
            return None

    def load_ray_corrector(
        self, monitor: MonitorGeometry, context: dict[str, object] | None = None
    ) -> RayCorrector | None:
        payload = self._load_compatible_payload(monitor, context)
        if payload is None or not isinstance(payload.get("ray_corrector"), dict):
            return None
        try:
            return ray_corrector_from_dict(payload["ray_corrector"])
        except (ValueError, TypeError, KeyError):
            return None

    def load_model_comparison(
        self, monitor: MonitorGeometry, context: dict[str, object] | None = None
    ) -> list[dict[str, object]]:
        payload = self._load_compatible_payload(monitor, context)
        if payload is None:
            return []
        comparison = payload.get("model_comparison")
        if not isinstance(comparison, list):
            return []
        return [entry for entry in comparison if isinstance(entry, dict)]

    def _load_compatible_payload(
        self, monitor: MonitorGeometry, context: dict[str, object] | None = None
    ) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return None
            if payload.get("profile_version") != PROFILE_VERSION:
                return None
            if payload.get("feature_names") != list(FEATURE_NAMES):
                return None
            if payload.get("geometry") != geometry_fingerprint(monitor):
                return None
            if payload.get("context", {}) != (context or {}):
                return None
            return payload
        except (OSError, json.JSONDecodeError):
            return None

    def update_adapted_model(
        self,
        model: CalibrationModel,
        monitor: MonitorGeometry,
        adaptation_count: int,
        context: dict[str, object] | None = None,
    ) -> None:
        payload: dict[str, Any] = {}
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
        payload.update(
            {
                "profile_version": PROFILE_VERSION,
                "updated_at": datetime.now(UTC).isoformat(),
                "feature_names": list(FEATURE_NAMES),
                "geometry": geometry_fingerprint(monitor),
                "context": context or {},
                "model": model.to_dict(),
                "passive_adaptation_count": int(adaptation_count),
            }
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)
