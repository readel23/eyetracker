from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eyetracker.compat import UTC

# V12 separates automatic estimates from manual measured mounts. Automatic
# records must never be keyed by, or silently replaced with, a manual preset.
GEOMETRY_STORE_VERSION = 12


def _default_geometry_path() -> Path:
    override = os.environ.get("OPENGAZE_GEOMETRY_PATH")
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "geometry" / "automatic.json"


@dataclass(frozen=True, slots=True)
class GeometryContext:
    camera_index: int
    capture_width: int
    capture_height: int
    screen_pixel_width: int
    screen_pixel_height: int
    screen_physical_width_mm: float
    screen_physical_height_mm: float
    monitor_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_anchor_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_intrinsics_fingerprint: str = ""
    position_mode: str = "automatic"

    def normalized(self) -> dict[str, object]:
        return {
            "camera_index": int(self.camera_index),
            "capture_width": int(self.capture_width),
            "capture_height": int(self.capture_height),
            "screen_pixel_width": int(self.screen_pixel_width),
            "screen_pixel_height": int(self.screen_pixel_height),
            "screen_physical_width_mm": round(float(self.screen_physical_width_mm), 3),
            "screen_physical_height_mm": round(float(self.screen_physical_height_mm), 3),
            "monitor_rotation_deg": [round(float(value), 3) for value in self.monitor_rotation_deg],
            "camera_anchor_mm": [round(float(value), 3) for value in self.camera_anchor_mm],
            "camera_intrinsics_fingerprint": str(self.camera_intrinsics_fingerprint),
            "position_mode": str(self.position_mode),
        }

    @property
    def key(self) -> str:
        serialized = json.dumps(self.normalized(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SavedCameraGeometry:
    offset_mm: NDArray[np.float64]
    camera_rotation_deg: NDArray[np.float64]
    position_trusted: bool
    created_at: str
    baseline_median_error_px: float
    candidate_median_error_px: float
    baseline_p95_error_px: float
    candidate_p95_error_px: float
    origin_scale: float = 1.0
    gaze_bias_rotation: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )
    geometry_confidence: float = 0.0
    geometry_residual_mm: float = math.nan
    geometry_observations: int = 0


class AutomaticGeometryStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_geometry_path()

    def load(self, context: GeometryContext) -> SavedCameraGeometry | None:
        payload = self._read_payload()
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return None
        raw = entries.get(context.key)
        if not isinstance(raw, dict) or raw.get("context") != context.normalized():
            return None
        try:
            offset = np.asarray(raw["offset_mm"], dtype=np.float64)
            rotation = np.asarray(raw.get("camera_rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
            origin_scale = float(raw.get("origin_scale", 1.0))
            gaze_bias = np.asarray(raw.get("gaze_bias_rotation", np.eye(3)), dtype=np.float64)
            if (
                offset.shape != (3,)
                or rotation.shape != (3,)
                or gaze_bias.shape != (3, 3)
                or not np.all(np.isfinite(offset))
                or not np.all(np.isfinite(rotation))
                or not np.all(np.isfinite(gaze_bias))
                or not 0.0 < origin_scale <= 10.0
            ):
                return None
            return SavedCameraGeometry(
                offset_mm=offset,
                camera_rotation_deg=rotation,
                position_trusted=bool(raw.get("position_trusted", False)),
                created_at=str(raw.get("created_at", "")),
                baseline_median_error_px=float(raw["baseline_median_error_px"]),
                candidate_median_error_px=float(raw["candidate_median_error_px"]),
                baseline_p95_error_px=float(raw["baseline_p95_error_px"]),
                candidate_p95_error_px=float(raw["candidate_p95_error_px"]),
                origin_scale=origin_scale,
                gaze_bias_rotation=gaze_bias,
                geometry_confidence=float(raw.get("geometry_confidence", 0.0)),
                geometry_residual_mm=float(raw.get("geometry_residual_mm", math.nan)),
                geometry_observations=int(raw.get("geometry_observations", 0)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def legacy_v9_rotations(self) -> list[NDArray[np.float64]]:
        """Read only rotations persisted by the defective V9 estimator.

        This is used once to undo QSettings contamination. It never makes a
        legacy geometry eligible for runtime loading.
        """
        if not self.path.is_file():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(payload, dict) or payload.get("version") != 9:
            return []
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return []
        rotations = []
        for raw in entries.values():
            if not isinstance(raw, dict):
                continue
            rotation = np.asarray(raw.get("camera_rotation_deg", []), dtype=np.float64)
            if rotation.shape == (3,) and np.all(np.isfinite(rotation)):
                rotations.append(rotation)
        return rotations

    def save(
        self,
        context: GeometryContext,
        offset_mm: NDArray[np.float64],
        *,
        camera_rotation_deg: NDArray[np.float64] | None = None,
        origin_scale: float = 1.0,
        gaze_bias_rotation: NDArray[np.float64] | None = None,
        position_trusted: bool = False,
        baseline_median_error_px: float,
        candidate_median_error_px: float,
        baseline_p95_error_px: float,
        candidate_p95_error_px: float,
        geometry_confidence: float = 0.0,
        geometry_residual_mm: float = math.nan,
        geometry_observations: int = 0,
    ) -> None:
        offset = np.asarray(offset_mm, dtype=np.float64)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValueError("automatic camera offset must be a finite 3D vector")
        rotation = (
            np.zeros(3, dtype=np.float64)
            if camera_rotation_deg is None
            else np.asarray(camera_rotation_deg, dtype=np.float64)
        )
        if rotation.shape != (3,) or not np.all(np.isfinite(rotation)):
            raise ValueError("automatic camera rotation must be a finite yaw/pitch/roll vector")
        bias = (
            np.eye(3, dtype=np.float64)
            if gaze_bias_rotation is None
            else np.asarray(gaze_bias_rotation, dtype=np.float64)
        )
        if not 0.0 < origin_scale <= 10.0 or bias.shape != (3, 3) or not np.all(np.isfinite(bias)):
            raise ValueError("automatic ray correction must be finite")
        payload = self._read_payload()
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            entries = {}
        record: dict[str, Any] = {
            "context": context.normalized(),
            "offset_mm": [round(float(value), 3) for value in offset],
            "camera_rotation_deg": [round(float(value), 3) for value in rotation],
            "origin_scale": round(float(origin_scale), 6),
            "gaze_bias_rotation": np.round(bias, 8).tolist(),
            "position_trusted": bool(position_trusted),
            "created_at": datetime.now(UTC).isoformat(),
            "baseline_median_error_px": float(baseline_median_error_px),
            "candidate_median_error_px": float(candidate_median_error_px),
            "baseline_p95_error_px": float(baseline_p95_error_px),
            "candidate_p95_error_px": float(candidate_p95_error_px),
            "geometry_confidence": float(geometry_confidence),
            "geometry_residual_mm": float(geometry_residual_mm),
            "geometry_observations": int(geometry_observations),
        }
        entries[context.key] = record
        output = {"version": GEOMETRY_STORE_VERSION, "entries": entries}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(output, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def _read_payload(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"version": GEOMETRY_STORE_VERSION, "entries": {}}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return {"version": GEOMETRY_STORE_VERSION, "entries": {}}
            if payload.get("version") != GEOMETRY_STORE_VERSION:
                return {"version": GEOMETRY_STORE_VERSION, "entries": {}}
            return payload
        except (OSError, json.JSONDecodeError):
            return {"version": GEOMETRY_STORE_VERSION, "entries": {}}
