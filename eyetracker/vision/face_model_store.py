"""Persist this user's measured rigid head-pose anchors between sessions.

Kept apart from the calibration profile on purpose. A calibration is tied to
one monitor geometry and one camera setup and is discarded when either
changes; a face is not. Kept apart from the camera intrinsics store too,
because that one pools estimates across runs to average out a noisy optical
measurement, and these anchors are not noisy in the same way -- across three
sessions the temple and cheek points landed within 0.8-1.0 mm of each other
(docs/RESEARCH_LOG.md, Finding 30). The most recent good measurement is the
right answer, not a running mean.

Anchors are stored in millimetres in the canonical model's own frame, so a
stored file stays meaningful even if the estimator's default mesh is ever
revised: `personalize_rigid_anchors` always solves from the canonical mesh,
never from whatever is currently active, because MediaPipe's landmark pixels
do not depend on the anchors at all. Only the solved pose does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from eyetracker.vision.face_personalization import CANONICAL_ANCHORS, PersonalizedAnchors

STORE_VERSION = 1


def _default_path() -> Path:
    return Path.home() / "AppData" / "Local" / "OpenGaze" / "face_model.json"


@dataclass(frozen=True, slots=True)
class StoredFaceModel:
    model_points: NDArray[np.float64]
    reprojection_before_px: float
    reprojection_after_px: float
    frame_count: int
    measured_at: str


class FaceModelStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_path()

    def save(self, anchors: PersonalizedAnchors) -> None:
        payload = {
            "version": STORE_VERSION,
            "measured_at": datetime.now(UTC).isoformat(),
            "model_points_mm": np.asarray(anchors.model_points, dtype=np.float64).tolist(),
            "reprojection_before_px": float(anchors.reprojection_before_px),
            "reprojection_after_px": float(anchors.reprojection_after_px),
            "frame_count": int(anchors.frame_count),
            "yaw_spread_deg": float(anchors.yaw_spread_deg),
            "pitch_spread_deg": float(anchors.pitch_spread_deg),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def load(self) -> StoredFaceModel | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict) or payload.get("version") != STORE_VERSION:
            return None
        try:
            points = np.asarray(payload["model_points_mm"], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return None
        if points.shape != CANONICAL_ANCHORS.shape or not np.all(np.isfinite(points)):
            return None
        return StoredFaceModel(
            model_points=points,
            reprojection_before_px=float(payload.get("reprojection_before_px", float("nan"))),
            reprojection_after_px=float(payload.get("reprojection_after_px", float("nan"))),
            frame_count=int(payload.get("frame_count", 0)),
            measured_at=str(payload.get("measured_at", "")),
        )
