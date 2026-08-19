from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from eyetracker.calibration.benchmark import BenchmarkMetrics
from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.profile import geometry_fingerprint
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    TemporalValidationFrame,
    ValidationObservation,
)
from eyetracker.compat import UTC
from eyetracker.screen.geometry import MonitorGeometry


def _default_history_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "benchmarks" / "history.jsonl"


class BenchmarkHistoryStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_history_path()

    def append(
        self,
        metrics: BenchmarkMetrics,
        monitor: MonitorGeometry,
        model: CalibrationModel | None,
        *,
        observations: list[ValidationObservation] | None = None,
        samples: list[GeometryValidationSample] | None = None,
        temporal_frames: list[TemporalValidationFrame] | None = None,
        target_variant: str = "standard",
        model_label: str | None = None,
        context: dict[str, object] | None = None,
    ) -> Path | None:
        recorded_at = datetime.now(UTC)
        point_results = []
        for observation in observations or []:
            dx = float(observation.predicted_x - observation.target.x)
            dy = float(observation.predicted_y - observation.target.y)
            point_results.append(
                {
                    "region": observation.target.region,
                    "target": [observation.target.x, observation.target.y],
                    "predicted": [observation.predicted_x, observation.predicted_y],
                    "delta": [dx, dy],
                    "error_px": math.hypot(dx, dy),
                }
            )
        payload = {
            "recorded_at": recorded_at.isoformat(),
            "geometry": geometry_fingerprint(monitor),
            "calibration_model": model.to_dict().get("type") if model is not None else None,
            "model_label": model_label,
            "target_variant": target_variant,
            "metrics": asdict(metrics),
            "points": point_results,
            "context": context or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(payload, separators=(",", ":")) + "\n")
        if not samples:
            return None
        runs = self.path.parent / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        run_path = runs / recorded_at.strftime("benchmark-%Y%m%d-%H%M%S-%f.npz")
        temporary = run_path.with_suffix(".tmp")
        metadata = {
            **payload,
            "privacy": "numeric calibration features only; no camera images or video",
            "feature_names": list(FEATURE_NAMES),
            "model": None if model is None else model.to_dict(),
        }
        with temporary.open("wb") as output:
            np.savez_compressed(
                output,
                metadata_json=np.asarray(json.dumps(metadata, separators=(",", ":"))),
                features=np.asarray([sample.features for sample in samples], dtype=np.float64),
                targets=np.asarray(
                    [[sample.target.x, sample.target.y] for sample in samples],
                    dtype=np.float64,
                ),
                regions=np.asarray([sample.target.region for sample in samples], dtype="U64"),
                confidence=np.asarray([sample.confidence for sample in samples], dtype=np.float64),
                distance_mm=np.asarray(
                    [sample.distance_mm for sample in samples], dtype=np.float64
                ),
                timestamps_unix=np.asarray(
                    [sample.timestamp_unix for sample in samples], dtype=np.float64
                ),
                displayed_points=np.asarray(
                    [[sample.displayed_x, sample.displayed_y] for sample in samples],
                    dtype=np.float64,
                ).reshape(-1, 2),
                gaze_origins=np.asarray(
                    [sample.gaze_origin for sample in samples], dtype=np.float64
                ),
                gaze_directions=np.asarray(
                    [sample.gaze_direction for sample in samples], dtype=np.float64
                ),
                neural_raw_gaze_origins=np.asarray(
                    [
                        sample.neural_raw_gaze_origin
                        if sample.neural_raw_gaze_origin is not None
                        else sample.gaze_origin
                        for sample in samples
                    ],
                    dtype=np.float64,
                ),
                neural_raw_gaze_directions=np.asarray(
                    [
                        sample.neural_raw_gaze_direction
                        if sample.neural_raw_gaze_direction is not None
                        else sample.gaze_direction
                        for sample in samples
                    ],
                    dtype=np.float64,
                ),
                temporal_targets=np.asarray(
                    [[frame.target.x, frame.target.y] for frame in temporal_frames or []],
                    dtype=np.float64,
                ).reshape(-1, 2),
                temporal_regions=np.asarray(
                    [frame.target.region for frame in temporal_frames or []], dtype="U64"
                ),
                temporal_timestamps_unix=np.asarray(
                    [frame.timestamp_unix for frame in temporal_frames or []], dtype=np.float64
                ),
                temporal_unfiltered_points=np.asarray(
                    [[frame.unfiltered_x, frame.unfiltered_y] for frame in temporal_frames or []],
                    dtype=np.float64,
                ).reshape(-1, 2),
                temporal_displayed_points=np.asarray(
                    [[frame.displayed_x, frame.displayed_y] for frame in temporal_frames or []],
                    dtype=np.float64,
                ).reshape(-1, 2),
                temporal_phases=np.asarray(
                    [frame.phase for frame in temporal_frames or []], dtype="U16"
                ),
                temporal_confidence=np.asarray(
                    [frame.confidence for frame in temporal_frames or []], dtype=np.float64
                ),
            )
        temporary.replace(run_path)
        return run_path

    def read_all(self) -> list[dict[str, object]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, object]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
        return records
