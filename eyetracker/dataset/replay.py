from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    sample_id: int
    # Empty for datasets written before phases existed (version <= 3),
    # which were a single undifferentiated pass.
    phase: str
    timestamp: float
    target_x: float
    target_y: float
    confidence: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    head_x: float
    head_y: float
    head_z: float
    frame_path: Path
    features_path: Path

    def load_bundle(self) -> dict[str, NDArray[np.float64]]:
        with np.load(self.features_path) as bundle:
            return {name: np.asarray(bundle[name], dtype=np.float64) for name in bundle.files}

    def load_features(self) -> NDArray[np.float64]:
        return self.load_bundle()["calibration_features"]


def _safe_dataset_path(session_directory: Path, relative_path: str) -> Path:
    root = session_directory.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"dataset path escapes its session: {relative_path}") from exc
    return candidate


def read_dataset(session_directory: Path) -> tuple[dict[str, object], list[DatasetRecord]]:
    metadata_path = session_directory / "metadata.json"
    samples_path = session_directory / "samples.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("dataset_version") not in (1, 2, 3, 4):
        raise ValueError("unsupported dataset version")
    records: list[DatasetRecord] = []
    with samples_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            features_path = _safe_dataset_path(session_directory, row["features_path"])
            frame_path = _safe_dataset_path(session_directory, row["frame_path"])
            if not features_path.is_file():
                raise FileNotFoundError(features_path)
            if not frame_path.is_file():
                raise FileNotFoundError(frame_path)
            records.append(
                DatasetRecord(
                    sample_id=int(row["sample_id"]),
                    phase=str(row.get("phase", "")),
                    timestamp=float(row["timestamp"]),
                    target_x=float(row["target_x"]),
                    target_y=float(row["target_y"]),
                    confidence=float(row["confidence"]),
                    head_yaw=float(row["head_yaw"]),
                    head_pitch=float(row["head_pitch"]),
                    head_roll=float(row["head_roll"]),
                    head_x=float(row["head_x"]),
                    head_y=float(row["head_y"]),
                    head_z=float(row["head_z"]),
                    frame_path=frame_path,
                    features_path=features_path,
                )
            )
    return metadata, records


def load_calibration_arrays(
    session_directory: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    _, records = read_dataset(session_directory)
    if not records:
        raise ValueError("dataset has no samples")
    features = np.vstack([record.load_features() for record in records])
    targets = np.asarray([[record.target_x, record.target_y] for record in records])
    weights = np.asarray([max(record.confidence, 0.05) ** 2 for record in records])
    return features, targets, weights
