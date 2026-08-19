from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from eyetracker.tracking.gaze_sample import GazeSample


@dataclass(slots=True)
class ReplayTimeline:
    samples: list[GazeSample]
    speed: float = 1.0
    index: int = 0

    def __post_init__(self) -> None:
        if self.speed <= 0:
            raise ValueError("replay speed must be positive")
        self.samples = [sample for sample in self.samples if sample.valid]
        self.samples.sort(key=lambda sample: sample.timestamp)

    @property
    def duration(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return (self.samples[-1].timestamp - self.samples[0].timestamp) / self.speed

    @property
    def complete(self) -> bool:
        return self.index >= len(self.samples)

    def reset(self) -> None:
        self.index = 0

    def advance(self, elapsed_seconds: float) -> list[GazeSample]:
        if not self.samples:
            return []
        target_timestamp = self.samples[0].timestamp + elapsed_seconds * self.speed
        emitted: list[GazeSample] = []
        while (
            self.index < len(self.samples)
            and self.samples[self.index].timestamp <= target_timestamp
        ):
            emitted.append(self.samples[self.index])
            self.index += 1
        return emitted


def iter_recording(path: Path) -> Iterator[GazeSample]:
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            yield GazeSample(
                timestamp=float(row["timestamp"]),
                raw_x=float(row["raw_x"]),
                raw_y=float(row["raw_y"]),
                corrected_x=float(row["corrected_x"]),
                corrected_y=float(row["corrected_y"]),
                filtered_x=float(row["filtered_x"]),
                filtered_y=float(row["filtered_y"]),
                confidence=float(row["confidence"]),
                left_eye_confidence=float(row["left_eye_confidence"]),
                right_eye_confidence=float(row["right_eye_confidence"]),
                head_yaw=float(row["head_yaw"]),
                head_pitch=float(row["head_pitch"]),
                head_roll=float(row["head_roll"]),
                head_x=float(row["head_x"]),
                head_y=float(row["head_y"]),
                head_z=float(row["head_z"]),
                blink=row["blink"].lower() == "true",
                valid=row["valid"].lower() == "true",
            )
