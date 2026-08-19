from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from eyetracker.vision.models import VisionResult


@dataclass(frozen=True, slots=True)
class GazeSample:
    timestamp: float
    raw_x: float
    raw_y: float
    corrected_x: float
    corrected_y: float
    filtered_x: float
    filtered_y: float
    confidence: float
    left_eye_confidence: float
    right_eye_confidence: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    head_x: float
    head_y: float
    head_z: float
    blink: bool
    valid: bool

    def to_row(self) -> dict[str, object]:
        return asdict(self)


def gaze_sample_from_result(result: VisionResult) -> GazeSample:
    point = result.screen_point
    invalid = math.nan
    return GazeSample(
        timestamp=result.timestamp_unix,
        raw_x=point.raw_x if point is not None else invalid,
        raw_y=point.raw_y if point is not None else invalid,
        corrected_x=point.corrected_x if point is not None else invalid,
        corrected_y=point.corrected_y if point is not None else invalid,
        filtered_x=point.screen_x if point is not None else invalid,
        filtered_y=point.screen_y if point is not None else invalid,
        confidence=result.confidence,
        left_eye_confidence=result.left_eye.confidence if result.left_eye is not None else 0.0,
        right_eye_confidence=result.right_eye.confidence if result.right_eye is not None else 0.0,
        head_yaw=result.head_pose.yaw,
        head_pitch=result.head_pose.pitch,
        head_roll=result.head_pose.roll,
        head_x=result.head_pose.tx,
        head_y=result.head_pose.ty,
        head_z=result.head_pose.tz,
        blink=result.blink,
        valid=result.gaze_valid,
    )
