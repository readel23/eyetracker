from __future__ import annotations

import math
from collections import deque

import numpy as np

from eyetracker.vision.models import VisionResult
from eyetracker.vision.pipeline import VisionPipeline


class PassiveCalibrationManager:
    def __init__(
        self,
        pipeline: VisionPipeline,
        minimum_confidence: float = 0.75,
        maximum_dispersion_px: float = 35.0,
        maximum_target_error_px: float = 180.0,
    ) -> None:
        self.pipeline = pipeline
        self.minimum_confidence = minimum_confidence
        self.maximum_dispersion_px = maximum_dispersion_px
        self.maximum_target_error_px = maximum_target_error_px
        self._recent: deque[VisionResult] = deque(maxlen=20)
        self.accepted_clicks = 0
        self.rejected_clicks = 0

    def observe(self, result: VisionResult) -> None:
        cutoff = result.timestamp_unix - 0.35
        while self._recent and self._recent[0].timestamp_unix < cutoff:
            self._recent.popleft()
        point = result.screen_point
        if (
            point is not None
            and point.valid
            and point.calibrated
            and result.calibration_features is not None
            and result.confidence >= self.minimum_confidence
            and not result.blink
        ):
            self._recent.append(result)

    def apply_click(self, target_x: float, target_y: float, timestamp: float) -> bool:
        recent = [result for result in self._recent if timestamp - result.timestamp_unix <= 0.25]
        if len(recent) < 8 or recent[-1].timestamp_unix - recent[0].timestamp_unix < 0.14:
            self.rejected_clicks += 1
            return False
        points = [result.screen_point for result in recent]
        xs = [point.screen_x for point in points if point is not None]
        ys = [point.screen_y for point in points if point is not None]
        dispersion = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        latest = recent[-1]
        predicted = np.asarray([[point.screen_x, point.screen_y] for point in points])
        median_point = np.median(predicted, axis=0)
        target_error = (
            math.hypot(median_point[0] - target_x, median_point[1] - target_y)
            if len(predicted)
            else math.inf
        )
        features = [result.calibration_features for result in recent]
        poses = np.asarray(
            [
                [
                    feature[5],
                    feature[6],
                    feature[7],
                    feature[8],
                    feature[9],
                    feature[10],
                ]
                for feature in features
                if feature is not None
            ],
            dtype=np.float64,
        )
        pose_ranges = np.ptp(poses, axis=0) if len(poses) else np.full(6, np.inf)
        if (
            dispersion > self.maximum_dispersion_px
            or target_error > self.maximum_target_error_px
            or latest.calibration_features is None
            or np.any(pose_ranges[:3] > 2.5)
            or np.any(pose_ranges[3:] > 8.0)
        ):
            self.rejected_clicks += 1
            return False
        stable_features = np.median(np.vstack(features), axis=0)
        accepted = self.pipeline.adapt_calibration(stable_features, target_x, target_y, weight=0.03)
        if accepted:
            self.accepted_clicks += 1
        else:
            self.rejected_clicks += 1
        return accepted
