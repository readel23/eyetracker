from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.camera.frame import CameraFrame
from eyetracker.config import AppConfig
from eyetracker.filtering.factory import create_temporal_filter
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.projector import ScreenProjector
from eyetracker.vision.face_landmarks import MediaPipeFaceLandmarker
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator
from eyetracker.vision.pipeline import VisionPipeline


def _fit_with_letterbox(image: NDArray[np.uint8], width: int, height: int) -> NDArray[np.uint8]:
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 32, dtype=np.uint8)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def _percentile(sorted_values: list[float], fraction: float) -> float:
    index = min(len(sorted_values) - 1, round(fraction * (len(sorted_values) - 1)))
    return sorted_values[index]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the complete local face, pose, gaze, projection, and render pipeline"
    )
    parser.add_argument("image", type=Path, help="A local image containing one visible face")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "directml"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        parser.error("iterations must be positive and warmup cannot be negative")
    if args.width <= 0 or args.height <= 0:
        parser.error("image dimensions must be positive")

    source = cv2.imread(str(args.image))
    if source is None:
        parser.error(f"cannot read image: {args.image}")
    image = _fit_with_letterbox(source, args.width, args.height)
    config = AppConfig(gaze=replace(AppConfig().gaze, device=args.device))
    monitor = MonitorGeometry.from_config(config.screen)
    gaze_estimator = ETHXGazeEstimator(config.gaze)
    pipeline = VisionPipeline(
        MediaPipeFaceLandmarker(config.vision),
        SolvePnPHeadPoseEstimator(),
        config.vision,
        gaze_estimator,
        ScreenProjector([monitor]),
        temporal_filter=create_temporal_filter(config.filtering),
    )

    measurements: list[float] = []
    face_frames = 0
    gaze_frames = 0
    gaze_backend = "unavailable"
    head_yaw: list[float] = []
    head_pitch: list[float] = []
    head_roll: list[float] = []
    pose_confidence: list[float] = []
    try:
        total = args.warmup + args.iterations
        for sequence in range(total):
            captured = time.perf_counter()
            result = pipeline.process(
                CameraFrame(
                    sequence=sequence,
                    captured_monotonic=captured,
                    timestamp_unix=time.time(),
                    read_latency_ms=0.0,
                    image_bgr=image,
                )
            )
            if sequence < args.warmup:
                continue
            measurements.append(result.metrics.processing_ms)
            face_frames += result.face is not None
            gaze_frames += result.gaze is not None
            if result.head_pose.confidence > 0.0:
                head_yaw.append(result.head_pose.yaw)
                head_pitch.append(result.head_pose.pitch)
                head_roll.append(result.head_pose.roll)
                pose_confidence.append(result.head_pose.confidence)
            if result.gaze is not None:
                gaze_backend = result.gaze.backend
    finally:
        pipeline.close()

    measurements.sort()
    median = statistics.median(measurements)
    print(f"backend={gaze_backend}")
    print(f"resolution={args.width}x{args.height}")
    print(f"iterations={args.iterations}")
    print(f"face_success={face_frames}/{args.iterations}")
    print(f"gaze_success={gaze_frames}/{args.iterations}")
    if pose_confidence:
        print(f"head_yaw_median_deg={statistics.median(head_yaw):.2f}")
        print(f"head_pitch_median_deg={statistics.median(head_pitch):.2f}")
        print(f"head_roll_median_deg={statistics.median(head_roll):.2f}")
        print(f"pose_confidence_median={statistics.median(pose_confidence):.3f}")
    print(f"median_ms={median:.2f}")
    print(f"p95_ms={_percentile(measurements, 0.95):.2f}")
    print(f"throughput_hz={1000.0 / median:.1f}")
    if gaze_frames != args.iterations:
        raise SystemExit("full-pipeline benchmark failed to produce gaze on every measured frame")


if __name__ == "__main__":
    main()
