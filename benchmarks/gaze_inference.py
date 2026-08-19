from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.vision.models import FaceObservation, HeadPose


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ETH-XGaze inference latency")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "directml"))
    args = parser.parse_args()

    estimator = ETHXGazeEstimator(GazeConfig(device=args.device))
    image = np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    face = FaceObservation(np.zeros((478, 3)), np.zeros((478, 3)), 1.0)
    head_pose = HeadPose(
        confidence=1.0,
        rotation_vector=np.zeros((3, 1), dtype=np.float64),
        translation_vector=np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64),
        tz=600.0,
    )
    prediction = None
    for _ in range(args.warmup):
        prediction = estimator.predict(image, face, None, None, head_pose)
    measurements: list[float] = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        prediction = estimator.predict(image, face, None, None, head_pose)
        measurements.append((time.perf_counter() - started) * 1000.0)
    measurements.sort()
    p95_index = min(len(measurements) - 1, round(0.95 * (len(measurements) - 1)))
    median = statistics.median(measurements)
    assert prediction is not None
    print(f"backend={prediction.backend}")
    print(f"iterations={args.iterations}")
    print(f"median_ms={median:.2f}")
    print(f"p95_ms={measurements[p95_index]:.2f}")
    print(f"throughput_hz={1000.0 / median:.1f}")
    estimator.close()


if __name__ == "__main__":
    main()
