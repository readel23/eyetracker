"""Does averaging the model's INPUT crop over a few frames reduce RAW jitter?

Research follow-up to docs/RESEARCH_LOG.md's Finding 8: a live-eye-vs-rigid-photo
experiment showed the dominant RAW gaze-angle jitter is not physiological
(microsaccades) and not model nondeterminism -- it enters as genuine
frame-to-frame pixel variation in the normalized face crop, which the CNN
amplifies. The previously tested mitigation (scripts/analyze_stage_jitter.py's
offline test) smoothed the model's OUTPUT angle and got only a modest ~12-14%
improvement. This script tests averaging the model's INPUT instead: for a
sliding window of the last K normalized face crops (K = 1, 2, 3, 4, 5), it
pixel-averages them and runs one inference on the averaged crop, comparing the
resulting angular jitter against the plain per-frame (K=1) baseline.

Privacy: this script opens the camera and runs face/gaze inference exactly like
the app, but it NEVER writes any image or video to disk and NEVER transmits
anything anywhere. Only the printed numeric summary (angular jitter in degrees
per K) is meant to be shared, exactly like scripts/analyze_stage_jitter.py's or
scripts/analyze_recording_jitter.py's printed output.

Usage:
    python scripts/experiment_input_averaging.py [--seconds 20] [--camera 0]

Look steadily at one fixed point on the screen for the full duration, exactly
as in the live_eye.csv / rigid_photo.csv recordings from the prior experiment.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from eyetracker.camera.camera_manager import CameraManager
from eyetracker.config import CameraConfig, GazeConfig, VisionConfig
from eyetracker.gaze.factory import create_gaze_estimator
from eyetracker.gaze.geometry import gaze_angles_to_vector
from eyetracker.vision.face_landmarks import MediaPipeFaceLandmarker
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator


def _angular_deg(vectors: np.ndarray, ref: np.ndarray) -> np.ndarray:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    r = ref / np.linalg.norm(ref)
    return np.degrees(np.arccos(np.clip(v @ r, -1.0, 1.0)))


def _p90(x: np.ndarray) -> float:
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def _normalize_mean_brightness(crop: np.ndarray, reference_mean: float) -> np.ndarray:
    """Rescale a crop so its own mean pixel intensity matches a fixed reference.

    Directly cancels a slow overall brightness drift (the kind an auto-exposure
    or auto-gain control loop would produce) without touching relative contrast.
    """
    current_mean = float(crop.mean())
    if current_mean < 1e-6:
        return crop
    return np.clip(crop * (reference_mean / current_mean), 0, 255)


def _normalize_clahe(crop: np.ndarray, _reference_mean: float) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization on the luminance channel.

    A more aggressive local-contrast normalization than a single global scale
    factor; tests whether finer photometric variation (not just overall
    brightness) is what the model is sensitive to.
    """
    lab = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2LAB)
    channels = list(cv2.split(lab))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    channels[0] = clahe.apply(channels[0])
    return cv2.cvtColor(cv2.merge(channels), cv2.COLOR_LAB2BGR).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    parser.add_argument("--max-k", type=int, default=5)
    args = parser.parse_args()

    camera_config = CameraConfig(index=args.camera, width=1280, height=720, fps=30)
    vision_config = VisionConfig()
    gaze_config = GazeConfig()

    print("Opening camera and loading models (this can take a few seconds)...")
    camera = CameraManager(camera_config)
    landmarker = MediaPipeFaceLandmarker(vision_config)
    head_pose_estimator = SolvePnPHeadPoseEstimator()
    gaze_estimator = create_gaze_estimator(gaze_config)

    normalized_crops: list[np.ndarray] = []
    timestamps: list[float] = []

    try:
        camera.start()
        deadline = None
        last_sequence = -1
        started_at = None
        print(
            f"Recording for {args.seconds:.0f}s (plus {args.warmup_seconds:.0f}s warmup). "
            "Look steadily at one fixed point on screen now."
        )
        while True:
            frame = camera.latest_frame(after_sequence=last_sequence)
            if frame is None:
                time.sleep(0.002)
                continue
            last_sequence = frame.sequence
            now = frame.captured_monotonic
            if started_at is None:
                started_at = now
                deadline = started_at + args.warmup_seconds + args.seconds
            elif now >= deadline:
                break
            if now - started_at < args.warmup_seconds:
                continue

            face = landmarker.detect(frame.image_bgr, int(frame.captured_monotonic * 1000))
            if face is None:
                continue
            height, width = frame.image_bgr.shape[:2]
            pose = head_pose_estimator.estimate(face, (width, height))
            if (
                pose.rotation_vector is None
                or pose.translation_vector is None
                or pose.confidence <= 0.0
            ):
                continue
            gaze = gaze_estimator.predict(frame.image_bgr, face, None, None, pose)
            if gaze.normalized_face_bgr is None:
                continue
            normalized_crops.append(gaze.normalized_face_bgr.astype(np.float64))
            timestamps.append(now)
            if len(timestamps) % 30 == 0:
                elapsed = now - started_at - args.warmup_seconds
                sys.stdout.write(f"\r  captured {len(timestamps)} usable frames ({elapsed:.0f}s)")
                sys.stdout.flush()
        print()
    finally:
        # gaze_estimator is deliberately kept open here: the K-averaging
        # analysis below still needs infer_normalized_angles(), which requires
        # the loaded model/session. It is closed in the outer finally instead.
        camera.stop()
        landmarker.close()

    try:
        n = len(normalized_crops)
        if n < args.max_k + 10:
            print(
                f"Only {n} usable frames captured -- too few for a reliable comparison. "
                "Check that your face was detected steadily (lighting, framing) and try again."
            )
            return

        print(
            f"\n{n} usable frames captured. Computing angular jitter for K = 1..{args.max_k}...\n"
        )

        # K=1 is the plain per-frame baseline (a "window" of one crop, i.e. the
        # crop itself, re-run through the same infer_normalized_angles path used
        # for every other K -- this keeps all K values exactly comparable rather
        # than mixing camera-space and normalized-space angle conventions).
        for k in range(1, args.max_k + 1):
            vectors = []
            for i in range(k - 1, n):
                window = normalized_crops[i - k + 1 : i + 1]
                averaged = np.clip(np.mean(window, axis=0), 0, 255).astype(np.uint8)
                pitch_rad, yaw_rad, _ = gaze_estimator.infer_normalized_angles(averaged)
                vectors.append(gaze_angles_to_vector(pitch_rad, yaw_rad))
            vectors = np.asarray(vectors)
            center = np.median(vectors, axis=0)
            jitter_deg = _angular_deg(vectors, center)
            added_lag_ms = (k - 1) * 1000.0 / 30.0
            print(
                f"  K={k}  (~{added_lag_ms:4.0f}ms added lag @30fps):  "
                f"P90 angular jitter = {_p90(jitter_deg):.3f} deg  (n={len(vectors)})"
            )

        # Same captured frames, no temporal averaging (K=1 always): does
        # cancelling per-frame brightness/contrast variation before inference
        # help more than averaging did? Tests the AGC/AE-hunting hypothesis
        # from a different angle (see docs/RESEARCH_LOG.md Finding 9).
        print("\nPer-frame photometric normalization (no temporal window, K=1):\n")
        reference_mean = float(np.mean([crop.mean() for crop in normalized_crops]))
        variants: list[tuple[str, object]] = [
            ("raw (no normalization)", lambda crop, _ref: crop),
            ("mean-brightness normalized", _normalize_mean_brightness),
            ("CLAHE contrast normalized", _normalize_clahe),
        ]
        for name, transform in variants:
            vectors = []
            for crop in normalized_crops:
                processed = transform(crop, reference_mean).astype(np.uint8)
                pitch_rad, yaw_rad, _ = gaze_estimator.infer_normalized_angles(processed)
                vectors.append(gaze_angles_to_vector(pitch_rad, yaw_rad))
            vectors = np.asarray(vectors)
            center = np.median(vectors, axis=0)
            jitter_deg = _angular_deg(vectors, center)
            print(f"  {name:32s}P90 angular jitter = {_p90(jitter_deg):.3f} deg")
    finally:
        gaze_estimator.close()


if __name__ == "__main__":
    main()
