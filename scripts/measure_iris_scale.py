"""Measure the per-user metric scale from iris diameter, independently of focal length.

Why this exists
---------------
A monocular camera cannot separate focal length ``f``, object size ``S`` and
distance ``Z``: apparent size in pixels is ``f * S / Z``, so a large face far
away through a long lens is indistinguishable from a small face nearby through
a wide one. A printed checkerboard resolves this by supplying a known ``S`` --
but requiring one defeats the point of an automatically-configuring consumer
eye tracker.

The human iris is the alternative: its horizontal visible diameter is about
11.7 mm with a population standard deviation near 0.4 mm (~3.5%), far tighter
than interpupillary distance or overall face size (~10%+), and it barely varies
with age, sex or ethnicity in adults. It is, in effect, a calibration target
every user already has.

The key trick is a ratio. For any landmark pair the image separation is
``p_px = f * S_mm / Z``. Dividing the iris measurement by a face measurement
cancels **both** ``f`` and ``Z``::

    d_iris_px / p_face_px = 11.7mm / S_face_mm

so the user's true facial dimensions in millimetres can be recovered from a
single frame without knowing the focal length or the distance at all. Comparing
that against the assumed canonical model in `vision/head_pose.py` yields the
per-user metric scale error that currently propagates into every downstream XYZ
estimate (see docs/RESEARCH_LOG.md).

Privacy: opens the camera and runs landmark detection exactly like the app, but
never writes or transmits any image -- only the printed numeric summary.

Usage::

    python scripts/measure_iris_scale.py [--seconds 10] [--true-distance-mm 600]

Sit normally and look roughly toward the camera. Blinking is fine. No sustained
fixation is required. Passing a tape-measured eye-to-camera distance additionally
back-solves the true focal length, which is the one measurement that tells us
whether the automatic multi-view focal estimate is trustworthy.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from eyetracker.calibration.features import LEFT_IRIS, RIGHT_IRIS
from eyetracker.camera.camera_manager import CameraManager
from eyetracker.config import CameraConfig, VisionConfig
from eyetracker.vision.face_landmarks import MediaPipeFaceLandmarker
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

# Horizontal visible iris diameter. Population mean ~11.7 mm, SD ~0.4 mm; this
# is a biometric constant, not a tuning parameter, and is the single assumption
# this measurement rests on.
IRIS_DIAMETER_MM = 11.7

# Landmark pairs whose canonical separation is read from the head-pose model, so
# the comparison always reflects the model the pipeline actually uses. Silhouette
# points are included but flagged: the visible edge of a rounded head slides
# across the surface as the head turns, so they are not fixed physical points.
_LANDMARK_PAIRS = {
    "outer eye corners": (33, 263, 3, 4, False),
    "inner eye corners": (133, 362, 5, 6, False),
    "temples (silhouette)": (127, 356, 7, 8, True),
    "cheek/ear (silhouette)": (234, 454, 9, 10, True),
}


def _iris_diameter_px(landmarks: np.ndarray, indices: np.ndarray) -> float | None:
    """Return the iris major-axis length in pixels, or None if unusable.

    The iris is a circle in 3D, so it projects to an ellipse whose major axis
    stays equal to the true diameter regardless of how far the eye has rotated;
    only the minor axis foreshortens. Taking the larger of the two cardinal
    chords therefore stays stable across gaze direction.
    """
    points = landmarks[indices, :2]
    centre, perimeter = points[0], points[1:]
    if len(perimeter) != 4:
        return None
    horizontal = float(np.linalg.norm(perimeter[0] - perimeter[2]))
    vertical = float(np.linalg.norm(perimeter[1] - perimeter[3]))
    radii = np.linalg.norm(perimeter - centre, axis=1)
    # Guard against a degenerate or mis-ordered landmark set.
    if not np.all(np.isfinite(radii)) or float(np.min(radii)) <= 0.5:
        return None
    return max(horizontal, vertical)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--warmup-seconds", type=float, default=1.5)
    parser.add_argument(
        "--true-distance-mm",
        type=float,
        default=None,
        help="Tape-measured distance from your eyes to the camera, if known.",
    )
    args = parser.parse_args()

    camera = CameraManager(CameraConfig(index=args.camera, width=1280, height=720, fps=30))
    landmarker = MediaPipeFaceLandmarker(VisionConfig())
    pose_estimator = SolvePnPHeadPoseEstimator()

    iris_px: list[float] = []
    pair_px: dict[str, list[float]] = {name: [] for name in _LANDMARK_PAIRS}
    solve_distance_mm: list[float] = []
    frame_size: tuple[int, int] | None = None

    print("Opening camera and loading models...")
    try:
        camera.start()
        started_at = None
        last_sequence = -1
        print(
            f"Recording for {args.seconds:.0f}s. Sit normally and look roughly toward the "
            "camera. Blinking is fine; no fixation needed."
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
            elif now - started_at >= args.warmup_seconds + args.seconds:
                break
            if now - started_at < args.warmup_seconds:
                continue

            face = landmarker.detect(frame.image_bgr, int(now * 1000))
            if face is None:
                continue
            height, width = frame.image_bgr.shape[:2]
            frame_size = (width, height)
            landmarks = face.landmarks_pixels
            if landmarks.shape[0] <= int(RIGHT_IRIS.max()):
                print(
                    f"\nThis landmark model returns only {landmarks.shape[0]} points and does "
                    "not include the iris refinement; this measurement needs it."
                )
                return

            left = _iris_diameter_px(landmarks, LEFT_IRIS)
            right = _iris_diameter_px(landmarks, RIGHT_IRIS)
            if left is None or right is None:
                continue
            iris_px.append(0.5 * (left + right))
            for name, (first, second, _, _, _) in _LANDMARK_PAIRS.items():
                pair_px[name].append(
                    float(np.linalg.norm(landmarks[first, :2] - landmarks[second, :2]))
                )

            pose = pose_estimator.estimate(face, (width, height))
            if pose.translation_vector is not None:
                solve_distance_mm.append(float(np.asarray(pose.translation_vector).reshape(3)[2]))

            if len(iris_px) % 30 == 0:
                sys.stdout.write(f"\r  {len(iris_px)} usable frames")
                sys.stdout.flush()
        print()
    finally:
        camera.stop()
        landmarker.close()

    if len(iris_px) < 30:
        print(f"Only {len(iris_px)} usable frames -- check lighting and framing, then retry.")
        return

    iris = float(np.median(iris_px))
    iris_spread = float(np.percentile(iris_px, 90) - np.percentile(iris_px, 10))
    assert frame_size is not None
    print(f"\n{len(iris_px)} frames, {frame_size[0]}x{frame_size[1]}")
    print(f"Iris major axis: median {iris:.2f} px  (P10-P90 spread {iris_spread:.2f} px)")
    print(f"Assumed true iris diameter: {IRIS_DIAMETER_MM} mm (population SD ~0.4 mm)\n")

    # px-per-mm implied by the iris. Every face measurement should agree with
    # this if the canonical model matches the user, because all of them share
    # the same f and Z.
    iris_px_per_mm = iris / IRIS_DIAMETER_MM

    print("Per-landmark-pair comparison (all share the same f and Z, so any")
    print("disagreement is a face-model shape/scale error, not an optics error):\n")
    header = f"  {'pair':<24}{'px':>8}{'model mm':>10}{'measured mm':>13}{'model err':>11}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    model = SolvePnPHeadPoseEstimator.MODEL_POINTS
    scale_errors: list[tuple[str, float]] = []
    for name, (_, _, row_a, row_b, silhouette) in _LANDMARK_PAIRS.items():
        measured_px = float(np.median(pair_px[name]))
        model_mm = float(np.linalg.norm(model[row_a] - model[row_b]))
        # f and Z cancel in this ratio, so this is the user's real dimension.
        measured_mm = measured_px / iris_px_per_mm
        error = measured_mm / model_mm
        flag = "  (silhouette)" if silhouette else ""
        print(
            f"  {name:<24}{measured_px:>8.1f}{model_mm:>10.1f}{measured_mm:>13.1f}"
            f"{error:>10.3f}x{flag}"
        )
        if not silhouette:
            scale_errors.append((name, error))

    stable_scale = float(np.median([value for _, value in scale_errors]))
    print(f"\nFace-model scale error from stable (non-silhouette) landmarks: {stable_scale:.3f}x")
    print("  (1.000 would mean the canonical model matches this user exactly.)")

    if solve_distance_mm:
        solved = float(np.median(solve_distance_mm))
        print(f"\nsolvePnP distance with the current camera matrix: {solved:.0f} mm")
        print(f"  corrected for the face-model scale above:      {solved * stable_scale:.0f} mm")

    if args.true_distance_mm:
        # With a known distance the iris pins the focal length directly, with no
        # multi-view perspective solve and no face-model assumption involved.
        implied_focal = iris_px_per_mm * args.true_distance_mm
        fov = 2.0 * np.degrees(np.arctan(frame_size[0] / 2.0 / implied_focal))
        print(f"\nUsing your tape-measured {args.true_distance_mm:.0f} mm:")
        print(f"  focal length implied by the iris: {implied_focal:.0f} px")
        print(f"  implied horizontal field of view: {fov:.1f} deg")
        print("  Compare this against the automatic multi-view focal estimate; a large")
        print("  gap means the face-based intrinsics solve is the weak link.")
    else:
        print("\nRe-run with --true-distance-mm <measured> to also back-solve the true")
        print("focal length. That single tape measurement is what separates a focal-length")
        print("error from a face-model error.")


if __name__ == "__main__":
    main()
