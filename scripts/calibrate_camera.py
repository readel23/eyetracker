from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from eyetracker.camera.calibration import (
    CameraCalibrationStore,
    calibrate_camera_from_points,
    chessboard_observation,
)
from eyetracker.camera.camera_manager import CameraManager
from eyetracker.config import CameraConfig


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Explicitly calibrate one webcam from a printed checkerboard"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--columns", type=int, default=9, help="inner checkerboard corners")
    parser.add_argument("--rows", type=int, default=6, help="inner checkerboard corners")
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--list-cameras", action="store_true")
    args = parser.parse_args()
    if args.list_cameras:
        names = CameraManager.device_names()
        if not names:
            print("Windows did not report camera names.")
        for index, name in enumerate(names):
            print(f"{index}: {name}")
        return 0
    if args.samples < 8:
        parser.error("--samples must be at least 8")

    camera = CameraManager(
        CameraConfig(
            index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    )
    try:
        camera.start()
    except RuntimeError as exc:
        print(str(exc))
        return 2
    active_device = camera.active_device
    if active_device is not None:
        print(f"Using {active_device.label} via {active_device.backend}")

    board_size = (args.columns, args.rows)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    window_name = "OpenGaze camera calibration"
    print("Show the full checkerboard at varied positions, angles and distances.")
    print("Press Space to accept a detected view; Escape cancels.")
    last_sequence = -1
    try:
        while len(object_points) < args.samples:
            captured = camera.latest_frame(last_sequence)
            if captured is None:
                if camera.last_error:
                    print(camera.last_error)
                    return 3
                cv2.waitKey(1)
                time.sleep(0.002)
                continue
            last_sequence = captured.sequence
            frame = captured.image_bgr
            height, width = frame.shape[:2]
            image_size = (width, height)
            observation = chessboard_observation(frame, board_size, args.square_mm)
            preview = frame.copy()
            if observation is not None:
                cv2.drawChessboardCorners(preview, board_size, observation[1], True)
            cv2.putText(
                preview,
                f"Accepted {len(object_points)}/{args.samples} | Space capture | Esc cancel",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if observation is not None else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("Calibration cancelled; no profile was written.")
                return 1
            if key == 32 and observation is not None:
                object_points.append(observation[0])
                image_points.append(observation[1])
    finally:
        camera.stop()
        cv2.destroyAllWindows()

    assert image_size is not None
    intrinsics = calibrate_camera_from_points(object_points, image_points, image_size, args.camera)
    store = CameraCalibrationStore()
    store.save(intrinsics)
    print(f"Saved: {store.path}")
    print(f"Resolution: {image_size[0]}x{image_size[1]}")
    print(f"RMS reprojection error: {intrinsics.rms_error:.4f} px")
    print(
        f"Accepted views: {intrinsics.image_count}; automatically rejected: "
        f"{intrinsics.rejected_image_count}"
    )
    if intrinsics.per_view_errors:
        print(
            "Per-view reprojection errors: "
            + ", ".join(f"{value:.3f}" for value in intrinsics.per_view_errors)
        )
    print(f"Camera matrix:\n{intrinsics.matrix}")
    print(f"Distortion: {intrinsics.distortion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
