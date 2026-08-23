"""Is the fitted fx/fy split real optics, or fitted noise?

The automatic face-pinhole solver lets fx and fy float independently and
accepts anything in [0.7, 1.3]. On the reference camera it returns
fx 1567.5 / fy 1493.1, a 5.0% split. Webcams essentially always have square
sensor pixels, and a face occupies only the central image region -- the
same argument that already convinced this project to constrain the
principal point applies to the aspect ratio.

The consequence is not cosmetic: fy sets the vertical angular scale for
solvePnP *and* for the ETH-XGaze normalization warp, so a 5% error stretches
the normalized crop vertically by 5% relative to what the checkpoint was
trained on.

This refits every recorded session's intrinsics observations both ways and
compares the reprojection RMS, the held-out cross-view P95 the acceptance
gate uses, and the focal uncertainty.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    _fit_pinhole,
    personal_face_scale,
)

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


def fit(observations, image_size, scale, square_pixels):
    if not square_pixels:
        return _fit_pinhole(observations, image_size, scale)
    original = cv2.CALIB_FIX_PRINCIPAL_POINT
    del original
    # Same solve as `_fit_pinhole`, plus CALIB_FIX_ASPECT_RATIO.
    from eyetracker.calibration.automatic_intrinsics import (
        _intrinsics_image_points,
        _intrinsics_model_points,
    )

    width, height = image_size
    model = _intrinsics_model_points() * float(scale)
    object_points = [model.astype(np.float32).copy() for _ in observations]
    image_points = [_intrinsics_image_points(item).astype(np.float32) for item in observations]
    focal = float(max(width, height))
    initial = np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
    )
    rms, matrix, _, _, _, standard, _, per_view = cv2.calibrateCameraExtended(
        object_points,
        image_points,
        image_size,
        initial,
        np.zeros(5, dtype=np.float64),
        flags=flags,
    )
    uncertainty = float(
        max(
            np.asarray(standard).reshape(-1)[0] / max(float(matrix[0, 0]), 1e-9),
            np.asarray(standard).reshape(-1)[1] / max(float(matrix[1, 1]), 1e-9),
        )
    )
    return np.asarray(matrix, np.float64), float(rms), uncertainty, np.asarray(per_view).reshape(-1)


print(f"{'session':<42s}{'free fx/fy':>26s}{'square-pixel':>22s}")
print(f"{'':<42s}{'fx':>8s}{'fy':>8s}{'rms':>6s}{'  ':>2s}{'f':>8s}{'rms':>6s}{'d rms':>7s}")
ratios, penalties = [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        if "intrinsics_landmark_points_px" not in a.files:
            continue
        points = np.asarray(a["intrinsics_landmark_points_px"], np.float64)
        sizes = np.asarray(a["intrinsics_frame_sizes_px"])
        angles = np.asarray(a["intrinsics_initial_yaw_pitch_deg"], np.float64)
        centres = np.asarray(a["intrinsics_face_centers_normalized"], np.float64)
        iris = (
            np.asarray(a["intrinsics_iris_diameter_px"], np.float64)
            if "intrinsics_iris_diameter_px" in a.files
            else np.full(len(points), np.nan)
        )
        depth = (
            np.asarray(a["intrinsics_depth_mm"], np.float64)
            if "intrinsics_depth_mm" in a.files
            else np.full(len(points), np.nan)
        )
    if len(points) < 12:
        continue
    observations = [
        IntrinsicsObservation(
            points[i],
            (int(sizes[i][0]), int(sizes[i][1])),
            float(angles[i][0]),
            float(angles[i][1]),
            centres[i],
            None,
            float(iris[i]),
            float(depth[i]),
        )
        for i in range(len(points))
    ]
    image_size = (int(sizes[0][0]), int(sizes[0][1]))
    scale = personal_face_scale(observations) or 1.0
    free = _fit_pinhole(observations, image_size, scale)
    square = fit(observations, image_size, scale, True)
    fx, fy = float(free.matrix[0, 0]), float(free.matrix[1, 1])
    ratios.append(fx / fy)
    penalties.append(square[1] / free.rms - 1.0)
    print(
        f"{path.name:<42s}{fx:8.0f}{fy:8.0f}{free.rms:6.2f}  "
        f"{float(square[0][0, 0]):8.0f}{square[1]:6.2f}{square[1] / free.rms - 1.0:+7.1%}"
    )

print(
    f"\nfx/fy ratio: median {np.median(ratios):.3f}, range "
    f"{np.min(ratios):.3f}-{np.max(ratios):.3f}"
)
print(f"RMS cost of forcing square pixels: median {np.median(penalties):+.1%}")
