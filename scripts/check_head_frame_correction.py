"""Is the personal gaze correction being applied in the wrong frame?

`PersonalGazeRayCorrector` maps neural gaze angles to physical ones in
*camera* coordinates, with no head-pose input by design. What it is
correcting is the personal optical-to-visual axis offset -- kappa -- and
kappa is a property of the eye, fixed in the *head's* frame, not the
camera's. Applied as a camera-frame offset it is only right at the head
pose where it was fitted; rotate the head and the same eye offset points
somewhere else.

That predicts exactly the residual just measured: an error that depends on
the product of head pose and gaze direction, which no head-pose-only
correction can express and which the interaction test found worth 160-185 px
on the head-following runs.

The test needs no new capture. For every benchmark frame, take the angular
error between the model's gaze direction and the direction geometry requires
(eye origin to the shown target), express it in the camera frame and again
in the head frame, and compare how much each varies with head pose. If the
head-frame error is the more constant of the two, a head-frame correction
removes what a camera-frame one cannot.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.geometry import normalize_vector

BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
YAW, PITCH, ROLL = (FEATURE_NAMES.index(name) for name in ("head_yaw", "head_pitch", "head_roll"))


def monitor_from(meta):
    g = meta["geometry"]
    return MonitorGeometry(
        pixel_width=g["pixel_width"],
        pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"],
        physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], np.float64),
    )


def monitor_point_to_camera(point_monitor, monitor):
    rotation = euler_degrees_to_matrix(monitor.camera_rotation_deg)
    return rotation.T @ (point_monitor - monitor.camera_offset_mm) / monitor.camera_origin_scale


print(f"{'run':<16s}{'variant':<14s}{'n':>5s}{'camera frame':>26s}{'head frame':>24s}")
print(f"{'':<16s}{'':<14s}{'':>5s}{'spread     pose-explained':>26s}{'spread     pose-explained':>24s}")
for path in sorted(BENCH.glob("benchmark-*.npz")):
    if path.name < "benchmark-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "features" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["features"], np.float64)
        targets = np.asarray(archive["targets"], np.float64)
        origins = np.asarray(archive["gaze_origins"], np.float64)
        directions = np.asarray(archive["gaze_directions"], np.float64)

    monitor = monitor_from(meta)
    camera_errors, head_errors, poses = [], [], []
    for index in range(len(features)):
        target_mm = monitor.pixels_to_millimeters(*targets[index])
        wanted = normalize_vector(
            monitor_point_to_camera(
                np.asarray([target_mm[0], target_mm[1], 0.0], dtype=np.float64), monitor
            )
            - origins[index]
        )
        actual = normalize_vector(directions[index])
        head = euler_degrees_to_matrix(features[index, [YAW, PITCH, ROLL]])
        camera_errors.append(
            np.degrees(np.asarray(gaze_vector_to_angles(actual)))
            - np.degrees(np.asarray(gaze_vector_to_angles(wanted)))
        )
        head_errors.append(
            np.degrees(np.asarray(gaze_vector_to_angles(head.T @ actual)))
            - np.degrees(np.asarray(gaze_vector_to_angles(head.T @ wanted)))
        )
        poses.append(features[index, [YAW, PITCH, ROLL]])
    camera_errors = np.asarray(camera_errors)
    head_errors = np.asarray(head_errors)
    poses = np.asarray(poses) - np.median(np.asarray(poses), axis=0)
    design = np.column_stack([np.ones(len(poses)), poses])

    def summary(values, design=design):
        spread = float(np.mean(np.std(values, axis=0)))
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        residual = values - design @ coefficients
        share = 1.0 - np.mean(np.var(residual, axis=0)) / max(np.mean(np.var(values, axis=0)), 1e-9)
        return spread, share

    camera_spread, camera_share = summary(camera_errors)
    head_spread, head_share = summary(head_errors)
    print(
        f"{path.name[10:23]:<16s}{meta.get('target_variant', '?'):<14s}{len(features):5d}"
        f"{camera_spread:14.2f} deg{camera_share:11.0%}"
        f"{head_spread:14.2f} deg{head_share:11.0%}"
    )
print(
    "\nspread: mean per-axis standard deviation of the angular error over the run."
    "\npose-explained: share of that variance a linear head yaw/pitch/roll fit removes."
)
