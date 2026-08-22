"""Where does the head-motion leak live: in the network, or downstream?

The pose stage holds one centre target while the head deliberately moves.
Because ETH-XGaze normalization aims the virtual camera at the face centre,
moving the head barely changes the gaze direction *in the normalized frame*
that geometry requires -- so any change in the network's normalized output
is the network's own error, measured in the network's own output space,
with no calibration model or screen projection in between.

Two questions are asked at once:

  * per head-pitch bin, to see whether the error is odd (a gain mismatch a
    linear correction can remove) or even (a shrinkage-like defect that
    needs a two-sided basis);
  * per manoeuvre leg, so a rotation-specific defect can be told apart from
    anything driven merely by the head being *in motion* -- the translation
    legs move just as much while barely rotating.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.geometry import compute_normalizing_rotation, gaze_vector_to_angles
from eyetracker.screen.geometry import MonitorGeometry, euler_degrees_to_matrix
from eyetracker.vision.face_model import FACE_CENTER_MODEL_MM
from eyetracker.vision.geometry import normalize_vector

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
HEAD_PITCH = FEATURE_NAMES.index("head_pitch")
HEAD_YAW = FEATURE_NAMES.index("head_yaw")
BIN_EDGES = np.asarray([-30.0, -9.0, -5.0, -2.0, 2.0, 5.0, 9.0, 30.0])
LEGS = (
    "left",
    "right",
    "up",
    "down",
    "shift-left",
    "shift-right",
    "shift-up",
    "shift-down",
    "near",
    "far",
)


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


def binned(angle, value):
    return [
        float(np.median(value[(angle >= low) & (angle < high)]))
        if ((angle >= low) & (angle < high)).sum() >= 3
        else np.nan
        for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)
    ]


pitch_bins, yaw_bins = [], []
leg_errors = {leg: [] for leg in LEGS}
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_raw_gaze_directions" not in a.files or len(a["pose_features"]) == 0:
            continue
        meta = json.loads(str(a["metadata_json"]))
        steps = np.asarray(a["pose_steps"])
        features = np.asarray(a["pose_features"], np.float64)
        targets = np.asarray(a["pose_targets"], np.float64)
        origins = np.asarray(a["pose_raw_gaze_origins"], np.float64)
        directions = np.asarray(a["pose_raw_gaze_directions"], np.float64)
        rotations = np.asarray(a["pose_head_pose_rotation_vectors"], np.float64)
        translations = np.asarray(a["pose_head_pose_translation_vectors_mm"], np.float64)

    monitor = monitor_from(meta)
    face_scale = float(meta["context"]["camera_intrinsics"].get("face_scale", 1.0))
    error = []
    for index in range(len(steps)):
        head_rotation, _ = cv2.Rodrigues(rotations[index])
        face_centre = translations[index] + head_rotation @ (FACE_CENTER_MODEL_MM * face_scale)
        normalizing = compute_normalizing_rotation(face_centre, head_rotation)
        predicted = gaze_vector_to_angles(normalizing @ directions[index])
        target_mm = monitor.pixels_to_millimeters(*targets[index])
        target_camera = monitor_point_to_camera(
            np.asarray([target_mm[0], target_mm[1], 0.0], dtype=np.float64), monitor
        )
        required = gaze_vector_to_angles(
            normalizing @ normalize_vector(target_camera - origins[index])
        )
        error.append((predicted[0] - required[0], predicted[1] - required[1]))
    error = np.degrees(np.asarray(error, dtype=np.float64))

    centre = steps == "center"
    if centre.sum() < 5:
        continue
    error -= np.median(error[centre], axis=0)
    neutral_pitch = float(np.median(features[centre, HEAD_PITCH]))
    neutral_yaw = float(np.median(features[centre, HEAD_YAW]))

    pitch_mask = np.isin(steps, ("center", "up", "down"))
    yaw_mask = np.isin(steps, ("center", "left", "right"))
    if pitch_mask.sum() >= 20:
        pitch_bins.append(binned(features[pitch_mask, HEAD_PITCH] - neutral_pitch, error[pitch_mask, 0]))
    if yaw_mask.sum() >= 20:
        yaw_bins.append(binned(features[yaw_mask, HEAD_YAW] - neutral_yaw, error[yaw_mask, 1]))
    for leg in LEGS:
        mask = steps == leg
        if mask.sum() >= 3:
            leg_errors[leg].append(np.median(error[mask], axis=0))

labels = [f"[{low:+.0f},{high:+.0f})" for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)]
print("network normalized-frame error vs head angle (deg, relative to neutral)")
print("  bin                 " + " ".join(f"{label:>7s}" for label in labels))
for name, rows in (("pitch err vs head pitch", pitch_bins), ("yaw err vs head yaw", yaw_bins)):
    medians = np.nanmedian(np.asarray(rows, dtype=np.float64), axis=0)
    print(f"  {name:<20s}" + " ".join(f"{v:+7.2f}" if np.isfinite(v) else "      ." for v in medians))

print(f"\nper-leg median network error over {len(pitch_bins)} sessions (deg)")
print("  leg           pitch err   yaw err   sessions")
for leg in LEGS:
    values = np.asarray(leg_errors[leg], dtype=np.float64)
    if values.size == 0:
        continue
    median = np.median(values, axis=0)
    print(f"  {leg:<14s}{median[0]:+8.2f}{median[1]:+10.2f}    {len(values)}")
