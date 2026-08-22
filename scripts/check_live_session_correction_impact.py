"""Did the shipped yaw+pitch correction actually help THIS live user, right
now -- not offline replay of old sessions, this specific fresh capture?

training_neural_raw_gaze_directions/origins are the TRUE, uncorrected
neural output (my correction runs upstream of this field entirely, see
ethxgaze.py's raw_ray). Reconstructs both the "no correction" world (raw
as-is) and "my correction" world (apply beta_yaw/beta_pitch with the
shipped gains to the SAME raw rays), fits a simple polynomial screen
calibration on each (matching check_full_pipeline_retest.py's already-
validated methodology), and evaluates both on this session's own held-out
validation set and the two same-sitting benchmark runs.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

CAL = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs" / "calibration-20260821-164655-673097.npz"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
YAW_GAIN = -0.30
PITCH_GAIN = 0.27


def monitor_from(metadata):
    g = metadata.get("geometry")
    return MonitorGeometry(
        pixel_width=g["pixel_width"], pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"], physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], dtype=np.float64),
    )


def apply_correction(origin, direction, yaw_gain, pitch_gain):
    beta_yaw = np.arctan2(origin[:, 0], origin[:, 2])
    angle_y = yaw_gain * beta_yaw
    cos_y, sin_y = np.cos(angle_y), np.sin(angle_y)
    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    x2, z2 = cos_y * x + sin_y * z, -sin_y * x + cos_y * z
    beta_pitch = np.arctan2(-origin[:, 1], origin[:, 2])
    angle_p = pitch_gain * beta_pitch
    cos_p, sin_p = np.cos(angle_p), np.sin(angle_p)
    y3, z3 = cos_p * y - sin_p * z2, sin_p * y + cos_p * z2
    return np.column_stack([x2, y3, z3])


def raw_screen_points(origin, direction, monitor):
    points = np.full((len(origin), 2), np.nan)
    for i in range(len(origin)):
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=origin[i], direction=direction[i]), monitor)
        if np.all(np.isfinite([p.raw_x, p.raw_y])):
            points[i] = [p.raw_x, p.raw_y]
    return points


def design_matrix(points):
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])


def fit_polynomial(points, targets):
    valid = np.all(np.isfinite(points), axis=1)
    coeffs, *_ = np.linalg.lstsq(design_matrix(points[valid]), targets[valid], rcond=None)
    return coeffs


def median_error(coeffs, points, targets):
    valid = np.all(np.isfinite(points), axis=1)
    if valid.sum() < 5:
        return float("nan")
    pred = design_matrix(points[valid]) @ coeffs
    return float(np.median(np.hypot(*(pred - targets[valid]).T))), pred - targets[valid]


with np.load(CAL, allow_pickle=False) as a:
    metadata = json.loads(str(a["metadata_json"]))
    monitor = monitor_from(metadata)
    tr_t = np.asarray(a["training_targets"], dtype=np.float64)
    tr_o = np.asarray(a["training_neural_raw_gaze_origins"], dtype=np.float64)
    tr_d = np.asarray(a["training_neural_raw_gaze_directions"], dtype=np.float64)
    va_t = np.asarray(a["validation_targets"], dtype=np.float64)
    va_o = np.asarray(a["validation_neural_raw_gaze_origins"], dtype=np.float64)
    va_d = np.asarray(a["validation_neural_raw_gaze_directions"], dtype=np.float64)

print(f"training frames: {len(tr_t)}, validation frames: {len(va_t)}\n")

# NO CORRECTION world
tr_points_off = raw_screen_points(tr_o, tr_d, monitor)
coeffs_off = fit_polynomial(tr_points_off, tr_t)
va_points_off = raw_screen_points(va_o, va_d, monitor)
val_off, val_off_vec = median_error(coeffs_off, va_points_off, va_t)

# SHIPPED CORRECTION world
tr_d_on = apply_correction(tr_o, tr_d, YAW_GAIN, PITCH_GAIN)
va_d_on = apply_correction(va_o, va_d, YAW_GAIN, PITCH_GAIN)
tr_points_on = raw_screen_points(tr_o, tr_d_on, monitor)
coeffs_on = fit_polynomial(tr_points_on, tr_t)
va_points_on = raw_screen_points(va_o, va_d_on, monitor)
val_on, val_on_vec = median_error(coeffs_on, va_points_on, va_t)

print(f"validation: no-correction={val_off:.1f}px   shipped-correction={val_on:.1f}px  "
      f"({100*(val_on-val_off)/val_off:+.1f}%)")
print(f"  mean signed error (dx,dy) no-correction : ({np.mean(val_off_vec[:,0]):+.1f},{np.mean(val_off_vec[:,1]):+.1f})")
print(f"  mean signed error (dx,dy) shipped        : ({np.mean(val_on_vec[:,0]):+.1f},{np.mean(val_on_vec[:,1]):+.1f})")

bench_files = sorted(BENCH_DIR.glob("benchmark-20260821-16*.npz"))
for bp in bench_files:
    with np.load(bp, allow_pickle=False) as a:
        if "neural_raw_gaze_origins" not in a.files:
            continue
        b_o = np.asarray(a["neural_raw_gaze_origins"], dtype=np.float64)
        b_d = np.asarray(a["neural_raw_gaze_directions"], dtype=np.float64)
        b_t = np.asarray(a["targets"], dtype=np.float64)
    b_points_off = raw_screen_points(b_o, b_d, monitor)
    off_err, off_vec = median_error(coeffs_off, b_points_off, b_t)
    b_d_on = apply_correction(b_o, b_d, YAW_GAIN, PITCH_GAIN)
    b_points_on = raw_screen_points(b_o, b_d_on, monitor)
    on_err, on_vec = median_error(coeffs_on, b_points_on, b_t)
    print(f"\n{bp.name}: no-correction={off_err:.1f}px  shipped-correction={on_err:.1f}px  "
          f"({100*(on_err-off_err)/off_err:+.1f}%)")
    print(f"  mean signed error (dx,dy) no-correction : ({np.mean(off_vec[:,0]):+.1f},{np.mean(off_vec[:,1]):+.1f})")
    print(f"  mean signed error (dx,dy) shipped        : ({np.mean(on_vec[:,0]):+.1f},{np.mean(on_vec[:,1]):+.1f})")
