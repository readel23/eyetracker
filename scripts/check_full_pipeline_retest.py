"""Does the face-angle correction actually help once a calibration model is
FIT on top of it, not just the raw parallax slope?

Everything shipped so far tested the RAW ray directly. This is the
stronger test: apply the correction to the RAW rays of the actual 25-point
TRAINING capture, fit a simple screen-space calibration on the corrected
(and, separately, uncorrected) rays, then evaluate both fitted models on
data neither ever trained on -- the session's own held-out validation set,
and the independent same-sitting benchmark run.

Uses origin-based beta (validated against exact face-center beta on
pose-benchmark data: slope ratio 0.984-0.999, check_beta_proxy_accuracy.py)
so the same formula applies uniformly to training/validation/benchmark
frames, since benchmark bundles do not store raw head-pose vectors.

Deliberately not the production CalibrationModel classes: those consume a
540-feature vector built by a larger pipeline, and correctly threading a
single corrected feature slot through it risks introducing an unrelated
bug. A standalone 2nd-order polynomial fit from the raw ray/monitor
intersection to the true target is simple enough to trust completely and
tests the same physical claim: does correcting the ray before spatial
fitting improve accuracy on genuinely independent data.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
GAIN = -0.30


def parse_stamp(name, prefix):
    return datetime.strptime(name[len(prefix):][:15], "%Y%m%d-%H%M%S")


def monitor_from(metadata):
    g = metadata.get("geometry")
    if g is None:
        return None
    return MonitorGeometry(
        pixel_width=g["pixel_width"], pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"], physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], dtype=np.float64),
    )


def corrected_direction(origin, direction, gain):
    beta = np.arctan2(origin[:, 0], origin[:, 2])
    angle = gain * beta
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    return np.column_stack([cos_a * x + sin_a * z, y, -sin_a * x + cos_a * z])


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
    design = design_matrix(points)
    coeffs, *_ = np.linalg.lstsq(design, targets, rcond=None)
    return coeffs


def predict(coeffs, points):
    return design_matrix(points) @ coeffs


def median_error(coeffs, points, targets):
    valid = np.all(np.isfinite(points), axis=1)
    if valid.sum() < 5:
        return float("nan")
    pred = predict(coeffs, points[valid])
    return float(np.median(np.hypot(*(pred - targets[valid]).T)))


bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

print(f"{'session':44s} {'val: off':>9s} {'->on':>7s} {'bench: off':>11s} {'->on':>7s}")
val_off_all, val_on_all, bench_off_all, bench_on_all = [], [], [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "training_targets", "training_neural_raw_gaze_origins",
            "training_neural_raw_gaze_directions", "validation_targets",
            "validation_neural_raw_gaze_origins", "validation_neural_raw_gaze_directions",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        if monitor is None:
            continue
        tr_t = np.asarray(a["training_targets"], dtype=np.float64)
        tr_o = np.asarray(a["training_neural_raw_gaze_origins"], dtype=np.float64)
        tr_d = np.asarray(a["training_neural_raw_gaze_directions"], dtype=np.float64)
        va_t = np.asarray(a["validation_targets"], dtype=np.float64)
        va_o = np.asarray(a["validation_neural_raw_gaze_origins"], dtype=np.float64)
        va_d = np.asarray(a["validation_neural_raw_gaze_directions"], dtype=np.float64)

    if len(tr_t) < 100 or len(va_t) < 10:
        continue

    # OFF (gain 0): fit and evaluate on the untouched raw rays.
    tr_points_off = raw_screen_points(tr_o, tr_d, monitor)
    va_points_off = raw_screen_points(va_o, va_d, monitor)
    valid_tr = np.all(np.isfinite(tr_points_off), axis=1)
    coeffs_off = fit_polynomial(tr_points_off[valid_tr], tr_t[valid_tr])
    val_off = median_error(coeffs_off, va_points_off, va_t)

    # ON: apply the correction to both training and validation rays, refit.
    tr_d_on = corrected_direction(tr_o, tr_d, GAIN)
    va_d_on = corrected_direction(va_o, va_d, GAIN)
    tr_points_on = raw_screen_points(tr_o, tr_d_on, monitor)
    va_points_on = raw_screen_points(va_o, va_d_on, monitor)
    valid_tr_on = np.all(np.isfinite(tr_points_on), axis=1)
    coeffs_on = fit_polynomial(tr_points_on[valid_tr_on], tr_t[valid_tr_on])
    val_on = median_error(coeffs_on, va_points_on, va_t)

    val_off_all.append(val_off)
    val_on_all.append(val_on)

    # Same-sitting benchmark: apply the same correction using origin-based
    # beta (benchmark bundles lack raw head-pose vectors).
    cal_time = parse_stamp(path.name, "calibration-")
    matches = [p for t, p in bench_stamps if 0 <= (t - cal_time).total_seconds() <= 900]
    bench_off, bench_on = float("nan"), float("nan")
    if matches:
        b_o_all, b_d_all, b_t_all = [], [], []
        for bp in matches:
            with np.load(bp, allow_pickle=False) as a:
                if "neural_raw_gaze_origins" not in a.files:
                    continue
                b_o_all.append(np.asarray(a["neural_raw_gaze_origins"], dtype=np.float64))
                b_d_all.append(np.asarray(a["neural_raw_gaze_directions"], dtype=np.float64))
                b_t_all.append(np.asarray(a["targets"], dtype=np.float64))
        if b_o_all:
            b_o = np.concatenate(b_o_all)
            b_d = np.concatenate(b_d_all)
            b_t = np.concatenate(b_t_all)
            bench_points_off = raw_screen_points(b_o, b_d, monitor)
            bench_off = median_error(coeffs_off, bench_points_off, b_t)
            b_d_on = corrected_direction(b_o, b_d, GAIN)
            bench_points_on = raw_screen_points(b_o, b_d_on, monitor)
            bench_on = median_error(coeffs_on, bench_points_on, b_t)
            bench_off_all.append(bench_off)
            bench_on_all.append(bench_on)

    print(f"{path.name:44s} {val_off:9.1f} {val_on:7.1f} {bench_off:11.1f} {bench_on:7.1f}")

val_off_all, val_on_all = np.asarray(val_off_all), np.asarray(val_on_all)
bench_off_all, bench_on_all = np.asarray(bench_off_all), np.asarray(bench_on_all)
print()
print(f"{len(val_off_all)} sessions")
print(f"validation median error: off={np.median(val_off_all):.1f}px  on={np.median(val_on_all):.1f}px  "
      f"({100*(np.median(val_on_all)-np.median(val_off_all))/np.median(val_off_all):+.1f}%)")
print(f"validation: improved {sum(val_on_all < val_off_all)}/{len(val_off_all)}")
if len(bench_off_all):
    print(f"benchmark  median error: off={np.median(bench_off_all):.1f}px  on={np.median(bench_on_all):.1f}px  "
          f"({100*(np.median(bench_on_all)-np.median(bench_off_all))/np.median(bench_off_all):+.1f}%)")
    print(f"benchmark: improved {sum(bench_on_all < bench_off_all)}/{len(bench_off_all)}")
