"""Correct form of the lateral-translation test.

Absolute RAW error at a pose step is dominated by the RAW ray's own large
uncorrected global bias (~400px), so comparing raw absolute dx between
steps is confounded. The physically meaningful quantity is the CHANGE
relative to the centre step: with correct 3D geometry, translating the
head sideways while fixating a fixed target must leave the computed gaze
point where it is, because the ray rotates to compensate. Any residual
motion is a geometry error, and its slope (px of drift per mm of head
motion) is a direct, interpretable measure of how wrong the geometry is.

A positive slope means the predicted point follows the head; a negative
slope means it moves opposite to the head (over-compensation). Zero is
correct.

Reports the slope separately for the RAW ray (pure geometry: camera
position/orientation + eye origin, no learned screen model) and for the
final model, so it is clear whether the screen model is fixing or
inheriting the geometry error.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"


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


raw_slopes, final_slopes = [], []
print(f"{'session':44s} {'RAWslope':>9s} {'FINALslope':>11s}  (px drift per mm of head X)")
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_targets", "pose_features",
            "pose_raw_gaze_origins", "pose_raw_gaze_directions",
            "pose_head_pose_translation_vectors_mm",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        model_dict = metadata.get("model")
        if monitor is None or model_dict is None:
            continue
        try:
            model = calibration_model_from_dict(model_dict)
        except Exception:
            continue
        steps = np.asarray([str(s) for s in a["pose_steps"]])
        targets = np.asarray(a["pose_targets"], dtype=np.float64)
        features = np.asarray(a["pose_features"], dtype=np.float64)
        r_o = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)
        r_d = np.asarray(a["pose_raw_gaze_directions"], dtype=np.float64)
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)

    # Use only the three pure-lateral-translation conditions, all of which
    # share one fixed gaze target, so gaze direction is constant by design
    # and only head position changes.
    mask = np.isin(steps, ("center", "shift-left", "shift-right"))
    if mask.sum() < 20:
        continue
    idx = np.flatnonzero(mask)
    head_x, raw_x, final_x = [], [], []
    for i in idx:
        p = intersect_gaze_ray_with_monitor(GazeRay(origin=r_o[i], direction=r_d[i]), monitor)
        pred = np.asarray(model.predict(features[i]), dtype=np.float64)
        if np.all(np.isfinite([p.raw_x, p.raw_y])) and np.all(np.isfinite(pred)):
            head_x.append(head_t[i, 0])
            raw_x.append(p.raw_x - targets[i, 0])
            final_x.append(pred[0] - targets[i, 0])
    if len(head_x) < 20 or (max(head_x) - min(head_x)) < 20:
        continue
    raw_slope = float(np.polyfit(head_x, raw_x, 1)[0])
    final_slope = float(np.polyfit(head_x, final_x, 1)[0])
    raw_slopes.append(raw_slope)
    final_slopes.append(final_slope)
    print(f"{path.name:44s} {raw_slope:+9.2f} {final_slope:+11.2f}")

print()
print(f"{len(raw_slopes)} sessions")
print(f"RAW   slope: median {np.median(raw_slopes):+.2f}  mean {np.mean(raw_slopes):+.2f}  std {np.std(raw_slopes):.2f}")
print(f"FINAL slope: median {np.median(final_slopes):+.2f}  mean {np.mean(final_slopes):+.2f}  std {np.std(final_slopes):.2f}")
print(f"RAW sign consistency: {sum(1 for s in raw_slopes if s<0)} negative / {len(raw_slopes)}")
print()
print("Reference: a perfect geometry gives slope 0. At ~40mm of real head")
print("motion, a slope of -3 px/mm already means ~120px of drift.")
