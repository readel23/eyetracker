"""Why is the still-head error six times worse at the corners than the centre?

The latest calibration holdout reads centre 8 px, edges 31 px, corners
50 px. That is measured with a still head against a fixed set of targets,
so target position is the only thing varying -- unlike the head-following
runs, where target position and head pose are 0.96 correlated and nothing
can be attributed.

Two candidates, and the recorded benchmarks can separate them:

  * the neural ray itself degrades off-axis, and the personal mapper cannot
    invent accuracy the ray never had;
  * the ray is fine and the mapper's own fit falls apart at the edges.

Reports both, by eccentricity band, for every recent benchmark run: the
error of the RAW neural ray intersected with the monitor, and the error of
the shipped model on the same frames.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
BANDS = (("centre", 0.0, 0.18), ("middle", 0.18, 0.34), ("outer", 0.34, 1.0))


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


def banded(radius, values):
    return [
        float(np.median(values[(radius >= low) & (radius < high)]))
        if ((radius >= low) & (radius < high)).sum() >= 3
        else float("nan")
        for _, low, high in BANDS
    ]


header = "".join(f"{name:>9s}" for name, _, _ in BANDS)
print(f"{'run':<16s}{'variant':<14s}{'RAW neural ray':>29s}{'shipped model':>29s}")
print(f"{'':<16s}{'':<14s}{header:>29s}{header:>29s}")
for path in sorted(BENCH.glob("benchmark-*.npz")):
    if path.name < "benchmark-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "features" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        targets = np.asarray(archive["targets"], np.float64)
        origins = np.asarray(archive["neural_raw_gaze_origins"], np.float64)
        directions = np.asarray(archive["neural_raw_gaze_directions"], np.float64)

    monitor = monitor_from(meta)
    points = []
    for origin, direction in zip(origins, directions, strict=True):
        hit = intersect_gaze_ray_with_monitor(GazeRay(origin=origin, direction=direction), monitor)
        points.append((hit.raw_x, hit.raw_y) if np.isfinite(hit.raw_x) else (np.nan, np.nan))
    points = np.asarray(points, dtype=np.float64)
    finite = np.all(np.isfinite(points), axis=1)
    raw_radius = np.hypot(
        targets[finite, 0] / monitor.pixel_width - 0.5,
        targets[finite, 1] / monitor.pixel_height - 0.5,
    )
    raw_error = np.hypot(*(points[finite] - targets[finite]).T)

    shipped = meta.get("points") or []
    shipped_targets = np.asarray([item["target"] for item in shipped], np.float64)
    shipped_error = np.asarray(
        [float(np.hypot(*item["delta"])) for item in shipped], dtype=np.float64
    )
    shipped_radius = np.hypot(
        shipped_targets[:, 0] / monitor.pixel_width - 0.5,
        shipped_targets[:, 1] / monitor.pixel_height - 0.5,
    )
    print(
        f"{path.name[10:23]:<16s}{meta.get('target_variant', '?'):<14s}"
        + "".join(f"{value:9.0f}" for value in banded(raw_radius, raw_error))
        + "  "
        + "".join(f"{value:9.0f}" for value in banded(shipped_radius, shipped_error))
    )
print(
    "\nRAW is the neural ray straight onto the monitor plane, before the personal"
    "\ncorrector and the screen mapper. If it is flat across the bands while the"
    "\nshipped model is not, the corners are the mapper's doing."
)
