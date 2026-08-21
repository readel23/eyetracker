"""Why does an independent benchmark run show worse error than the
calibration's own held-out validation set? Isolate "time/physical drift
between sittings" from "the fit itself does not generalize" by pairing
each calibration with the benchmark run(s) recorded a few minutes later,
same sitting, same physical setup, same saved profile -- the smallest
possible gap in which a real transfer failure could show up.

Compares, bucketed by gaze eccentricity:
  (a) the calibration's OWN held-out validation set (true final prediction,
      via the deserialized model's own `.predict(features)`).
  (b) the immediately-following benchmark run(s), same profile, same way.

Methodology note (see docs/RESEARCH_LOG.md, 2026-08-20 "methodology bug
found and fixed"): uses `metadata["model"].predict(features)` for "final",
not ray-plane intersection of the stored `gaze_direction`/`gaze_origin`
fields -- those are only the ray-space-corrected intermediate, before the
screen-space model stack. An earlier version of this script used ray
intersection; corrected numbers here are smaller (the screen-space stages,
including HeadPoseCompensatedCalibrationModel, do real work that the ray-
only version silently skipped).

Result (8 usable session pairs, 2026-08-20): real ~1.4-1.5x gap survives
at every eccentricity bucket even with the fix -- center 36.0px in-session
vs 54.9px same-sitting benchmark, mid 38.0 vs 60.8px, edge 47.0 vs 65.1px.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.screen.geometry import MonitorGeometry

CAL_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"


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


def load_model(metadata):
    model_dict = metadata.get("model")
    if model_dict is None:
        return None
    try:
        return calibration_model_from_dict(model_dict)
    except Exception:
        return None


def errors_by_bucket(features, targets, model, monitor):
    cx, cy = monitor.pixel_width / 2.0, monitor.pixel_height / 2.0
    diag = float(np.hypot(cx, cy))
    out = {"center": [], "mid": [], "edge": []}
    for i in range(len(targets)):
        prediction = np.asarray(model.predict(features[i]), dtype=np.float64)
        if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
            continue
        ecc = float(np.hypot(targets[i, 0] - cx, targets[i, 1] - cy)) / diag
        err = float(np.hypot(prediction[0] - targets[i, 0], prediction[1] - targets[i, 1]))
        bucket = "center" if ecc < 0.25 else ("mid" if ecc < 0.55 else "edge")
        out[bucket].append(err)
    return out


cal_files = sorted(CAL_DIR.glob("calibration-*.npz"))
bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

pairs = []
for cal_path in cal_files:
    # Exclude 2026-08-12 recordings: a full week before this research
    # session's own baseline commit (96f0423, 2026-08-19) and every fix in
    # docs/RESEARCH_LOG.md since -- pooling them with current-system data
    # would compare across two different systems as if they were one.
    # (They also predate the validation_neural_raw_gaze_* fields, so other
    # scripts that require those are naturally unaffected; this one is not.)
    if cal_path.name < "calibration-20260813":
        continue
    try:
        cal_time = parse_stamp(cal_path.name, "calibration-")
    except ValueError:
        continue
    matches = [p for t, p in bench_stamps if 0 <= (t - cal_time).total_seconds() <= 900]
    if matches:
        pairs.append((cal_path, matches))

print(f"{len(pairs)} calibration sessions with a same-sitting benchmark run within 15 minutes\n")

all_val, all_bench = {"center": [], "mid": [], "edge": []}, {"center": [], "mid": [], "edge": []}

for cal_path, bench_paths in pairs:
    with np.load(cal_path, allow_pickle=False) as a:
        if "validation_features" not in a.files or "validation_targets" not in a.files:
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        model = load_model(metadata)
        if monitor is None or model is None:
            continue
        vf = np.asarray(a["validation_features"], dtype=np.float64)
        vt = np.asarray(a["validation_targets"], dtype=np.float64)
    val_buckets = errors_by_bucket(vf, vt, model, monitor)

    bench_buckets = {"center": [], "mid": [], "edge": []}
    for bp in bench_paths:
        with np.load(bp, allow_pickle=False) as a:
            if "features" not in a.files or "targets" not in a.files:
                continue
            bm = json.loads(str(a["metadata_json"]))
            bmonitor = monitor_from(bm)
            bmodel = load_model(bm)
            if bmonitor is None or bmodel is None:
                continue
            bfeat = np.asarray(a["features"], dtype=np.float64)
            bt = np.asarray(a["targets"], dtype=np.float64)
        bb = errors_by_bucket(bfeat, bt, bmodel, bmonitor)
        for k in bench_buckets:
            bench_buckets[k].extend(bb[k])

    def fmt(buckets):
        return "  ".join(
            f"{k}={np.median(v):5.1f}px(n={len(v)})" if v else f"{k}=n/a"
            for k, v in buckets.items()
        )

    print(f"{cal_path.name}")
    print(f"  in-session validation : {fmt(val_buckets)}")
    print(f"  same-sitting benchmark: {fmt(bench_buckets)}")

    for k in all_val:
        all_val[k].extend(val_buckets[k])
        all_bench[k].extend(bench_buckets[k])

print("\n=== pooled across all paired sessions (TRUE final via model.predict) ===")
for k in all_val:
    v, b = all_val[k], all_bench[k]
    if v and b:
        print(
            f"{k:7s}: in-session validation median={np.median(v):6.1f}px (n={len(v):4d})   "
            f"same-sitting benchmark median={np.median(b):6.1f}px (n={len(b):4d})"
        )
