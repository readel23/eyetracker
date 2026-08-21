"""How much of the correction stack's improvement (RAW neural error -> TRUE
FINAL corrected error) actually transfers from the calibration's own
held-out validation set to an independent benchmark run a few minutes
later, same sitting, same saved profile?

If in-session improvement is much larger (relatively) than same-sitting
benchmark improvement, that is direct outcome-level evidence that some
part of the multi-stage correction stack (physical_foundation -> ray
correctors x2 -> screen model -> bias -> head-pose/eye/mouth compensation
-> online residual -> adaptive refit; see docs/RESEARCH_LOG.md Finding 5)
is fitting session-specific structure that does not generalize, on top of
whatever the neural-output pose leakage already explains.

Methodology note (see docs/RESEARCH_LOG.md, 2026-08-20 "methodology bug
found and fixed"): the FINAL side must use the deserialized model's own
`.predict(features)` (via `metadata["model"]`), not ray-plane intersection
of the stored `gaze_direction`/`gaze_origin` fields -- those are only the
ray-space-corrected intermediate, before the screen-space model stack.
An earlier version of this script used ray intersection and understated
how much correction actually ran (RAW->FINAL looked like -86.1%/-81.4%;
the corrected true numbers are -88.2%/-84.3% -- the relative-improvement
gap between in-session and independent data is, if anything, slightly
smaller than first measured, reinforcing rather than overturning the
original "not primarily a whole-stack-overfitting story" conclusion).
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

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


def raw_err(origin, direction, target, monitor):
    ray = GazeRay(origin=origin, direction=direction)
    p = intersect_gaze_ray_with_monitor(ray, monitor)
    if not np.all(np.isfinite([p.raw_x, p.raw_y])):
        return None
    return float(np.hypot(p.raw_x - target[0], p.raw_y - target[1]))


def final_errs(features, targets, model):
    out = []
    for i in range(len(targets)):
        prediction = np.asarray(model.predict(features[i]), dtype=np.float64)
        if prediction.shape == (2,) and np.all(np.isfinite(prediction)):
            out.append(float(np.hypot(prediction[0] - targets[i, 0], prediction[1] - targets[i, 1])))
    return out


def raw_errs(origins, directions, targets, monitor):
    out = []
    for i in range(len(targets)):
        e = raw_err(origins[i], directions[i], targets[i], monitor)
        if e is not None:
            out.append(e)
    return out


cal_files = sorted(CAL_DIR.glob("calibration-*.npz"))
bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

val_raw, val_final = [], []
bench_raw, bench_final = [], []

for cal_path in cal_files:
    try:
        cal_time = parse_stamp(cal_path.name, "calibration-")
    except ValueError:
        continue
    matches = [p for t, p in bench_stamps if 0 <= (t - cal_time).total_seconds() <= 900]
    if not matches:
        continue

    with np.load(cal_path, allow_pickle=False) as a:
        need = (
            "validation_features", "validation_targets",
            "validation_neural_raw_gaze_origins", "validation_neural_raw_gaze_directions",
        )
        if any(k not in a.files for k in need):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        monitor = monitor_from(metadata)
        model = load_model(metadata)
        if monitor is None or model is None:
            continue
        vf = np.asarray(a["validation_features"], dtype=np.float64)
        vt = np.asarray(a["validation_targets"], dtype=np.float64)
        v_raw_o = np.asarray(a["validation_neural_raw_gaze_origins"], dtype=np.float64)
        v_raw_d = np.asarray(a["validation_neural_raw_gaze_directions"], dtype=np.float64)

    session_val_raw = raw_errs(v_raw_o, v_raw_d, vt, monitor)
    session_val_final = final_errs(vf, vt, model)

    session_bench_raw, session_bench_final = [], []
    for bp in matches:
        with np.load(bp, allow_pickle=False) as a:
            need = (
                "features", "targets",
                "neural_raw_gaze_origins", "neural_raw_gaze_directions",
            )
            if any(k not in a.files for k in need):
                continue
            bm = json.loads(str(a["metadata_json"]))
            bmonitor = monitor_from(bm)
            bmodel = load_model(bm)
            if bmonitor is None or bmodel is None:
                continue
            bfeat = np.asarray(a["features"], dtype=np.float64)
            bt = np.asarray(a["targets"], dtype=np.float64)
            b_raw_o = np.asarray(a["neural_raw_gaze_origins"], dtype=np.float64)
            b_raw_d = np.asarray(a["neural_raw_gaze_directions"], dtype=np.float64)
        session_bench_raw.extend(raw_errs(b_raw_o, b_raw_d, bt, bmonitor))
        session_bench_final.extend(final_errs(bfeat, bt, bmodel))

    if not session_bench_raw or not session_val_raw:
        continue

    vr, vf_ = np.median(session_val_raw), np.median(session_val_final)
    br, bf = np.median(session_bench_raw), np.median(session_bench_final)
    print(
        f"{cal_path.name}\n"
        f"  in-session validation : raw={vr:7.1f}px -> final={vf_:6.1f}px "
        f"(-{100*(1-vf_/vr):5.1f}%)\n"
        f"  same-sitting benchmark: raw={br:7.1f}px -> final={bf:6.1f}px "
        f"(-{100*(1-bf/br):5.1f}%)"
    )

    val_raw.extend(session_val_raw)
    val_final.extend(session_val_final)
    bench_raw.extend(session_bench_raw)
    bench_final.extend(session_bench_final)

print("\n=== pooled (TRUE final via model.predict) ===")
vr, vf_ = np.median(val_raw), np.median(val_final)
br, bf = np.median(bench_raw), np.median(bench_final)
print(f"in-session validation : raw={vr:7.1f}px -> final={vf_:6.1f}px  (-{100*(1-vf_/vr):5.1f}%, n={len(val_raw)})")
print(f"same-sitting benchmark: raw={br:7.1f}px -> final={bf:6.1f}px  (-{100*(1-bf/br):5.1f}%, n={len(bench_raw)})")
