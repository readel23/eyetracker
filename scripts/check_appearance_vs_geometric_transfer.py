"""Decisive test: does the appearance-embedding-based spatial model
(DenseAppearanceCalibrationModel, "ray-appearance-*") show a MUCH larger
in-session-to-independent-benchmark gap than a purely geometric model
(PhysicalRayCalibrationModel, "ray-local"/"ray-affine"/etc)?

Motivation: ray-appearance mixes a physical-ray feature with a PCA
projection of the 512-dim CNN appearance embedding. That embedding encodes
lighting, exact expression, and other session-specific detail that a
purely geometric ray does not -- if it drifts between the calibration
sitting and a benchmark run minutes later (different lighting moment,
different micro-expression distribution), the appearance-conditioned
mapping could be actively wrong in a way pure geometry cannot be. This
would show up as a much larger session-transfer gap specifically for
appearance-based chains -- exactly the multi-session, real evidence
needed before concluding this is the dominant lever (not vibes about the
architecture).

For every session with a same-sitting benchmark, walks the model chain to
find which spatial-model family is at the base (DenseAppearance vs
PhysicalRay), then compares TRUE-final in-session validation error against
same-sitting benchmark error using the actual production model.predict()
-- exactly the already-validated methodology from earlier today, just
split by model family this time.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"


def parse_stamp(name, prefix):
    return datetime.strptime(name[len(prefix):][:15], "%Y%m%d-%H%M%S")


def base_model_family(model):
    current = model
    for _ in range(8):
        base = getattr(current, "base_model", None)
        if base is None:
            return type(current).__name__
        current = base
    return type(current).__name__


bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

rows = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260813":
        continue
    with np.load(path, allow_pickle=False) as a:
        if "validation_features" not in a.files or "validation_targets" not in a.files:
            continue
        metadata = json.loads(str(a["metadata_json"]))
        model_dict = metadata.get("model")
        if model_dict is None:
            continue
        try:
            model = calibration_model_from_dict(model_dict)
        except Exception:
            continue
        vf = np.asarray(a["validation_features"], dtype=np.float64)
        vt = np.asarray(a["validation_targets"], dtype=np.float64)

    cal_time = parse_stamp(path.name, "calibration-")
    matches = [p for t, p in bench_stamps if 0 <= (t - cal_time).total_seconds() <= 900]
    if not matches:
        continue

    val_errs = []
    for i in range(len(vt)):
        pred = np.asarray(model.predict(vf[i]), dtype=np.float64)
        if np.all(np.isfinite(pred)):
            val_errs.append(float(np.hypot(*(pred - vt[i]))))
    if len(val_errs) < 5:
        continue

    bench_errs = []
    for bp in matches:
        with np.load(bp, allow_pickle=False) as a:
            if "features" not in a.files or "targets" not in a.files:
                continue
            bfeat = np.asarray(a["features"], dtype=np.float64)
            bt = np.asarray(a["targets"], dtype=np.float64)
        for i in range(len(bt)):
            pred = np.asarray(model.predict(bfeat[i]), dtype=np.float64)
            if np.all(np.isfinite(pred)):
                bench_errs.append(float(np.hypot(*(pred - bt[i]))))
    if len(bench_errs) < 20:
        continue

    family = base_model_family(model)
    val_median = float(np.median(val_errs))
    bench_median = float(np.median(bench_errs))
    ratio = bench_median / val_median if val_median > 0 else float("nan")
    rows.append((path.name, family, val_median, bench_median, ratio))

print(f"{'session':44s} {'family':30s} {'val':>7s} {'bench':>7s} {'ratio':>6s}")
for name, family, val_median, bench_median, ratio in rows:
    print(f"{name:44s} {family:30s} {val_median:7.1f} {bench_median:7.1f} {ratio:6.2f}")

print()
for label, matcher in (
    ("DenseAppearanceCalibrationModel (ray-appearance)", "DenseAppearanceCalibrationModel"),
    ("PhysicalRayCalibrationModel (ray-local/ray-affine)", "PhysicalRayCalibrationModel"),
):
    subset = [r for r in rows if r[1] == matcher]
    if not subset:
        print(f"{label}: no sessions")
        continue
    vals = [r[2] for r in subset]
    benches = [r[3] for r in subset]
    ratios = [r[4] for r in subset]
    print(
        f"{label}: n={len(subset)}  median val={np.median(vals):.1f}px  "
        f"median bench={np.median(benches):.1f}px  median ratio={np.median(ratios):.2f}x  "
        f"mean ratio={np.mean(ratios):.2f}x"
    )
