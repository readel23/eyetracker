"""What does the residual benchmark error look like as a field?

The last calibration report showed the *centre* region as the worst one
(66 px against 31 px at the edges), which is backwards from the usual
pattern and would point at something systematic rather than at noise. This
pools every recorded 25-point benchmark and reports median error by target
position, plus the mean signed error vector per position, so a coherent
offset field is distinguishable from scattered noise.

Also reports how far the head actually sits from the calibration pose
during a benchmark, which bounds how much of the residual the measured
head-pose leak can explain.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
HEAD_YAW = FEATURE_NAMES.index("head_yaw")
HEAD_PITCH = FEATURE_NAMES.index("head_pitch")
WIDTH, HEIGHT = 2560.0, 1440.0


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


cells = {}
radial = {"centre": [], "middle": [], "outer": []}
for path in sorted(BENCH.glob("benchmark-*.npz")):
    if path.name < "benchmark-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        meta = json.loads(str(a["metadata_json"]))
    points = meta.get("points") or []
    if not points:
        print(f"{path.name}: no per-point residuals")
        continue
    targets = np.asarray([point["target"] for point in points], np.float64)
    error = np.asarray([point["delta"] for point in points], np.float64)
    for target, delta in zip(targets, error, strict=True):
        column = int(np.clip(round(target[0] / WIDTH * 4), 0, 4))
        row = int(np.clip(round(target[1] / HEIGHT * 4), 0, 4))
        cells.setdefault((row, column), []).append(delta)
        distance = np.hypot(target[0] / WIDTH - 0.5, target[1] / HEIGHT - 0.5)
        band = "centre" if distance < 0.18 else "middle" if distance < 0.34 else "outer"
        radial[band].append(float(np.hypot(*delta)))

if cells:
    print("median error magnitude by target cell, px")
    for row in range(5):
        line = []
        for column in range(5):
            values = cells.get((row, column))
            line.append(
                f"{np.median([np.hypot(*d) for d in values]):6.0f}" if values else "     ."
            )
        print("  " + " ".join(line))
    print("\nmean signed error vector by target cell, px (dx/dy)")
    for row in range(5):
        line = []
        for column in range(5):
            values = cells.get((row, column))
            if not values:
                line.append("       .   ")
                continue
            mean = np.mean(np.asarray(values), axis=0)
            line.append(f"{mean[0]:+5.0f}/{mean[1]:+4.0f}")
        print("  " + " ".join(line))
    print("\nmedian error by radial band, px")
    for band, values in radial.items():
        if values:
            print(f"  {band:<8s}{np.median(values):6.0f}   n={len(values)}")

print("\nhead pose during a benchmark, relative to its own calibration")
benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        if "training_features" not in a.files:
            continue
        train = np.asarray(a["training_features"], np.float64)
    started = stamp(path.name, "calibration-")
    matches = [p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900]
    for match in matches:
        with np.load(match, allow_pickle=False) as a:
            if "features" not in a.files:
                continue
            features = np.asarray(a["features"], np.float64)
        offset_yaw = np.median(features[:, HEAD_YAW]) - np.median(train[:, HEAD_YAW])
        offset_pitch = np.median(features[:, HEAD_PITCH]) - np.median(train[:, HEAD_PITCH])
        spread_yaw = np.percentile(features[:, HEAD_YAW], 95) - np.percentile(
            features[:, HEAD_YAW], 5
        )
        spread_pitch = np.percentile(features[:, HEAD_PITCH], 95) - np.percentile(
            features[:, HEAD_PITCH], 5
        )
        print(
            f"  {match.name}  offset yaw {offset_yaw:+5.1f} pitch {offset_pitch:+5.1f} deg"
            f"   within-run spread yaw {spread_yaw:4.1f} pitch {spread_pitch:4.1f} deg"
        )
