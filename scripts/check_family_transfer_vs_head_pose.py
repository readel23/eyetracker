"""Does head-pose leakage explain the session-transfer gap?

`check_family_head_motion_leak.py` shows the appearance mapper families
carry ~2.6x more head-pose leakage than the geometric ones while scoring
the same on the static holdout. If that leakage is real, it should also
show up where the recorded data can see off-centre gaze: the separate
25-point benchmark, captured in its own sitting at whatever head pose the
user happened to adopt. A family that leaks head pose should transfer
worse, and worse still the further that sitting's head pose sits from the
calibration's.

Reports, per family: in-session holdout error, benchmark error, their
ratio, and the head-pose shift between the two sittings.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
HEAD_YAW = FEATURE_NAMES.index("head_yaw")
HEAD_PITCH = FEATURE_NAMES.index("head_pitch")


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def median_error(model, features, targets):
    errors = []
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            errors.append(float(np.hypot(*(prediction - target))))
    return float(np.median(errors)) if errors else float("nan")


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
families = list(stabilized_screen_factories())
ratios = {name: [] for name in families}
benchmark_errors = {name: [] for name in families}
shifts = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = ("training_features", "validation_features")
        if any(key not in a.files for key in needed):
            continue
        train_features = np.asarray(a["training_features"], np.float64)
        train_targets = np.asarray(a["training_targets"], np.float64)
        train_weights = np.asarray(a["training_weights"], np.float64)
        holdout_features = np.asarray(a["validation_features"], np.float64)
        holdout_targets = np.asarray(a["validation_targets"], np.float64)

    started = stamp(path.name, "calibration-")
    matches = [p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900]
    bench_features, bench_targets = [], []
    for match in matches:
        with np.load(match, allow_pickle=False) as a:
            if "features" not in a.files:
                continue
            bench_features.append(np.asarray(a["features"], np.float64))
            bench_targets.append(np.asarray(a["targets"], np.float64))
    if not bench_features:
        continue
    bench_features = np.concatenate(bench_features)
    bench_targets = np.concatenate(bench_targets)

    shift = np.hypot(
        np.median(bench_features[:, HEAD_YAW]) - np.median(train_features[:, HEAD_YAW]),
        np.median(bench_features[:, HEAD_PITCH]) - np.median(train_features[:, HEAD_PITCH]),
    )
    shifts.append(shift)
    print(f"\n{path.name}   head-pose shift to benchmark sitting {shift:4.1f} deg")
    for name, factory in stabilized_screen_factories().items():
        model = factory()
        try:
            model.fit(train_features, train_targets, train_weights)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        holdout = median_error(model, holdout_features, holdout_targets)
        benchmark = median_error(model, bench_features, bench_targets)
        ratios[name].append(benchmark / holdout if holdout > 0 else np.nan)
        benchmark_errors[name].append(benchmark)
        print(
            f"  {name:<22s} holdout {holdout:5.1f} px"
            f"   benchmark {benchmark:6.1f} px   ratio {benchmark / holdout:4.2f}"
        )

print(f"\nmedians over {len(shifts)} sessions with a same-sitting benchmark")
print(f"  {'family':<22s}{'benchmark px':>14s}{'transfer ratio':>16s}")
for name in families:
    if not ratios[name]:
        continue
    print(f"  {name:<22s}{np.median(benchmark_errors[name]):14.1f}{np.median(ratios[name]):16.2f}")
print(f"  median head-pose shift between sittings: {np.median(shifts):.1f} deg")
