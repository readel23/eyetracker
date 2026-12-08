"""Is the head-following error dynamic lag rather than a modelling failure?

Every attempt to model the head-motion error better has now failed on
held-out targets: target position, its products with pose, eye-in-head
(Finding 24), a correction fitted on the following condition itself
(`check_following_stage_fit.py`), a wider deadzone, and small-angle
weighting. Meanwhile Finding 25 showed the raw neural ray is flat across
eccentricity on still runs and degrades only on moving ones. Taken together
that points upstream of the screen-space correction.

The cheapest upstream mechanism is dynamic, not spatial. The benchmark waits
a fixed 0.90 s after each target appears and then collects for 0.90 s. On a
still run the head is already stationary, so the wait is ample. On a
following run the user swings the head toward the new target, and both the
head-pose estimate and the temporal gaze filter need time to catch up. If
the head is still travelling when collection opens, the error being reported
is settling lag -- which no correction fitted on head pose can remove,
because the pose itself is what is stale.

Three measurements per run, split by target:

  drift      how far head yaw travels *during* the collection window, as the
             span of the collected frames, against the same figure on the
             still run
  halves     error over the first half of each target's collected frames
             against the second half; a settling run improves across the
             window
  slope      correlation between a target's drift and its error, which says
             whether the targets that are still moving are the ones that
             miss

If the second half is markedly better than the first, the fix is capture
timing, and it is free.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
YAW = FEATURE_NAMES.index("head_yaw")
PITCH = FEATURE_NAMES.index("head_pitch")


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def grouped_by_target(features, targets, predictions):
    """Frames stay in capture order, which is what makes a halves split mean anything."""
    order = {}
    for index, target in enumerate(targets):
        key = (round(target[0], 1), round(target[1], 1))
        order.setdefault(key, []).append(index)
    return {
        key: (features[indices], predictions[indices], np.asarray(key, dtype=np.float64))
        for key, indices in order.items()
        if len(indices) >= 8
    }


def error_of(points, key):
    return float(np.hypot(*(np.median(points, axis=0) - key)))


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "training_features" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["training_features"], np.float64)
        targets = np.asarray(archive["training_targets"], np.float64)
        weights = np.asarray(archive["training_weights"], np.float64)

    started = stamp(path.name, "calibration-")
    runs = {}
    for match in sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            variant = json.loads(str(archive["metadata_json"])).get("target_variant", "?")
            runs[variant] = (
                np.asarray(archive["features"], np.float64),
                np.asarray(archive["targets"], np.float64),
            )
    if "confirmation" not in runs or "standard" not in runs:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(features, targets, weights)

    print(f"\n{path.name}   family {family}")
    print(
        f"  {'run':<14s}{'yaw drift':>11s}{'pitch drift':>13s}"
        f"{'first half':>12s}{'second half':>13s}{'drift-error r':>15s}"
    )
    for variant in ("standard", "confirmation"):
        run_features, run_targets = runs[variant]
        predictions = np.asarray([base.predict(f) for f in run_features], np.float64)
        finite = np.all(np.isfinite(predictions), axis=1)
        groups = grouped_by_target(run_features[finite], run_targets[finite], predictions[finite])
        if not groups:
            continue
        drifts, firsts, seconds, errors = [], [], [], []
        for group_features, points, key in groups.values():
            middle = len(points) // 2
            drifts.append(
                (
                    float(np.ptp(group_features[:, YAW])),
                    float(np.ptp(group_features[:, PITCH])),
                )
            )
            firsts.append(error_of(points[:middle], key))
            seconds.append(error_of(points[middle:], key))
            errors.append(error_of(points, key))
        drift_array = np.asarray(drifts)
        correlation = float(np.corrcoef(drift_array[:, 0], errors)[0, 1])
        print(
            f"  {variant:<14s}{np.median(drift_array[:, 0]):11.2f}"
            f"{np.median(drift_array[:, 1]):13.2f}"
            f"{np.median(firsts):12.1f}{np.median(seconds):13.1f}{correlation:15.2f}"
        )
print(
    "\nDrifts are degrees of head travel within one target's collection window."
    "\nHalves are per-target median error over the first and second half of that"
    "\nwindow. A large second-half improvement on the following run means the"
    "\nbenchmark is measuring settling lag, not gaze error."
)
