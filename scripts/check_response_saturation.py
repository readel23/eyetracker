"""Is the head-pose error response linear, or does it flatten at big angles?

This decides whether a capture change is worth the user's time.

The pose stage measures each axis only at its extreme -- the legs are
accepted at 13-15 degrees -- and fits one slope through that and the centre.
Ordinary use lives at 4-9 degrees. If the true response is linear the two
agree and there is nothing to fix. If it saturates, a slope drawn from the
extreme under-predicts the near-neutral region, which is exactly the
under-application seen in `check_correction_slopes.py`: pitch into
horizontal error wanted at -13.4/-13.8/-8.9 px/deg while the shipped
correction supplies -1.0/-3.0/+0.2.

The head-following benchmark spans a continuum -- 16-24 degrees of yaw, 10-16
of roll, 4-9 of pitch -- so it can answer this directly. For each axis, fit
the raw model's residual against that axis separately over the frames whose
excursion is below the median and above it, and compare the two slopes. A
saturating response gives a steeper inner slope than outer.

`raw` uses the base screen model with no pose correction applied, so what is
measured is the underlying response rather than whatever the correction has
already removed.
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
STATES = ("head_yaw", "head_pitch", "head_roll")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def axis_slope(values, residual):
    """Least-squares px/deg of `residual` against a single centred axis."""
    design = np.column_stack([np.ones(len(values)), values])
    coefficients, *_ = np.linalg.lstsq(design, residual, rcond=None)
    return coefficients[1]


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
    following = None
    for match in sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)[:2]:
        with np.load(match, allow_pickle=True) as archive:
            if "features" not in archive.files:
                continue
            if json.loads(str(archive["metadata_json"])).get("target_variant") != "confirmation":
                continue
            following = (
                np.asarray(archive["features"], np.float64),
                np.asarray(archive["targets"], np.float64),
            )
    if following is None:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(features, targets, weights)

    follow_features, follow_targets = following
    predictions = np.asarray([base.predict(f) for f in follow_features], np.float64)
    finite = np.all(np.isfinite(predictions), axis=1)
    states = follow_features[finite][:, INDICES]
    states = states - np.median(states, axis=0)
    residual = follow_targets[finite] - predictions[finite]

    print(f"\n{path.name}   family {family}   {len(states)} frames")
    print(f"  {'axis':<11s}{'band':>16s}{'n':>6s}{'dx/deg':>9s}{'dy/deg':>9s}")
    for index, name in enumerate(STATES):
        excursion = np.abs(states[:, index])
        split = float(np.median(excursion))
        for label, mask in (
            (f"inner <{split:4.1f} deg", excursion <= split),
            (f"outer >{split:4.1f} deg", excursion > split),
        ):
            if np.sum(mask) < 30:
                continue
            values = states[mask][:, index]
            print(
                f"  {name:<11s}{label:>16s}{int(np.sum(mask)):6d}"
                f"{axis_slope(values, residual[mask][:, 0]):9.2f}"
                f"{axis_slope(values, residual[mask][:, 1]):9.2f}"
            )
print(
    "\nA steeper inner than outer slope means the response saturates, and a"
    "\nslope measured only at the pose stage's extremes under-reads the range"
    "\nordinary use covers."
)
