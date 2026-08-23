"""Does the main calibration's own head drift carry the small-angle slopes?

The weighting sweep (`check_pose_weighting.py`) failed for a reason worth
stating: it could not create data that is not there. The pose stage accepts a
frame only once the head has passed that leg's deadband, so every stored leg
frame sits at 13-15 degrees and the only sample near neutral is the centre
leg at exactly zero. Re-weighting toward small angles therefore just
upweights the centre point, which carries no slope information at all.

Meanwhile Finding 24 showed a pose-only fit on the head-following run's own
frames -- angles of 4-9 degrees, i.e. the range ordinary use covers --
generalizes to targets it never saw and beats the shipped correction by
10-33%. So slopes fitted in the used range are the better slopes; the
project simply has no capture that measures them.

Except it might. The main 25-point calibration runs for a minute across
every screen position, and the head is never perfectly still. That drift is
small-angle head-pose data with known ground truth, already recorded, free.

This asks two things of it:

  1. how much head-pose range the calibration frames actually span, and
  2. whether a pose fit on their residual -- cross-validated by target, so
     the answer is never scored on a frame it was fitted on -- recovers
     slopes resembling what the benchmark says it wants.

The cross-validation matters more than usual here: the base model is fitted
on these very frames, so its in-sample residual is already minimized and a
naive fit would read approximately zero.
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
FOLDS = 4


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def slopes(states, values):
    design = np.column_stack([np.ones(len(states)), states])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coefficients[1:]


def spread(values):
    return float(np.percentile(values, 95) - np.percentile(values, 5))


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

    # Group calibration frames by target so a fold holds out whole targets;
    # frames of one target are far too correlated to split across folds.
    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in targets})
    assignment = {key: index % FOLDS for index, key in enumerate(keys)}
    fold_of = np.asarray([assignment[(round(t[0], 1), round(t[1], 1))] for t in targets], dtype=int)

    held_states, held_residuals = [], []
    for fold in range(FOLDS):
        train = fold_of != fold
        test = ~train
        if not np.any(test) or np.sum(train) < 50:
            continue
        model = stabilized_screen_factories()[family]()
        model.fit(features[train], targets[train], weights[train])
        predictions = np.asarray([model.predict(f) for f in features[test]], np.float64)
        finite = np.all(np.isfinite(predictions), axis=1)
        held_states.append(features[test][finite][:, INDICES])
        held_residuals.append(targets[test][finite] - predictions[finite])
    if not held_states:
        continue
    calib_states = np.vstack(held_states)
    calib_residuals = np.vstack(held_residuals)
    calib_states = calib_states - np.median(calib_states, axis=0)

    follow_features, follow_targets = following
    base = stabilized_screen_factories()[family]()
    base.fit(features, targets, weights)
    follow_predictions = np.asarray([base.predict(f) for f in follow_features], np.float64)
    finite = np.all(np.isfinite(follow_predictions), axis=1)
    follow_states = follow_features[finite][:, INDICES]
    follow_states = follow_states - np.median(follow_states, axis=0)
    follow_residuals = follow_targets[finite] - follow_predictions[finite]

    calib_slopes = slopes(calib_states, calib_residuals)
    follow_slopes = slopes(follow_states, follow_residuals)

    print(f"\n{path.name}   family {family}   {len(calib_states)} held-out calibration frames")
    print(
        f"  {'state':<11s}{'calib range':>12s}{'follow range':>13s}{'calib dx/dy':>20s}{'follow dx/dy':>22s}"
    )
    for index, name in enumerate(STATES):
        print(
            f"  {name:<11s}{spread(calib_states[:, index]):12.1f}"
            f"{spread(follow_states[:, index]):13.1f}"
            f"{calib_slopes[index, 0]:10.2f}{calib_slopes[index, 1]:10.2f}"
            f"{follow_slopes[index, 0]:11.2f}{follow_slopes[index, 1]:11.2f}"
        )
print(
    "\nRanges are 5-95 percentile degrees. 'calib' slopes come from held-out"
    "\ncalibration folds, 'follow' from the head-following benchmark residual."
)
