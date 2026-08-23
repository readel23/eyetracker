"""Does the pose stage measure the response that ordinary use experiences?

Three explanations for the under-applied correction have now been refuted:
the deadzone (`check_pose_deadzone.py`), the fitting weights
(`check_pose_weighting.py`) and a saturating response
(`check_response_saturation.py` -- the response is linear or slightly
expansive, so the extremes the stage visits are not the problem).

That leaves the condition itself. The two captures differ in what the eye
is doing, not in how far the head turns:

  pose stage      gaze pinned to the centre target while the head turns, so
                  the eye counter-rotates and eye-in-head reaches -13 deg
  ordinary use    head and gaze turn toward the same target together, so
                  eye-in-head stays near zero

If the error is driven by where the eye sits in the head rather than by
where the head sits in space, a correction fitted on the first condition is
the wrong function for the second, at any angle.

Measures one slope per axis under each condition, from the same base model
and the same estimator, so the two are directly comparable. `stage` uses the
pose stage's own frames, `use` the head-following benchmark run. Agreement
means the stage generalizes and the shortfall lies elsewhere; disagreement
in a consistent direction means the capture protocol is measuring the wrong
thing.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def joint_slopes(states, residual):
    """px/deg for every axis at once, so correlated axes do not double-count."""
    design = np.column_stack([np.ones(len(states)), states])
    coefficients, *_ = np.linalg.lstsq(design, residual, rcond=None)
    return coefficients[1:]


def residual_against(model, features, targets):
    predictions = np.asarray([model.predict(f) for f in features], np.float64)
    finite = np.all(np.isfinite(predictions), axis=1)
    states = features[finite][:, INDICES]
    return states - np.median(states, axis=0), targets[finite] - predictions[finite]


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "pose_features" not in archive.files or len(archive["pose_features"]) == 0:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["training_features"], np.float64)
        targets = np.asarray(archive["training_targets"], np.float64)
        weights = np.asarray(archive["training_weights"], np.float64)
        pose_features = np.asarray(archive["pose_features"], np.float64)
        pose_steps = np.asarray(archive["pose_steps"])
        pose_targets = np.asarray(archive["pose_targets"], np.float64)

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

    keep = np.asarray([str(step) in POSE_DIRECTION_KEYS for step in pose_steps])
    stage_states, stage_residual = residual_against(base, pose_features[keep], pose_targets[keep])
    use_states, use_residual = residual_against(base, *following)

    stage_slopes = joint_slopes(stage_states, stage_residual)
    use_slopes = joint_slopes(use_states, use_residual)

    print(f"\n{path.name}   family {family}")
    print(
        f"  {'axis':<11s}{'stage range':>12s}{'use range':>11s}"
        f"{'stage dx/dy':>20s}{'use dx/dy':>19s}"
    )
    for index, name in enumerate(STATES):
        stage_span = float(
            np.percentile(stage_states[:, index], 95) - np.percentile(stage_states[:, index], 5)
        )
        use_span = float(
            np.percentile(use_states[:, index], 95) - np.percentile(use_states[:, index], 5)
        )
        print(
            f"  {name:<11s}{stage_span:12.1f}{use_span:11.1f}"
            f"{stage_slopes[index, 0]:10.2f}{stage_slopes[index, 1]:10.2f}"
            f"{use_slopes[index, 0]:10.2f}{use_slopes[index, 1]:9.2f}"
        )
print(
    "\nRanges are 5-95 percentile degrees. Both slope sets come from the same"
    "\nbase model's residual, so any difference is the condition, not the fit."
)
