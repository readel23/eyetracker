"""The second benchmark run of every pair is a head-motion test in disguise.

Measured across the recorded pairs: during the first (standard-grid) run
the head barely moves -- 5-95 percentile yaw spread under 1 deg -- while
during the second (shifted confirmation) run the user turns their head to
follow the targets, with a yaw spread of 12-27 deg and a correlation
between head yaw and target x of up to -0.98. That is ordinary human
eye-head coordination: a 27-inch display at 700 mm spans +-23 deg, well
past where people start moving their head instead of only their eyes.

So the pair is not "same conditions, second opinion". The first run
measures a still head at the calibration pose; the second measures gaze
with natural head motion at off-centre targets -- which is what ordinary
use looks like, and the only recorded data that exercises head motion
anywhere other than screen centre.

That makes it the missing test for where the head-pose correction belongs:
the screen-space one is fitted at screen centre and has to extrapolate,
while the ray-space one is a gaze-angle correction that should not care
where on the screen the user is looking. Both are evaluated here, on both
run types, against models fitted only from the calibration session.
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.pose_benchmark import (
    pose_metrics_for_model,
    should_accept_pose_refinement,
)
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.calibration.validation import (
    GeometryValidationSample,
    calculate_validation_metrics,
    observations_for_model,
)
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.gaze.models import GazeRay
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
FAMILY = sys.argv[1] if len(sys.argv) > 1 else "ray-appearance-20"
HEAD_YAW = FEATURE_NAMES.index("head_yaw")
RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
GAZE_FIELDS = ("gaze_vector_x", "gaze_vector_y", "gaze_vector_z")
STAGES = ("none", "live", "ray")
POSE_GAINS = (1.0, 0.75, 0.50, 0.375, 0.25, 0.125)
MIN_LEAK_MM = 35.0


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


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


def corrected_features(features, origins, directions, corrector, monitor):
    """Mirror `_correct_sample_features` over a whole recorded array."""
    out = np.asarray(features, dtype=np.float64).copy()
    for index in range(len(out)):
        direction = corrector.correct_feature_direction(out[index], directions[index])
        pitch, yaw = gaze_vector_to_angles(direction)
        out[index, FEATURE_NAMES.index("gaze_yaw")] = math.degrees(yaw)
        out[index, FEATURE_NAMES.index("gaze_pitch")] = math.degrees(pitch)
        for name, value in zip(GAZE_FIELDS, direction, strict=True):
            out[index, FEATURE_NAMES.index(name)] = float(value)
        hit = intersect_gaze_ray_with_monitor(GazeRay(origins[index], direction), monitor)
        out[index, RAW_X] = hit.raw_x / monitor.pixel_width
        out[index, RAW_Y] = hit.raw_y / monitor.pixel_height
    return out


def per_target_errors(model, features, targets):
    grouped = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.percentile(errors, 95.0))


def gated_pose_model(base, train_frames, hold_frames, target, holdout, monitor):
    """Reproduce `_decide_pose_refinement`'s accept/shrink decision."""

    def spatial(model):
        observations = observations_for_model(holdout, model)
        return (
            calculate_validation_metrics(observations, monitor) if len(observations) >= 5 else None
        )

    base_metrics = spatial(base)
    if base_metrics is None:
        return base, 0.0
    train_error, train_drift = pose_metrics_for_model(train_frames, base, target)
    hold_error, hold_drift = pose_metrics_for_model(hold_frames, base, target)
    millimetres_per_pixel = (monitor.mm_per_pixel_x + monitor.mm_per_pixel_y) / 2.0
    leak = max([*train_error.values(), *hold_error.values()]) * millimetres_per_pixel
    if leak < MIN_LEAK_MM:
        return base, 0.0
    tgt = np.asarray([target.x, target.y], np.float64)
    try:
        forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, train_frames, tgt, basis_order=1
        )
        reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, hold_frames, tgt, basis_order=1
        )
    except (ValueError, np.linalg.LinAlgError):
        return base, 0.0, base
    accepted = []
    for gain in POSE_GAINS:
        candidate_forward, candidate_reverse = forward.scaled(gain), reverse.scaled(gain)
        forward_error, forward_drift = pose_metrics_for_model(
            hold_frames, candidate_forward, target
        )
        reverse_error, reverse_drift = pose_metrics_for_model(
            train_frames, candidate_reverse, target
        )
        forward_spatial, reverse_spatial = spatial(candidate_forward), spatial(candidate_reverse)
        if forward_spatial is None or reverse_spatial is None:
            continue
        if should_accept_pose_refinement(
            base_metrics, forward_spatial, hold_error, hold_drift, forward_error, forward_drift
        ) and should_accept_pose_refinement(
            base_metrics, reverse_spatial, train_error, train_drift, reverse_error, reverse_drift
        ):
            cross_error = max(max(forward_error.values()), max(reverse_error.values()))
            cross_drift = max(max(forward_drift.values()), max(reverse_drift.values()))
            score = cross_error + cross_drift
            accepted.append((score, -gain, candidate_reverse, cross_error, cross_drift))
    if not accepted:
        return base, 0.0
    _, negative_gain, candidate, cross_error, cross_drift = min(
        accepted, key=lambda item: (item[0], item[1])
    )
    gain = -negative_gain
    every = [*train_frames, *hold_frames]
    combined = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, every, tgt, basis_order=1
    ).scaled(gain)
    refit_error, refit_drift = pose_metrics_for_model(every, combined, target)
    if (
        max(refit_error.values()) > cross_error * 1.05
        or max(refit_drift.values()) > cross_drift * 1.05
    ):
        return candidate, gain
    return combined, gain


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
rows = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            continue
        meta = json.loads(str(a["metadata_json"]))
        data = {
            key: np.asarray(a[key])
            for key in (
                "training_features",
                "training_targets",
                "training_weights",
                "training_gaze_origins",
                "training_gaze_directions",
                "pose_features",
                "pose_steps",
                "pose_passes",
                "pose_targets",
                "pose_gaze_origins",
                "pose_gaze_directions",
                "validation_features",
                "validation_targets",
                "validation_regions",
                "validation_confidence",
                "validation_distance_mm",
                "validation_gaze_origins",
                "validation_gaze_directions",
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    if len(matches) < 2:
        continue

    monitor = monitor_from(meta)
    steps, passes = data["pose_steps"], data["pose_passes"]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    pose_order = [i for i in range(len(steps)) if passes[i] in ("training", "selection")]
    if len(pose_order) < 50:
        continue

    def pose_frames(features, pose_order=pose_order, steps=steps, data=data):
        return [
            SimpleNamespace(
                step_key=str(steps[i]),
                sample=SimpleNamespace(
                    features=features[position],
                    gaze_origin=data["pose_gaze_origins"][i],
                    gaze_direction=data["pose_gaze_directions"][i],
                ),
            )
            for position, i in enumerate(pose_order)
        ]

    runs = []
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as a:
            if "features" not in a.files:
                continue
            run_meta = json.loads(str(a["metadata_json"]))
            runs.append(
                (
                    run_meta.get("target_variant", "?"),
                    np.asarray(a["features"], np.float64),
                    np.asarray(a["targets"], np.float64),
                    np.asarray(a["gaze_origins"], np.float64),
                    np.asarray(a["gaze_directions"], np.float64),
                )
            )
    if len(runs) < 2:
        continue

    holdout = [
        GeometryValidationSample(
            CalibrationTarget(float(t[0]), float(t[1]), str(r)), f, o, d, float(c), float(dm)
        )
        for f, t, r, c, dm, o, d in zip(
            data["validation_features"],
            data["validation_targets"],
            data["validation_regions"],
            data["validation_confidence"],
            data["validation_distance_mm"],
            data["validation_gaze_origins"],
            data["validation_gaze_directions"],
            strict=True,
        )
    ]
    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    frames = pose_frames(data["pose_features"][pose_order])
    training_pass = [
        frame for frame, i in zip(frames, pose_order, strict=True) if passes[i] == "training"
    ]
    selection_pass = [
        frame for frame, i in zip(frames, pose_order, strict=True) if passes[i] == "selection"
    ]
    live_model, gated_gain = gated_pose_model(
        base, training_pass, selection_pass, target, holdout, monitor
    )
    ray = PoseConsistentRayCorrector.fit_from_frames(
        frames, monitor, gain=1.0, use_preserved_raw=False
    )
    ray_training = corrected_features(
        data["training_features"],
        data["training_gaze_origins"],
        data["training_gaze_directions"],
        ray,
        monitor,
    )
    ray_base = stabilized_screen_factories()[FAMILY]()
    ray_base.fit(ray_training, data["training_targets"], data["training_weights"])
    ray_frames = pose_frames(
        corrected_features(
            data["pose_features"][pose_order],
            data["pose_gaze_origins"][pose_order],
            data["pose_gaze_directions"][pose_order],
            ray,
            monitor,
        )
    )
    both_model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        ray_base, ray_frames, np.asarray([target.x, target.y], np.float64), basis_order=1
    )

    print(f"\n{path.name}")
    for variant, features, targets, origins, directions in runs:
        spread = float(
            np.percentile(features[:, HEAD_YAW], 95) - np.percentile(features[:, HEAD_YAW], 5)
        )
        correlation = float(np.corrcoef(features[:, HEAD_YAW], targets[:, 0])[0, 1])
        ray_features = corrected_features(features, origins, directions, ray, monitor)
        scores = {
            "none": per_target_errors(base, features, targets),
            "live": per_target_errors(live_model, features, targets),
            "ray": per_target_errors(ray_base, ray_features, targets),
        }
        rows.append((variant, spread, scores))
        print(
            f"  {variant:<13s} yaw spread {spread:5.1f} deg  corr {correlation:+5.2f}   "
            + "   ".join(f"{name} {scores[name][0]:5.0f}/{scores[name][1]:5.0f}" for name in STAGES)
        )

print(f"\nfamily {FAMILY}; median px / P95 px, medians over sessions")
print("  variant        yaw spread" + "".join(f"{name:>14s}" for name in STAGES))
for variant in sorted({row[0] for row in rows}):
    selected = [row for row in rows if row[0] == variant]
    cells = "".join(
        f"{np.median([r[2][name][0] for r in selected]):7.0f}/"
        f"{np.median([r[2][name][1] for r in selected]):-6.0f}"
        for name in STAGES
    )
    print(f"  {variant:<14s}{np.median([r[1] for r in selected]):6.1f} deg{cells}")
