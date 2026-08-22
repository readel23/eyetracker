"""End-to-end replay of both re-enabled head-motion stages.

Two independent defects kept the head-motion machinery switched off:
absolute ceilings refusing `PoseConsistentRayCorrector` (ray level), and a
false motion-direction conflict refusing `HeadPoseCompensatedCalibration
Model` (screen level). This replays each session through the live decision
sequence -- ray stabilization first (motion gate, then the spatial-holdout
guard), then the screen-level head-pose refinement with its own
bidirectional gate -- and reports static holdout accuracy alongside the
head-motion metrics, so a robustness gain paid for in static accuracy
cannot hide.

Pass --no-spatial-guard to see what the ray stage would do without the
holdout check, which is what motivated adding it.
"""

import json
import math
import sys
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
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector, stabilization_is_safe
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = "ray-appearance-20"
RAY_GAINS = (1.0, 0.75, 0.50, 0.25)
POSE_GAINS = (1.0, 0.75, 0.50, 0.375, 0.25, 0.125)
RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
GAZE_FIELDS = ("gaze_vector_x", "gaze_vector_y", "gaze_vector_z")
SPATIAL_GUARD = "--no-spatial-guard" not in sys.argv
RAY_STAGE = "--no-ray" not in sys.argv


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


def head_motion(model, train_frames, hold_frames, target):
    train_error, train_drift = pose_metrics_for_model(train_frames, model, target)
    hold_error, hold_drift = pose_metrics_for_model(hold_frames, model, target)
    drifts = [*train_drift.values(), *hold_drift.values()]
    return (
        max([*train_error.values(), *hold_error.values()]),
        max(drifts) if drifts else float("nan"),
    )


def choose_ray_corrector(train, hold, monitor):
    baseline_train = PoseConsistentRayCorrector.center_error_metrics(
        train, monitor, use_preserved_raw=False
    )
    baseline_hold = PoseConsistentRayCorrector.center_error_metrics(
        hold, monitor, use_preserved_raw=False
    )
    accepted = []
    for gain in RAY_GAINS:
        forward = PoseConsistentRayCorrector.fit_from_frames(
            train, monitor, gain=gain, use_preserved_raw=False
        )
        reverse = PoseConsistentRayCorrector.fit_from_frames(
            hold, monitor, gain=gain, use_preserved_raw=False
        )
        forward_metrics = PoseConsistentRayCorrector.center_error_metrics(
            hold, monitor, forward, use_preserved_raw=False
        )
        reverse_metrics = PoseConsistentRayCorrector.center_error_metrics(
            train, monitor, reverse, use_preserved_raw=False
        )
        if all(
            stabilization_is_safe(
                baseline[:3],
                candidate[:3],
                required_gain=0.10,
                regression_tolerance=0.05,
                p95_limit_px=180.0,
                stage_limit_px=140.0,
            )
            for baseline, candidate in (
                (baseline_hold, forward_metrics),
                (baseline_train, reverse_metrics),
            )
        ):
            score = max(forward_metrics[2], reverse_metrics[2]) + 0.35 * max(
                forward_metrics[1], reverse_metrics[1]
            )
            accepted.append((score, gain))
    if not accepted:
        return None, 0.0
    best = min(item[0] for item in accepted)
    _, gain = min((item for item in accepted if item[0] <= best * 1.03 + 1.0), key=lambda i: i[1])
    return (
        PoseConsistentRayCorrector.fit_from_frames(
            [*train, *hold], monitor, gain=gain, use_preserved_raw=False
        ),
        gain,
    )


def spatial_metrics(model, holdout, monitor):
    observations = observations_for_model(holdout, model)
    if len(observations) < 5:
        return None
    return calculate_validation_metrics(observations, monitor)


def spatial_guard_passes(baseline, candidate):
    if candidate is None or baseline is None:
        return True
    baseline_score = baseline.median_error_px + 0.25 * baseline.p95_error_px
    candidate_score = candidate.median_error_px + 0.25 * candidate.p95_error_px
    return (
        math.isfinite(candidate_score)
        and candidate_score <= max(baseline_score * 1.07, baseline_score + 8.0)
        and candidate.p95_error_px <= baseline.p95_error_px * 1.05
    )


def choose_pose_model(base, base_metrics, train_frames, hold_frames, target, holdout, monitor):
    tgt = np.asarray([target.x, target.y], np.float64)
    train_error, train_drift = pose_metrics_for_model(train_frames, base, target)
    hold_error, hold_drift = pose_metrics_for_model(hold_frames, base, target)
    try:
        forward = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, train_frames, tgt, basis_order=1
        )
        reverse = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, hold_frames, tgt, basis_order=1
        )
    except (ValueError, np.linalg.LinAlgError):
        return base, 0.0
    accepted = []
    for gain in POSE_GAINS:
        candidate_forward = forward.scaled(gain)
        candidate_reverse = reverse.scaled(gain)
        forward_error, forward_drift = pose_metrics_for_model(
            hold_frames, candidate_forward, target
        )
        reverse_error, reverse_drift = pose_metrics_for_model(
            train_frames, candidate_reverse, target
        )
        forward_spatial = spatial_metrics(candidate_forward, holdout, monitor)
        reverse_spatial = spatial_metrics(candidate_reverse, holdout, monitor)
        if forward_spatial is None or reverse_spatial is None:
            continue
        if should_accept_pose_refinement(
            base_metrics, forward_spatial, hold_error, hold_drift, forward_error, forward_drift
        ) and should_accept_pose_refinement(
            base_metrics, reverse_spatial, train_error, train_drift, reverse_error, reverse_drift
        ):
            cross_error = max(max(forward_error.values()), max(reverse_error.values()))
            cross_drift = max(max(forward_drift.values()), max(reverse_drift.values()))
            accepted.append((cross_error + cross_drift, -gain, candidate_reverse))
    if not accepted:
        return base, 0.0
    _, negative_gain, candidate = min(accepted, key=lambda item: (item[0], item[1]))
    return candidate, -negative_gain


rows = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_raw_gaze_directions" not in a.files or len(a["pose_features"]) == 0:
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
                "validation_features",
                "validation_targets",
                "validation_regions",
                "validation_confidence",
                "validation_distance_mm",
                "validation_gaze_origins",
                "validation_gaze_directions",
                "pose_features",
                "pose_steps",
                "pose_passes",
                "pose_targets",
                "pose_gaze_origins",
                "pose_gaze_directions",
            )
        }

    monitor = monitor_from(meta)
    steps, passes = data["pose_steps"], data["pose_passes"]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )

    def make_frames(features, want, steps=steps, passes=passes, data=data):
        return [
            SimpleNamespace(
                step_key=str(steps[i]),
                sample=SimpleNamespace(
                    features=features[i],
                    gaze_origin=data["pose_gaze_origins"][i],
                    gaze_direction=data["pose_gaze_directions"][i],
                ),
            )
            for i in range(len(steps))
            if passes[i] == want
        ]

    def make_holdout(features, data=data):
        return [
            GeometryValidationSample(
                CalibrationTarget(float(t[0]), float(t[1]), str(r)), f, o, d, float(c), float(dm)
            )
            for f, t, r, c, dm, o, d in zip(
                features,
                data["validation_targets"],
                data["validation_regions"],
                data["validation_confidence"],
                data["validation_distance_mm"],
                data["validation_gaze_origins"],
                data["validation_gaze_directions"],
                strict=True,
            )
        ]

    train_frames = make_frames(data["pose_features"], "training")
    hold_frames = make_frames(data["pose_features"], "selection")
    if len(train_frames) < 25 or len(hold_frames) < 25:
        continue

    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    holdout = make_holdout(data["validation_features"])
    base_metrics = spatial_metrics(base, holdout, monitor)
    before_error, _ = head_motion(base, train_frames, hold_frames, target)

    corrector, ray_gain = (
        choose_ray_corrector(train_frames, hold_frames, monitor) if RAY_STAGE else (None, 0.0)
    )
    ray_note = "-"
    model, metrics, frames_pair = base, base_metrics, (train_frames, hold_frames)
    active_holdout = holdout
    if corrector is not None:
        stabilized = {
            name: corrected_features(
                data[f"{name}_features"],
                data[f"{name}_gaze_origins"],
                data[f"{name}_gaze_directions"],
                corrector,
                monitor,
            )
            for name in ("training", "validation", "pose")
        }
        candidate = stabilized_screen_factories()[FAMILY]()
        candidate.fit(
            stabilized["training"], data["training_targets"], data["training_weights"]
        )
        candidate_holdout = make_holdout(stabilized["validation"])
        candidate_metrics = spatial_metrics(candidate, candidate_holdout, monitor)
        if not SPATIAL_GUARD or spatial_guard_passes(base_metrics, candidate_metrics):
            model, metrics, active_holdout = candidate, candidate_metrics, candidate_holdout
            frames_pair = (
                make_frames(stabilized["pose"], "training"),
                make_frames(stabilized["pose"], "selection"),
            )
            ray_note = f"{ray_gain:.0%}"
        else:
            ray_note = f"{ray_gain:.0%} refused by spatial guard"

    final, pose_gain = choose_pose_model(
        model, metrics, frames_pair[0], frames_pair[1], target, active_holdout, monitor
    )
    after_error, after_drift = head_motion(final, frames_pair[0], frames_pair[1], target)
    final_metrics = spatial_metrics(final, active_holdout, monitor)
    rows.append(
        (
            path.name,
            base_metrics.median_error_px,
            before_error,
            final_metrics.median_error_px,
            after_error,
            ray_note,
            pose_gain,
        )
    )
    print(
        f"{path.name}  static {base_metrics.median_error_px:5.1f} -> {final_metrics.median_error_px:5.1f} px"
        f"   head-motion {before_error:5.0f} -> {after_error:5.0f} px"
        f"   ray {ray_note}, pose {pose_gain:.0%}"
    )

print(f"\nspatial guard on ray stage: {'enabled' if SPATIAL_GUARD else 'DISABLED'}")
static_before = np.asarray([r[1] for r in rows])
motion_before = np.asarray([r[2] for r in rows])
static_after = np.asarray([r[3] for r in rows])
motion_after = np.asarray([r[4] for r in rows])
print(f"  median static      {np.median(static_before):6.1f} -> {np.median(static_after):6.1f} px")
print(f"  median head-motion {np.median(motion_before):6.0f} -> {np.median(motion_after):6.0f} px")
print(f"  worst  head-motion {np.max(motion_before):6.0f} -> {np.max(motion_after):6.0f} px")
print(f"  sessions where static regressed: {(static_after > static_before + 2.0).sum()}/{len(rows)}")
