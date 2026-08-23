"""What is left in the head-following gap once the live pipeline has run?

The latest session lands at 44 px with a still head and 54 px while the
head follows the targets -- a 1.22x ratio, down from 4.2x three days ago.
Closing the rest needs to know what the remaining 10 px is made of, and
that has to be measured against the pipeline the session actually shipped:
the accepted ray stabilization, the family the session selected after it,
and the head-pose correction on top. Reconstructing with the wrong base
family and no ray stage puts the same run at 56/93 px instead of 44/54, so
any conclusion drawn from that would be about a model nobody runs.

Regresses the shipped model's per-frame residual on the head state during
each benchmark run, target position held, so a leftover pose slope (more
correction would help) is separated from a flat offset and from noise (it
would not). The "worth" column is that slope times the head range the run
actually covered -- how many pixels the axis is still moving the point.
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
from eyetracker.calibration.pose_benchmark import POSE_DIRECTION_KEYS
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.gaze.models import GazeRay
from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector, stabilization_is_safe
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll", "head_z")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]
RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
GAZE_FIELDS = ("gaze_vector_x", "gaze_vector_y", "gaze_vector_z")
RAY_GAINS = (1.0, 0.75, 0.50, 0.25)


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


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


def gated_ray_corrector(train, hold, monitor):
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
            accepted.append(
                (
                    max(forward_metrics[2], reverse_metrics[2])
                    + 0.35 * max(forward_metrics[1], reverse_metrics[1]),
                    gain,
                )
            )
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


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if len(sys.argv) > 1 and sys.argv[1] not in path.name:
        continue
    if len(sys.argv) == 1 and path.name < "calibration-20260823-08":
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
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    if not matches:
        continue

    monitor = monitor_from(meta)
    family = meta.get("selected_model_name") or "ray-appearance-20"
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    # When the session accepted ray stabilization, every stored feature and
    # direction was already re-expressed through it, so refitting the stage
    # here would apply it twice.
    corrector = meta.get("ray_corrector") or {}
    stages = (
        [stage.get("type") for stage in corrector.get("stages", [])]
        if corrector.get("type") == "ray-correction-chain"
        else [corrector.get("type")]
    )
    already_stabilized = "pose-consistent-ray" in stages
    steps, passes = data["pose_steps"], data["pose_passes"]
    order = [i for i in range(len(steps)) if str(steps[i]) in POSE_DIRECTION_KEYS]

    def pose_frames(features, order=order, steps=steps, data=data):
        return [
            SimpleNamespace(
                step_key=str(steps[i]),
                sample=SimpleNamespace(
                    features=features[position],
                    gaze_origin=data["pose_gaze_origins"][i],
                    gaze_direction=data["pose_gaze_directions"][i],
                ),
            )
            for position, i in enumerate(order)
        ]

    frames = pose_frames(data["pose_features"][order])
    train = [f for f, i in zip(frames, order, strict=True) if passes[i] == "training"]
    hold = [f for f, i in zip(frames, order, strict=True) if passes[i] == "selection"]
    ray, ray_gain = (None, 0.0) if already_stabilized else gated_ray_corrector(train, hold, monitor)

    if ray is None:
        training_features = data["training_features"]
        fitted_frames = frames
    else:
        training_features = corrected_features(
            data["training_features"],
            data["training_gaze_origins"],
            data["training_gaze_directions"],
            ray,
            monitor,
        )
        fitted_frames = pose_frames(
            corrected_features(
                data["pose_features"][order],
                data["pose_gaze_origins"][order],
                data["pose_gaze_directions"][order],
                ray,
                monitor,
            )
        )
    base = stabilized_screen_factories()[family]()
    base.fit(training_features, data["training_targets"], data["training_weights"])
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
        base, fitted_frames, np.asarray([target.x, target.y], np.float64), basis_order=1
    )

    print(f"\n{path.name}   family {family}, ray stabilization {ray_gain:.0%}")
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as a:
            if "features" not in a.files:
                continue
            run_meta = json.loads(str(a["metadata_json"]))
            features = np.asarray(a["features"], np.float64)
            targets = np.asarray(a["targets"], np.float64)
            origins = np.asarray(a["gaze_origins"], np.float64)
            directions = np.asarray(a["gaze_directions"], np.float64)
        scored = (
            features
            if ray is None
            else corrected_features(features, origins, directions, ray, monitor)
        )
        error = np.asarray([model.predict(f) for f in scored], np.float64) - targets
        states = features[:, INDICES] - np.median(features[:, INDICES], axis=0)
        design = np.column_stack([np.ones(len(states)), targets[:, 0], targets[:, 1], states])
        coefficients, *_ = np.linalg.lstsq(design, error, rcond=None)
        residual = error - design @ coefficients
        explained = 1.0 - np.var(residual, axis=0) / np.var(error, axis=0)
        print(
            f"  {run_meta.get('target_variant', '?'):<13s}"
            f" median error {np.median(np.hypot(*error.T)):5.1f} px"
            f"   head state explains {explained[0]:4.0%} of x, {explained[1]:4.0%} of y"
        )
        for index, name in enumerate(STATES):
            spread = float(
                np.percentile(states[:, index], 95) - np.percentile(states[:, index], 5)
            )
            slope = coefficients[3 + index]
            print(
                f"      {name:<11s} range {spread:6.1f}"
                f"   dx {slope[0]:+7.2f}  dy {slope[1]:+7.2f} per unit"
                f"   worth {abs(slope[0]) * spread:5.0f}/{abs(slope[1]) * spread:5.0f} px"
            )
