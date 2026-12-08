"""Replay the live acceptance gate for head-motion refinement.

`_decide_pose_refinement` skips the whole correction when a convention
conflict is flagged. This asks the follow-up question: if the conflict had
not fired, would the live decision have applied a candidate, and at what
gain? Everything below mirrors the dialog's own sequence -- per-gain
cross-pass safety, then the stricter final both-passes re-check of the
later-pass model -- driven from a recorded calibration run instead of a
camera.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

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
from eyetracker.screen.geometry import MonitorGeometry

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = sys.argv[1] if len(sys.argv) > 1 else "ray-appearance-20"
GAINS = (1.0, 0.75, 0.50, 0.375, 0.25, 0.125)


def worst_by_key(first, second):
    out = {}
    for key in first.keys() | second.keys():
        values = [v for v in (first.get(key), second.get(key)) if v is not None and np.isfinite(v)]
        if values:
            out[key] = max(values)
    return out


def load(path):
    with np.load(path, allow_pickle=True) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            return None
        return {
            "meta": json.loads(str(a["metadata_json"])),
            **{
                key: np.asarray(a[key])
                for key in (
                    "training_features",
                    "training_targets",
                    "training_weights",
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
                )
            },
        }


for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    data = load(path)
    if data is None:
        continue
    g = data["meta"]["geometry"]
    monitor = MonitorGeometry(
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
    geometry_samples = [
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
    pose_targets = data["pose_targets"]
    target = CalibrationTarget(
        float(np.median(pose_targets[:, 0])), float(np.median(pose_targets[:, 1])), "pose-center"
    )
    tgt = np.asarray([target.x, target.y], np.float64)
    pose_frames = [
        (str(step), str(pass_key), features)
        for features, step, pass_key in zip(
            data["pose_features"], data["pose_steps"], data["pose_passes"], strict=True
        )
    ]
    train = [
        SimpleNamespace(step_key=s, sample=SimpleNamespace(features=f))
        for s, p, f in pose_frames
        if p == "training"
    ]
    hold = [
        SimpleNamespace(step_key=s, sample=SimpleNamespace(features=f))
        for s, p, f in pose_frames
        if p == "selection"
    ]
    if len(train) < 20 or len(hold) < 20:
        continue

    base = stabilized_screen_factories()[FAMILY]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    base_metrics = calculate_validation_metrics(
        observations_for_model(geometry_samples, base), monitor
    )
    train_err, train_drift = pose_metrics_for_model(train, base, target)
    hold_err, hold_drift = pose_metrics_for_model(hold, base, target)
    base_err = worst_by_key(train_err, hold_err)
    base_drift = worst_by_key(train_drift, hold_drift)
    print(
        f"{path.name}  base worst-direction {max(base_err.values()):5.0f}px"
        f"  drift {max(base_drift.values()):5.0f}px"
        f"  spatial {base_metrics.median_error_px:5.1f}px"
    )

    fwd_full = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, train, tgt, basis_order=1)
    rev_full = HeadPoseCompensatedCalibrationModel.fit_from_frames(base, hold, tgt, basis_order=1)
    accepted = []
    for gain in GAINS:
        fwd, rev = fwd_full.scaled(gain), rev_full.scaled(gain)
        f_err, f_drift = pose_metrics_for_model(hold, fwd, target)
        r_err, r_drift = pose_metrics_for_model(train, rev, target)
        f_obs = observations_for_model(geometry_samples, fwd)
        r_obs = observations_for_model(geometry_samples, rev)
        if len(f_obs) < 5 or len(r_obs) < 5:
            continue
        f_m = calculate_validation_metrics(f_obs, monitor)
        r_m = calculate_validation_metrics(r_obs, monitor)
        if should_accept_pose_refinement(
            base_metrics, f_m, hold_err, hold_drift, f_err, f_drift
        ) and should_accept_pose_refinement(
            base_metrics, r_m, train_err, train_drift, r_err, r_drift
        ):
            cross_error = max(max(f_err.values()), max(r_err.values()))
            cross_drift = max(max(f_drift.values()), max(r_drift.values()))
            accepted.append((cross_error + cross_drift, -gain, cross_error, cross_drift, rev))
    if not accepted:
        print("    no gain passed the cross-pass gate")
        continue

    _, negative_gain, cross_error, cross_drift, candidate = min(
        accepted, key=lambda item: (item[0], item[1])
    )
    candidate_metrics = calculate_validation_metrics(
        observations_for_model(geometry_samples, candidate), monitor
    )
    c_train_err, c_train_drift = pose_metrics_for_model(train, candidate, target)
    c_hold_err, c_hold_drift = pose_metrics_for_model(hold, candidate, target)
    cand_err = worst_by_key(c_train_err, c_hold_err)
    cand_drift = worst_by_key(c_train_drift, c_hold_drift)
    applied = (
        max(cand_err.values()) <= cross_error * 1.05
        and max(cand_drift.values()) <= cross_drift * 1.05
        and should_accept_pose_refinement(
            base_metrics, candidate_metrics, base_err, base_drift, cand_err, cand_drift
        )
    )
    print(
        f"    {'APPLIED ' if applied else 'REJECTED'}"
        f"  gain={-negative_gain:5.3f}"
        f"  worst-direction {max(cand_err.values()):5.0f}px"
        f"  drift {max(cand_drift.values()):5.0f}px"
        f"  spatial {candidate_metrics.median_error_px:5.1f}px"
    )
