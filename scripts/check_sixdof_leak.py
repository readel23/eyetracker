"""How many degrees of gaze error does one degree of head motion buy?

`check_pose_invariance.py` measures the same stage in pixels of screen travel.
Pixels are what the user sees, but they mix two things: the estimate's angular
error and the distance it is projected over. This reports the angular quantity
instead, because that is the unit the goal is stated in and the unit that
compares to published trackers.

The measurement is possible because the centre-fixation stage knows the answer.
The user is holding a fixation on one physically known screen point while the
head is driven through each degree of freedom in turn, so for every frame the
true gaze direction can be computed from the estimated eye position to that
known point, and the estimate can be subtracted from it.

Two subtleties decide whether the number means anything:

Turning the head also moves the eye. At arm's length a 20 degree turn carries
the eye several centimetres sideways, which genuinely rotates the true gaze
direction by several degrees. Comparing the estimate against a fixed direction
would charge that real rotation to the tracker. Recomputing the true direction
per frame from that frame's own estimated origin removes it.

A constant angular offset is not a 6-DoF defect. Personal calibration exists to
remove exactly that, and it does. So every error here is reported relative to
the same session's still-head median: the question is not where the estimate
sits, but how far it walks away when only the head moves.

What remains is charged to the tracker, including the part caused by the
session's own estimated optics and camera pose, since a user cannot tell those
apart from the estimator and neither can the product.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_direction_to_monitor,
    camera_point_to_monitor,
)

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

AXES = ("yaw", "pitch", "roll", "x", "y", "z")
DOF_INDEX = {axis: FEATURE_NAMES.index(f"head_{axis}") for axis in AXES}
AXIS_UNIT = {"yaw": "deg", "pitch": "deg", "roll": "deg", "x": "mm", "y": "mm", "z": "mm"}
LEG_AXIS = {
    "left": "yaw",
    "right": "yaw",
    "up": "pitch",
    "down": "pitch",
    "tilt-left": "roll",
    "tilt-right": "roll",
    "shift-left": "x",
    "shift-right": "x",
    "shift-up": "y",
    "shift-down": "y",
    "near": "z",
    "far": "z",
}
MINIMUM_EXCURSION = {"deg": 6.0, "mm": 25.0}
RAYS = ("neural", "corrected")


def build_monitor(geometry: dict) -> MonitorGeometry | None:
    try:
        return MonitorGeometry(
            pixel_width=int(geometry["pixel_width"]),
            pixel_height=int(geometry["pixel_height"]),
            physical_width_mm=float(geometry["physical_width_mm"]),
            physical_height_mm=float(geometry["physical_height_mm"]),
            camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
            monitor_rotation_deg=np.asarray(
                geometry.get("monitor_rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64
            ),
            camera_rotation_deg=np.asarray(
                geometry.get("camera_rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64
            ),
            camera_origin_scale=float(geometry.get("camera_origin_scale", 1.0)),
            gaze_bias_rotation=np.asarray(
                geometry.get("gaze_bias_rotation", np.eye(3).tolist()), dtype=np.float64
            ),
        )
    except (KeyError, ValueError, TypeError):
        return None


def angular_error(
    origins: np.ndarray,
    directions: np.ndarray,
    target_mm: np.ndarray,
    monitor: MonitorGeometry,
) -> np.ndarray:
    """Signed horizontal/vertical error of each ray against the known target.

    Both are expressed in the monitor frame, where the horizontal component is
    a rotation about the vertical axis and the vertical component a rotation
    about the horizontal one, so they read as the yaw and pitch of the error.
    """
    errors = np.full((origins.shape[0], 2), np.nan, dtype=np.float64)
    for index, (origin, direction) in enumerate(zip(origins, directions, strict=True)):
        if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(direction))):
            continue
        norm = float(np.linalg.norm(direction))
        if norm <= 0:
            continue
        origin_monitor = camera_point_to_monitor(origin, monitor)
        estimate = camera_direction_to_monitor(direction / norm, monitor)
        truth = target_mm - origin_monitor
        truth_norm = float(np.linalg.norm(truth))
        if truth_norm <= 0:
            continue
        truth = truth / truth_norm
        estimate = estimate / float(np.linalg.norm(estimate))
        # Horizontal: angle in the XZ plane. Vertical: elevation out of it.
        horizontal = np.degrees(np.arctan2(estimate[0], estimate[2])) - np.degrees(
            np.arctan2(truth[0], truth[2])
        )
        vertical = np.degrees(np.arcsin(np.clip(estimate[1], -1.0, 1.0))) - np.degrees(
            np.arcsin(np.clip(truth[1], -1.0, 1.0))
        )
        errors[index] = (horizontal, vertical)
    return errors


def load_run(path: Path) -> dict | None:
    with np.load(path, allow_pickle=True) as data:
        required = {
            "pose_features",
            "pose_steps",
            "pose_targets",
            "pose_raw_gaze_origins",
            "pose_raw_gaze_directions",
            "pose_gaze_origins",
            "pose_gaze_directions",
        }
        if not required.issubset(set(data.files)):
            return None
        features = np.asarray(data["pose_features"], dtype=np.float64)
        steps = np.asarray(data["pose_steps"]).astype(str)
        targets = np.asarray(data["pose_targets"], dtype=np.float64)
        rays = {
            "neural": (
                np.asarray(data["pose_raw_gaze_origins"], dtype=np.float64),
                np.asarray(data["pose_raw_gaze_directions"], dtype=np.float64),
            ),
            "corrected": (
                np.asarray(data["pose_gaze_origins"], dtype=np.float64),
                np.asarray(data["pose_gaze_directions"], dtype=np.float64),
            ),
        }
        metadata = json.loads(str(data["metadata_json"]))
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        return None
    if targets.size == 0 or len(np.unique(targets, axis=0)) != 1:
        return None
    monitor = build_monitor(metadata.get("geometry") or {})
    if monitor is None:
        return None
    target_x_mm, target_y_mm = monitor.pixels_to_millimeters(*targets[0])
    target_mm = np.asarray([target_x_mm, target_y_mm, 0.0], dtype=np.float64)

    errors = {name: angular_error(*values, target_mm, monitor) for name, values in rays.items()}
    pose = np.column_stack([features[:, DOF_INDEX[axis]] for axis in AXES])
    finite = np.isfinite(pose).all(axis=1)
    for values in errors.values():
        finite &= np.isfinite(values).all(axis=1)
    if finite.sum() < 60:
        return None
    return {
        "name": path.name,
        "created_at": str(metadata.get("created_at") or ""),
        "errors": {name: values[finite] for name, values in errors.items()},
        "steps": steps[finite],
        "pose": pose[finite],
        "features": features[finite],
    }


def summarise_ray(run: dict, error: np.ndarray) -> dict | None:
    centre = run["steps"] == "center"
    if centre.sum() < 20:
        return None
    anchor_error = np.median(error[centre], axis=0)
    anchor_pose = np.median(run["pose"][centre], axis=0)
    residual = error - anchor_error

    legs: dict[str, dict] = {}
    for leg, axis in LEG_AXIS.items():
        mask = run["steps"] == leg
        if mask.sum() < 12:
            continue
        excursion = abs(
            float(
                np.median(run["pose"][mask], axis=0)[AXES.index(axis)]
                - anchor_pose[AXES.index(axis)]
            )
        )
        if excursion < MINIMUM_EXCURSION[AXIS_UNIT[axis]]:
            continue
        leg_error = residual[mask]
        magnitude = float(np.median(np.hypot(*leg_error.T)))
        legs[leg] = {
            "axis": axis,
            "frames": int(mask.sum()),
            "excursion": excursion,
            "error_deg": magnitude,
            "gain": magnitude / excursion,
            # Signed medians say whether opposite legs of one axis push the
            # estimate opposite ways, which a slope model can remove, or the
            # same way, which it cannot.
            "signed_deg": [float(np.median(leg_error[:, 0])), float(np.median(leg_error[:, 1]))],
            "scatter_deg": float(
                np.median(np.hypot(*(leg_error - np.median(leg_error, axis=0)).T))
            ),
        }
    if not legs:
        return None

    per_axis: dict[str, dict] = {}
    for axis in AXES:
        matching = [values for values in legs.values() if values["axis"] == axis]
        if not matching:
            continue
        signed = np.asarray([values["signed_deg"] for values in matching])
        per_axis[axis] = {
            "gain": float(np.mean([values["gain"] for values in matching])),
            "error_deg": float(np.mean([values["error_deg"] for values in matching])),
            "excursion": float(np.mean([values["excursion"] for values in matching])),
            "scatter_deg": float(np.mean([values["scatter_deg"] for values in matching])),
            # With two opposite legs, the mean of the signed errors is the part
            # that survives reversing the motion: a genuine offset rather than
            # a slope. The half-difference is the slope-like part.
            "common_deg": float(np.hypot(*signed.mean(axis=0)))
            if len(matching) > 1
            else float("nan"),
            "legs": len(matching),
        }
    return {
        "still_deg": float(np.median(np.hypot(*(error[centre] - anchor_error).T))),
        "bias_deg": float(np.hypot(*anchor_error)),
        "legs": legs,
        "axes": per_axis,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--since", type=str, default="", help="only runs after this stamp")
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    rows: list[dict] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        if arguments.since and path.name[len("calibration-") :] < arguments.since:
            continue
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        summaries = {}
        for name in RAYS:
            summary = summarise_ray(run, run["errors"][name])
            if summary is None:
                summaries = {}
                break
            summaries[name] = summary
        if not summaries:
            continue
        rows.append({"name": run["name"], "created_at": run["created_at"], "rays": summaries})

    if not rows:
        print("no run carried a usable fixed-target head-motion stage")
        return 1

    print(f"{len(rows)} sessions\n")
    print("gaze error added per unit of head motion, neural -> corrected")
    print(f"{'session':14s} {'still':>11s} " + " ".join(f"{axis:>13s}" for axis in AXES))
    print(
        f"{'':14s} {'deg':>11s} "
        + " ".join(
            f"{('deg/' + AXIS_UNIT[a]) if AXIS_UNIT[a] == 'deg' else 'deg/10mm':>13s}" for a in AXES
        )
    )
    for row in rows:
        cells = []
        for axis in AXES:
            neural = row["rays"]["neural"]["axes"].get(axis)
            corrected = row["rays"]["corrected"]["axes"].get(axis)
            scale = 1.0 if AXIS_UNIT[axis] == "deg" else 10.0
            cells.append(
                f"{neural['gain'] * scale:5.2f}>{corrected['gain'] * scale:6.2f}"
                if neural and corrected
                else f"{'-':>13s}"
            )
        stamp = row["name"][len("calibration-") : len("calibration-") + 13]
        still = (
            f"{row['rays']['neural']['still_deg']:4.2f}>"
            f"{row['rays']['corrected']['still_deg']:5.2f}"
        )
        print(f"{stamp:14s} {still:>11s} " + " ".join(cells))

    print("\npooled")
    print(
        f"{'axis':6s} {'unit':9s} {'n':>3s} {'neural':>8s} {'corrected':>10s} {'removed':>8s} "
        f"{'excursion':>10s} {'cost@excursion':>15s}"
    )
    pooled: dict[str, dict] = {}
    for axis in AXES:
        neural = np.asarray(
            [
                r["rays"]["neural"]["axes"][axis]["gain"]
                for r in rows
                if axis in r["rays"]["neural"]["axes"]
            ]
        )
        corrected = np.asarray(
            [
                r["rays"]["corrected"]["axes"][axis]["gain"]
                for r in rows
                if axis in r["rays"]["corrected"]["axes"]
            ]
        )
        spans = np.asarray(
            [
                r["rays"]["neural"]["axes"][axis]["excursion"]
                for r in rows
                if axis in r["rays"]["neural"]["axes"]
            ]
        )
        if neural.size < 3 or corrected.size != neural.size:
            continue
        scale = 1.0 if AXIS_UNIT[axis] == "deg" else 10.0
        unit = "deg/deg" if AXIS_UNIT[axis] == "deg" else "deg/10mm"
        median_neural = float(np.median(neural))
        median_corrected = float(np.median(corrected))
        pooled[axis] = {
            "sessions": int(neural.size),
            "unit": unit,
            "median_neural_gain": median_neural * scale,
            "median_corrected_gain": median_corrected * scale,
            "removed_fraction": 1.0 - median_corrected / max(median_neural, 1e-9),
            "median_excursion": float(np.median(spans)),
            "cost_at_excursion_deg": median_corrected * float(np.median(spans)),
        }
        print(
            f"{axis:6s} {unit:9s} {neural.size:3d} {median_neural * scale:8.2f} "
            f"{median_corrected * scale:10.2f} "
            f"{1.0 - median_corrected / max(median_neural, 1e-9):7.0%} "
            f"{np.median(spans):10.1f} {median_corrected * float(np.median(spans)):14.2f}deg"
        )

    still = np.asarray([r["rays"]["corrected"]["still_deg"] for r in rows])
    bias = np.asarray([r["rays"]["corrected"]["bias_deg"] for r in rows])
    print(
        f"\nstill-head wander {np.median(still):.2f} deg; "
        f"constant offset personal calibration must absorb {np.median(bias):.2f} deg"
    )

    print("\nis the residual a slope or an offset? corrected ray, per axis")
    print(
        "(common = the part that survives reversing the motion, so a linear"
        " model of that axis cannot remove it)"
    )
    print(
        f"{'axis':6s} {'n':>3s} {'error':>8s} {'common':>8s} {'scatter':>8s} {'common share':>13s}"
    )
    for axis in AXES:
        entries = [
            r["rays"]["corrected"]["axes"][axis]
            for r in rows
            if axis in r["rays"]["corrected"]["axes"]
            and np.isfinite(r["rays"]["corrected"]["axes"][axis]["common_deg"])
        ]
        if len(entries) < 3:
            continue
        error = float(np.median([e["error_deg"] for e in entries]))
        common = float(np.median([e["common_deg"] for e in entries]))
        scatter = float(np.median([e["scatter_deg"] for e in entries]))
        print(
            f"{axis:6s} {len(entries):3d} {error:8.2f} {common:8.2f} {scatter:8.2f} "
            f"{common / max(error, 1e-9):12.0%}"
        )

    if arguments.json:
        arguments.json.write_text(
            json.dumps({"sessions": rows, "pooled": pooled}, indent=2), encoding="utf-8"
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
