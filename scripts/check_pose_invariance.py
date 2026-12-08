"""What does the uncalibrated estimate do when only the head moves?

Every calibration run contains a stage nobody has mined for this: the user
holds a fixation on one physically known point -- the screen centre -- while
the head is driven through thirteen labelled legs covering all six degrees of
freedom separately. Yaw left/right, pitch up/down, roll both ways, lateral and
vertical shift, and near/far depth.

The gaze target never moves. So every pixel the estimate travels during that
stage is error, and the label says which degree of freedom caused it. That is
exactly the quantity the 6-DoF goal is about, and it is already recorded in 80
sessions.

Each leg is summarised by a median rather than a fitted slope. The legs are
short, the estimate is noisy, and a least-squares slope through that gives a
number dominated by whichever frames wandered furthest. The median displacement
of the estimate, divided by the median motion of the axis the leg was asked to
move, is the same quantity a user would experience: turn your head this far,
watch the cursor leave by that much.

The legs are not perfectly pure -- turning the head left also translates the
face left by some centimetres -- and this reports the coupled quantity on
purpose, because that is what a real head turn does.

Two rays are measured, both reconstructed here from the stored origins and
directions rather than read out of the feature vector. The feature vector's
`raw_screen_*` is not comparable across runs: in sessions where a personal ray
correction was already active it carries the corrected ray, and in others the
neural one, so a table built from it silently compares two different
quantities. The recorded rays are unambiguous -- `pose_raw_gaze_*` is the
estimator's own output and `pose_gaze_*` is what the next stage received.

  neural      the estimator plus the session's geometry, uncorrected
  corrected   after the personal camera-space ray correction

Session geometry is carried alongside, because both rays are computed through
per-session estimated optics and a per-session camera pose, and any
instability there arrives as pose response.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

RAYS = ("neural", "corrected")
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
# A leg only counts when it actually moved its axis this far, otherwise the
# ratio divides by something indistinguishable from the pose estimate's noise.
MINIMUM_EXCURSION = {"deg": 6.0, "mm": 25.0}


def build_monitor(geometry: dict) -> MonitorGeometry | None:
    """Rebuild the session's own monitor/camera frame from its recorded numbers."""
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


def project(origins: np.ndarray, directions: np.ndarray, monitor: MonitorGeometry) -> np.ndarray:
    """Intersect stored rays with the screen plane, in pixels, NaN where invalid.

    Bounds are deliberately ignored: an estimate that lands off the panel is
    still a measurement of how far the estimate moved, and discarding it would
    quietly drop the worst poses and flatter every gain in this report.
    """
    points = np.full((origins.shape[0], 2), np.nan, dtype=np.float64)
    for index, (origin, direction) in enumerate(zip(origins, directions, strict=True)):
        if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(direction))):
            continue
        if not np.any(direction):
            continue
        result = intersect_gaze_ray_with_monitor(
            GazeRay(origin=origin, direction=direction), monitor
        )
        if result.reason in {
            "invalid ray origin",
            "invalid ray direction",
            "ray is parallel to monitor",
            "monitor is behind gaze direction",
        }:
            continue
        points[index] = (result.raw_x, result.raw_y)
    return points


def load_run(path: Path) -> dict | None:
    """Read one run's fixed-target head-motion stage, or None when it has none."""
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
        return None  # the method rests on the target being physically fixed
    geometry = metadata.get("geometry") or {}
    monitor = build_monitor(geometry)
    if monitor is None:
        return None
    points = {name: project(*values, monitor) for name, values in rays.items()}
    pose = np.column_stack([features[:, DOF_INDEX[axis]] for axis in AXES])
    finite = np.isfinite(pose).all(axis=1)
    for values in points.values():
        finite &= np.isfinite(values).all(axis=1)
    if finite.sum() < 60:
        return None
    points = {name: values[finite] for name, values in points.items()}
    width = float(geometry.get("pixel_width") or 0.0)
    context = metadata.get("context") or {}
    intrinsics = context.get("camera_intrinsics") or {}
    matrix = intrinsics.get("matrix") or [[0, 0, 0], [0, 0, 0]]
    extrinsics = metadata.get("camera_extrinsics") or {}
    offset = geometry.get("camera_offset_mm") or [float("nan")] * 3
    rotation = geometry.get("camera_rotation_deg") or [float("nan")] * 3
    return {
        "name": path.name,
        "created_at": str(metadata.get("created_at") or ""),
        "points": points,
        "steps": steps[finite],
        "pose": pose[finite],
        "target": targets[0],
        "pixel_width": width,
        "model": str(metadata.get("selected_model_name") or ""),
        "geometry": {
            "fx": float(matrix[0][0]),
            "fy": float(matrix[1][1]),
            "face_scale": float(intrinsics.get("face_scale") or float("nan")),
            "intrinsics_source": str(intrinsics.get("source") or ""),
            "intrinsics_confidence": float(intrinsics.get("confidence") or float("nan")),
            "camera_x_mm": float(offset[0]),
            "camera_y_mm": float(offset[1]),
            "camera_z_mm": float(offset[2]),
            "camera_pitch_deg": float(rotation[0]),
            "camera_yaw_deg": float(rotation[1]),
            "camera_roll_deg": float(rotation[2]),
            "extrinsics_source": str(extrinsics.get("source") or ""),
            "extrinsics_confidence": float(extrinsics.get("confidence") or float("nan")),
            "extrinsics_residual_mm": float(extrinsics.get("residual_mm") or float("nan")),
        },
    }


def summarise_ray(run: dict, point: np.ndarray) -> dict | None:
    """Per-leg displacement of one ray's screen point against its still anchor."""
    centre = run["steps"] == "center"
    if centre.sum() < 20:
        return None
    anchor_point = np.median(point[centre], axis=0)
    anchor_pose = np.median(run["pose"][centre], axis=0)
    still = float(np.median(np.hypot(*(point[centre] - anchor_point).T)))

    legs: dict[str, dict] = {}
    for leg, axis in LEG_AXIS.items():
        mask = run["steps"] == leg
        if mask.sum() < 12:
            continue
        delta = np.median(run["pose"][mask], axis=0) - anchor_pose
        excursion = abs(float(delta[AXES.index(axis)]))
        if excursion < MINIMUM_EXCURSION[AXIS_UNIT[axis]]:
            continue
        travel = point[mask] - anchor_point
        legs[leg] = {
            "axis": axis,
            "frames": int(mask.sum()),
            "excursion": excursion,
            "displacement_px": float(np.median(np.hypot(*travel.T))),
            "gain": float(np.median(np.hypot(*travel.T))) / excursion,
            # Scatter within the leg: the part no function of pose can remove,
            # because pose is essentially constant across it.
            "scatter_px": float(
                np.median(np.hypot(*(point[mask] - np.median(point[mask], axis=0)).T))
            ),
        }
    if not legs:
        return None

    per_axis: dict[str, dict] = {}
    for axis in AXES:
        matching = [values for values in legs.values() if values["axis"] == axis]
        if not matching:
            continue
        per_axis[axis] = {
            "gain": float(np.mean([values["gain"] for values in matching])),
            "displacement_px": float(np.mean([values["displacement_px"] for values in matching])),
            "excursion": float(np.mean([values["excursion"] for values in matching])),
            "scatter_px": float(np.mean([values["scatter_px"] for values in matching])),
            "legs": len(matching),
        }
    return {"still_px": still, "legs": legs, "axes": per_axis}


def summarise(run: dict) -> dict | None:
    """Summarise both rays, or None when the still-head anchor is missing."""
    summaries = {}
    for name in RAYS:
        summary = summarise_ray(run, run["points"][name])
        if summary is None:
            return None
        summaries[name] = summary
    return summaries


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, so one outlying session cannot manufacture a trend."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float(ra @ rb / denominator) if denominator > 0 else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    rows: list[dict] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        summary = summarise(run)
        if summary is None:
            continue
        rows.append(
            {
                "rays": summary,
                "name": run["name"],
                "geometry": run["geometry"],
                "model": run["model"],
                "created_at": run["created_at"],
            }
        )

    if not rows:
        print("no run carried a usable fixed-target head-motion stage")
        return 1

    print(f"{len(rows)} sessions with a fixed-target head-motion stage\n")
    print("estimate displacement per unit of head motion, neural ray -> corrected ray")
    print(f"{'session':14s} {'still':>11s} " + " ".join(f"{axis:>13s}" for axis in AXES))
    print(f"{'':14s} {'px':>11s} " + " ".join(f"{'px/' + AXIS_UNIT[a]:>13s}" for a in AXES))
    for row in rows:
        cells = []
        for axis in AXES:
            neural = row["rays"]["neural"]["axes"].get(axis)
            corrected = row["rays"]["corrected"]["axes"].get(axis)
            cells.append(
                f"{neural['gain']:5.1f}>{corrected['gain']:6.1f}"
                if neural and corrected
                else f"{'-':>13s}"
            )
        stamp = row["name"][len("calibration-") : len("calibration-") + 13]
        still = (
            f"{row['rays']['neural']['still_px']:4.0f}>{row['rays']['corrected']['still_px']:5.1f}"
        )
        print(f"{stamp:14s} {still:>11s} " + " ".join(cells))

    print("\npooled")
    print(
        f"{'axis':6s} {'n':>3s} {'neural':>8s} {'corrected':>10s} {'removed':>8s} "
        f"{'p10':>8s} {'p90':>8s} {'ratio':>6s} {'excursion':>10s}"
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
        low, high = float(np.percentile(corrected, 10)), float(np.percentile(corrected, 90))
        pooled[axis] = {
            "sessions": int(neural.size),
            "median_neural_gain": float(np.median(neural)),
            "median_corrected_gain": float(np.median(corrected)),
            "p10_corrected": low,
            "p90_corrected": high,
            "spread_ratio": high / max(low, 1e-9),
            "median_excursion": float(np.median(spans)),
        }
        removed = 1.0 - float(np.median(corrected)) / max(float(np.median(neural)), 1e-9)
        print(
            f"{axis:6s} {neural.size:3d} {np.median(neural):8.2f} {np.median(corrected):10.2f} "
            f"{removed:7.0%} {low:8.2f} {high:8.2f} {high / max(low, 1e-9):6.1f} "
            f"{np.median(spans):10.1f}"
        )

    still = np.asarray([r["rays"]["corrected"]["still_px"] for r in rows])
    neural_still = np.asarray([r["rays"]["neural"]["still_px"] for r in rows])
    print(
        f"\nstill-head wander about its own median: neural {np.median(neural_still):.1f} px, "
        f"corrected {np.median(still):.1f} px"
    )

    print("\ndoes the session's estimated geometry predict its pose response?")
    print("(Spearman rank correlation against the session's yaw and pitch gain)")
    keys = [
        "fx",
        "fy",
        "face_scale",
        "intrinsics_confidence",
        "camera_x_mm",
        "camera_y_mm",
        "camera_z_mm",
        "camera_pitch_deg",
        "camera_yaw_deg",
        "camera_roll_deg",
        "extrinsics_confidence",
        "extrinsics_residual_mm",
    ]
    correlations: dict[str, dict] = {}
    print(f"{'parameter':24s} {'yaw':>7s} {'pitch':>7s} {'roll':>7s} {'still':>7s}")
    for key in keys:
        values = np.asarray([r["geometry"].get(key, float("nan")) for r in rows], dtype=float)
        cells = {}
        for axis in ("yaw", "pitch", "roll"):
            gains = np.asarray(
                [r["rays"]["neural"]["axes"].get(axis, {}).get("gain", float("nan")) for r in rows],
                dtype=float,
            )
            cells[axis] = spearman(values, gains)
        cells["still"] = spearman(values, neural_still)
        correlations[key] = cells
        print(
            f"{key:24s} {cells['yaw']:7.2f} {cells['pitch']:7.2f} "
            f"{cells['roll']:7.2f} {cells['still']:7.2f}"
        )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "sessions": [
                        {
                            "name": r["name"],
                            "created_at": r["created_at"],
                            "model": r["model"],
                            "rays": r["rays"],
                            "geometry": r["geometry"],
                        }
                        for r in rows
                    ],
                    "pooled": pooled,
                    "geometry_correlations": correlations,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
