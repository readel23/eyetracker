"""Is the head-motion error a rotation being fitted in the wrong space?

`check_holdout_power.py` showed that a correction linear in head pose,
applied in screen pixels, removes everything it can and then stops at 66 px
however much pose-linear error is injected. Production already reaches 61 px
there. So the residual is not pose-linear *in pixels*.

That does not mean it is not pose-driven. If the head pose estimate is wrong
by a fraction of a degree at rotated poses -- which a generic rigid face
model in solvePnP will do, since it is not this user's face -- then the
error enters as a rotation of the gaze ray, because the pose is what
de-normalizes the network's output. A rotation reaches the screen through a
plane intersection whose effect depends on where the eye is and where the
target lies, so it is *not* a linear function of head pose in pixels. A
pixel-space correction would be fitting the wrong shape, and would floor out
exactly the way it does.

The magnitudes agree. At 700 mm on this monitor one degree is about 12 mm,
which is 52 px, so the 65 px head-following error is roughly 1.2 degrees --
squarely the size of a generic-face-model pose error at 20 degrees of yaw.

Compares three corrections carrying the *same* head-pose information, all
fitted on half the run's targets and scored on the other half:

  pixels        screen offset linear in pose, the production form (8)
  pixels-rich   the same plus the three rotation products, so that capacity
                rather than geometry cannot explain a difference (14)
  rotation      a constant rotation of the ray, no pose dependence (3)
  angular       rotation vector linear in pose (12)

If `angular` clears the pixel floor, the correction is being applied in the
wrong space and the fix is geometric rather than statistical. If it does
not, the error is not a pose-driven rotation and the remaining lead is the
gaze network itself.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import least_squares

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.screen.geometry import (
    MonitorGeometry,
    camera_direction_to_monitor,
    camera_point_to_monitor,
)

BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]
FORMS = ("none", "pixels", "pixels-rich", "rotation", "angular")


def monitor_from(geometry):
    return MonitorGeometry(
        pixel_width=int(geometry["pixel_width"]),
        pixel_height=int(geometry["pixel_height"]),
        physical_width_mm=float(geometry["physical_width_mm"]),
        physical_height_mm=float(geometry["physical_height_mm"]),
        camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(geometry["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(geometry["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=float(geometry["camera_origin_scale"]),
        gaze_bias_rotation=np.asarray(geometry["gaze_bias_rotation"], dtype=np.float64),
    )


def rotate(directions, rotation_vectors):
    """Rodrigues, applied per row, exact rather than small-angle."""
    angles = np.linalg.norm(rotation_vectors, axis=1, keepdims=True)
    safe = np.where(angles < 1e-12, 1.0, angles)
    axes = rotation_vectors / safe
    cos = np.cos(angles)
    sin = np.sin(angles)
    dot = np.sum(axes * directions, axis=1, keepdims=True)
    return directions * cos + np.cross(axes, directions) * sin + axes * dot * (1.0 - cos)


def intersect(origins, directions, monitor):
    """Camera-space rays to screen pixels; rows that miss come back as NaN."""
    origins_screen = np.asarray(
        [camera_point_to_monitor(origin, monitor) for origin in origins], dtype=np.float64
    )
    directions_screen = np.asarray(
        [camera_direction_to_monitor(direction, monitor) for direction in directions],
        dtype=np.float64,
    )
    norms = np.linalg.norm(directions_screen, axis=1, keepdims=True)
    directions_screen = directions_screen / np.where(norms < 1e-12, 1.0, norms)
    denominator = directions_screen[:, 2]
    distance = np.where(
        np.abs(denominator) > 1e-8,
        -origins_screen[:, 2] / np.where(denominator == 0, 1, denominator),
        np.nan,
    )
    distance = np.where(distance > 0, distance, np.nan)
    intersection = origins_screen + distance[:, None] * directions_screen
    x_px = (intersection[:, 0] / monitor.physical_width_mm + 0.5) * monitor.pixel_width
    y_px = (intersection[:, 1] / monitor.physical_height_mm + 0.5) * monitor.pixel_height
    return np.column_stack([x_px, y_px])


def per_target_median(points, targets):
    grouped = {}
    for point, target in zip(points, targets, strict=True):
        if not np.all(np.isfinite(point)):
            continue
        grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(point)
    errors = [
        float(np.hypot(*(np.median(np.asarray(values), axis=0) - np.asarray(key))))
        for key, values in grouped.items()
        if len(values) >= 3
    ]
    return float(np.median(errors)) if errors else float("nan")


def pixel_design(states, form):
    columns = [np.ones(len(states))]
    columns.extend(states[:, column] for column in range(states.shape[1]))
    if form == "pixels-rich":
        columns.extend(
            states[:, first] * states[:, second] for first, second in ((0, 1), (0, 2), (1, 2))
        )
    return np.column_stack(columns)


def predict(parameters, form, origins, directions, states, monitor, raw_points):
    if form == "none":
        return raw_points
    if form in ("pixels", "pixels-rich"):
        design = pixel_design(states, form)
        return raw_points + design @ parameters.reshape(-1, 2)
    if form == "rotation":
        vectors = np.tile(parameters[:3], (len(states), 1))
    else:
        vectors = parameters[:3] + states @ parameters[3:].reshape(3, 3)
    return intersect(origins, rotate(directions, vectors), monitor)


def fit(form, origins, directions, states, targets, monitor, raw_points):
    if form == "none":
        return np.zeros(0)
    if form in ("pixels", "pixels-rich"):
        design = pixel_design(states, form)
        solution, *_ = np.linalg.lstsq(design, targets - raw_points, rcond=None)
        return solution.reshape(-1)

    size = 3 if form == "rotation" else 12

    def cost(parameters):
        points = predict(parameters, form, origins, directions, states, monitor, raw_points)
        error = (points - targets).reshape(-1)
        return np.nan_to_num(error, nan=1000.0)

    # `diff_step` has to be set explicitly. It is relative to the current
    # value, so starting every parameter at zero makes scipy's default step
    # about 1e-8 radians, which moves the screen point by 1e-4 px -- pure
    # float64 noise, and the numeric Jacobian comes back empty. A milliradian
    # moves it about 3 px, which is well clear of the residual scale.
    result = least_squares(
        cost,
        np.zeros(size),
        loss="soft_l1",
        f_scale=60.0,
        x_scale=1e-3,
        diff_step=1e-3,
        max_nfev=2000,
    )
    return result.x


table = {form: [] for form in FORMS}
for path in sorted(BENCH.glob("benchmark-*.npz")):
    if path.name < "benchmark-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "neural_raw_gaze_directions" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        if meta.get("target_variant") != "confirmation":
            continue
        features = np.asarray(archive["features"], np.float64)
        targets = np.asarray(archive["targets"], np.float64)
        origins = np.asarray(archive["neural_raw_gaze_origins"], np.float64)
        directions = np.asarray(archive["neural_raw_gaze_directions"], np.float64)

    monitor = monitor_from(meta["geometry"])
    raw_points = intersect(origins, directions, monitor)
    usable = np.all(np.isfinite(raw_points), axis=1)
    origins, directions = origins[usable], directions[usable]
    features, targets, raw_points = features[usable], targets[usable], raw_points[usable]
    states = features[:, INDICES]
    states = states - np.median(states, axis=0)

    keys = sorted({(round(t[0], 1), round(t[1], 1)) for t in targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(t[0], 1), round(t[1], 1))] for t in targets])

    print(f"\n{path.name}   {len(targets)} frames, {len(keys)} targets")
    scores = {}
    for form in FORMS:
        folds = []
        for holdout in (0, 1):
            train, test = side != holdout, side == holdout
            parameters = fit(
                form,
                origins[train],
                directions[train],
                states[train],
                targets[train],
                monitor,
                raw_points[train],
            )
            points = predict(
                parameters,
                form,
                origins[test],
                directions[test],
                states[test],
                monitor,
                raw_points[test],
            )
            folds.append(per_target_median(points, targets[test]))
        scores[form] = float(np.mean(folds))
        table[form].append(scores[form])
    print("  " + "".join(f"{form:>12s}" for form in FORMS))
    print("  " + "".join(f"{scores[form]:12.1f}" for form in FORMS))

print(f"\nmedians over {len(table['none'])} head-following runs")
print("  " + "".join(f"{form:>12s}" for form in FORMS))
print("  " + "".join(f"{np.median(table[form]):12.1f}" for form in FORMS))
print(
    "\nHeld-out-target medians in pixels, on the raw neural ray with no"
    "\npersonal calibration, so all four share the same starting point."
)
