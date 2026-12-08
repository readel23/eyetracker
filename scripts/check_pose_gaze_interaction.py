"""Does the head-motion residual depend on *where the user is looking*?

The head-pose correction is fitted from a stage that holds one target at
screen centre for every leg. That makes it a function of head pose alone.
But head pose and gaze direction are not independent in use: to reach the
top of the screen the user tilts up *and* rotates the eyes up, while the
pose stage's up-tilt leg has them tilting up and rotating the eyes *down*
to stay on centre. Same head pitch, opposite eye-in-head state, one
coefficient.

If that is what remains, the residual during head-following should depend
on the product of head pose and target position, not on head pose alone.
The signature is already visible in the raw benchmark: mean signed vertical
error by screen row, on the three most recent head-following runs, reads
+81/+24/+47/+29/+34, +77/+63/+89/+74/+48 and +176/+83/+52/+76/+1 px --
largest at the top row every time, and always the same sign.

Fits three nested models to each run's per-frame residual and reports how
much variance each explains:

  target      target position only (a static field the mapper missed)
  + pose      plus head yaw/pitch/roll/depth (what the correction models)
  + product   plus their products (what it structurally cannot)
"""

import json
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

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
STATES = ("head_yaw", "head_pitch", "head_roll", "head_z")
INDICES = [FEATURE_NAMES.index(name) for name in STATES]


def stamp(name, prefix):
    return datetime.strptime(name[len(prefix) :][:15], "%Y%m%d-%H%M%S").replace(
        tzinfo=timezone.utc
    )


def explained(design, values):
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ coefficients
    total = np.var(values, axis=0)
    return 1.0 - np.var(residual, axis=0) / np.where(total > 0, total, 1.0), coefficients


benchmarks = [(stamp(p.name, "benchmark-"), p) for p in sorted(BENCH.glob("benchmark-*.npz"))]
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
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
                "pose_features",
                "pose_steps",
                "pose_targets",
            )
        }
    started = stamp(path.name, "calibration-")
    matches = sorted(p for t, p in benchmarks if 0 <= (t - started).total_seconds() <= 900)
    if not matches:
        continue

    family = meta.get("selected_model_name")
    if family not in stabilized_screen_factories():
        family = "ray-appearance-20"
    base = stabilized_screen_factories()[family]()
    base.fit(data["training_features"], data["training_targets"], data["training_weights"])
    steps = data["pose_steps"]
    frames = [
        SimpleNamespace(
            step_key=str(steps[i]), sample=SimpleNamespace(features=data["pose_features"][i])
        )
        for i in range(len(steps))
        if str(steps[i]) in POSE_DIRECTION_KEYS
    ]
    target = CalibrationTarget(
        float(np.median(data["pose_targets"][:, 0])),
        float(np.median(data["pose_targets"][:, 1])),
        "pose-center",
    )
    order = 3 if "tilt-left" in {frame.step_key for frame in frames} else 1
    try:
        model = HeadPoseCompensatedCalibrationModel.fit_from_frames(
            base, frames, np.asarray([target.x, target.y], np.float64), basis_order=order
        )
    except (ValueError, np.linalg.LinAlgError):
        model = base

    print(f"\n{path.name}   family {family}, basis order {order}")
    for match in matches[:2]:
        with np.load(match, allow_pickle=True) as a:
            if "features" not in a.files:
                continue
            run_meta = json.loads(str(a["metadata_json"]))
            features = np.asarray(a["features"], np.float64)
            targets = np.asarray(a["targets"], np.float64)
        error = np.asarray([model.predict(f) for f in features], np.float64) - targets
        pose = features[:, INDICES] - np.median(features[:, INDICES], axis=0)
        width = run_meta["geometry"]["pixel_width"]
        height = run_meta["geometry"]["pixel_height"]
        screen = np.column_stack([targets[:, 0] / width - 0.5, targets[:, 1] / height - 0.5])
        products = np.column_stack(
            [pose[:, index] * screen[:, axis] for index in range(pose.shape[1]) for axis in (0, 1)]
        )
        ones = np.ones((len(pose), 1))
        # A quadratic in target position alone is the rival explanation: the
        # mapper could simply be worse at eccentric targets, with head pose
        # only correlated with where the user is looking. It carries five
        # columns against the products' eight, so if the products are only
        # standing in for target curvature this will pick most of it up.
        curved = np.column_stack(
            [screen[:, 0] ** 2, screen[:, 1] ** 2, screen[:, 0] * screen[:, 1]]
        )
        models = {
            "target": np.hstack([ones, screen]),
            "target^2": np.hstack([ones, screen, curved]),
            "+ pose": np.hstack([ones, screen, curved, pose]),
            "+ product": np.hstack([ones, screen, curved, pose, products]),
        }
        line = []
        for name, design in models.items():
            share, _ = explained(design, error)
            line.append(f"{name} {share[0]:4.0%}/{share[1]:4.0%}")
        print(
            f"  {run_meta.get('target_variant', '?'):<13s}"
            f" median {np.median(np.hypot(*error.T)):5.1f} px"
            f"   variance explained (x/y):   " + "   ".join(line)
        )
        if run_meta.get("target_variant") == "confirmation":
            _, coefficients = explained(models["+ product"], error)
            names = [f"{state} x screen_{axis}" for state in STATES for axis in ("x", "y")]
            worth = [
                (
                    abs(coefficients[3 + pose.shape[1] + index, 1]) * float(np.ptp(products[:, index])),
                    names[index],
                )
                for index in range(products.shape[1])
            ]
            worth.sort(reverse=True)
            print("      largest vertical product terms: " + ", ".join(
                f"{name} {value:.0f} px" for value, name in worth[:3]
            ))
