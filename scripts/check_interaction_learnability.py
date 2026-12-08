"""Is the pose-by-gaze interaction learnable, or just collinearity?

The head-following residual is well explained by products of head pose and
target position, but on that run head yaw and target x are 0.96 correlated,
so a regression cannot tell a genuine interaction from a smooth field in
either variable alone. Fitting and *testing on different targets* can.

Splits the head-following run's targets into two interleaved halves, fits a
correction on the frames of one half and scores it on the other, so the
test targets were never seen. Compares three correction forms:

  pose            head yaw/pitch/roll/depth only -- what the live stage can
                  learn from a centre-held pose block
  + position      plus where the raw ray says the user is looking, which is
                  available at runtime and varies across the screen
  + product       plus their products -- the term that would need the pose
                  block to be run at more than one target
  + eye-in-head   instead, the gaze direction expressed relative to the head.
                  This is the variable that actually distinguishes the two
                  regimes: the pose stage has the user hold centre while the
                  head turns, so the eyes counter-rotate by the full head
                  angle, while head-following has them turn *with* the head
                  and barely move in the socket. Same head pose, opposite
                  eye state -- and unlike target position it is known at
                  runtime and already varies inside the existing capture.

If "+ product" wins on held-out targets, the interaction is real and the
pose protocol needs to move off the screen centre. If it does not, the
apparent interaction was the collinearity.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.gaze.geometry import gaze_vector_to_angles
from eyetracker.screen.geometry import euler_degrees_to_matrix
from eyetracker.vision.geometry import normalize_vector

BENCH = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
POSE_NAMES = ("head_yaw", "head_pitch", "head_roll", "head_z")
POSE_INDICES = [FEATURE_NAMES.index(name) for name in POSE_NAMES]
RAW_X = FEATURE_NAMES.index("raw_screen_x_normalized")
RAW_Y = FEATURE_NAMES.index("raw_screen_y_normalized")
GAZE_VECTOR = [FEATURE_NAMES.index(name) for name in ("gaze_vector_x", "gaze_vector_y", "gaze_vector_z")]
HEAD_ANGLES = [FEATURE_NAMES.index(name) for name in ("head_yaw", "head_pitch", "head_roll")]
RIDGE = 1e-3


def fit_and_score(design_train, error_train, design_test, error_test):
    system = design_train.T @ design_train + RIDGE * np.eye(design_train.shape[1])
    coefficients = np.linalg.solve(system, design_train.T @ error_train)
    residual = error_test - design_test @ coefficients
    return float(np.median(np.hypot(*residual.T)))


print(
    f"{'run':<16s}{'variant':<14s}{'uncorrected':>13s}{'pose':>9s}"
    f"{'+position':>11s}{'+product':>10s}{'+eye-in-head':>14s}"
)
for path in sorted(BENCH.glob("benchmark-*.npz")):
    if path.name < "benchmark-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        if "features" not in archive.files:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        features = np.asarray(archive["features"], np.float64)
        targets = np.asarray(archive["targets"], np.float64)
    points = meta.get("points") or []
    if not points:
        continue
    # Per-target residual of the shipped model, mapped back onto every frame
    # of that target, so the correction is fitted against what the user saw.
    residual_by_target = {
        (round(item["target"][0], 1), round(item["target"][1], 1)): np.asarray(
            item["delta"], dtype=np.float64
        )
        for item in points
    }
    keys = sorted(residual_by_target)
    if len(keys) < 10:
        continue
    error, pose, position, socket, group = [], [], [], [], []
    for index in range(len(features)):
        key = (round(targets[index][0], 1), round(targets[index][1], 1))
        if key not in residual_by_target:
            continue
        error.append(residual_by_target[key])
        pose.append(features[index, POSE_INDICES])
        position.append([features[index, RAW_X] - 0.5, features[index, RAW_Y] - 0.5])
        head = euler_degrees_to_matrix(features[index, HEAD_ANGLES])
        in_head = head.T @ normalize_vector(features[index, GAZE_VECTOR])
        socket.append(np.degrees(np.asarray(gaze_vector_to_angles(in_head))))
        group.append(keys.index(key) % 2)
    error = np.asarray(error)
    pose = np.asarray(pose) - np.median(np.asarray(pose), axis=0)
    position = np.asarray(position)
    group = np.asarray(group)
    ones = np.ones((len(pose), 1))
    products = np.column_stack(
        [pose[:, index] * position[:, axis] for index in range(pose.shape[1]) for axis in (0, 1)]
    )
    socket = np.asarray(socket) - np.median(np.asarray(socket), axis=0)
    designs = {
        "pose": np.hstack([ones, pose]),
        "+position": np.hstack([ones, pose, position]),
        "+product": np.hstack([ones, pose, position, products]),
        "+eye-in-head": np.hstack([ones, pose, socket]),
    }
    scores = []
    for design in designs.values():
        halves = [
            fit_and_score(design[group == a], error[group == a], design[group == b], error[group == b])
            for a, b in ((0, 1), (1, 0))
        ]
        scores.append(float(np.mean(halves)))
    print(
        f"{path.name[10:23]:<16s}{meta.get('target_variant', '?'):<14s}"
        f"{float(np.median(np.hypot(*error.T))):13.1f}"
        + "".join(
            f"{value:{width}.1f}" for value, width in zip(scores, (9, 11, 10, 14), strict=True)
        )
    )
print(
    "\nEvery number is the median residual on targets the fit never saw."
    "\n'uncorrected' is the shipped model's own error on the same frames."
)
