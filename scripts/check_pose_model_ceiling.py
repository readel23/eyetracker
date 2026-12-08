"""How much of the head-motion error is a function of head position at all?

The shared-law test showed that a linear correction in the six head axes takes
11% off the median head-motion error and 43% off its tail, and that refitting
it per session reaches 30% and 59%. Those are the numbers for one model shape.
Before concluding anything about the estimator, the shape has to be ruled out
as the limitation: a richer function of the same six numbers might do far
better, in which case the fix is a better correction rather than a better
estimator.

This measures the ceiling of that whole family. Each session is split into
held-out temporal blocks, several model shapes of growing capacity are fitted
on some blocks and scored on the others, and the best one says how much of the
error head position can explain in principle.

Blocks, not random frames. Within a fixation the estimate's noise is
correlated over a few hundred milliseconds, so random splitting would put
neighbouring frames on both sides and let a flexible model memorise the noise
and score well on its own copy of it.

The shapes, all fitted on the same folds:

  linear      six terms, the shipped shape
  quadratic   plus squares and cross terms, which can express a response that
              is the same turning left and turning right
  neighbours  local interpolation over the observed head positions, roughly
              the most flexible thing that still respects locality

A floor that all three hit together is a property of the data, not of the
model, and it means head position simply does not carry the information.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pose_gain_law import session_frames
from scripts.check_sixdof_leak import RUNS, load_run

BLOCK = 12  # frames; overridden from the command line by --block
FOLDS = 3


def scale_pose(pose: np.ndarray) -> np.ndarray:
    """Put degrees and millimetres on a comparable footing.

    Distances mix the two units, so without this the neighbour model would be
    driven almost entirely by translation, which has the larger raw numbers.
    """
    spread = np.percentile(np.abs(pose), 90, axis=0)
    spread[spread < 1e-6] = 1.0
    return pose / spread


def blocks(count: int) -> np.ndarray:
    """Fold assignment by contiguous blocks of frames."""
    return (np.arange(count) // BLOCK) % FOLDS


def fit_linear(pose: np.ndarray, target: np.ndarray, order: int) -> np.ndarray:
    matrix = expand(pose, order)
    ridge = 1e-4 * np.trace(matrix.T @ matrix) / matrix.shape[1]
    return np.linalg.solve(matrix.T @ matrix + ridge * np.eye(matrix.shape[1]), matrix.T @ target)


def expand(pose: np.ndarray, order: int) -> np.ndarray:
    columns = [np.ones(len(pose)), *pose.T]
    if order >= 2:
        for first in range(pose.shape[1]):
            for second in range(first, pose.shape[1]):
                columns.append(pose[:, first] * pose[:, second])
    return np.column_stack(columns)


def predict_neighbours(
    train_pose: np.ndarray,
    train_target: np.ndarray,
    query_pose: np.ndarray,
    neighbours: int = 25,
) -> np.ndarray:
    """Inverse-distance interpolation over the observed head positions."""
    predictions = np.zeros((len(query_pose), train_target.shape[1]))
    for index, query in enumerate(query_pose):
        distance = np.linalg.norm(train_pose - query, axis=1)
        take = np.argsort(distance)[:neighbours]
        weight = 1.0 / np.maximum(distance[take], 0.03) ** 2
        predictions[index] = (weight[:, None] * train_target[take]).sum(axis=0) / weight.sum()
    return predictions


def evaluate(session: dict) -> dict | None:
    pose = session["pose"]
    residual = session["residual"]
    if len(pose) < FOLDS * BLOCK * 3:
        return None
    scaled = scale_pose(pose)
    assignment = blocks(len(pose))
    predictions = {name: np.zeros_like(residual) for name in ("linear", "quadratic", "neighbours")}
    for fold in range(FOLDS):
        test = assignment == fold
        train = ~test
        if train.sum() < 40 or test.sum() < 10:
            return None
        for name, order in (("linear", 1), ("quadratic", 2)):
            coefficients = fit_linear(pose[train], residual[train], order)
            predictions[name][test] = expand(pose[test], order) @ coefficients
        predictions["neighbours"][test] = predict_neighbours(
            scaled[train], residual[train], scaled[test]
        )
    scores = {"none": residual}
    scores.update({name: residual - value for name, value in predictions.items()})
    return {
        name: (
            float(np.median(np.hypot(*value.T))),
            float(np.percentile(np.hypot(*value.T), 95)),
        )
        for name, value in scores.items()
    }


def main() -> int:
    global BLOCK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument(
        "--block",
        type=int,
        default=BLOCK,
        help="frames per held-out block; raise it to push temporally "
        "correlated noise out of the training folds",
    )
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()
    BLOCK = arguments.block

    rows: list[dict] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        frames = session_frames(run, arguments.ray)
        if frames is None:
            continue
        scores = evaluate(frames)
        if scores is None:
            continue
        rows.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "frames": len(frames["pose"]),
                "scores": scores,
            }
        )

    if len(rows) < 6:
        print(f"only {len(rows)} usable sessions")
        return 1

    shapes = ("none", "linear", "quadratic", "neighbours")
    print(
        f"{len(rows)} sessions, {arguments.ray} ray, "
        f"held-out blocks of {BLOCK} frames, {FOLDS} folds\n"
    )
    print(f"{'session':14s} " + " ".join(f"{shape:>13s}" for shape in shapes))
    for row in rows:
        print(
            f"{row['name']:14s} "
            + " ".join(
                f"{row['scores'][shape][0]:6.2f}/{row['scores'][shape][1]:6.2f}" for shape in shapes
            )
        )

    print("\npooled, degrees of gaze error during head motion")
    print(
        f"{'shape':12s} {'median':>8s} {'P95':>8s} {'median gain':>12s} {'P95 gain':>10s} "
        f"{'sessions improved':>18s}"
    )
    summary = {}
    baseline_median = float(np.median([r["scores"]["none"][0] for r in rows]))
    baseline_p95 = float(np.median([r["scores"]["none"][1] for r in rows]))
    for shape in shapes:
        median = float(np.median([r["scores"][shape][0] for r in rows]))
        p95 = float(np.median([r["scores"][shape][1] for r in rows]))
        improved = sum(1 for r in rows if r["scores"][shape][0] < r["scores"]["none"][0])
        summary[shape] = {"median_deg": median, "p95_deg": p95, "improved": improved}
        print(
            f"{shape:12s} {median:8.2f} {p95:8.2f} {1 - median / baseline_median:11.0%} "
            f"{1 - p95 / baseline_p95:9.0%} {improved:12d}/{len(rows)}"
        )

    if arguments.json:
        arguments.json.write_text(
            json.dumps({"ray": arguments.ray, "sessions": rows, "summary": summary}, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
