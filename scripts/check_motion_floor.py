"""What is the 0.80 degree floor made of?

Head position explains about half the head-motion error and stops there. Two
independent starting points converge on the same 0.80 deg residual, and the
still-head wander is 0.57 deg, so head motion adds roughly 0.56 deg in
quadrature that no function of where the head *is* can reach.

The obvious candidate is how fast it is going. Capture, landmark estimation,
face normalisation and the network each cost time, so the image the estimate
comes from describes a head position that has already been left behind. That
error is proportional to velocity, not position, and entering a pose looks
different from leaving it -- which is exactly the shape a position-only model
cannot express.

This measures the leftover directly. The position model is fitted and removed
first, on held-out blocks as before, and whatever remains is then given the
velocity of the same six axes, on the same held-out blocks:

  after pose     the 0.80 deg floor as it stands
  + velocity     linear in the six axis velocities
  + speed        plus the magnitudes, which capture a cost of moving at all
                 regardless of direction

Velocity is differenced between stored frames within one leg only, and frames
at a leg boundary are dropped rather than differenced across a gap where the
user was reading an instruction card.

A floor that velocity does not move is not about latency, and the search has to
go to the image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pose_gain_law import session_frames
from scripts.check_pose_model_ceiling import blocks, predict_neighbours, scale_pose
from scripts.check_sixdof_leak import RUNS, load_run

NEIGHBOURS = 25
FOLDS = 3


def velocities(pose: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame change in each head axis, and a mask of frames it is valid on."""
    difference = np.zeros_like(pose)
    difference[1:] = pose[1:] - pose[:-1]
    valid = np.zeros(len(pose), dtype=bool)
    valid[1:] = steps[1:] == steps[:-1]
    return difference, valid


def fit_linear(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    ridge = 1e-4 * np.trace(matrix.T @ matrix) / matrix.shape[1]
    return np.linalg.solve(matrix.T @ matrix + ridge * np.eye(matrix.shape[1]), matrix.T @ target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--block", type=int, default=30)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    import scripts.check_pose_model_ceiling as ceiling

    ceiling.BLOCK = arguments.block

    shapes = ("none", "pose", "pose+velocity", "pose+velocity+speed")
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
        if frames is None or len(frames["pose"]) < FOLDS * arguments.block * 3:
            continue

        change, valid = velocities(frames["pose"], frames["steps"])
        if valid.sum() < FOLDS * arguments.block * 2:
            continue
        pose = scale_pose(frames["pose"])[valid]
        residual = frames["residual"][valid]
        change = change[valid]
        speed = np.abs(change)
        assignment = blocks(len(residual)) % FOLDS

        after_pose = np.zeros_like(residual)
        for fold in range(FOLDS):
            test = assignment == fold
            train = ~test
            if train.sum() < 40 or test.sum() < 5:
                continue
            after_pose[test] = residual[test] - predict_neighbours(
                pose[train], residual[train], pose[test], NEIGHBOURS
            )

        scores = {"none": residual, "pose": after_pose}
        for label, extra in (
            ("pose+velocity", change),
            ("pose+velocity+speed", np.column_stack([change, speed])),
        ):
            matrix = np.column_stack([extra, np.ones(len(extra))])
            corrected = after_pose.copy()
            for fold in range(FOLDS):
                test = assignment == fold
                train = ~test
                if train.sum() < 40 or test.sum() < 5:
                    continue
                coefficients = fit_linear(matrix[train], after_pose[train])
                corrected[test] = after_pose[test] - matrix[test] @ coefficients
            scores[label] = corrected

        rows.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "frames": int(valid.sum()),
                "scores": {
                    name: (
                        float(np.median(np.hypot(*value.T))),
                        float(np.percentile(np.hypot(*value.T), 95)),
                    )
                    for name, value in scores.items()
                },
            }
        )

    if len(rows) < 6:
        print(f"only {len(rows)} usable sessions")
        return 1

    print(f"{len(rows)} sessions, {arguments.ray} ray, blocks of {arguments.block} frames\n")
    print(f"{'session':14s} " + " ".join(f"{shape:>19s}" for shape in shapes))
    for row in rows:
        print(
            f"{row['name']:14s} "
            + " ".join(
                f"{row['scores'][shape][0]:9.2f}/{row['scores'][shape][1]:9.2f}" for shape in shapes
            )
        )

    print("\npooled, degrees of gaze error during head motion")
    print(f"{'predictors':22s} {'median':>8s} {'P95':>8s} {'vs pose':>9s} {'improved':>10s}")
    summary = {}
    pose_median = float(np.median([r["scores"]["pose"][0] for r in rows]))
    for shape in shapes:
        median = float(np.median([r["scores"][shape][0] for r in rows]))
        p95 = float(np.median([r["scores"][shape][1] for r in rows]))
        improved = sum(1 for r in rows if r["scores"][shape][0] < r["scores"]["pose"][0])
        summary[shape] = {"median_deg": median, "p95_deg": p95, "improved_over_pose": improved}
        print(
            f"{shape:22s} {median:8.2f} {p95:8.2f} {1 - median / pose_median:8.0%} "
            f"{improved:6d}/{len(rows)}"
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
