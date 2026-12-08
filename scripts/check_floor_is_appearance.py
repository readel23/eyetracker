"""The same head position, twice, gives different errors. What differs?

Finding 56 narrowed the 0.80 deg floor to something specific and awkward: it
survives at held, essentially stationary head positions, so it is not latency,
and it is what a model of head position cannot predict, so it is not position.
The head is in the same place and the estimate is somewhere else.

The only other thing that changes is the image. The network sees a face, not a
pose, and at one head position the face still varies -- eyelid, pupil size, the
light moving across it, the crop landing a pixel differently.

That is testable without any new recording, because the network's own 512-value
appearance embedding is stored for every frame of the stage. If the floor is
driven by the image, the embedding should predict it. If the embedding cannot,
the residual is not something the pipeline has any handle on, and averaging is
the only remedy.

The trap here is capacity. Five hundred and twelve predictors against a few
hundred frames will fit anything, so three guards are used together:

  held-out blocks    as before, contiguous, so temporally correlated noise
                     does not sit on both sides of the split. `--split leg`
                     instead holds out whole legs, which asks a harder and more
                     useful question: does the correction survive a head
                     position the calibration never visited
  a fixed budget     the embedding is reduced to a few components computed on
                     the training blocks only, never on the frames being scored
  a shuffled control the same pipeline with the embedding rows permuted, which
                     destroys the correspondence while keeping every dimension
                     and every ounce of capacity

A real effect beats its own shuffled control. Anything that does not is the
model fitting itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.calibration.features import APPEARANCE_FEATURE_NAMES, FEATURE_NAMES
from scripts.check_pose_gain_law import session_frames
from scripts.check_pose_model_ceiling import blocks, predict_neighbours, scale_pose
from scripts.check_sixdof_leak import RUNS, load_run

APPEARANCE_START = len(FEATURE_NAMES) - len(APPEARANCE_FEATURE_NAMES)
NEIGHBOURS = 25
FOLDS = 3
COMPONENTS = 12


def components(train: np.ndarray, every: np.ndarray, count: int) -> np.ndarray:
    """Project the embedding onto directions found on the training frames only."""
    centre = train.mean(axis=0)
    _, _, basis = np.linalg.svd(train - centre, full_matrices=False)
    taken = basis[: min(count, basis.shape[0])]
    projected = (every - centre) @ taken.T
    spread = np.percentile(np.abs(projected), 90, axis=0)
    spread[spread < 1e-9] = 1.0
    return projected / spread


def fit_linear(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    ridge = 1e-2 * np.trace(matrix.T @ matrix) / matrix.shape[1]
    return np.linalg.solve(matrix.T @ matrix + ridge * np.eye(matrix.shape[1]), matrix.T @ target)


def score(residual: np.ndarray) -> tuple[float, float]:
    size = np.hypot(*residual.T)
    return float(np.median(size)), float(np.percentile(size, 95))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--block", type=int, default=30)
    parser.add_argument("--components", type=int, default=COMPONENTS)
    parser.add_argument(
        "--split",
        choices=("block", "leg"),
        default="block",
        help="block: interpolate within the poses seen. leg: extrapolate to poses held out",
    )
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    import scripts.check_pose_model_ceiling as ceiling

    ceiling.BLOCK = arguments.block

    generator = np.random.default_rng(20260907)
    shapes = ("none", "pose", "pose+appearance", "pose+shuffled")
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

        residual = frames["residual"]
        pose = scale_pose(frames["pose"])
        appearance = frames["features"][:, APPEARANCE_START:]
        if not np.all(np.isfinite(appearance)) or np.allclose(appearance, 0.0):
            continue
        shuffled = appearance[generator.permutation(len(appearance))]
        if arguments.split == "block":
            assignment = blocks(len(residual)) % FOLDS
        else:
            # Whole legs to a fold, so a held-out fold contains head positions
            # no training frame visited. Legs are dealt round-robin in a fixed
            # order rather than at random, so opposite legs of one axis do not
            # both land in the same fold and make the split easy.
            order = sorted(set(frames["steps"].tolist()))
            if len(order) < FOLDS * 2:
                continue
            fold_of = {leg: index % FOLDS for index, leg in enumerate(order)}
            assignment = np.asarray([fold_of[leg] for leg in frames["steps"]])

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
        for label, source in (("pose+appearance", appearance), ("pose+shuffled", shuffled)):
            corrected = after_pose.copy()
            for fold in range(FOLDS):
                test = assignment == fold
                train = ~test
                if train.sum() < 40 or test.sum() < 5:
                    continue
                projected = components(source[train], source, arguments.components)
                matrix = np.column_stack([projected, np.ones(len(projected))])
                coefficients = fit_linear(matrix[train], after_pose[train])
                corrected[test] = after_pose[test] - matrix[test] @ coefficients
            scores[label] = corrected

        rows.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "frames": len(residual),
                "scores": {name: score(value) for name, value in scores.items()},
            }
        )

    if len(rows) < 6:
        print(f"only {len(rows)} usable sessions")
        return 1

    print(
        f"{len(rows)} sessions, {arguments.ray} ray, blocks of {arguments.block} frames, "
        f"{arguments.components} embedding components\n"
    )
    print(f"{'session':14s} " + " ".join(f"{shape:>15s}" for shape in shapes))
    for row in rows:
        print(
            f"{row['name']:14s} "
            + " ".join(
                f"{row['scores'][shape][0]:7.2f}/{row['scores'][shape][1]:7.2f}" for shape in shapes
            )
        )

    print("\npooled, degrees of gaze error at held head positions")
    print(
        f"{'predictors':18s} {'median':>8s} {'P95':>8s} {'vs pose':>9s} {'improved on pose':>18s}"
    )
    summary = {}
    pose_median = float(np.median([r["scores"]["pose"][0] for r in rows]))
    for shape in shapes:
        median = float(np.median([r["scores"][shape][0] for r in rows]))
        p95 = float(np.median([r["scores"][shape][1] for r in rows]))
        improved = sum(1 for r in rows if r["scores"][shape][0] < r["scores"]["pose"][0])
        summary[shape] = {"median_deg": median, "p95_deg": p95, "improved_over_pose": improved}
        print(
            f"{shape:18s} {median:8.2f} {p95:8.2f} {1 - median / pose_median:8.0%} "
            f"{improved:12d}/{len(rows)}"
        )

    beats_control = sum(
        1 for r in rows if r["scores"]["pose+appearance"][0] < r["scores"]["pose+shuffled"][0]
    )
    print(
        f"\nthe real embedding beats its shuffled control in {beats_control}/{len(rows)} sessions"
    )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "components": arguments.components,
                    "sessions": rows,
                    "summary": summary,
                    "beats_control": beats_control,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
