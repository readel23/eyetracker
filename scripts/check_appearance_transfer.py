"""Does the appearance-based correction survive into another session?

Two facts sit next to each other and point opposite ways.

A local model of head position removes half the head-motion error inside a
session and almost nothing in the next one (Finding 53). The network's own
appearance embedding removes a further fifth on top of it, and unlike the pose
model it keeps working on head positions the training frames never visited: at
whole-leg splits it improves 20 of 23 sessions while the pose model manages
10%.

Generalising across pose is not the same as generalising across sessions, and
only the second one ships. This holds out an entire session, fits on the
others, and scores on the held-out one, so the correction is asked the question
a product asks: you were fitted on someone's earlier recordings, here is a new
one.

  none          the head-motion error as recorded
  pose          the local pose model carried across, Finding 53's 18%
  appearance    embedding components, fitted on the other sessions
  both          appearance on top of the transferred pose model
  orthogonal    appearance with everything a linear function of the six
                measured head axes could predict removed from it first. The
                embedding is known to encode head pose implicitly, so without
                this the result could simply be a better-conditioned pose model
  shuffled      the same appearance fit with the training rows permuted, so the
                correspondence between an image and its error is destroyed
                while every dimension and all the capacity remain

The embedding basis is computed on the training sessions only. Every session
contributes equally to it regardless of length, so one long recording cannot
define the basis for the rest.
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
from scripts.check_pose_model_ceiling import scale_pose
from scripts.check_pose_transfer_mechanism import predict
from scripts.check_sixdof_leak import RUNS, load_run

APPEARANCE_START = len(FEATURE_NAMES) - len(APPEARANCE_FEATURE_NAMES)
NEIGHBOURS = 25


def basis_of(train: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    centre = train.mean(axis=0)
    _, _, directions = np.linalg.svd(train - centre, full_matrices=False)
    return centre, directions[: min(count, directions.shape[0])]


def project(source: np.ndarray, centre: np.ndarray, directions: np.ndarray) -> np.ndarray:
    return (source - centre) @ directions.T


def fit_linear(matrix: np.ndarray, target: np.ndarray, strength: float) -> np.ndarray:
    ridge = strength * np.trace(matrix.T @ matrix) / matrix.shape[1]
    return np.linalg.solve(matrix.T @ matrix + ridge * np.eye(matrix.shape[1]), matrix.T @ target)


def score(residual: np.ndarray) -> tuple[float, float]:
    size = np.hypot(*residual.T)
    return float(np.median(size)), float(np.percentile(size, 95))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--components", type=int, default=60)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    sessions: list[dict] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        frames = session_frames(run, arguments.ray)
        if frames is None or len(frames["pose"]) < 200:
            continue
        appearance = frames["features"][:, APPEARANCE_START:]
        if not np.all(np.isfinite(appearance)) or np.allclose(appearance, 0.0):
            continue
        sessions.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "scaled": scale_pose(frames["pose"]),
                "residual": frames["residual"],
                "appearance": appearance,
            }
        )

    if len(sessions) < 8:
        print(f"only {len(sessions)} usable sessions")
        return 1

    print(
        f"{len(sessions)} sessions, {arguments.ray} ray, {arguments.components} components, "
        f"whole sessions held out\n"
    )

    shapes = (
        "none",
        "pose",
        "local-pose",
        "appearance",
        "local-appearance",
        "orthogonal",
        "shuffled",
    )
    rows: list[dict] = []
    print(f"{'session':14s} " + " ".join(f"{shape:>15s}" for shape in shapes))
    for index, target in enumerate(sessions):
        rest = [s for position, s in enumerate(sessions) if position != index]
        # Equal weight per session: subsample each to the shortest, so the fit
        # and the basis are not dominated by whichever recording ran longest.
        shortest = min(len(s["residual"]) for s in rest)
        take = [np.linspace(0, len(s["residual"]) - 1, shortest).astype(int) for s in rest]
        train_pose = np.concatenate([s["scaled"][t] for s, t in zip(rest, take, strict=True)])
        train_residual = np.concatenate([s["residual"][t] for s, t in zip(rest, take, strict=True)])
        train_appearance = np.concatenate(
            [s["appearance"][t] for s, t in zip(rest, take, strict=True)]
        )

        residual = target["residual"]
        scores = {"none": residual}

        after_pose = residual - predict(train_pose, train_residual, target["scaled"], NEIGHBOURS)
        scores["local-pose"] = after_pose
        pose_linear = np.column_stack([train_pose, np.ones(len(train_pose))])
        scores["pose"] = residual - np.column_stack(
            [target["scaled"], np.ones(len(target["scaled"]))]
        ) @ fit_linear(pose_linear, train_residual, arguments.ridge)

        centre, directions = basis_of(train_appearance, arguments.components)
        train_matrix = np.column_stack(
            [project(train_appearance, centre, directions), np.ones(len(train_appearance))]
        )
        test_matrix = np.column_stack(
            [
                project(target["appearance"], centre, directions),
                np.ones(len(target["appearance"])),
            ]
        )
        scale = np.percentile(np.abs(train_matrix[:, :-1]), 90, axis=0)
        scale[scale < 1e-9] = 1.0
        train_matrix[:, :-1] /= scale
        test_matrix[:, :-1] /= scale

        coefficients = fit_linear(train_matrix, train_residual, arguments.ridge)
        scores["appearance"] = residual - test_matrix @ coefficients

        # The same local shape as the pose model, but in the coordinate the
        # network computes for itself rather than the one solvePnP measures.
        scores["local-appearance"] = residual - predict(
            train_matrix[:, :-1], train_residual, test_matrix[:, :-1], NEIGHBOURS
        )

        # Strip the part of the embedding that measured head pose explains, so
        # what is left cannot be pose wearing a different coat.
        pose_train = np.column_stack([train_pose, np.ones(len(train_pose))])
        pose_test = np.column_stack([target["scaled"], np.ones(len(target["scaled"]))])
        weights = fit_linear(pose_train, train_matrix[:, :-1], 1e-6)
        orthogonal_train = np.column_stack(
            [train_matrix[:, :-1] - pose_train @ weights, np.ones(len(train_matrix))]
        )
        orthogonal_test = np.column_stack(
            [test_matrix[:, :-1] - pose_test @ weights, np.ones(len(test_matrix))]
        )
        coefficients = fit_linear(orthogonal_train, train_residual, arguments.ridge)
        scores["orthogonal"] = residual - orthogonal_test @ coefficients

        permuted = np.random.default_rng(20260907).permutation(len(train_residual))
        coefficients = fit_linear(train_matrix[permuted], train_residual, arguments.ridge)
        scores["shuffled"] = residual - test_matrix @ coefficients

        rows.append(
            {
                "name": target["name"],
                "frames": len(residual),
                "scores": {name: score(value) for name, value in scores.items()},
            }
        )
        print(
            f"{target['name']:14s} "
            + " ".join(
                f"{rows[-1]['scores'][shape][0]:7.2f}/{rows[-1]['scores'][shape][1]:7.2f}"
                for shape in shapes
            )
        )

    print("\npooled, degrees of gaze error during head motion, whole sessions held out")
    print(f"{'shape':12s} {'median':>8s} {'P95':>8s} {'median gain':>12s} {'improved':>10s}")
    baseline = float(np.median([r["scores"]["none"][0] for r in rows]))
    summary = {}
    for shape in shapes:
        median = float(np.median([r["scores"][shape][0] for r in rows]))
        p95 = float(np.median([r["scores"][shape][1] for r in rows]))
        improved = sum(1 for r in rows if r["scores"][shape][0] < r["scores"]["none"][0])
        summary[shape] = {"median_deg": median, "p95_deg": p95, "improved": improved}
        print(
            f"{shape:12s} {median:8.2f} {p95:8.2f} {1 - median / baseline:11.0%} "
            f"{improved:6d}/{len(rows)}"
        )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "components": arguments.components,
                    "sessions": rows,
                    "summary": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
