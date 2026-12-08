"""Was the local pose model reading the head, or reading the clock?

Finding 52 credited head position with explaining half the head-motion error,
on the strength of a local interpolator that beat every global shape and
improved every session. Finding 53 then found that the same model transfers to
no other session, not even one recorded five minutes later, and that neither
elapsed time nor the session's re-estimated geometry explains why.

A model that works perfectly inside a recording and not at all outside it is
the signature of a confound rather than a mechanism, and this stage has an
obvious one. Its legs run in a fixed order over some minutes: centre, then
left, right, up, down, the tilts, the shifts, near and far. Head position and
elapsed time therefore move together. If the estimate drifts slowly during the
stage -- exposure settling, posture, the user tiring of holding a fixation --
then an interpolator given head position can reach that drift through the
correlation, score well on held-out blocks of the same recording, and carry
nothing to the next one, because the next recording's drift is its own.

So the same held-out protocol is run with the predictors swapped:

  pose     the six head axes, as in Finding 52
  clock    frame index alone, which knows nothing about the head
  both     the six axes and the clock together

If the clock alone matches pose, Finding 52 was measuring drift and its
headroom claim is wrong. If pose clearly beats the clock, the finding stands
and the transfer failure needs a different explanation.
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


def scale_clock(clock: np.ndarray) -> np.ndarray:
    """The clock in the same units the scaled pose axes use, so distances mix."""
    spread = float(np.percentile(np.abs(clock - clock.mean()), 90))
    return ((clock - clock.mean()) / max(spread, 1e-9)).reshape(-1, 1)


def held_out(features: np.ndarray, residual: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    prediction = np.zeros_like(residual)
    for fold in range(FOLDS):
        test = assignment == fold
        train = ~test
        if train.sum() < 40 or test.sum() < 5:
            continue
        prediction[test] = predict_neighbours(
            features[train], residual[train], features[test], NEIGHBOURS
        )
    return prediction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--block", type=int, default=30)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    import scripts.check_pose_model_ceiling as ceiling

    ceiling.BLOCK = arguments.block

    shapes = ("none", "clock", "pose", "both")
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
        clock = scale_clock(frames["elapsed"])
        assignment = blocks(len(residual)) % FOLDS
        scores = {"none": residual}
        scores["clock"] = residual - held_out(clock, residual, assignment)
        scores["pose"] = residual - held_out(pose, residual, assignment)
        scores["both"] = residual - held_out(np.column_stack([pose, clock]), residual, assignment)
        rows.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "frames": len(residual),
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

    print(
        f"{len(rows)} sessions, {arguments.ray} ray, held-out blocks of {arguments.block} frames\n"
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
        f"{'predictors':12s} {'median':>8s} {'P95':>8s} {'median gain':>12s} {'P95 gain':>10s} "
        f"{'sessions improved':>18s}"
    )
    baseline = float(np.median([r["scores"]["none"][0] for r in rows]))
    baseline_p95 = float(np.median([r["scores"]["none"][1] for r in rows]))
    summary = {}
    for shape in shapes:
        median = float(np.median([r["scores"][shape][0] for r in rows]))
        p95 = float(np.median([r["scores"][shape][1] for r in rows]))
        improved = sum(1 for r in rows if r["scores"][shape][0] < r["scores"]["none"][0])
        summary[shape] = {"median_deg": median, "p95_deg": p95, "improved": improved}
        print(
            f"{shape:12s} {median:8.2f} {p95:8.2f} {1 - median / baseline:11.0%} "
            f"{1 - p95 / baseline_p95:9.0%} {improved:12d}/{len(rows)}"
        )

    pose_wins = sum(1 for r in rows if r["scores"]["pose"][0] < r["scores"]["clock"][0])
    print(f"\npose beats the clock in {pose_wins}/{len(rows)} sessions")

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "block": arguments.block,
                    "sessions": rows,
                    "summary": summary,
                    "pose_beats_clock": pose_wins,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
