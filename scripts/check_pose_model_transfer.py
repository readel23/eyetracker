"""Does a local pose correction survive being carried into another session?

Finding 52 measured a floor: local interpolation over the observed head
positions halves the head-motion error, and two different starting points land
on the same 0.80 deg. That was measured within each session, fitting on some of
its temporal blocks and scoring on others. A product cannot do that. It fits
during calibration and then has to be right for the rest of the sitting, and
ideally for the next one.

So the floor is only reachable if the local response is a property of the
person and the rig rather than of the afternoon. This tests it the honest way:
hold one session out entirely, fit on the others, and score on the held-out
session's frames.

Four things are compared on identical frames:

  none        the head-motion error as recorded
  linear      the shared linear law, already known to be worth 11% and 43%
  transfer    local interpolation over every other session's frames pooled
  nearest     the same, but fitted only on the session recorded closest in
              time, which is the question a product actually faces: does the
              calibration you did earlier still describe you now
  sameday     the same, restricted to other sessions from the same calendar day
  own         local interpolation fitted on the held-out session's own blocks,
              the within-session ceiling from Finding 52

`transfer` beating `linear` means the shape is worth carrying across sessions.
`transfer` approaching `own` means the response is stable enough to ship. A
`transfer` that lands near `none` means the response is real but personal to
each sitting, and the only way to have it is to measure it every time.

Pose axes mix degrees and millimetres, so distances are taken in units of each
session's own spread. That is a per-session adjustment, but it uses only head
positions, never the gaze error, so it is available in production the moment
the head has moved -- no targets and no labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pose_gain_law import apply, fit_shared, session_frames
from scripts.check_pose_model_ceiling import blocks, predict_neighbours, scale_pose
from scripts.check_sixdof_leak import RUNS, load_run

NEIGHBOURS = 25


def magnitude(residual: np.ndarray) -> tuple[float, float]:
    size = np.hypot(*residual.T)
    return float(np.median(size)), float(np.percentile(size, 95))


def own_prediction(session: dict, folds: int = 3) -> np.ndarray:
    """The within-session ceiling, recomputed here on the same frames."""
    scaled = scale_pose(session["pose"])
    assignment = blocks(len(scaled)) % folds
    prediction = np.zeros_like(session["residual"])
    for fold in range(folds):
        test = assignment == fold
        train = ~test
        if train.sum() < 40 or test.sum() < 5:
            continue
        prediction[test] = predict_neighbours(
            scaled[train], session["residual"][train], scaled[test], NEIGHBOURS
        )
    return prediction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--neighbours", type=int, default=NEIGHBOURS)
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
        if frames is None or len(frames["pose"]) < 120:
            continue
        frames["name"] = run["name"][len("calibration-") : len("calibration-") + 13]
        frames["day"] = frames["name"][:8]
        frames["stamp"] = frames["name"]
        frames["scaled"] = scale_pose(frames["pose"])
        sessions.append(frames)

    if len(sessions) < 8:
        print(f"only {len(sessions)} usable sessions")
        return 1

    print(
        f"{len(sessions)} sessions, {arguments.ray} ray, "
        f"{sum(len(s['pose']) for s in sessions)} centre-fixation frames, "
        f"{arguments.neighbours} neighbours\n"
    )

    shapes = ("none", "linear", "transfer", "sameday", "nearest", "own")
    print(f"{'session':14s} {'frames':>6s} " + " ".join(f"{shape:>13s}" for shape in shapes))
    rows: list[dict] = []
    for index, target in enumerate(sessions):
        rest = [s for position, s in enumerate(sessions) if position != index]
        pooled_pose = np.concatenate([s["scaled"] for s in rest])
        pooled_residual = np.concatenate([s["residual"] for s in rest])

        scores = {"none": magnitude(target["residual"])}
        linear = fit_shared(rest, "linear")
        scores["linear"] = magnitude(target["residual"] - apply(linear, target["pose"]))
        transfer = predict_neighbours(
            pooled_pose, pooled_residual, target["scaled"], arguments.neighbours
        )
        scores["transfer"] = magnitude(target["residual"] - transfer)

        # Same day, and the single nearest session in time. Both answer a
        # narrower and more useful question than pooling six weeks of runs
        # recorded through several different versions of the pipeline.
        for label, subset in (
            ("sameday", [s for s in rest if s["day"] == target["day"]]),
            (
                "nearest",
                sorted(
                    rest,
                    key=lambda s: abs(
                        int(s["stamp"].replace("-", "")) - int(target["stamp"].replace("-", ""))
                    ),
                )[:1],
            ),
        ):
            if not subset:
                scores[label] = scores["none"]
                continue
            prediction = predict_neighbours(
                np.concatenate([s["scaled"] for s in subset]),
                np.concatenate([s["residual"] for s in subset]),
                target["scaled"],
                arguments.neighbours,
            )
            scores[label] = magnitude(target["residual"] - prediction)

        scores["own"] = magnitude(target["residual"] - own_prediction(target))

        rows.append({"name": target["name"], "frames": len(target["pose"]), "scores": scores})
        print(
            f"{target['name']:14s} {len(target['pose']):6d} "
            + " ".join(f"{scores[shape][0]:6.2f}/{scores[shape][1]:6.2f}" for shape in shapes)
        )

    print("\npooled, degrees of gaze error during head motion")
    print(
        f"{'shape':10s} {'median':>8s} {'P95':>8s} {'median gain':>12s} {'P95 gain':>10s} "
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
            f"{shape:10s} {median:8.2f} {p95:8.2f} {1 - median / baseline:11.0%} "
            f"{1 - p95 / baseline_p95:9.0%} {improved:12d}/{len(rows)}"
        )

    captured = (baseline - summary["transfer"]["median_deg"]) / max(
        baseline - summary["own"]["median_deg"], 1e-9
    )
    print(
        f"\ncarrying the model across sessions captures {captured:.0%} of what "
        f"fitting it inside the session achieves"
    )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "neighbours": arguments.neighbours,
                    "sessions": rows,
                    "summary": summary,
                    "transfer_share_of_ceiling": captured,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
