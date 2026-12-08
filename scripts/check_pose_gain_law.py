"""Is the head-motion error a law, or is it noise that must be refitted daily?

`check_sixdof_leak.py` establishes the size: the uncorrected estimate loses
about half a degree of accuracy for every degree the head turns, measured
against a physically known target the user is holding a fixation on.

Size alone does not say what to do about it. A response that is the same in
every session is a property of the estimator and can be cancelled once, in the
shipped code, for every user. A response that changes from session to session
has to be measured again each time, which is what the current calibration does
and why head motion still costs what it costs.

This separates those two cases the only way that settles it: fit the response
on every session except one, apply it to the session that was held out, and
report what fraction of that session's head-motion error it removes. A law
generalises to a session it never saw. Session noise does not.

Three shapes are compared, each fitted the same way:

  scalar     one number per axis, the same for every session
  linear     slope and offset per axis, still shared across sessions
  session    the same linear shape but fitted on the held-out session itself,
             which is the ceiling any shared correction is competing against

The centre-fixation legs are the only frames used, because they are the only
frames where the true gaze direction is known independently of the estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_sixdof_leak import AXES, RUNS, load_run

# Both components of the gaze error are regressed on all six head axes rather
# than on a hand-picked pairing. Turning the head does not only move the
# estimate sideways, and choosing the pairings in advance would decide the
# answer before measuring it.
TERMS = tuple(f"{axis}.{'h' if component == 0 else 'v'}" for component in (0, 1) for axis in AXES)


def session_frames(run: dict, ray: str) -> dict | None:
    """Centre-fixation frames, with the still-head anchor already removed."""
    centre = run["steps"] == "center"
    if centre.sum() < 20:
        return None
    error = run["errors"][ray]
    anchor_error = np.median(error[centre], axis=0)
    anchor_pose = np.median(run["pose"][centre], axis=0)
    residual = error - anchor_error
    pose = run["pose"] - anchor_pose
    # Excursions beyond what a person does at a desk are almost always a broken
    # pose solve rather than a real head position, and one of them would set
    # the slope for a whole session.
    plausible = (
        (np.abs(pose[:, AXES.index("yaw")]) < 45)
        & (np.abs(pose[:, AXES.index("pitch")]) < 35)
        & (np.abs(pose[:, AXES.index("roll")]) < 35)
        & (np.abs(pose[:, AXES.index("x")]) < 250)
        & (np.abs(pose[:, AXES.index("y")]) < 250)
        & (np.abs(pose[:, AXES.index("z")]) < 300)
        & (np.abs(residual).max(axis=1) < 25)
    )
    if plausible.sum() < 60:
        return None
    # A clock for the stage. The recorded wall-clock stamps are finite on only
    # about 5% of frames, but those few are monotone in storage order, which
    # confirms the arrays are in capture order -- so the frame index is a valid
    # monotone clock and is used instead.
    elapsed = np.arange(len(run["pose"]), dtype=np.float64)
    return {
        "pose": pose[plausible],
        "residual": residual[plausible],
        "steps": run["steps"][plausible],
        "elapsed": elapsed[plausible],
        "features": run["features"][plausible],
    }


def design(pose: np.ndarray) -> np.ndarray:
    """One column per head axis, in the units that axis is measured in."""
    return np.column_stack([pose[:, AXES.index(axis)] for axis in AXES])


def fit_shared(sessions: list[dict], shape: str) -> np.ndarray:
    """Fit one correction over several sessions pooled together.

    Each session contributes equally regardless of how many frames it recorded,
    so a single long session cannot become the law.
    """
    columns = len(AXES)
    normal = np.zeros((columns + 1, columns + 1))
    moment = np.zeros((columns + 1, 2))
    for session in sessions:
        pose = session["pose"]
        matrix = np.column_stack([design(pose), np.ones(len(pose))])
        if shape == "scalar":
            matrix[:, -1] = 0.0  # no free offset: a pose-independent shift is
            # exactly what personal calibration already removes
        weight = 1.0 / len(pose)
        normal += weight * (matrix.T @ matrix)
        moment += weight * (matrix.T @ session["residual"])
    # Ridge on the shared fit only, small relative to the pooled scale, so a
    # near-degenerate axis returns roughly zero instead of a large number.
    normal += 1e-6 * np.trace(normal) / (columns + 1) * np.eye(columns + 1)
    return np.linalg.solve(normal, moment)


def apply(coefficients: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """The error this correction predicts for each frame's head position."""
    return np.column_stack([design(pose), np.ones(len(pose))]) @ coefficients


def magnitude(residual: np.ndarray) -> tuple[float, float]:
    size = np.hypot(*residual.T)
    return float(np.median(size)), float(np.percentile(size, 95))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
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
        if frames is None:
            continue
        frames["name"] = run["name"][len("calibration-") : len("calibration-") + 13]
        sessions.append(frames)

    if len(sessions) < 6:
        print(f"only {len(sessions)} usable sessions; not enough to hold one out")
        return 1

    print(
        f"{len(sessions)} sessions, {arguments.ray} ray, "
        f"{sum(len(s['pose']) for s in sessions)} centre-fixation frames\n"
    )

    print(
        "per-session response, fitted on that session alone "
        "(degrees of error per degree, or per millimetre, of head motion)"
    )
    print(f"{'session':14s} {'frames':>6s} " + " ".join(f"{term:>9s}" for term in TERMS))
    own_fits = []
    for session in sessions:
        coefficients = fit_shared([session], "linear")
        own_fits.append(coefficients)
        cells = " ".join(
            f"{coefficients[AXES.index(term.split('.')[0]), 0 if term.endswith('h') else 1]:9.3f}"
            for term in TERMS
        )
        print(f"{session['name']:14s} {len(session['pose']):6d} " + cells)

    stacked = np.stack(own_fits)
    print("\nagreement of those per-session responses")
    print(f"{'term':10s} {'median':>9s} {'p25':>9s} {'p75':>9s} {'sign agrees':>12s}")
    per_term: dict[str, np.ndarray] = {}
    for term in TERMS:
        axis, suffix = term.split(".")
        values = stacked[:, AXES.index(axis), 0 if suffix == "h" else 1]
        per_term[term] = values
        median = float(np.median(values))
        share = float(np.mean(np.sign(values) == np.sign(median)))
        print(
            f"{term:10s} {median:9.3f} {np.percentile(values, 25):9.3f} "
            f"{np.percentile(values, 75):9.3f} {share:11.0%}"
        )

    print("\nheld-out test: fit on every other session, score on this one")
    print(f"{'session':14s} {'none':>13s} {'scalar':>13s} {'linear':>13s} {'session':>13s}")
    results: dict[str, list] = {"none": [], "scalar": [], "linear": [], "session": []}
    for held_out in range(len(sessions)):
        rest = [s for index, s in enumerate(sessions) if index != held_out]
        target = sessions[held_out]
        row = {"none": magnitude(target["residual"])}
        for shape in ("scalar", "linear"):
            coefficients = fit_shared(rest, shape)
            row[shape] = magnitude(target["residual"] - apply(coefficients, target["pose"]))
        own = fit_shared([target], "linear")
        row["session"] = magnitude(target["residual"] - apply(own, target["pose"]))
        for key, value in row.items():
            results[key].append(value)
        print(
            f"{target['name']:14s} "
            + " ".join(
                f"{row[key][0]:6.2f}/{row[key][1]:6.2f}"
                for key in ("none", "scalar", "linear", "session")
            )
        )

    print("\npooled over held-out sessions (median / P95 of gaze error, degrees)")
    print(f"{'correction':10s} {'median':>8s} {'P95':>8s} {'median gain':>12s} {'P95 gain':>10s}")
    baseline = np.median([value[0] for value in results["none"]])
    baseline_p95 = np.median([value[1] for value in results["none"]])
    summary = {}
    for key in ("none", "scalar", "linear", "session"):
        median = float(np.median([value[0] for value in results[key]]))
        p95 = float(np.median([value[1] for value in results[key]]))
        summary[key] = {"median_deg": median, "p95_deg": p95}
        print(
            f"{key:10s} {median:8.2f} {p95:8.2f} "
            f"{1 - median / baseline:11.0%} {1 - p95 / baseline_p95:9.0%}"
        )

    wins = sum(
        1
        for index in range(len(sessions))
        if results["linear"][index][0] < results["none"][index][0]
    )
    print(f"\nthe shared linear correction improves {wins}/{len(sessions)} held-out sessions")

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "sessions": [s["name"] for s in sessions],
                    "per_session_terms": {
                        term: values.tolist() for term, values in per_term.items()
                    },
                    "held_out": {
                        key: [list(value) for value in values] for key, values in results.items()
                    },
                    "summary": summary,
                    "linear_wins": wins,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
