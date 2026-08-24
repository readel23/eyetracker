"""Does an offline replay of a phased dataset reproduce the live session?

This is the gate everything else has to pass through. Finding 34 established
that the previous offline proxy was not merely noisy but actively
misleading: it endorsed two changes that live sessions then contradicted,
because it could only fit one constant rotation below the pose while the
real pipeline fits a whole screen model there, on features derived from the
pose.

A phased dataset can do the real thing. `calibration` is the training pass,
`still` and `motion` are held-out passes on a different grid, so fitting on
the first and scoring on the others mirrors exactly what the live
calibration and its two benchmark runs do.

Every frame's `calibration_features` were computed by the live pipeline and
stored, so this baseline needs no re-inference at all: it re-fits the shipped
screen-model family on the training pass and scores it on the other two. That
makes it fast, and it isolates the question being asked here, which is
whether the replay lands where the live session landed. Re-inference is only
needed once something *upstream* of the features is being changed, and there
is no point paying for it until the baseline is trusted.

Pass the live session's own numbers to compare against:

    python scripts/replay_dataset.py <dataset> --still 31.9 --motion 87.7
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.features import FEATURE_NAMES
from eyetracker.calibration.pose_model import _REGULARIZATION_STRENGTH_ORDER_1
from eyetracker.calibration.ray_model import stabilized_screen_factories

POSE_INDICES = [FEATURE_NAMES.index(name) for name in ("head_yaw", "head_pitch", "head_roll")]
PHASES = ("calibration", "still", "motion")


def load_phase_arrays(dataset: Path):
    """Features, targets and head pose per phase, in capture order."""
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[str, dict[str, list]] = {
        phase: {"features": [], "targets": [], "pose": []} for phase in PHASES
    }
    for row in rows:
        phase = row.get("phase") or "calibration"
        if phase not in grouped:
            continue
        with np.load(dataset / row["features_path"]) as bundle:
            features = np.asarray(bundle["calibration_features"], dtype=np.float64)
        grouped[phase]["features"].append(features)
        grouped[phase]["targets"].append([float(row["target_x"]), float(row["target_y"])])
        grouped[phase]["pose"].append(
            [float(row["head_yaw"]), float(row["head_pitch"]), float(row["head_roll"])]
        )
    return {
        phase: (
            np.asarray(data["features"], dtype=np.float64),
            np.asarray(data["targets"], dtype=np.float64),
            np.asarray(data["pose"], dtype=np.float64),
        )
        for phase, data in grouped.items()
        if data["features"]
    }


def per_target_median(model, features, targets):
    grouped: dict[tuple[float, float], list] = {}
    for feature, target in zip(features, targets, strict=True):
        prediction = np.asarray(model.predict(feature), dtype=np.float64)
        if np.all(np.isfinite(prediction)):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(prediction)
    errors = [
        float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
        for key, points in grouped.items()
        if len(points) >= 3
    ]
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.percentile(errors, 95))


def pose_basis(states):
    """Production's shipped form: linear in each rotation, plus their products.

    basis_order=3 is what the live session used, and matching it matters --
    with only the linear terms the replay lands at 100 px against the live
    88, and with them at 83.
    """
    columns = [np.ones(len(states))]
    columns.extend(states[:, index] for index in range(states.shape[1]))
    columns.extend(
        states[:, first] * states[:, second] for first, second in ((0, 1), (0, 2), (1, 2))
    )
    return np.column_stack(columns)


def scored_with_pose_correction(model, features, targets):
    """Median error after a pose correction fitted on half this pass's targets.

    The live pipeline fits its pose correction on a dedicated stage this
    dataset does not contain, so the replay fits one here instead and holds
    out half the targets to keep the score honest. Interleaving by target
    means both halves span the screen.
    """
    raw = np.asarray([model.predict(feature) for feature in features], dtype=np.float64)
    usable = np.all(np.isfinite(raw), axis=1)
    features, targets, raw = features[usable], targets[usable], raw[usable]
    states = features[:, POSE_INDICES]
    states = states - np.median(states, axis=0)

    keys = sorted({(round(x, 1), round(y, 1)) for x, y in targets})
    half = {key: index % 2 for index, key in enumerate(keys)}
    side = np.asarray([half[(round(x, 1), round(y, 1))] for x, y in targets])

    folds = []
    for holdout in (0, 1):
        train, test = side != holdout, side == holdout
        design = pose_basis(states[train])
        regularization = np.eye(design.shape[1]) * _REGULARIZATION_STRENGTH_ORDER_1
        regularization[0, 0] = 0.0
        coefficients = np.linalg.solve(
            design.T @ design + regularization, design.T @ (targets[train] - raw[train])
        )
        corrected = raw[test] + pose_basis(states[test]) @ coefficients
        grouped: dict[tuple[float, float], list] = {}
        for point, target in zip(corrected, targets[test], strict=True):
            grouped.setdefault((round(target[0], 1), round(target[1], 1)), []).append(point)
        errors = [
            float(np.hypot(*(np.median(np.asarray(points), axis=0) - np.asarray(key))))
            for key, points in grouped.items()
            if len(points) >= 3
        ]
        if errors:
            folds.append(float(np.median(errors)))
    return float(np.mean(folds)) if folds else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--family", default=None, help="screen model family to fit")
    parser.add_argument("--still", type=float, default=None, help="live still median px")
    parser.add_argument("--motion", type=float, default=None, help="live moving median px")
    arguments = parser.parse_args()

    metadata = json.loads((arguments.dataset / "metadata.json").read_text(encoding="utf-8"))
    phases = load_phase_arrays(arguments.dataset)
    missing = [phase for phase in PHASES if phase not in phases]
    if missing:
        raise SystemExit(f"dataset is missing phases: {', '.join(missing)}")

    factories = stabilized_screen_factories()
    family = arguments.family or "ray-appearance-20"
    if family not in factories:
        raise SystemExit(f"unknown family {family}; have {sorted(factories)}")

    features, targets, _ = phases["calibration"]
    model = factories[family]()
    model.fit(features, targets, np.ones(len(features)))

    print(f"{arguments.dataset.name}   family {family}")
    print(f"  written {metadata.get('written_samples')}, dropped {metadata.get('dropped_samples')}")
    print(f"\n  {'pass':<14s}{'frames':>8s}{'yaw':>7s}{'bare':>9s}{'+pose':>9s}{'live':>9s}")
    live = {"still": arguments.still, "motion": arguments.motion}
    for phase in PHASES:
        phase_features, phase_targets, pose = phases[phase]
        median, _ = per_target_median(model, phase_features, phase_targets)
        spread = float(np.percentile(pose[:, 0], 95) - np.percentile(pose[:, 0], 5))
        corrected = (
            float("nan")
            if phase == "calibration"
            else scored_with_pose_correction(model, phase_features, phase_targets)
        )
        expected = live.get(phase)
        print(
            f"  {phase:<14s}{len(phase_features):8d}{spread:7.1f}{median:9.1f}"
            f"{corrected:9.1f}{'' if expected is None else f'{expected:9.1f}'}"
        )
    print(
        "\n  'bare' is the screen model alone; '+pose' adds the head-pose"
        "\n  correction the live pipeline also applies, fitted on half this"
        "\n  pass's targets and scored on the other half. 'calibration' is"
        "\n  in-sample and only a sanity check. The '+pose' column is what has"
        "\n  to land near the live session before this replay is trusted to"
        "\n  judge anything (docs/RESEARCH_LOG.md, Findings 34 and 35)."
    )


if __name__ == "__main__":
    main()
