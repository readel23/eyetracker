"""Can iris geometry supply the fast component the network gets wrong?

The two available gaze sensors fail in opposite ways, measured on held-out
targets:

    network     44 px accurate, 37 px of within-fixation jitter
    geometry   350 px accurate, 29 px of jitter

The network knows where the user is looking and cannot hold still; the
landmark geometry holds still and does not know where the user is looking.
That is the classic case for a complementary filter -- take the slow
component from the accurate sensor and the fast component from the steady
one:

    fused = lowpass(network) + gain * (geometry - lowpass(geometry))

Both low-passes are causal, because a live pipeline cannot see the future,
and both use the same window so the two halves meet cleanly. Geometry's
terrible absolute accuracy is removed by its own high-pass and never reaches
the output; only its *changes* do.

Plain low-passing of the network is included as the control that matters. If
fusion merely matches it, the geometry adds nothing and a filter would have
done -- and Finding 9 already measured that plain averaging hits a 12.5%
ceiling because the network's noise is correlated over 250-300 ms.

Both accuracy and jitter are reported. They are not independent here: Finding
36 showed the per-target median is itself driven by the wander, because 1.2 s
does not average out noise that slow, so a real reduction in jitter should
pull the median error down with it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from check_iris_geometry_gaze import GEOMETRY, RIDGE_GRID, choose_ridge, design, fit_ridge
from replay_dataset import load_phase_arrays

from eyetracker.calibration.ray_model import stabilized_screen_factories

WINDOWS = (1, 5, 9, 15)
GAINS = (0.0, 0.5, 1.0)


def ordered_indices(dataset: Path, phase: str):
    """Row order within each target, which is capture order and therefore time."""
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if (row.get("phase") or "") == phase]
    groups: dict[tuple[float, float], list[int]] = {}
    for index, row in enumerate(rows):
        key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
        groups.setdefault(key, []).append(index)
    return groups


def causal_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    out = np.empty_like(values)
    for index in range(len(values)):
        out[index] = values[max(0, index - window + 1) : index + 1].mean(axis=0)
    return out


def summarize(points_by_target):
    errors, spreads = [], []
    for key, points in points_by_target.items():
        values = np.asarray(points, dtype=np.float64)
        if len(values) < 8:
            continue
        centre = np.median(values, axis=0)
        errors.append(float(np.hypot(*(centre - np.asarray(key)))))
        deviation = np.median(np.abs(values - centre), axis=0) * 1.4826
        spreads.append(float(np.hypot(*deviation)))
    if not errors:
        return float("nan"), float("nan")
    return float(np.median(errors)), float(np.median(spreads))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--family", default="ray-appearance-20")
    arguments = parser.parse_args()

    phases = load_phase_arrays(arguments.dataset)
    train_features, train_targets, _ = phases["calibration"]

    network = stabilized_screen_factories()[arguments.family]()
    network.fit(train_features, train_targets, np.ones(len(train_features)))

    values = train_features[:, GEOMETRY]
    mean = values.mean(axis=0)
    scale = np.where(values.std(axis=0) < 1e-9, 1.0, values.std(axis=0))
    strength, _ = choose_ridge((values - mean) / scale, train_targets, RIDGE_GRID)
    geometry = fit_ridge((values - mean) / scale, train_targets, strength)

    print(f"{arguments.dataset.name}   network {arguments.family}, geometry ridge {strength:.0f}")
    for phase in ("still", "motion"):
        features, _, _ = phases[phase]
        groups = ordered_indices(arguments.dataset, phase)
        network_points = np.asarray(
            [network.predict(feature) for feature in features], dtype=np.float64
        )
        geometry_points = design((features[:, GEOMETRY] - mean) / scale) @ geometry

        print(f"\n  {phase}")
        print(f"    {'window':>7s}{'gain':>7s}{'error':>9s}{'jitter':>9s}")
        for window in WINDOWS:
            for gain in GAINS:
                if window == 1 and gain != 0.0:
                    continue
                fused: dict[tuple[float, float], list] = {}
                for key, indices in groups.items():
                    order = np.asarray(indices)
                    if len(order) < 8:
                        continue
                    slow = causal_mean(network_points[order], window)
                    fast = geometry_points[order] - causal_mean(geometry_points[order], window)
                    fused[key] = list(slow + gain * fast)
                error, jitter = summarize(fused)
                label = "raw" if window == 1 else f"{window}"
                print(f"    {label:>7s}{gain:7.1f}{error:9.1f}{jitter:9.1f}")
    print(
        "\n  gain 0 is plain causal smoothing of the network, the control."
        "\n  A gain that beats it at the same window means the landmark"
        "\n  geometry carried fast information the network did not."
    )


if __name__ == "__main__":
    main()
