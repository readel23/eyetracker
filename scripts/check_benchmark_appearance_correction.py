"""Does the embedding correction hold where the user is not looking at the centre?

Finding 59 fitted a linear correction on the appearance embedding, using the
centre-fixation stages of other sessions, and it removed 37% of the median
head-motion error and 72% of the tail on a session it had never seen. Two
limits were recorded with it. Every frame it was fitted and scored on has the
user looking at the screen centre, and every number was taken on the neural ray
rather than the point the user actually sees.

The 25-point benchmark runs answer the first one. They are a different stage,
recorded at a different time, with targets across the whole panel, and they
store the same 540 features and the same neural ray. So the correction can be
fitted entirely on calibration stages -- centre gaze only -- and then asked
about frames where the user is looking anywhere.

That is the honest test of whether the correction learned a property of the
estimator or a property of looking at the middle of the screen. If it learned
the second, it will help at the centre region and hurt at the edges, and the
regional breakdown will say so.

A constant offset is removed from both sides by anchoring each run on its own
median error, because personal calibration absorbs exactly that and crediting
the correction with it would flatter it.

Runs are split by how much the head moved, since a still run has little for a
head-motion correction to do and pooling the two hides which is which.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.calibration.features import APPEARANCE_FEATURE_NAMES, FEATURE_NAMES
from scripts.check_appearance_transfer import basis_of, fit_linear, project
from scripts.check_pose_gain_law import session_frames
from scripts.check_sixdof_leak import (
    RUNS,
    build_monitor,
    load_run,
)
from scripts.check_sixdof_leak import (
    angular_error as ray_angular_error,
)

BENCHMARKS = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
APPEARANCE_START = len(FEATURE_NAMES) - len(APPEARANCE_FEATURE_NAMES)
YAW = FEATURE_NAMES.index("head_yaw")
MOVING_YAW_DEG = 6.0


def load_benchmark(path: Path) -> dict | None:
    """One benchmark run's frames, with each frame's own target."""
    with np.load(path, allow_pickle=True) as data:
        required = {
            "features",
            "targets",
            "neural_raw_gaze_origins",
            "neural_raw_gaze_directions",
            "metadata_json",
        }
        if not required.issubset(set(data.files)):
            return None
        features = np.asarray(data["features"], dtype=np.float64)
        targets = np.asarray(data["targets"], dtype=np.float64)
        origins = np.asarray(data["neural_raw_gaze_origins"], dtype=np.float64)
        directions = np.asarray(data["neural_raw_gaze_directions"], dtype=np.float64)
        regions = (
            np.asarray(data["regions"]).astype(str)
            if "regions" in data.files
            else np.full(len(targets), "unknown")
        )
        metadata = json.loads(str(data["metadata_json"]))
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        return None
    monitor = build_monitor(metadata.get("geometry") or {})
    if monitor is None:
        return None

    errors = np.full((len(targets), 2), np.nan, dtype=np.float64)
    for index, target in enumerate(targets):
        x_mm, y_mm = monitor.pixels_to_millimeters(*target)
        errors[index] = ray_angular_error(
            origins[index : index + 1],
            directions[index : index + 1],
            np.asarray([x_mm, y_mm, 0.0]),
            monitor,
        )[0]
    finite = np.isfinite(errors).all(axis=1) & np.isfinite(features).all(axis=1)
    # A ray that lands a screen away is a failed frame, not a hard case, and
    # one of them would decide a P95.
    finite &= np.abs(errors).max(axis=1) < 25
    if finite.sum() < 100:
        return None
    return {
        "name": path.name[len("benchmark-") : len("benchmark-") + 13],
        "features": features[finite],
        "errors": errors[finite],
        "regions": regions[finite],
        "yaw_spread": float(
            np.percentile(features[finite, YAW], 95) - np.percentile(features[finite, YAW], 5)
        ),
    }


def anchored(errors: np.ndarray) -> np.ndarray:
    return errors - np.median(errors, axis=0)


def score(errors: np.ndarray) -> tuple[float, float]:
    size = np.hypot(*errors.T)
    return float(np.median(size)), float(np.percentile(size, 95))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--benchmarks", type=Path, default=BENCHMARKS)
    parser.add_argument("--components", type=int, default=120)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    # Fit on calibration centre-fixation stages only: centre gaze, head moving.
    train_appearance: list[np.ndarray] = []
    train_residual: list[np.ndarray] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError):
            continue
        if run is None:
            continue
        frames = session_frames(run, "neural")
        if frames is None or len(frames["pose"]) < 200:
            continue
        appearance = frames["features"][:, APPEARANCE_START:]
        if not np.all(np.isfinite(appearance)) or np.allclose(appearance, 0.0):
            continue
        train_appearance.append(appearance)
        train_residual.append(frames["residual"])

    if len(train_appearance) < 10:
        print(f"only {len(train_appearance)} calibration stages to fit on")
        return 1

    shortest = min(len(a) for a in train_appearance)
    take = [np.linspace(0, len(a) - 1, shortest).astype(int) for a in train_appearance]
    pooled_appearance = np.concatenate([a[t] for a, t in zip(train_appearance, take, strict=True)])
    pooled_residual = np.concatenate([r[t] for r, t in zip(train_residual, take, strict=True)])

    centre, directions = basis_of(pooled_appearance, arguments.components)
    matrix = np.column_stack(
        [project(pooled_appearance, centre, directions), np.ones(len(pooled_appearance))]
    )
    scale = np.percentile(np.abs(matrix[:, :-1]), 90, axis=0)
    scale[scale < 1e-9] = 1.0
    matrix[:, :-1] /= scale
    coefficients = fit_linear(matrix, pooled_residual, arguments.ridge)
    permuted = np.random.default_rng(20260907).permutation(len(pooled_residual))
    control = fit_linear(matrix[permuted], pooled_residual, arguments.ridge)

    print(
        f"fitted on {len(train_appearance)} calibration stages "
        f"({len(pooled_residual)} centre-gaze frames), {arguments.components} components\n"
    )

    rows: list[dict] = []
    for path in sorted(arguments.benchmarks.glob("benchmark-*.npz")):
        try:
            run = load_benchmark(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        appearance = run["features"][:, APPEARANCE_START:]
        if not np.all(np.isfinite(appearance)) or np.allclose(appearance, 0.0):
            continue
        test = np.column_stack([project(appearance, centre, directions), np.ones(len(appearance))])
        test[:, :-1] /= scale
        rows.append(
            {
                "name": run["name"],
                "frames": len(appearance),
                "moving": run["yaw_spread"] >= MOVING_YAW_DEG,
                "yaw_spread": run["yaw_spread"],
                "none": score(anchored(run["errors"])),
                "corrected": score(anchored(run["errors"] - test @ coefficients)),
                "shuffled": score(anchored(run["errors"] - test @ control)),
                "regions": {
                    region: (
                        score(anchored(run["errors"])[run["regions"] == region]),
                        score(
                            anchored(run["errors"] - test @ coefficients)[run["regions"] == region]
                        ),
                    )
                    for region in sorted(set(run["regions"].tolist()))
                    if (run["regions"] == region).sum() >= 25
                },
            }
        )

    if len(rows) < 6:
        print(f"only {len(rows)} usable benchmark runs")
        return 1

    print(
        f"{'run':14s} {'yaw':>6s} {'moving':>7s} {'none':>13s} {'corrected':>13s} {'shuffled':>13s}"
    )
    for row in rows:
        print(
            f"{row['name']:14s} {row['yaw_spread']:6.1f} {row['moving']!s:>7s} "
            + " ".join(
                f"{row[key][0]:6.2f}/{row[key][1]:6.2f}"
                for key in ("none", "corrected", "shuffled")
            )
        )

    print("\npooled, angular error of the neural ray against the displayed target")
    print(
        f"{'group':14s} {'runs':>5s} {'none':>13s} {'corrected':>13s} {'gain':>16s} "
        f"{'shuffled':>13s}"
    )
    summary = {}
    for label, subset in (
        ("all", rows),
        ("moving head", [r for r in rows if r["moving"]]),
        ("still head", [r for r in rows if not r["moving"]]),
    ):
        if len(subset) < 3:
            continue
        values = {
            key: (
                float(np.median([r[key][0] for r in subset])),
                float(np.median([r[key][1] for r in subset])),
            )
            for key in ("none", "corrected", "shuffled")
        }
        improved = sum(1 for r in subset if r["corrected"][0] < r["none"][0])
        summary[label] = {**values, "runs": len(subset), "improved": improved}
        print(
            f"{label:14s} {len(subset):5d} "
            + " ".join(
                f"{values[key][0]:6.2f}/{values[key][1]:6.2f}" for key in ("none", "corrected")
            )
            + f"  {1 - values['corrected'][0] / values['none'][0]:6.0%} med,"
            f"{1 - values['corrected'][1] / values['none'][1]:5.0%} P95"
            + f" {values['shuffled'][0]:6.2f}/{values['shuffled'][1]:6.2f}"
            + f"   {improved}/{len(subset)} improved"
        )

    print("\nby screen region: does it only work where it was fitted?")
    regions = sorted({region for row in rows for region in row["regions"]})
    print(f"{'region':16s} {'runs':>5s} {'none':>8s} {'corrected':>10s} {'gain':>7s}")
    region_summary = {}
    for region in regions:
        before = [row["regions"][region][0][0] for row in rows if region in row["regions"]]
        after = [row["regions"][region][1][0] for row in rows if region in row["regions"]]
        if len(before) < 5:
            continue
        region_summary[region] = {
            "runs": len(before),
            "none_deg": float(np.median(before)),
            "corrected_deg": float(np.median(after)),
        }
        print(
            f"{region:16s} {len(before):5d} {np.median(before):8.2f} {np.median(after):10.2f} "
            f"{1 - np.median(after) / max(np.median(before), 1e-9):6.0%}"
        )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "components": arguments.components,
                    "runs": rows,
                    "summary": summary,
                    "regions": region_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
