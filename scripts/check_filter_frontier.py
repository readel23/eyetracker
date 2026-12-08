"""How much accuracy is the temporal filter leaving on the table, and at what lag?

The still-head half of the goal runs into a wall this log has measured three
ways: the estimate wanders about 0.57-0.63 deg within a fixation, and that
wander, not any bias, is what the per-target error is made of. A temporal
filter is the one tool that acts on wander without touching the estimator, and
production runs one -- one-euro, min_cutoff 1.2, beta 0.012.

Nothing has measured what that particular filter costs and buys against the
alternatives on real recordings. Findings 44 and the jitter comparison used a
plain causal window on stored features; the shipped filter has never been put on
the same axes as its competitors.

Every benchmark run stores what is needed: the unfiltered point per frame, the
point actually displayed after filtering, the target, real timestamps, and a
phase label separating the settling after a target jump from the collection
that follows. So each candidate can be run causally over the same stream and
scored on both things that matter:

  accuracy    per-target error of the filtered point during collection
  jitter      how far it wanders inside one fixation
  lag         how long after a target jump the estimate takes to cover 90% of
              the jump, over and above what the unfiltered stream takes

Lag is the reason this is a frontier and not a ranking. Any amount of jitter
can be removed by averaging long enough, and the result is a cursor that
arrives after the user has looked away. The shipped filter's place on that
curve is the question.

The production parameters are included as a candidate and their output is
checked against the stored displayed points, so a disagreement shows up as a
bug in this script rather than as a finding.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyetracker.filtering.one_euro import OneEuroGazeFilter
from eyetracker.filtering.scaled import ScaledTemporalFilter
from eyetracker.screen.geometry import MonitorGeometry
from scripts.check_sixdof_leak import build_monitor

BENCHMARKS = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
# Lag is measured separately for large and small jumps. One-euro widens its own
# cutoff when the signal is moving fast, so a low min_cutoff can leave large
# jumps untouched while making small ones sluggish -- which is the risk of
# lowering it, and the reason a single lag number would hide it.
LARGE_STEP_PX = 200.0
SMALL_STEP_PX = (60.0, 200.0)
ARRIVAL_FRACTION = 0.9


def load_run(path: Path) -> dict | None:
    with np.load(path, allow_pickle=True) as data:
        required = {
            "temporal_unfiltered_points",
            "temporal_displayed_points",
            "temporal_targets",
            "temporal_timestamps_unix",
            "temporal_phases",
            "metadata_json",
        }
        if not required.issubset(set(data.files)):
            return None
        unfiltered = np.asarray(data["temporal_unfiltered_points"], dtype=np.float64)
        displayed = np.asarray(data["temporal_displayed_points"], dtype=np.float64)
        targets = np.asarray(data["temporal_targets"], dtype=np.float64)
        timestamps = np.asarray(data["temporal_timestamps_unix"], dtype=np.float64)
        phases = np.asarray(data["temporal_phases"]).astype(str)
        metadata = json.loads(str(data["metadata_json"]))
    finite = (
        np.isfinite(unfiltered).all(axis=1)
        & np.isfinite(displayed).all(axis=1)
        & np.isfinite(targets).all(axis=1)
        & np.isfinite(timestamps)
    )
    if finite.sum() < 200:
        return None
    monitor = build_monitor(metadata.get("geometry") or {})
    if monitor is None:
        return None
    order = np.argsort(timestamps[finite], kind="stable")
    context = metadata.get("context") or {}
    return {
        "name": path.name[len("benchmark-") : len("benchmark-") + 13],
        "unfiltered": unfiltered[finite][order],
        "displayed": displayed[finite][order],
        "targets": targets[finite][order],
        "timestamps": timestamps[finite][order],
        "phases": phases[finite][order],
        "monitor": monitor,
        "filter_config": context.get("temporal_filter") or {},
    }


def one_euro(run: dict, min_cutoff: float, beta: float) -> np.ndarray:
    """The shipped filter, wrapped exactly as production wraps it."""
    monitor: MonitorGeometry = run["monitor"]
    filtered = ScaledTemporalFilter(
        OneEuroGazeFilter(min_cutoff, beta, 1.0), monitor.mm_per_pixel_x, monitor.mm_per_pixel_y
    )
    return np.asarray(
        [
            filtered.filter(float(x), float(y), float(t))
            for (x, y), t in zip(run["unfiltered"], run["timestamps"], strict=True)
        ],
        dtype=np.float64,
    )


def window(points: np.ndarray, size: int, kind: str) -> np.ndarray:
    """Causal window: each frame sees only itself and the ones before it."""
    output = np.empty_like(points)
    for index in range(len(points)):
        chunk = points[max(0, index - size + 1) : index + 1]
        output[index] = np.mean(chunk, axis=0) if kind == "mean" else np.median(chunk, axis=0)
    return output


def trials(run: dict) -> list[tuple[int, int, int]]:
    """(start, collect_start, end) index triples, one per displayed target."""
    targets = run["targets"]
    change = np.any(np.abs(np.diff(targets, axis=0)) > 0.5, axis=1)
    edges = [0, *(np.flatnonzero(change) + 1).tolist(), len(targets)]
    found = []
    for start, end in pairwise(edges):
        collecting = np.flatnonzero(run["phases"][start:end] == "collecting")
        if collecting.size < 5 or end - start < 8:
            continue
        found.append((start, start + int(collecting[0]), end))
    return found


def measure(run: dict, points: np.ndarray, reference: dict | None) -> dict:
    accuracy, jitter, lag, small_lag = [], [], [], []
    previous_resting = None
    for start, collect_start, end in trials(run):
        collected = points[collect_start:end]
        resting = np.median(collected, axis=0)
        target = run["targets"][collect_start]
        accuracy.append(float(np.hypot(*(resting - target))))
        jitter.append(float(np.median(np.hypot(*(collected - resting).T))))
        # Rise time along the jump itself. Projecting onto the step direction
        # means noise across the step contributes only through its component
        # along it, and a minimum step size keeps that component small
        # relative to the distance being covered.
        if previous_resting is not None:
            step = resting - previous_resting
            size = float(np.hypot(*step))
            if size >= SMALL_STEP_PX[0]:
                direction = step / size
                travelled = (points[start:end] - previous_resting) @ direction
                crossed = np.flatnonzero(travelled >= ARRIVAL_FRACTION * size)
                if crossed.size:
                    elapsed = float(
                        run["timestamps"][start + int(crossed[0])] - run["timestamps"][start]
                    )
                    if size >= LARGE_STEP_PX:
                        lag.append(elapsed)
                    elif size < SMALL_STEP_PX[1]:
                        small_lag.append(elapsed)
        previous_resting = resting
    if len(accuracy) < 8:
        return {}
    result = {
        "accuracy_px": float(np.median(accuracy)),
        "accuracy_p95_px": float(np.percentile(accuracy, 95)),
        "jitter_px": float(np.median(jitter)),
        "lag_s": float(np.median(lag)) if lag else float("nan"),
        "small_lag_s": float(np.median(small_lag)) if small_lag else float("nan"),
        "small_steps": len(small_lag),
    }
    if reference is not None:
        result["added_lag_ms"] = 1000.0 * (result["lag_s"] - reference["lag_s"])
        result["added_small_lag_ms"] = 1000.0 * (result["small_lag_s"] - reference["small_lag_s"])
    return result


def candidates(run: dict) -> dict[str, np.ndarray]:
    config = run["filter_config"]
    shipped = (float(config.get("min_cutoff", 1.2)), float(config.get("beta", 0.012)))
    built = {
        "none": run["unfiltered"],
        f"one-euro {shipped[0]:g}/{shipped[1]:g} (shipped)": one_euro(run, *shipped),
    }
    for min_cutoff in (0.05, 0.1, 0.2, 0.4, 0.8):
        built[f"one-euro {min_cutoff:g}/0.012"] = one_euro(run, min_cutoff, 0.012)
    for beta in (0.004, 0.05):
        built[f"one-euro 0.1/{beta:g}"] = one_euro(run, 0.1, beta)
    for size in (5, 9, 15):
        built[f"mean {size}"] = window(run["unfiltered"], size, "mean")
    for size in (5, 9, 15):
        built[f"median {size}"] = window(run["unfiltered"], size, "median")
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=BENCHMARKS)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    collected: dict[str, list[dict]] = {}
    agreement: list[float] = []
    runs = 0
    for path in sorted(arguments.benchmarks.glob("benchmark-*.npz")):
        try:
            run = load_run(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None:
            continue
        built = candidates(run)
        reference = measure(run, built["none"], None)
        if not reference:
            continue
        runs += 1
        shipped_name = next(name for name in built if name.endswith("(shipped)"))
        agreement.append(float(np.median(np.hypot(*(built[shipped_name] - run["displayed"]).T))))
        results = {name: measure(run, points, reference) for name, points in built.items()}
        if not results.get(shipped_name):
            continue
        for name, result in results.items():
            if result:
                result["beats_shipped"] = (
                    result["accuracy_px"] < results[shipped_name]["accuracy_px"]
                )
                result["steadier_than_shipped"] = (
                    result["jitter_px"] < results[shipped_name]["jitter_px"]
                )
                collected.setdefault(name, []).append(result)

    if runs < 6:
        print(f"only {runs} usable benchmark runs")
        return 1

    print(f"{runs} benchmark runs\n")
    print(
        "reproducing production: median distance between this script's shipped "
        f"filter and the stored displayed point is {np.median(agreement):.2f} px"
    )
    if np.median(agreement) > 5.0:
        print("  WARNING: that should be near zero; treat the table below as suspect")

    print("\ncausal filters on the same recorded streams")
    print(
        f"{'filter':28s} {'accuracy':>9s} {'P95':>8s} {'jitter':>8s} {'lag':>8s} "
        f"{'added lag':>10s} {'more accurate':>14s} {'steadier':>10s}"
    )
    summary = {}
    order = sorted(
        collected, key=lambda name: float(np.median([r["accuracy_px"] for r in collected[name]]))
    )
    for name in order:
        results = collected[name]
        values = {
            "accuracy_px": float(np.median([r["accuracy_px"] for r in results])),
            "accuracy_p95_px": float(np.median([r["accuracy_p95_px"] for r in results])),
            "jitter_px": float(np.median([r["jitter_px"] for r in results])),
            "lag_s": float(np.median([r["lag_s"] for r in results])),
            "added_lag_ms": float(np.median([r.get("added_lag_ms", 0.0) for r in results])),
            "added_small_lag_ms": float(
                np.nanmedian([r.get("added_small_lag_ms", np.nan) for r in results])
            ),
            "runs": len(results),
            "beats_shipped": sum(1 for r in results if r.get("beats_shipped")),
            "steadier_than_shipped": sum(1 for r in results if r.get("steadier_than_shipped")),
        }
        summary[name] = values
        print(
            f"{name:28s} {values['accuracy_px']:9.1f} {values['accuracy_p95_px']:8.1f} "
            f"{values['jitter_px']:8.1f} {values['lag_s']:7.2f}s {values['added_lag_ms']:5.0f}ms"
            f" {values['beats_shipped']:4d}/{values['runs']}"
            f" {values['steadier_than_shipped']:6d}/{values['runs']}"
        )

    small_steps = sum(r.get("small_steps", 0) for results in collected.values() for r in results)
    if small_steps == 0:
        print(
            f"\nno target jump between {SMALL_STEP_PX[0]:.0f} and {SMALL_STEP_PX[1]:.0f} px "
            "occurs anywhere in these recordings, so the lag column covers large jumps "
            "only.\nA 25-point grid on this panel puts its nearest neighbours some 300 px "
            "apart, so the sluggishness a low min_cutoff could cause on small movements is "
            "not measurable here and has to be judged live."
        )

    shipped = next(name for name in summary if name.endswith("(shipped)"))
    best = min(
        (
            name
            for name in summary
            if summary[name]["added_lag_ms"] <= summary[shipped]["added_lag_ms"] + 1
        ),
        key=lambda name: summary[name]["accuracy_px"],
    )
    print(
        f"\nat or below the shipped filter's lag, the best candidate is '{best}': "
        f"{summary[best]['accuracy_px']:.1f} px against {summary[shipped]['accuracy_px']:.1f}, "
        f"jitter {summary[best]['jitter_px']:.1f} against {summary[shipped]['jitter_px']:.1f}"
    )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "runs": runs,
                    "shipped_agreement_px": float(np.median(agreement)),
                    "filters": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
