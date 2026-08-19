"""Measure stationary-fixation jitter from a plain CSV recording.

Companion to scripts/analyze_stage_jitter.py, for the case where there is no
calibration-run .npz bundle available -- just a CSV produced by the app's
"Record CSV" button (main_window.py) while the user held a fixed gaze target.
Reports P90 dispersion of the RAW (pre-personal-calibration) screen point and
of head pose, so two recordings (e.g. a live eye vs. a rigid photo, to
separate physiological microsaccades from image/model noise -- see
docs/RESEARCH_LOG.md, Follow-up 1) can be compared directly.

Usage:
    python scripts/analyze_recording_jitter.py path\\to\\recording.csv [more.csv ...]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _p90(x: np.ndarray) -> float:
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def analyze(path: Path, warmup_seconds: float) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print(f"{path}: empty recording")
        return

    timestamps = np.asarray([float(r["timestamp"]) for r in rows])
    raw_xy = np.asarray([[float(r["raw_x"]), float(r["raw_y"])] for r in rows])
    head = np.asarray(
        [[float(r["head_yaw"]), float(r["head_pitch"]), float(r["head_roll"])] for r in rows]
    )
    head_translation = np.asarray(
        [[float(r["head_x"]), float(r["head_y"]), float(r["head_z"])] for r in rows]
    )
    valid = np.asarray([r["valid"].strip().lower() == "true" for r in rows])
    valid &= np.all(np.isfinite(raw_xy), axis=1)
    valid &= np.all(np.isfinite(head), axis=1)

    start = timestamps[0] + warmup_seconds
    valid &= timestamps >= start

    n_total = len(rows)
    n_valid = int(np.count_nonzero(valid))
    if n_valid < 10:
        print(f"{path}: only {n_valid}/{n_total} usable frames after warmup/validity filtering")
        return

    raw = raw_xy[valid]
    pose = head[valid]
    translation = head_translation[valid]

    raw_center = np.median(raw, axis=0)
    raw_jitter = np.linalg.norm(raw - raw_center, axis=1)

    pose_center = np.median(pose, axis=0)
    pose_jitter = np.linalg.norm(pose - pose_center, axis=1)

    translation_center = np.median(translation, axis=0)
    translation_jitter = np.linalg.norm(translation - translation_center, axis=1)

    duration = timestamps[valid][-1] - timestamps[valid][0]
    print(f"=== {path} ===")
    print(
        f"  frames: {n_valid}/{n_total} valid, {duration:.1f}s span (after {warmup_seconds:.1f}s warmup trim)"
    )
    print(f"  RAW screen point:  P90 jitter = {_p90(raw_jitter):6.1f} px   (median-centered)")
    print(f"  head yaw/pitch/roll: P90 jitter = {_p90(pose_jitter):6.3f} deg")
    print(f"  head X/Y/Z:         P90 jitter = {_p90(translation_jitter):6.3f} mm")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", help="One or more recording CSV files")
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=2.0,
        help="Trim this many seconds from the start of each recording (settling in on the target)",
    )
    args = parser.parse_args()
    for recording in args.recordings:
        analyze(Path(recording), args.warmup_seconds)


if __name__ == "__main__":
    main()
