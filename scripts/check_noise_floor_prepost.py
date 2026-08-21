"""Noise floor per session, measured identically across every recorded
session, so the exposure-lock change (commit 3bf914c, 2026-08-20 17:06:50
+0500) can be compared before vs after on like-for-like data.

Methodology note carried over from the earlier window-sweep work: frames
must be grouped into CONTIGUOUS dwell runs (same target AND inter-frame gap
< 1s), not merely by matching (x,y) tuple -- the latter silently merges
genuinely separate visits to the same screen position (e.g. the calibration
centre point and a later pose-benchmark centre step) into one fake "dwell",
which corrupts the dispersion estimate.

Measures within-dwell dispersion of the RAW (pre-personal-calibration)
neural gaze direction, expressed in degrees, which is upstream of every
fitted correction and therefore comparable across sessions with different
calibration outcomes.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

# Commit 3bf914c landed 2026-08-20 17:06:50 +0500 == 12:06:50 UTC.
# Bundle filenames are UTC (confirmed against file mtimes, which are local +5).
FIX_UTC = "20260820-120650"


def dwell_runs(targets, timestamps, directions, max_gap_s=1.0, min_len=5):
    """Contiguous runs: same target AND no time gap."""
    runs = []
    start = 0
    for i in range(1, len(targets) + 1):
        broken = (
            i == len(targets)
            or not np.allclose(targets[i], targets[start])
            or (timestamps[i] - timestamps[i - 1]) > max_gap_s
        )
        if broken:
            if i - start >= min_len:
                runs.append(directions[start:i])
            start = i
    return runs


def session_noise_deg(path):
    with np.load(path, allow_pickle=False) as a:
        out = []
        for phase in ("training", "validation", "pose"):
            tk, sk = f"{phase}_targets", f"{phase}_timestamps_unix"
            dk = (
                f"{phase}_neural_raw_gaze_directions"
                if f"{phase}_neural_raw_gaze_directions" in a.files
                else f"{phase}_raw_gaze_directions"
            )
            if tk not in a.files or sk not in a.files or dk not in a.files:
                continue
            t = np.asarray(a[tk], dtype=np.float64)
            ts = np.asarray(a[sk], dtype=np.float64)
            d = np.asarray(a[dk], dtype=np.float64)
            if len(t) < 10 or len(t) != len(ts) or len(t) != len(d):
                continue
            out.extend(dwell_runs(t, ts, d))
    if not out:
        return None
    # Within-dwell angular dispersion: mean angle between each sample and
    # its own dwell's mean direction.
    spreads = []
    for run in out:
        unit = run / np.linalg.norm(run, axis=1, keepdims=True)
        mean = unit.mean(axis=0)
        mean = mean / np.linalg.norm(mean)
        ang = np.degrees(np.arccos(np.clip(unit @ mean, -1.0, 1.0)))
        spreads.append(np.percentile(ang, 90))
    return float(np.median(spreads)), len(out)


before, after = [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    stamp = path.name.split("calibration-")[1][:15]
    res = session_noise_deg(path)
    if res is None:
        continue
    noise, n_runs = res
    bucket = after if stamp > FIX_UTC else before
    bucket.append((path.name, noise, n_runs))

print(f"{'session':45s} {'P90 within-dwell (deg)':>22s} {'dwells':>7s}")
print("--- BEFORE exposure lock ---")
for n, v, c in before:
    print(f"{n:45s} {v:22.3f} {c:7d}")
print("--- AFTER exposure lock ---")
for n, v, c in after:
    print(f"{n:45s} {v:22.3f} {c:7d}")

if before:
    b = [v for _, v, _ in before]
    print(f"\nbefore: n={len(b)} median={np.median(b):.3f}deg range={min(b):.3f}-{max(b):.3f}")
if after:
    aft = [v for _, v, _ in after]
    print(f"after:  n={len(aft)} median={np.median(aft):.3f}deg range={min(aft):.3f}-{max(aft):.3f}")
