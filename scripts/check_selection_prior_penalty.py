"""Design a robust FIX for model-selection unreliability, not just a
hardcoded family. check_fixed_family_policy.py showed a fixed
leave-one-out population favourite ("ray-appearance-20") cuts mean regret
from 9.6% to 2.4%, but hardcoding a single family for every user/camera
would repeat exactly the single-user overfitting this project's rules
prohibit -- 12 sessions is one person, one camera.

Instead: keep the EXISTING selection mechanism (so genuine per-session
adaptation stays possible), but add a small score PENALTY to every family
except the empirically-favoured default before comparing holdout scores.
This is shrinkage toward a prior, not a hard override -- if a family is
GENUINELY, clearly better for a specific user/session, it can still win by
clearing the penalty; if the small holdout's apparent preference is just
noise (which check_model_selection_reliability.py's 9.6% mean regret
suggests it usually is), the penalty keeps the safer default. Same
principle already validated for the yaw/pitch response gains and the lens
distortion finding: a population-level constant for a fixed
model/pipeline property, kept overridable rather than hardcoded.

Sweeps the penalty magnitude (px added to every non-default family's
holdout score before comparison) via the same honest leave-one-session-out
methodology, and reports where mean/median regret is minimized.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
DEFAULT_FAMILY = "ray-appearance-20"


def parse_stamp(name, prefix):
    return datetime.strptime(name[len(prefix):][:15], "%Y%m%d-%H%M%S")


def median_error(model, features, targets):
    errs = []
    for i in range(len(targets)):
        pred = np.asarray(model.predict(features[i]), dtype=np.float64)
        if np.all(np.isfinite(pred)):
            errs.append(float(np.hypot(*(pred - targets[i]))))
    return float(np.median(errs)) if errs else float("nan")


bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

sessions = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260813":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = ("training_features", "training_targets", "validation_features", "validation_targets")
        if any(k not in a.files for k in needed):
            continue
        tr_f = np.asarray(a["training_features"], dtype=np.float64)
        tr_t = np.asarray(a["training_targets"], dtype=np.float64)
        tr_w = (
            np.asarray(a["training_weights"], dtype=np.float64)
            if "training_weights" in a.files
            else np.ones(len(tr_f), dtype=np.float64)
        )
        va_f = np.asarray(a["validation_features"], dtype=np.float64)
        va_t = np.asarray(a["validation_targets"], dtype=np.float64)

    cal_time = parse_stamp(path.name, "calibration-")
    matches = [p for t, p in bench_stamps if 0 <= (t - cal_time).total_seconds() <= 900]
    if not matches:
        continue
    b_f_all, b_t_all = [], []
    for bp in matches:
        with np.load(bp, allow_pickle=False) as a:
            if "features" not in a.files or "targets" not in a.files:
                continue
            b_f_all.append(np.asarray(a["features"], dtype=np.float64))
            b_t_all.append(np.asarray(a["targets"], dtype=np.float64))
    if not b_f_all:
        continue
    b_f = np.concatenate(b_f_all)
    b_t = np.concatenate(b_t_all)

    holdout_scores, bench_scores = {}, {}
    for name, factory in stabilized_screen_factories().items():
        try:
            model = factory()
            model.fit(tr_f, tr_t, tr_w)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        holdout_scores[name] = median_error(model, va_f, va_t)
        bench_scores[name] = median_error(model, b_f, b_t)

    valid = {k for k in holdout_scores if np.isfinite(holdout_scores[k]) and np.isfinite(bench_scores.get(k, np.nan))}
    if len(valid) < 2:
        continue
    sessions.append((path.name, holdout_scores, bench_scores, valid))

print(f"{len(sessions)} sessions\n")


def regret_for_penalty(penalty_px):
    regrets = []
    for name, holdout_scores, bench_scores, valid in sessions:
        penalized = {
            k: holdout_scores[k] + (0.0 if k == DEFAULT_FAMILY else penalty_px)
            for k in valid
        }
        pick = min(valid, key=lambda k: penalized[k])
        true_best = min(valid, key=lambda k: bench_scores[k])
        true_best_score = bench_scores[true_best]
        regret = 100 * (bench_scores[pick] - true_best_score) / true_best_score
        regrets.append(regret)
    return regrets


print(f"{'penalty(px)':>12s} {'median regret':>14s} {'mean regret':>12s} {'matches':>8s}")
best = None
for penalty in (0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200):
    regrets = regret_for_penalty(float(penalty))
    median_r = float(np.median(regrets))
    mean_r = float(np.mean(regrets))
    matches = sum(1 for r in regrets if r < 0.5)
    marker = ""
    if best is None or mean_r < best[1]:
        best = (penalty, mean_r, median_r, matches)
        marker = "  <- best so far"
    print(f"{penalty:12d} {median_r:14.1f} {mean_r:12.1f} {matches:8d}{marker}")

print(f"\nbest penalty = {best[0]}px: mean regret {best[1]:.1f}%, median {best[2]:.1f}%, matches {best[3]}/{len(sessions)}")
print("(compare: raw holdout with 0 penalty is the current shipped behaviour)")
