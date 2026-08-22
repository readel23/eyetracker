"""Since neither the current small-holdout selection nor a k-fold CV
refinement can reliably predict which model family generalizes best out
of session (check_model_selection_reliability.py: 3/12 matches;
check_kfold_selection_fix.py: 2/12, both cannot beat picking blind), test
the simplest possible alternative: does ALWAYS using one fixed, population
-chosen family (whichever wins most often across sessions) beat the
current per-session selection process on true held-out benchmark accuracy?

This is legitimate for the same reason population priors were legitimate
for lens distortion and the yaw/pitch response gains earlier this week:
if per-session selection cannot reliably outperform a fixed choice (which
this and the CV test both suggest), the extra per-session complexity is
pure risk with no measured benefit, and a stable default is safer.
"""

import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"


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

    holdout_scores, bench_scores, models = {}, {}, {}
    for name, factory in stabilized_screen_factories().items():
        try:
            model = factory()
            model.fit(tr_f, tr_t, tr_w)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        holdout_scores[name] = median_error(model, va_f, va_t)
        bench_scores[name] = median_error(model, b_f, b_t)
        models[name] = model

    valid = {k for k in holdout_scores if np.isfinite(holdout_scores[k]) and np.isfinite(bench_scores.get(k, np.nan))}
    if len(valid) < 2:
        continue
    sessions.append((path.name, holdout_scores, bench_scores, valid))

# Leave-one-session-out: for each session, determine the "population
# favourite" family using every OTHER session's true-best result (honest --
# never uses the held-out session's own bench outcome to pick its family),
# then compare that fixed choice's actual bench score against the current
# holdout-based pick and the true best.
print(f"{len(sessions)} sessions\n")
fixed_matches, fixed_regrets = 0, []
holdout_regrets = []
for i, (name, holdout_scores, bench_scores, valid) in enumerate(sessions):
    other_bests = [min(s[3], key=lambda k: s[2][k]) for j, s in enumerate(sessions) if j != i]
    other_bests = [b for b in other_bests if b in valid]
    if not other_bests:
        continue
    population_favourite = Counter(other_bests).most_common(1)[0][0]
    if population_favourite not in bench_scores:
        continue

    true_best = min(valid, key=lambda k: bench_scores[k])
    true_best_score = bench_scores[true_best]
    holdout_pick = min(valid, key=lambda k: holdout_scores[k])

    fixed_score = bench_scores[population_favourite]
    fixed_regret = 100 * (fixed_score - true_best_score) / true_best_score
    holdout_regret = 100 * (bench_scores[holdout_pick] - true_best_score) / true_best_score

    fixed_matches += population_favourite == true_best
    fixed_regrets.append(fixed_regret)
    holdout_regrets.append(holdout_regret)
    print(
        f"{name}: population favourite (LOSO)={population_favourite:20s}({fixed_regret:+5.1f}%)  "
        f"holdout pick={holdout_pick:20s}({holdout_regret:+5.1f}%)  true_best={true_best}"
    )

n = len(fixed_regrets)
print(f"\n{n} sessions")
print(f"fixed population-favourite (leave-one-out): matched true best {fixed_matches}/{n}  "
      f"median regret {np.median(fixed_regrets):+.1f}%  mean {np.mean(fixed_regrets):+.1f}%")
print(f"current holdout-based selection            : "
      f"median regret {np.median(holdout_regrets):+.1f}%  mean {np.mean(holdout_regrets):+.1f}%")

overall_best_counts = Counter(min(s[3], key=lambda k: s[2][k]) for s in sessions)
print(f"\ntrue-best family distribution across all {len(sessions)} sessions: {dict(overall_best_counts)}")
