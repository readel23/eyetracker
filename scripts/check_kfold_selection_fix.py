"""Does a k-fold cross-validation score computed from the training data
itself (~1000+ frames from the dense 25-point grid) pick the true-best
model family more reliably than the current small validation holdout
(7-9 points), per check_model_selection_reliability.py's finding that the
holdout's pick matches the true best-on-benchmark family only 3/12 times
(25%), with up to 35% regret in the worst cases?

For each session: refits every candidate family with 5-fold CV on the
training samples (grouped by contiguous fixation so folds don't leak
frames from the same dwell across train/test), computes each family's
median CV error, and checks whether the CV-based pick matches the true
best-on-benchmark family more often than the holdout's pick does.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
BENCH_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"
N_FOLDS = 5


def parse_stamp(name, prefix):
    return datetime.strptime(name[len(prefix):][:15], "%Y%m%d-%H%M%S")


def median_error(model, features, targets):
    errs = []
    for i in range(len(targets)):
        pred = np.asarray(model.predict(features[i]), dtype=np.float64)
        if np.all(np.isfinite(pred)):
            errs.append(float(np.hypot(*(pred - targets[i]))))
    return float(np.median(errs)) if errs else float("nan")


def fixation_fold_assignment(targets, n_folds):
    """Assign contiguous same-target runs to folds, not individual frames,
    so a fold split never leaks frames from one fixation across train/test.
    """
    rounded = np.round(targets, decimals=4)
    boundaries = np.r_[True, np.any(rounded[1:] != rounded[:-1], axis=1)]
    run_id = np.cumsum(boundaries) - 1
    n_runs = int(run_id[-1]) + 1
    rng = np.random.default_rng(0)
    run_fold = rng.integers(0, n_folds, size=n_runs)
    return run_fold[run_id]


def kfold_score(factory, features, targets, weights, n_folds):
    fold_of = fixation_fold_assignment(targets, n_folds)
    errs = []
    for fold in range(n_folds):
        test_mask = fold_of == fold
        train_mask = ~test_mask
        if test_mask.sum() < 3 or train_mask.sum() < 20:
            continue
        try:
            model = factory()
            model.fit(features[train_mask], targets[train_mask], weights[train_mask])
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        for i in np.flatnonzero(test_mask):
            pred = np.asarray(model.predict(features[i]), dtype=np.float64)
            if np.all(np.isfinite(pred)):
                errs.append(float(np.hypot(*(pred - targets[i]))))
    return float(np.median(errs)) if len(errs) >= 5 else float("nan")


bench_stamps = [(parse_stamp(p.name, "benchmark-"), p) for p in sorted(BENCH_DIR.glob("benchmark-*.npz"))]

holdout_matches, cv_matches = 0, 0
holdout_regrets, cv_regrets = [], []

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

    holdout_scores, cv_scores, bench_scores = {}, {}, {}
    for name, factory in stabilized_screen_factories().items():
        try:
            model = factory()
            model.fit(tr_f, tr_t, tr_w)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        holdout_scores[name] = median_error(model, va_f, va_t)
        bench_scores[name] = median_error(model, b_f, b_t)
        cv_scores[name] = kfold_score(factory, tr_f, tr_t, tr_w, N_FOLDS)

    valid = {
        k for k in holdout_scores
        if np.isfinite(holdout_scores[k]) and np.isfinite(bench_scores.get(k, np.nan))
        and np.isfinite(cv_scores.get(k, np.nan))
    }
    if len(valid) < 2:
        continue
    holdout_pick = min(valid, key=lambda k: holdout_scores[k])
    cv_pick = min(valid, key=lambda k: cv_scores[k])
    true_best = min(valid, key=lambda k: bench_scores[k])
    true_best_score = bench_scores[true_best]

    holdout_regret = 100 * (bench_scores[holdout_pick] - true_best_score) / true_best_score
    cv_regret = 100 * (bench_scores[cv_pick] - true_best_score) / true_best_score
    holdout_matches += holdout_pick == true_best
    cv_matches += cv_pick == true_best
    holdout_regrets.append(holdout_regret)
    cv_regrets.append(cv_regret)

    print(
        f"{path.name}: holdout->{holdout_pick:20s}({holdout_regret:+5.1f}%)  "
        f"cv->{cv_pick:20s}({cv_regret:+5.1f}%)  true_best={true_best}"
    )

n = len(holdout_regrets)
print(f"\n{n} sessions")
print(f"holdout-based selection : matched true best {holdout_matches}/{n}  "
      f"median regret {np.median(holdout_regrets):+.1f}%  mean {np.mean(holdout_regrets):+.1f}%")
print(f"CV-based selection      : matched true best {cv_matches}/{n}  "
      f"median regret {np.median(cv_regrets):+.1f}%  mean {np.mean(cv_regrets):+.1f}%")
