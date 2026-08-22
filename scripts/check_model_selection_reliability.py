"""Does model selection on the small validation holdout (7-9 points)
actually pick the model family that performs best on genuinely independent
data (the same-sitting 25-point benchmark)?

Refits every candidate family (`stabilized_screen_factories`: ray-affine,
ray-local, ray-local-flex, ray-local-dense, ray-appearance-12,
ray-appearance-20) from the session's own recorded training data, scores
each on (a) the validation holdout -- what the live selection process
actually sees and decides with -- and (b) the true same-sitting benchmark
-- the ground truth for "which model is actually best". If the holdout
winner and the benchmark winner disagree often, and the gap between
"holdout's pick" and "the true best" is large, that is direct, actionable
evidence that model selection itself is a bigger lever than any single
correction term.
"""

import sys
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

results = []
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

    valid_holdout = {k: v for k, v in holdout_scores.items() if np.isfinite(v)}
    valid_bench = {k: v for k, v in bench_scores.items() if np.isfinite(v) and k in valid_holdout}
    if len(valid_bench) < 2:
        continue

    holdout_winner = min(valid_holdout, key=valid_holdout.get)
    bench_winner = min(valid_bench, key=valid_bench.get)
    holdout_winner_bench_score = valid_bench.get(holdout_winner, float("nan"))
    true_best_bench_score = valid_bench[bench_winner]
    regret = holdout_winner_bench_score - true_best_bench_score
    regret_pct = 100 * regret / true_best_bench_score if true_best_bench_score > 0 else float("nan")

    results.append(
        (path.name, holdout_winner, bench_winner, holdout_winner_bench_score, true_best_bench_score, regret_pct)
    )
    print(
        f"{path.name}: holdout picked {holdout_winner:20s} (bench={holdout_winner_bench_score:6.1f}px)  "
        f"true best was {bench_winner:20s} (bench={true_best_bench_score:6.1f}px)  "
        f"regret={regret_pct:+6.1f}%  {'MATCH' if holdout_winner == bench_winner else 'MISMATCH'}"
    )

print(f"\n{len(results)} sessions with a same-sitting benchmark and refittable candidates")
matches = sum(1 for r in results if r[1] == r[2])
print(f"holdout's pick matched the true best-on-benchmark family: {matches}/{len(results)}")
regrets = [r[5] for r in results if np.isfinite(r[5])]
print(f"regret from trusting the holdout's pick instead of the true best: "
      f"median {np.median(regrets):+.1f}%  mean {np.mean(regrets):+.1f}%")
print(f"sessions with material regret (>10%): {sum(1 for r in regrets if r > 10)}/{len(regrets)}")
