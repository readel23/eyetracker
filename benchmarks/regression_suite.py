from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from eyetracker.compat import UTC
from eyetracker.evaluation.regression import (
    build_report,
    compare_reports,
    write_report,
)


def _evaluation_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
    return base / "OpenGaze" / "evaluation"


def _recorded_runs() -> list[Path]:
    root = _evaluation_root().parent
    return sorted([*root.glob("calibration_runs/*.npz"), *root.glob("benchmarks/runs/*.npz")])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay numeric OpenGaze runs and reject independent-metric regressions"
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="calibration/benchmark NPZ files; defaults to all local numeric runs",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=_evaluation_root() / "best.json",
        help="JSON report from the exact same datasets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="candidate report path; defaults to a timestamped local evaluation run",
    )
    parser.add_argument(
        "--promote-baseline",
        action="store_true",
        help="atomically replace --baseline only when the regression gate passes",
    )
    parser.add_argument(
        "--no-refit-current",
        action="store_true",
        help="evaluate only models embedded in recordings",
    )
    args = parser.parse_args()
    baseline = None
    if args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline_paths = (
        [Path(str(run["path"])) for run in baseline.get("runs", [])]
        if isinstance(baseline, dict)
        else []
    )
    # Once a best report exists, its exact immutable input set is the default.
    # Newly recorded sessions do not silently change the benchmark population.
    paths = args.paths or baseline_paths or _recorded_runs()
    if not paths:
        parser.error("no numeric calibration or benchmark runs were found")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("recorded inputs are missing: " + ", ".join(missing))
    output = args.output or (
        _evaluation_root() / "runs" / datetime.now(UTC).strftime("evaluation-%Y%m%d-%H%M%S.json")
    )
    report = build_report(paths, refit_current=not args.no_refit_current)
    gate = None
    if baseline is not None:
        gate = compare_reports(report, baseline)
        report["regression_gate"] = gate
    else:
        report["regression_gate"] = {
            "passed": None,
            "status": "no baseline; candidate was evaluated but not automatically promoted",
            "failures": [],
            "comparisons": [],
        }
    report["report_saved_to"] = str(output)
    if args.promote_baseline:
        if gate is not None and not gate["eligible_for_promotion"]:
            write_report(output, report)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            raise SystemExit(2)
        report["baseline_promoted_to"] = str(args.baseline)
        write_report(args.baseline, report)
    write_report(output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if gate is not None and not gate["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
