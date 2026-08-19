from __future__ import annotations

import argparse
from pathlib import Path

from eyetracker.calibration.comparison import compare_calibration_models
from eyetracker.dataset.replay import load_calibration_arrays


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare calibration models on identical target-held-out dataset samples"
    )
    parser.add_argument("dataset", type=Path, help="dataset/session_* directory")
    args = parser.parse_args()
    features, targets, weights = load_calibration_arrays(args.dataset)
    comparisons = compare_calibration_models(features, targets, weights)
    print("model,median_px,mean_px,p95_px,stability_p90_px,fit_ms,predict_ms_per_sample")
    for result in comparisons:
        print(
            f"{result.name},{result.median_error_px:.3f},{result.mean_error_px:.3f},"
            f"{result.p95_error_px:.3f},{result.stability_p90_px:.3f},{result.fit_ms:.3f},"
            f"{result.prediction_ms_per_sample:.6f}"
        )


if __name__ == "__main__":
    main()
