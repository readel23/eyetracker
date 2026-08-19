from __future__ import annotations

from eyetracker.calibration.comparison import MODEL_FACTORIES, fit_best_calibration_model
from eyetracker.calibration.interfaces import CalibrationModel, stack_training_data
from eyetracker.calibration.session import CalibrationSample


def fit_personal_model(
    samples: list[CalibrationSample],
    alpha: float = 3.0,
    model_name: str | None = None,
) -> CalibrationModel:
    features, targets, weights = stack_training_data(samples)
    del alpha  # Candidate factories own model-specific regularization.
    if model_name is None:
        model, comparisons = fit_best_calibration_model(features, targets, weights)
        model_name = comparisons[0].name
    else:
        if model_name not in MODEL_FACTORIES:
            raise ValueError(f"unknown calibration model: {model_name}")
        comparisons = fit_best_calibration_model(features, targets, weights)[1]
        model = MODEL_FACTORIES[model_name]()
        model.fit(features, targets, weights)

    # Never discard the globally worst target: a systematic regional error is
    # exactly the information adaptive calibration must preserve. Robust models
    # reject frame outliers inside each static target instead.
    model.comparison_results = comparisons
    return model
