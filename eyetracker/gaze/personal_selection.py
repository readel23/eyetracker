from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from eyetracker.calibration.session import CalibrationSample
from eyetracker.calibration.validation import GeometryValidationSample
from eyetracker.gaze.binocular_iris import BinocularIrisRayCorrector
from eyetracker.gaze.personal_calibration import (
    PersonalGazeRayCorrector,
    PersonalRayValidation,
)
from eyetracker.gaze.ray_corrector import RayCorrector
from eyetracker.screen.geometry import MonitorGeometry

RAW_MEDIAN_LIMIT_PX = 100.0
RAW_P95_LIMIT_PX = 180.0
RAW_REQUIRED_SCORE_GAIN = 0.10
RAW_P95_SELECTION_TOLERANCE = 0.02
RAW_CONFIRMATION_P95_RATIO = 1.35


@dataclass(frozen=True, slots=True)
class PersonalRayCandidate:
    name: str
    corrector: RayCorrector
    validation: PersonalRayValidation


def fit_personal_ray_candidates(
    training_samples: Sequence[CalibrationSample],
    validation_samples: Sequence[GeometryValidationSample],
    foundation_camera_frames: Sequence[object],
    foundation_center_frames: Sequence[object],
    foundation_monitor: MonitorGeometry,
) -> tuple[MonitorGeometry, list[PersonalRayCandidate]]:
    """Fit the predeclared camera-space candidate family.

    The same function is used by the live state machine and numeric replay so
    candidate grids cannot silently diverge. Validation samples never enter a
    fit. The returned monitor removes the two-anchor bias because an accepted
    personal corrector owns that angular calibration exactly once.
    """
    personal_monitor = replace(
        foundation_monitor,
        gaze_bias_rotation=np.eye(3, dtype=np.float64),
    )
    camera_training = foundation_camera_frames[::2]
    center_training = foundation_center_frames[::2]
    candidates: list[PersonalRayCandidate] = []
    for degree in (1, 2):
        for anchor_weight in (0.25, 1.0, 4.0):
            # The non-local model is the baseline.  The local kappa candidate
            # may repair a smooth edge residual, but is admitted only by the
            # entirely separate RAW selection and confirmation sets.
            for local_residual, residual_alpha in ((False, 0.35), (True, 0.20), (True, 0.75)):
                try:
                    corrector = PersonalGazeRayCorrector.fit(
                        training_samples,
                        camera_training,
                        center_training,
                        personal_monitor,
                        degree=degree,
                        anchor_equivalent_targets=anchor_weight,
                        local_residual=local_residual,
                        residual_alpha=residual_alpha,
                    )
                    validation = corrector.validate(validation_samples, personal_monitor)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    continue
                suffix = "" if not local_residual else f"-local{residual_alpha:g}"
                candidates.append(
                    PersonalRayCandidate(
                        f"personal-gaze-ray-d{degree}-a{anchor_weight:g}{suffix}",
                        corrector,
                        validation,
                    )
                )
    for degree in (1, 2):
        for neural_weight in (0.0, 0.25, 0.50, 0.75):
            try:
                corrector = BinocularIrisRayCorrector.fit(
                    training_samples,
                    personal_monitor,
                    degree=degree,
                    neural_weight=neural_weight,
                )
                validation = corrector.validate(validation_samples, personal_monitor)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
            candidates.append(
                PersonalRayCandidate(
                    f"binocular-iris-d{degree}-neural{neural_weight:.2f}",
                    corrector,
                    validation,
                )
            )
    return personal_monitor, candidates
