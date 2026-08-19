from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from eyetracker.calibration.gaze_mapper import RobustGazeCalibrationModel
from eyetracker.calibration.interfaces import stack_training_data
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.session import CalibrationSample
from eyetracker.screen.geometry import MonitorGeometry


def _target_key(x: float, y: float) -> tuple[float, float]:
    return round(float(x), 4), round(float(y), 4)


def suspect_fixation_targets(
    samples: Sequence[CalibrationSample],
    monitor: MonitorGeometry,
    *,
    max_targets: int = 2,
) -> tuple[CalibrationTarget, ...]:
    """Find grossly mislabeled static fixations without judging fine accuracy.

    A conservative neural-angle affine mapper should preserve the coarse
    monotonic layout of the screen. A dot whose robust median still lands
    hundreds of pixels away after fitting all dots usually means collection
    began before the user's saccade completed. The threshold is deliberately
    high and robust so ordinary model curvature is never treated as a miss.
    """
    if max_targets <= 0:
        return ()
    try:
        features, targets, weights = stack_training_data(samples)
    except ValueError:
        return ()
    keys = [_target_key(*target) for target in targets]
    unique_keys = list(dict.fromkeys(keys))
    if len(unique_keys) < 8:
        return ()
    masks = [np.asarray([key == candidate for key in keys]) for candidate in unique_keys]
    active = np.ones(len(samples), dtype=np.bool_)
    suspects: list[CalibrationTarget] = []
    absolute_limit = max(100.0, math.hypot(monitor.pixel_width, monitor.pixel_height) * 0.055)

    for _ in range(min(max_targets, len(unique_keys) - 5)):
        try:
            model = RobustGazeCalibrationModel("neural", local_correction=False)
            model.fit(features[active], targets[active], weights[active])
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            break
        errors = np.full(len(masks), np.nan, dtype=np.float64)
        for index, mask in enumerate(masks):
            selected = active & mask
            if int(np.count_nonzero(selected)) < 2:
                continue
            prediction = np.median(model.predict(features[selected]), axis=0)
            expected = targets[selected][0]
            errors[index] = float(np.linalg.norm(prediction - expected))
        finite = errors[np.isfinite(errors)]
        if len(finite) < 6:
            break
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median))) * 1.4826
        limit = max(absolute_limit, median + 3.0 * max(mad, 10.0))
        worst = int(np.nanargmax(errors))
        if not math.isfinite(float(errors[worst])) or errors[worst] <= limit:
            break
        x, y = unique_keys[worst]
        suspects.append(CalibrationTarget(x, y, "fixation-recheck"))
        active[masks[worst]] = False
    return tuple(suspects)
