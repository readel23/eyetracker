from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.compat import UTC

FloatImage = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ReflectionSample:
    """One normalized eye crop captured for a known display stimulus."""

    trial_index: int
    repetition: int
    marker_key: str
    phase: str
    eye: str
    image_bgr: NDArray[np.uint8]
    source_eye_width_px: float
    source_eye_height_px: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True, slots=True)
class ReflectionTrialMeasurement:
    trial_index: int
    repetition: int
    marker_key: str
    eye: str
    screen_x: float
    screen_y: float
    response_x: float
    response_y: float
    snr: float
    spread_px: float
    source_eye_width_px: float
    baseline_frames: int
    stimulus_frames: int


@dataclass(frozen=True, slots=True)
class EyeReflectionMetrics:
    eye: str
    measurement_count: int
    detected_fraction: float
    median_snr: float
    median_spread_px: float
    repeatability_px: float
    repeatability_source_px: float
    affine_holdout_px: float
    response_span_px: float
    mapping_condition: float
    observable: bool


@dataclass(frozen=True, slots=True)
class CornealReflectionReport:
    verdict: str
    reason: str
    source_width_px: int
    source_height_px: int
    accepted_frames: int
    rejected_frames: int
    pose_span_deg: tuple[float, float, float]
    eyes: tuple[EyeReflectionMetrics, ...]
    measurements: tuple[ReflectionTrialMeasurement, ...]
    privacy: str = "numeric response metrics only; no camera frames or eye images persisted"


# These are observability gates, not gaze-coordinate corrections.  They express
# the minimum evidence needed to distinguish a 2-D screen response from sensor
# noise: a five-sigma peak, most trials detected, repeat agreement within one
# source pixel, and a non-degenerate two-axis response.
MIN_DETECTION_SNR = 5.0
MIN_DETECTED_FRACTION = 0.70
MAX_REPEATABILITY_SOURCE_PX = 1.0
MAX_AFFINE_HOLDOUT_PX = 10.0
MIN_RESPONSE_SPAN_PX = 3.0
MAX_MAPPING_CONDITION = 12.0

MARKER_POSITIONS: dict[str, tuple[float, float]] = {
    "top-left": (0.14, 0.14),
    "top-right": (0.86, 0.14),
    "center": (0.50, 0.50),
    "bottom-left": (0.14, 0.86),
    "bottom-right": (0.86, 0.86),
}


def _grayscale_stack(samples: list[ReflectionSample]) -> FloatImage:
    images: list[FloatImage] = []
    for sample in samples:
        gray = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Per-frame robust normalization removes camera auto-exposure response.
        low, high = np.percentile(gray, [10.0, 90.0])
        scale = max(float(high - low), 8.0)
        images.append(np.clip((gray - float(low)) / scale, -1.0, 2.0))
    return np.asarray(images, dtype=np.float32)


def _eye_mask(shape: tuple[int, int]) -> NDArray[np.bool_]:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    nx = (xx - (width - 1) / 2.0) / max(width * 0.44, 1.0)
    ny = (yy - (height - 1) / 2.0) / max(height * 0.27, 1.0)
    return (nx * nx + ny * ny) <= 1.0


def _response_measurement(
    baseline: list[ReflectionSample],
    stimulus: list[ReflectionSample],
) -> tuple[float, float, float, float]:
    baseline_image = np.median(_grayscale_stack(baseline), axis=0).astype(np.float32)
    stimulus_image = np.median(_grayscale_stack(stimulus), axis=0).astype(np.float32)
    difference = stimulus_image - baseline_image
    # Screen illumination and auto-exposure vary smoothly over the crop.  A
    # corneal reflection is spatially compact, so remove only the low-frequency
    # component rather than subtracting an arbitrary intensity offset.
    sigma = max(min(difference.shape) / 12.0, 3.0)
    residual = difference - cv2.GaussianBlur(difference, (0, 0), sigma)
    residual = cv2.GaussianBlur(residual, (0, 0), 1.0)
    mask = _eye_mask(residual.shape)
    values = residual[mask]
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    noise = max(1.4826 * mad, 1e-4)
    scored = residual - center
    scored[~mask] = -np.inf
    peak_y, peak_x = np.unravel_index(int(np.argmax(scored)), scored.shape)
    peak = float(scored[peak_y, peak_x])
    snr = peak / noise

    yy, xx = np.ogrid[: scored.shape[0], : scored.shape[1]]
    local = (xx - peak_x) ** 2 + (yy - peak_y) ** 2 <= 14.0**2
    weights = np.maximum(residual - center - 2.0 * noise, 0.0)
    weights[~(mask & local)] = 0.0
    total = float(np.sum(weights))
    if total <= 1e-8:
        return float(peak_x), float(peak_y), float(snr), math.inf
    response_x = float(np.sum(weights * xx) / total)
    response_y = float(np.sum(weights * yy) / total)
    spread = float(
        math.sqrt(
            np.sum(weights * ((xx - response_x) ** 2 + (yy - response_y) ** 2)) / total
        )
    )
    return response_x, response_y, float(snr), spread


def measure_reflections(samples: list[ReflectionSample]) -> list[ReflectionTrialMeasurement]:
    grouped: dict[tuple[int, str, str], list[ReflectionSample]] = {}
    for sample in samples:
        grouped.setdefault((sample.trial_index, sample.eye, sample.phase), []).append(sample)

    measurements: list[ReflectionTrialMeasurement] = []
    trial_keys = sorted({sample.trial_index for sample in samples})
    for trial_index in trial_keys:
        trial_samples = [sample for sample in samples if sample.trial_index == trial_index]
        if not trial_samples:
            continue
        representative = trial_samples[0]
        screen_x, screen_y = MARKER_POSITIONS[representative.marker_key]
        for eye in ("left", "right"):
            baseline = grouped.get((trial_index, eye, "baseline"), [])
            stimulus = grouped.get((trial_index, eye, "stimulus"), [])
            if len(baseline) < 3 or len(stimulus) < 3:
                continue
            response_x, response_y, snr, spread = _response_measurement(baseline, stimulus)
            widths = [sample.source_eye_width_px for sample in baseline + stimulus]
            measurements.append(
                ReflectionTrialMeasurement(
                    trial_index=trial_index,
                    repetition=representative.repetition,
                    marker_key=representative.marker_key,
                    eye=eye,
                    screen_x=screen_x,
                    screen_y=screen_y,
                    response_x=response_x,
                    response_y=response_y,
                    snr=snr,
                    spread_px=spread,
                    source_eye_width_px=float(np.median(widths)),
                    baseline_frames=len(baseline),
                    stimulus_frames=len(stimulus),
                )
            )
    return measurements


def _fit_affine(
    items: list[ReflectionTrialMeasurement],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    if len(items) < 3:
        return None
    screen = np.asarray([[item.screen_x, item.screen_y, 1.0] for item in items])
    response = np.asarray([[item.response_x, item.response_y] for item in items])
    matrix, *_ = np.linalg.lstsq(screen, response, rcond=None)
    return matrix, response


def _eye_metrics(
    eye: str,
    measurements: list[ReflectionTrialMeasurement],
    crop_width: int,
) -> EyeReflectionMetrics:
    items = [item for item in measurements if item.eye == eye]
    snrs = np.asarray([item.snr for item in items], dtype=np.float64)
    spreads = np.asarray([item.spread_px for item in items], dtype=np.float64)
    detected_fraction = float(np.mean(snrs >= MIN_DETECTION_SNR)) if len(snrs) else 0.0

    repeated_distances: list[float] = []
    for marker_key in MARKER_POSITIONS:
        marker_items = [item for item in items if item.marker_key == marker_key]
        if len(marker_items) >= 2:
            first, second = marker_items[:2]
            repeated_distances.append(
                float(
                    np.linalg.norm(
                        [first.response_x - second.response_x, first.response_y - second.response_y]
                    )
                )
            )
    repeatability = float(np.median(repeated_distances)) if repeated_distances else math.inf
    source_width = float(np.median([item.source_eye_width_px for item in items])) if items else 0.0
    repeatability_source = repeatability * source_width / max(float(crop_width), 1.0)

    training = [item for item in items if item.repetition == 0 and item.snr >= MIN_DETECTION_SNR]
    holdout = [item for item in items if item.repetition == 1 and item.snr >= MIN_DETECTION_SNR]
    fitted = _fit_affine(training)
    affine_holdout = math.inf
    response_span = 0.0
    mapping_condition = math.inf
    if fitted is not None:
        matrix, _ = fitted
        jacobian = matrix[:2, :].T
        singular = np.linalg.svd(jacobian, compute_uv=False)
        response_span = float(np.min(singular))
        if singular[-1] > 1e-9:
            mapping_condition = float(singular[0] / singular[-1])
        errors = []
        for item in holdout:
            predicted = np.asarray([item.screen_x, item.screen_y, 1.0]) @ matrix
            errors.append(float(np.linalg.norm(predicted - [item.response_x, item.response_y])))
        if errors:
            affine_holdout = float(np.median(errors))

    median_snr = float(np.median(snrs)) if len(snrs) else 0.0
    finite_spreads = spreads[np.isfinite(spreads)]
    median_spread = float(np.median(finite_spreads)) if len(finite_spreads) else math.inf
    observable = bool(
        len(items) >= 8
        and detected_fraction >= MIN_DETECTED_FRACTION
        and median_snr >= MIN_DETECTION_SNR
        and repeatability_source <= MAX_REPEATABILITY_SOURCE_PX
        and affine_holdout <= MAX_AFFINE_HOLDOUT_PX
        and response_span >= MIN_RESPONSE_SPAN_PX
        and mapping_condition <= MAX_MAPPING_CONDITION
    )
    return EyeReflectionMetrics(
        eye=eye,
        measurement_count=len(items),
        detected_fraction=detected_fraction,
        median_snr=median_snr,
        median_spread_px=median_spread,
        repeatability_px=repeatability,
        repeatability_source_px=repeatability_source,
        affine_holdout_px=affine_holdout,
        response_span_px=response_span,
        mapping_condition=mapping_condition,
        observable=observable,
    )


def analyze_corneal_reflections(
    samples: list[ReflectionSample],
    *,
    source_size_px: tuple[int, int],
    rejected_frames: int = 0,
) -> CornealReflectionReport:
    measurements = measure_reflections(samples)
    crop_width = int(samples[0].image_bgr.shape[1]) if samples else 1
    eyes = tuple(_eye_metrics(eye, measurements, crop_width) for eye in ("left", "right"))
    pose = np.asarray(
        [[sample.yaw_deg, sample.pitch_deg, sample.roll_deg] for sample in samples],
        dtype=np.float64,
    )
    pose_span = (
        tuple(float(value) for value in np.ptp(pose, axis=0))
        if len(pose)
        else (math.nan, math.nan, math.nan)
    )
    observable_count = sum(item.observable for item in eyes)
    if observable_count == 2:
        verdict = "observable"
        reason = "repeatable two-axis corneal screen response was measured in both eyes"
    elif observable_count == 1:
        verdict = "weak"
        reason = "screen response was observable in only one eye; 6-DOF geometry is not yet safe"
    else:
        verdict = "not-observable"
        reason = "the active camera stream did not resolve a repeatable two-axis corneal response"
    return CornealReflectionReport(
        verdict=verdict,
        reason=reason,
        source_width_px=int(source_size_px[0]),
        source_height_px=int(source_size_px[1]),
        accepted_frames=len(samples),
        rejected_frames=int(rejected_frames),
        pose_span_deg=pose_span,
        eyes=eyes,
        measurements=tuple(measurements),
    )


class CornealReflectionRunStore:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or self.default_directory()

    @staticmethod
    def default_directory() -> Path:
        override = os.environ.get("OPENGAZE_REFLECTION_RUNS")
        if override:
            return Path(override)
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / ".opengaze"
        return base / "OpenGaze" / "reflection_runs"

    def save(self, report: CornealReflectionReport) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        created = datetime.now(UTC)
        path = self.directory / created.strftime("reflection-%Y%m%d-%H%M%S-%f.json")
        temporary = path.with_suffix(".tmp")
        payload = _json_safe(
            {
            "version": 1,
            "created_at": created.isoformat(),
            **asdict(report),
            }
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(path)
        return path


def _json_safe(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value
