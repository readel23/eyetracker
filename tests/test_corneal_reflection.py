from __future__ import annotations

import json

import cv2
import numpy as np

from eyetracker.calibration.corneal_reflection import (
    MARKER_POSITIONS,
    CornealReflectionRunStore,
    ReflectionSample,
    analyze_corneal_reflections,
)


def _synthetic_samples(*, structured_response: bool) -> list[ReflectionSample]:
    rng = np.random.default_rng(20260814)
    size = 128
    yy, xx = np.mgrid[:size, :size]
    samples: list[ReflectionSample] = []
    trial_index = 0
    for repetition in range(2):
        for marker_key, (screen_x, screen_y) in MARKER_POSITIONS.items():
            for eye_index, eye in enumerate(("left", "right")):
                response_x = 31.0 + 58.0 * screen_x + 4.0 * screen_y + eye_index * 2.0
                response_y = 35.0 - 3.0 * screen_x + 52.0 * screen_y
                response_x += repetition * 0.25
                response_y -= repetition * 0.20
                for phase in ("baseline", "stimulus"):
                    for _ in range(7):
                        image = 75.0 + 9.0 * np.sin(xx / 17.0) + 6.0 * np.cos(yy / 21.0)
                        image += rng.normal(0.0, 0.8, image.shape)
                        if phase == "stimulus":
                            if structured_response:
                                radius_squared = (xx - response_x) ** 2 + (yy - response_y) ** 2
                                image += 48.0 * np.exp(-radius_squared / (2.0 * 2.2**2))
                            else:
                                image += 18.0
                        gray = np.clip(image, 0, 255).astype(np.uint8)
                        samples.append(
                            ReflectionSample(
                                trial_index=trial_index,
                                repetition=repetition,
                                marker_key=marker_key,
                                phase=phase,
                                eye=eye,
                                image_bgr=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                source_eye_width_px=54.0,
                                source_eye_height_px=24.0,
                                yaw_deg=0.1,
                                pitch_deg=-0.2,
                                roll_deg=0.0,
                            )
                        )
            trial_index += 1
    return samples


def test_repeatable_two_axis_reflection_is_observable() -> None:
    samples = _synthetic_samples(structured_response=True)

    report = analyze_corneal_reflections(samples, source_size_px=(1920, 1080))

    assert report.verdict == "observable"
    assert all(eye.observable for eye in report.eyes)
    assert all(eye.detected_fraction == 1.0 for eye in report.eyes)
    assert all(eye.repeatability_source_px < 0.5 for eye in report.eyes)
    assert all(eye.mapping_condition < 2.0 for eye in report.eyes)


def test_global_auto_exposure_change_is_not_mistaken_for_reflection() -> None:
    samples = _synthetic_samples(structured_response=False)

    report = analyze_corneal_reflections(samples, source_size_px=(1280, 720))

    assert report.verdict == "not-observable"
    assert not any(eye.observable for eye in report.eyes)


def test_numeric_store_does_not_persist_images(tmp_path) -> None:
    report = analyze_corneal_reflections(
        _synthetic_samples(structured_response=True),
        source_size_px=(1920, 1080),
        rejected_frames=3,
    )

    path = CornealReflectionRunStore(tmp_path).save(report)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["privacy"].startswith("numeric response metrics only")
    assert payload["rejected_frames"] == 3
    assert "samples" not in payload
    assert all("image_bgr" not in measurement for measurement in payload["measurements"])
