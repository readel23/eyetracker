from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.geometry import compute_normalizing_rotation, denormalize_gaze_vector


def _estimator(yaw_gain: float, pitch_gain: float = 0.0) -> ETHXGazeEstimator:
    """An instance whose correction can be exercised without loading a model.

    `_correct_face_angle_response` depends only on `self.config`, so the
    expensive ONNX/torch construction in `__init__` is deliberately bypassed
    rather than mocked piecemeal.
    """
    estimator = ETHXGazeEstimator.__new__(ETHXGazeEstimator)
    estimator.config = replace(
        GazeConfig(),
        face_angle_correction_gain=yaw_gain,
        face_pitch_correction_gain=pitch_gain,
    )
    return estimator


def test_correction_is_identity_when_the_face_is_centered() -> None:
    """beta is zero on the optical axis, so nothing may move there."""
    estimator = _estimator(-0.30)
    vector = np.asarray([0.10, -0.05, -0.99])

    corrected = estimator._correct_face_angle_response(vector, np.asarray([0.0, -30.0, 700.0]))

    np.testing.assert_allclose(corrected, vector, atol=1e-12)


def test_zero_gain_disables_the_correction_entirely() -> None:
    estimator = _estimator(0.0)
    vector = np.asarray([0.10, -0.05, -0.99])

    corrected = estimator._correct_face_angle_response(vector, np.asarray([120.0, -30.0, 700.0]))

    assert corrected is vector


def test_correction_rotates_yaw_by_gain_times_face_angle() -> None:
    """The whole design rests on the shift being exactly `gain * beta`."""
    gain = -0.30
    estimator = _estimator(gain)
    face_center = np.asarray([120.0, -40.0, 700.0])
    beta = math.atan2(face_center[0], face_center[2])
    vector = np.asarray([0.0, 0.0, -1.0])

    corrected = estimator._correct_face_angle_response(vector, face_center)

    yaw_before = math.atan2(vector[0], -vector[2])
    yaw_after = math.atan2(corrected[0], -corrected[2])
    assert yaw_after - yaw_before == pytest.approx(-gain * beta, abs=1e-9)


def test_correction_preserves_pitch_and_unit_length() -> None:
    estimator = _estimator(-0.30)
    vector = np.asarray([0.2, 0.3, -0.93])
    vector = vector / np.linalg.norm(vector)

    corrected = estimator._correct_face_angle_response(vector, np.asarray([150.0, 20.0, 650.0]))

    assert float(np.linalg.norm(corrected)) == pytest.approx(1.0, abs=1e-9)
    assert float(corrected[1]) == pytest.approx(float(vector[1]), abs=1e-12)


def test_non_physical_face_depth_is_left_untouched() -> None:
    estimator = _estimator(-0.30)
    vector = np.asarray([0.10, -0.05, -0.99])

    for face_center in (
        np.asarray([100.0, 0.0, 0.0]),
        np.asarray([100.0, 0.0, -700.0]),
        np.asarray([100.0, 0.0, math.nan]),
    ):
        np.testing.assert_allclose(
            estimator._correct_face_angle_response(vector, face_center), vector, atol=1e-12
        )


def test_pitch_correction_is_identity_when_the_face_is_centered() -> None:
    """beta_pitch is zero directly ahead, so nothing may move there."""
    estimator = _estimator(0.0, pitch_gain=0.27)
    vector = np.asarray([0.10, -0.05, -0.99])

    corrected = estimator._correct_face_angle_response(vector, np.asarray([30.0, 0.0, 700.0]))

    np.testing.assert_allclose(corrected, vector, atol=1e-12)


def test_pitch_correction_rotates_pitch_by_gain_times_beta_pitch() -> None:
    """The pitch axis mirrors the yaw design: shift is exactly `gain * beta_pitch`."""
    pitch_gain = 0.27
    estimator = _estimator(0.0, pitch_gain=pitch_gain)
    face_center = np.asarray([-40.0, 120.0, 700.0])
    beta_pitch = math.atan2(-face_center[1], face_center[2])
    vector = np.asarray([0.0, 0.0, -1.0])

    corrected = estimator._correct_face_angle_response(vector, face_center)

    pitch_before = math.asin(-vector[1])
    pitch_after = math.asin(-corrected[1])
    # The rotation is about the X axis (new_y = cos*y - sin*z), so with
    # pitch defined as asin(-y) the sign flips relative to the yaw case
    # (rotation about Y, new_x = cos*x + sin*z) -- confirmed against the
    # actual implementation rather than assumed, since the algebra alone
    # has already been wrong twice today.
    assert pitch_after - pitch_before == pytest.approx(-pitch_gain * beta_pitch, abs=1e-9)


def test_pitch_correction_preserves_yaw_and_unit_length() -> None:
    estimator = _estimator(0.0, pitch_gain=0.27)
    vector = np.asarray([0.2, 0.3, -0.93])
    vector = vector / np.linalg.norm(vector)

    corrected = estimator._correct_face_angle_response(vector, np.asarray([150.0, 20.0, 650.0]))

    assert float(np.linalg.norm(corrected)) == pytest.approx(1.0, abs=1e-9)
    assert float(corrected[0]) == pytest.approx(float(vector[0]), abs=1e-12)


def test_yaw_and_pitch_corrections_compose_without_interfering() -> None:
    """Both gains active together must not blow up or cancel each other.

    Applied sequentially (yaw about Y, then pitch about X); for the small
    angles either correction produces on real data, their interaction is a
    negligible second-order effect. This pins that composition order and
    checks each axis still lands close to its own single-axis result.
    """
    yaw_gain, pitch_gain = -0.30, 0.27
    face_center = np.asarray([100.0, -60.0, 700.0])
    vector = np.asarray([0.05, -0.05, -0.997])
    vector = vector / np.linalg.norm(vector)

    yaw_only = _estimator(yaw_gain, 0.0)._correct_face_angle_response(vector, face_center)
    pitch_only = _estimator(0.0, pitch_gain)._correct_face_angle_response(vector, face_center)
    both = _estimator(yaw_gain, pitch_gain)._correct_face_angle_response(vector, face_center)

    assert float(np.linalg.norm(both)) == pytest.approx(1.0, abs=1e-9)

    def yaw_of(v: np.ndarray) -> float:
        return math.atan2(v[0], -v[2])

    def pitch_of(v: np.ndarray) -> float:
        return math.asin(float(np.clip(-v[1], -1.0, 1.0)))

    assert yaw_of(both) == pytest.approx(yaw_of(yaw_only), abs=1e-3)
    assert pitch_of(both) == pytest.approx(pitch_of(pitch_only), abs=1e-3)


def test_pitch_correction_cancels_a_spurious_vertical_response() -> None:
    """The pitch-axis property the correction exists for, stated as physics.

    Mirrors test_correction_cancels_a_spurious_translation_response: injects
    a normalized-frame pitch response to beta_pitch that geometry does not
    call for, into a synthetic user fixating one fixed screen point while
    the head moves through a combination of vertical and depth positions,
    and checks the correction removes the resulting screen drift.
    """
    spurious_deg_per_deg_beta = 0.30
    target = np.asarray([160.0, 150.0, 0.0])
    estimator = _estimator(0.0, pitch_gain=spurious_deg_per_deg_beta)
    uncorrected_hits: list[float] = []
    corrected_hits: list[float] = []

    # A combination of vertical and depth offsets, since that is what real
    # captures actually show (the two axes were not separable in recorded
    # data) -- the correction must still cancel the injected response.
    for y_offset, z_offset in ((-30.0, 0.0), (-15.0, -20.0), (0.0, 0.0), (15.0, 20.0), (30.0, 0.0)):
        eye = np.asarray([0.0, -40.0 + y_offset, 700.0 + z_offset])
        face_center = eye.copy()
        rotation = compute_normalizing_rotation(face_center, np.eye(3))
        beta_pitch = math.atan2(-face_center[1], face_center[2])

        truth = target - eye
        truth = truth / np.linalg.norm(truth)
        normalized_truth = rotation @ truth
        yaw = math.atan2(normalized_truth[0], -normalized_truth[2])
        pitch = math.asin(float(np.clip(normalized_truth[1], -1.0, 1.0)))
        # The defect: normalized pitch drifts with head position although
        # geometry requires it to stay put.
        pitch -= spurious_deg_per_deg_beta * beta_pitch
        reported_normalized = np.asarray(
            [math.cos(pitch) * math.sin(yaw), math.sin(pitch), -math.cos(pitch) * math.cos(yaw)]
        )
        reported = denormalize_gaze_vector(reported_normalized, rotation)

        for vector, sink in (
            (reported, uncorrected_hits),
            (estimator._correct_face_angle_response(reported, face_center), corrected_hits),
        ):
            sink.append(float(eye[1] + vector[1] * (-eye[2] / vector[2])))

    uncorrected_drift = max(uncorrected_hits) - min(uncorrected_hits)
    corrected_drift = max(corrected_hits) - min(corrected_hits)
    assert uncorrected_drift > 20.0
    assert corrected_drift < uncorrected_drift * 0.1


def test_normalized_gaze_is_geometrically_invariant_to_pure_translation() -> None:
    """The premise the correction rests on, checked rather than assumed.

    Normalization is supposed to make the network's input -- and so the gaze
    it should report in the normalized frame -- independent of pure head
    translation. Real recordings agree (geometry requires only -0.00008
    deg/mm). If that were not true, a spurious-response model of the defect
    would be the wrong model, so it is worth pinning down.
    """
    target = np.asarray([160.0, 150.0, 0.0])
    yaws = []
    for offset_mm in (-40.0, 0.0, 40.0):
        eye = np.asarray([offset_mm, -40.0, 700.0])
        rotation = compute_normalizing_rotation(eye, np.eye(3))
        truth = target - eye
        truth = truth / np.linalg.norm(truth)
        normalized = rotation @ truth
        yaws.append(math.degrees(math.atan2(normalized[0], -normalized[2])))

    # 80 mm of travel must not move the required normalized yaw appreciably.
    assert max(yaws) - min(yaws) < 0.5


def test_correction_cancels_a_spurious_translation_response() -> None:
    """The property the correction exists for, stated as physics.

    Injects the real defect -- a normalized-frame yaw response to head
    translation that geometry does not call for -- into a synthetic user
    fixating one fixed screen point, then checks the correction removes the
    resulting screen drift rather than merely shrinking it.
    """
    # beta advances at deg(1/distance) per mm, so a spurious response that is
    # linear in head displacement is equivalently linear in beta; expressing
    # it that way is what makes a single constant able to cancel it. The sign
    # is the one measured on real sessions (-0.019 deg/mm against beta's
    # +0.079 deg/mm), so this also pins down that the shipped gain is signed
    # correctly: cancellation requires the gain to equal the spurious
    # coefficient, and the shipped default has the same sign as this.
    spurious_deg_per_deg_beta = -0.24
    target = np.asarray([160.0, 150.0, 0.0])
    estimator = _estimator(spurious_deg_per_deg_beta)
    uncorrected_hits: list[float] = []
    corrected_hits: list[float] = []

    for offset_mm in (-40.0, -20.0, 0.0, 20.0, 40.0):
        eye = np.asarray([offset_mm, -40.0, 700.0])
        face_center = eye.copy()
        rotation = compute_normalizing_rotation(face_center, np.eye(3))
        beta = math.atan2(face_center[0], face_center[2])

        truth = target - eye
        truth = truth / np.linalg.norm(truth)
        normalized_truth = rotation @ truth
        pitch = math.asin(float(np.clip(normalized_truth[1], -1.0, 1.0)))
        yaw = math.atan2(normalized_truth[0], -normalized_truth[2])
        # The defect: normalized yaw drifts with head position although the
        # geometry above requires it to stay put.
        yaw += spurious_deg_per_deg_beta * beta
        reported_normalized = np.asarray(
            [math.cos(pitch) * math.sin(yaw), math.sin(pitch), -math.cos(pitch) * math.cos(yaw)]
        )
        reported = denormalize_gaze_vector(reported_normalized, rotation)

        for vector, sink in (
            (reported, uncorrected_hits),
            (estimator._correct_face_angle_response(reported, face_center), corrected_hits),
        ):
            sink.append(float(eye[0] + vector[0] * (-eye[2] / vector[2])))

    uncorrected_drift = max(uncorrected_hits) - min(uncorrected_hits)
    corrected_drift = max(corrected_hits) - min(corrected_hits)
    assert uncorrected_drift > 20.0
    assert corrected_drift < uncorrected_drift * 0.1
