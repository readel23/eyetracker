from __future__ import annotations

import cv2
import numpy as np
import pytest

from eyetracker.calibration.automatic_intrinsics import (
    AutomaticIntrinsicsSession,
    IntrinsicsObservation,
    estimate_automatic_intrinsics,
    personal_face_scale,
)
from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.vision.face_model import IRIS_DIAMETER_MM
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator
from eyetracker.vision.models import FaceObservation, HeadPose, PipelineMetrics, VisionResult


def _synthetic_observations(noise_px: float = 0.25) -> list[IntrinsicsObservation]:
    matrix = np.asarray([[930.0, 0.0, 638.0], [0.0, 918.0, 361.0], [0.0, 0.0, 1.0]])
    observations = []
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            rotation = np.radians(np.asarray([pitch, yaw, 1.5 * np.sin(row + column)]))
            translation = np.asarray(
                [55.0 * np.sin(column), 38.0 * np.cos(row), 590.0 + 25.0 * np.sin(row + column)]
            )
            points, _ = cv2.projectPoints(
                SolvePnPHeadPoseEstimator.MODEL_POINTS,
                rotation,
                translation,
                matrix,
                np.zeros(5),
            )
            rng = np.random.default_rng(row * 10 + column)
            points = points.reshape(-1, 2) + rng.normal(
                0.0, noise_px, (len(SolvePnPHeadPoseEstimator.MODEL_POINTS), 2)
            )
            facial_rotation, _ = cv2.Rodrigues(rotation)
            observations.append(
                IntrinsicsObservation(
                    points,
                    (1280, 720),
                    yaw,
                    pitch,
                    np.mean(points, axis=0) / np.asarray([1280.0, 720.0]),
                    facial_rotation,
                )
            )
    return observations


def _weak_depth_observations(
    face_scale: float, matrix: np.ndarray, noise_px: float = 0.25, with_iris: bool = False
) -> list[IntrinsicsObservation]:
    """Rotation-only views at a near-constant distance -- the regime the real
    automatic-intrinsics capture actually uses (it asks the user to "trace a
    small circle" with their head, giving angular but not depth diversity).
    Only +/-3mm of depth jitter, vs. +/-25mm in _synthetic_observations. See
    test_iris_scale_is_reported_without_materially_moving_the_multiview_focal_fit
    for what this regime does and does not make identifiable.

    The synthetic iris diameter is itself projected through cv2.projectPoints
    at the eye region's own depth (not the model origin's), the same way the
    real landmark points are -- the eyes sit ~40mm closer to the camera than
    the nose-tip origin MODEL_POINTS is defined relative to, and skipping that
    offset (e.g. computing iris_px from focal*diameter/translation_z directly)
    silently reintroduces a several-percent bias from the wrong reference
    depth, which the real pipeline never has since it measures both quantities
    directly from one image rather than from a formula.
    """
    scaled_model = SolvePnPHeadPoseEstimator.MODEL_POINTS * face_scale
    iris_centre = (
        np.asarray(
            [
                0.0,
                SolvePnPHeadPoseEstimator.MODEL_POINTS[3:7, 1].mean(),
                SolvePnPHeadPoseEstimator.MODEL_POINTS[3:7, 2].mean(),
            ]
        )
        * face_scale
    )
    half_iris = IRIS_DIAMETER_MM / 2.0
    iris_endpoints = np.asarray(
        [iris_centre + [half_iris, 0.0, 0.0], iris_centre - [half_iris, 0.0, 0.0]]
    )
    observations = []
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            rotation = np.radians(np.asarray([pitch, yaw, 1.5 * np.sin(row + column)]))
            distance = 590.0 + 3.0 * np.sin(row + column)
            translation = np.asarray([55.0 * np.sin(column), 38.0 * np.cos(row), distance])
            points, _ = cv2.projectPoints(scaled_model, rotation, translation, matrix, np.zeros(5))
            rng = np.random.default_rng(row * 10 + column)
            points = points.reshape(-1, 2) + rng.normal(0.0, noise_px, (len(scaled_model), 2))
            facial_rotation, _ = cv2.Rodrigues(rotation)
            if with_iris:
                iris_2d, _ = cv2.projectPoints(
                    iris_endpoints, rotation, translation, matrix, np.zeros(5)
                )
                iris_2d = iris_2d.reshape(-1, 2)
                iris_px = float(np.linalg.norm(iris_2d[0] - iris_2d[1]))
            else:
                iris_px = float("nan")
            observations.append(
                IntrinsicsObservation(
                    points,
                    (1280, 720),
                    yaw,
                    pitch,
                    np.mean(points, axis=0) / np.asarray([1280.0, 720.0]),
                    facial_rotation,
                    iris_px,
                )
            )
    return observations


def test_personal_face_scale_recovers_a_known_non_canonical_face_size() -> None:
    true_matrix = np.asarray([[1400.0, 0.0, 640.0], [0.0, 1400.0, 360.0], [0.0, 0.0, 1.0]])
    observations = _weak_depth_observations(1.15, true_matrix, noise_px=0.1, with_iris=True)

    scale = personal_face_scale(observations)

    assert scale is not None
    assert scale == pytest.approx(1.15, abs=0.03)


def test_personal_face_scale_is_none_without_iris_evidence() -> None:
    observations = _weak_depth_observations(1.15, np.eye(3) * 1000, with_iris=False)
    assert personal_face_scale(observations) is None


def test_iris_scale_is_reported_without_materially_moving_the_multiview_focal_fit() -> None:
    """Correcting an initial hypothesis: multi-view rigid-face calibration with
    per-view free rotation AND translation turns out to identify focal length
    correctly even when the assumed object size is wrong by 15%, as long as the
    object's internal *shape* (relative proportions) is correct -- the scale
    error is absorbed entirely into each view's fitted translation.z instead
    (verified empirically here: both with and without the iris correction,
    fx/fy land within ~1px of the true 1400, not near the naively-expected
    1400*1.15=1610). This is *not* the mechanism behind the ~47% real-world
    focal discrepancy measured on the user's session in docs/RESEARCH_LOG.md;
    that gap needs a different explanation (see the corrected write-up there).

    personal_face_scale is kept and applied to _fit_pinhole anyway because it
    is independently useful: it is the same measurement that fixes the
    confirmed, separate face-model-scale error (~12% on that session) affecting
    every live solvePnP distance/XYZ estimate, and giving the bundle
    adjustment a correctly-sized object makes its internally reported
    per-view distances physically meaningful. This test exists to keep that
    narrower, honest claim from silently regressing back into the disproven
    "fixes focal length" one.
    """
    true_focal = 1400.0
    true_matrix = np.asarray([[true_focal, 0.0, 640.0], [0.0, true_focal, 360.0], [0.0, 0.0, 1.0]])
    true_face_scale = 1.15  # this user's face is 15% larger than the canonical model

    without_iris = estimate_automatic_intrinsics(
        _weak_depth_observations(true_face_scale, true_matrix, with_iris=False), camera_index=0
    )
    with_iris = estimate_automatic_intrinsics(
        _weak_depth_observations(true_face_scale, true_matrix, with_iris=True), camera_index=0
    )

    without_iris_focal = float(
        np.mean([without_iris.intrinsics.matrix[0, 0], without_iris.intrinsics.matrix[1, 1]])
    )
    with_iris_focal = float(
        np.mean([with_iris.intrinsics.matrix[0, 0], with_iris.intrinsics.matrix[1, 1]])
    )

    assert with_iris.personal_face_scale_applied == pytest.approx(true_face_scale, abs=0.03)
    assert without_iris.personal_face_scale_applied is None
    # Both land close to the true focal length regardless of the iris
    # correction -- the point of this test is that this does NOT regress.
    assert abs(with_iris_focal - true_focal) / true_focal < 0.02
    assert abs(without_iris_focal - true_focal) / true_focal < 0.02


def test_multiview_face_intrinsics_recovers_stable_pinhole_model() -> None:
    estimate = estimate_automatic_intrinsics(_synthetic_observations(), camera_index=3)

    assert estimate.intrinsics.camera_index == 3
    assert estimate.intrinsics.source == "automatic-face-pinhole"
    assert estimate.intrinsics.confidence == estimate.confidence
    assert estimate.rms_px < 0.5
    assert estimate.p95_view_rms_px < 0.7
    assert estimate.split_focal_difference_relative < 0.05
    assert estimate.cross_holdout_p95_px < 0.7
    assert estimate.principal_point_uncertainty_px < 30.0
    assert estimate.rotation_agreement_p95_deg < 1.0
    assert abs(estimate.intrinsics.matrix[0, 0] - 930.0) < 35.0
    assert abs(estimate.intrinsics.matrix[1, 1] - 918.0) < 35.0
    np.testing.assert_array_equal(estimate.intrinsics.distortion, np.zeros(5))


def test_multiview_face_intrinsics_constrains_the_principal_point_to_the_image_centre() -> None:
    """A face only covers the image centre, where the principal point is not
    identifiable and merely absorbs landmark noise. It must stay pinned to the
    geometric centre so focal length remains well conditioned, even when the
    synthetic truth is deliberately offset from it (638/361 here)."""
    estimate = estimate_automatic_intrinsics(_synthetic_observations(), camera_index=3)

    assert estimate.intrinsics.matrix[0, 2] == pytest.approx(1280.0 / 2.0)
    assert estimate.intrinsics.matrix[1, 2] == pytest.approx(720.0 / 2.0)
    # A pinned parameter has no fitted spread, so it must not keep contributing
    # a penalty term that would silently inflate the reported confidence.
    assert estimate.principal_point_uncertainty_px == pytest.approx(0.0)


def test_intrinsics_rejects_rather_than_silently_absorbs_a_gross_shape_mismatch() -> None:
    """The chin and eye corners now participate in the fit (see
    _intrinsics_model_points()'s docstring for why), so a badly shape-mismatched
    capture -- not just uniform scale, but per-point distortion no real face
    has -- can no longer be excluded by construction. It should instead be
    caught by the rigid-subset quality gate and rejected outright, rather than
    silently accepted with a biased focal length. This replaces a prior version
    of this test asserting the old exclude-by-construction behaviour, which the
    new point set makes impossible to preserve; rejection is the safe
    replacement property. A real session's actual eye-corner shape variation
    (measured at ~8.7% between outer and inner corner ratios,
    docs/RESEARCH_LOG.md) is far smaller than this synthetic distortion and is
    NOT rejected -- see test_iris_scale_is_reported_without_materially_moving_...
    and the real-data evidence cited in _intrinsics_model_points().
    """
    observations = []
    non_rigid = np.asarray([2, 3, 4, 5, 6])
    base = _synthetic_observations()
    for index, item in enumerate(base):
        points = item.landmark_points_px.copy()
        phase = index / max(len(base) - 1, 1)
        points[non_rigid, 0] += 7.0 + 5.0 * np.sin(phase * np.pi * 2.0)
        points[non_rigid, 1] += np.asarray([10.0, -5.0, 4.0, -7.0, 8.0])
        observations.append(
            IntrinsicsObservation(
                points,
                item.frame_size_px,
                item.yaw_deg,
                item.pitch_deg,
                item.face_center_normalized,
                item.facial_rotation_matrix,
            )
        )

    with pytest.raises(ValueError, match="reprojection is too large"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def test_multiview_face_intrinsics_rejects_unobservable_pose_coverage() -> None:
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg * 0.1,
            item.pitch_deg * 0.1,
            item.face_center_normalized,
            item.facial_rotation_matrix,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="under-observed"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def test_multiview_face_intrinsics_rejects_unobservable_principal_point() -> None:
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg,
            item.pitch_deg,
            np.asarray([0.5, 0.5]),
            item.facial_rotation_matrix,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="principal point is under-observed"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def test_multiview_face_intrinsics_rejects_independent_rotation_disagreement() -> None:
    wrong_rotation, _ = cv2.Rodrigues(np.asarray([0.9, 0.0, 0.0]))
    observations = [
        IntrinsicsObservation(
            item.landmark_points_px,
            item.frame_size_px,
            item.yaw_deg,
            item.pitch_deg,
            item.face_center_normalized,
            wrong_rotation,
        )
        for item in _synthetic_observations()
    ]

    with pytest.raises(ValueError, match="independent facial rotation"):
        estimate_automatic_intrinsics(observations, camera_index=0)


def _intrinsics_capture_result(
    sequence: int,
    yaw: float,
    pitch: float,
    distance: float,
    timestamp: float,
    *,
    tx: float = 0.0,
    ty: float = 0.0,
) -> VisionResult:
    """A live VisionResult with real projected landmarks at LANDMARK_INDICES,
    for driving AutomaticIntrinsicsSession.update() the way the live pipeline
    does -- unlike _synthetic_observations, which builds IntrinsicsObservation
    directly and never exercises the capture session's own coverage gating.
    tx/ty give the same incidental image-space wandering _synthetic_observations
    uses, needed to satisfy the session's own image_coverage requirement.
    """
    matrix = np.asarray([[930.0, 0.0, 638.0], [0.0, 918.0, 361.0], [0.0, 0.0, 1.0]])
    rotation = np.radians(np.asarray([pitch, yaw, 0.0]))
    translation = np.asarray([tx, ty, distance])
    projected, _ = cv2.projectPoints(
        SolvePnPHeadPoseEstimator.MODEL_POINTS, rotation, translation, matrix, np.zeros(5)
    )
    pixels = np.zeros((478, 3), dtype=np.float64)
    pixels[SolvePnPHeadPoseEstimator.LANDMARK_INDICES, :2] = projected.reshape(-1, 2)
    face = FaceObservation(pixels.copy(), pixels, 1.0)
    head_pose = HeadPose(yaw=yaw, pitch=pitch, tz=distance, confidence=1.0)
    vector = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    ray = GazeRay(np.asarray([0.0, 0.0, distance]), vector)
    return VisionResult(
        sequence=sequence,
        timestamp_unix=timestamp,
        source_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        annotated_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        face=face,
        head_pose=head_pose,
        left_eye=None,
        right_eye=None,
        gaze=GazePrediction(0.0, 0.0, vector, 1.0, ray, 1.0, "fake"),
        screen_point=None,
        calibration_features=None,
        blink=False,
        blink_state="open",
        confidence=1.0,
        gaze_valid=False,
        metrics=PipelineMetrics(1.0, 2.0, 3.0, 30.0),
    )


def test_automatic_intrinsics_session_does_not_complete_on_rotation_only_capture() -> None:
    """FAST-circle rotation with the near-constant distance the real "trace a
    small circle" instruction actually produces (see _weak_depth_observations'
    docstring) is a known-degenerate configuration for jointly separating
    focal length, distance and object scale. The capture session must not
    call itself complete on rotation alone -- it needs genuine near/far
    coverage too (depth_coverage_mm), which is what the "lean closer then
    farther" instruction addition exists to collect.
    """
    session = AutomaticIntrinsicsSession(settle_seconds=0.0, min_samples=20)
    sequence = 0
    now = session._started
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            sequence += 1
            now += 0.1
            distance = 590.0 + 3.0 * np.sin(row + column)  # +/-3mm: incidental jitter only
            session.update(
                _intrinsics_capture_result(
                    sequence,
                    float(yaw),
                    float(pitch),
                    distance,
                    now,
                    tx=55.0 * np.sin(column),
                    ty=38.0 * np.cos(row),
                ),
                now=now,
            )

    assert len(session.observations) >= 20
    assert session.coverage_deg[0] >= 18.0
    assert session.coverage_deg[1] >= 12.0
    assert session.depth_coverage_mm < 60.0
    assert not session.complete
    # Rotation/image coverage were satisfied, so the session should already
    # have advanced to asking specifically for depth motion, not still be
    # showing the rotation instruction the user already completed.
    assert session.phase == "depth"


def test_automatic_intrinsics_session_completes_with_near_far_coverage() -> None:
    session = AutomaticIntrinsicsSession(settle_seconds=0.0, min_samples=20)
    sequence = 0
    now = session._started
    for row, pitch in enumerate(np.linspace(-9.0, 9.0, 5)):
        for column, yaw in enumerate(np.linspace(-13.0, 13.0, 7)):
            sequence += 1
            now += 0.1
            # Genuine lean-closer/lean-farther motion, comparable in spirit
            # to the +/-25mm used in _synthetic_observations.
            distance = 590.0 + 35.0 * np.sin(row + column)
            session.update(
                _intrinsics_capture_result(
                    sequence,
                    float(yaw),
                    float(pitch),
                    distance,
                    now,
                    tx=55.0 * np.sin(column),
                    ty=38.0 * np.cos(row),
                ),
                now=now,
            )

    assert session.depth_coverage_mm >= 60.0
    assert session.complete
    assert session.phase == "depth"


def test_automatic_intrinsics_session_starts_in_the_rotate_phase() -> None:
    """calibration_dialog.py picks its instruction text from `phase`: "rotate"
    before rotation/image coverage are satisfied, "depth" after. A session
    that has barely started (one frame, no meaningful rotation yet) must
    still be asking the user to rotate, not to lean -- the opposite order
    would show "now lean closer/farther" before the user has done anything.
    """
    session = AutomaticIntrinsicsSession(settle_seconds=0.0, min_samples=20)
    now = session._started + 0.1
    session.update(_intrinsics_capture_result(1, 0.0, 0.0, 590.0, now), now=now)

    assert session.phase == "rotate"
