from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.vision.face_model import IRIS_DIAMETER_MM, iris_diameter_px
from eyetracker.vision.head_pose import (
    SolvePnPHeadPoseEstimator,
    rotation_from_facial_transformation,
)
from eyetracker.vision.models import VisionResult

# Indices, within the 11-point LANDMARK_INDICES/MODEL_POINTS ordering, of the
# outer and inner eye-corner pairs. Both are stable, non-silhouette anatomical
# points (unlike the temple/cheek positions in the same 11-point set, whose
# visible position slides across the skull surface as the head turns), so
# their canonical separation is a meaningful physical reference length.
_EYE_CORNER_PAIRS = ((3, 4), (5, 6))
# A real adult head is not going to be outside roughly this range relative to
# the canonical MediaPipe model; a computed correction outside it indicates a
# bad measurement (poor lighting, partial occlusion, motion blur) rather than
# real anatomy, and is discarded rather than applied.
_PLAUSIBLE_SCALE_RANGE = (0.75, 1.35)
# Acceptance gate for the rigid-subset reprojection residual (see
# `_IntrinsicsFit.rigid_subset_per_view_errors`). Fitting on all 11 points
# (instead of the old 6-point rigid-only fit) trades a higher noise floor for
# far better depth conditioning, so the old 6-point-era limits (3.0/4.5 px)
# no longer describe a healthy fit -- re-derived from 13 real recorded
# sessions spanning 2026-08-13..2026-08-19 (one user, two cameras), whose
# rigid_rms ranged 2.45-3.16 px (p90 3.14) and rigid_p95 ranged 2.94-4.33 px
# (p90 4.03) with no independent quality signal indicating any of them were
# bad captures. The old limit sat almost exactly at that p90, so it was
# rejecting a healthy fraction of normal sessions. These limits keep ~25-30%
# margin above the observed max instead of sitting at the observed edge.
# Still only one user/camera pair's worth of evidence -- revisit once
# multi-camera/multi-user data exists (see docs/RESEARCH_LOG.md).
_RIGID_RMS_LIMIT_PX = 4.0
_RIGID_P95_LIMIT_PX = 5.5


def _intrinsics_model_points() -> NDArray[np.float64]:
    """The point set used to fit focal length -- deliberately not
    `SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS`.

    That 6-point subset (nose, forehead, temples, cheeks) is tuned for live
    per-frame pose *robustness*: it excludes the mouth because speaking used to
    move the solvePnP pose, and it is dominated by the temple/cheek pair, whose
    visible position slides across the skull's rounded surface as the head
    turns rather than staying at a fixed physical point. For live tracking
    that is the right trade-off. But it also means those 4 of 6 points sit at
    a narrow Z range (94.8-99.1mm) with almost no depth structure outside
    them (the other two, nose and forehead, sit on the X=0 midline and
    contribute width, i.e. contribute little independent perspective
    information toward focal length either) -- there just is not enough
    genuine 3D depth extent in that subset to strongly constrain focal length
    from perspective effects. Measured directly on a real recorded session
    (docs/RESEARCH_LOG.md): fitting with the 6-point rigid subset gave a focal
    length of 1108px against an independent (iris-anchored, tape-measured)
    ground truth of 1605px -- a 31% error -- while fitting with all 11 points
    (adding the eye corners and chin, whose Z depth of 0-43mm gives the fit
    real perspective structure to work with) gave 1608px, and was *also* more
    repeatable across interleaved-split refits (0.3% vs 1.8% focal
    disagreement) despite the eye corners and chin being individually less
    perfectly rigid than temples/cheeks. Automatic-intrinsics fitting is a
    one-time, offline-ish process that can afford the full point set for
    better-conditioned geometry; live per-frame pose tracking keeps its own,
    separate, robustness-first subset unchanged.
    """
    return SolvePnPHeadPoseEstimator.MODEL_POINTS


def _intrinsics_image_points(observation: IntrinsicsObservation) -> NDArray[np.float64]:
    points = np.asarray(observation.landmark_points_px, dtype=np.float64)
    if points.shape != (len(SolvePnPHeadPoseEstimator.MODEL_POINTS), 2):
        raise ValueError("automatic intrinsics landmark evidence has an invalid shape")
    return points


def _rigid_model_points() -> NDArray[np.float64]:
    """The historically rigid 6-point subset, used only for post-hoc quality
    gating of a fit produced from `_intrinsics_model_points()`'s full 11 --
    not for the fit itself. See `_IntrinsicsFit.rigid_subset_per_view_errors`.
    """
    return SolvePnPHeadPoseEstimator.MODEL_POINTS[SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS]


def personal_face_scale(observations: list[IntrinsicsObservation]) -> float | None:
    """Estimate this user's face scale relative to the canonical model.

    For any two image points, separation_px = f * size_mm / Z. Dividing an
    eye-corner separation by the iris diameter cancels both f and Z, leaving a
    direct estimate of this user's real eye-corner separation in millimetres,
    with no focal length or distance assumption involved -- the same role a
    printed checkerboard plays (a reference object of known physical size),
    without requiring one; see docs/RESEARCH_LOG.md for the derivation and for
    what this measurement does and does not fix (it does not materially change
    the multi-view focal-length fit -- an earlier hypothesis that it would has
    been corrected there -- but it does correct the model's absolute size,
    which every live solvePnP distance/XYZ estimate depends on).

    Returns ``None`` (meaning: use the unscaled canonical model, today's
    behaviour) if too few observations carry a usable iris measurement, or if
    the computed scale falls outside a physiologically plausible range.
    """
    model = SolvePnPHeadPoseEstimator.MODEL_POINTS
    ratios: list[float] = []
    for observation in observations:
        if not math.isfinite(observation.iris_diameter_px) or observation.iris_diameter_px <= 0.0:
            continue
        px_per_mm = observation.iris_diameter_px / IRIS_DIAMETER_MM
        points = np.asarray(observation.landmark_points_px, dtype=np.float64)
        for first, second in _EYE_CORNER_PAIRS:
            measured_px = float(np.linalg.norm(points[first] - points[second]))
            model_mm = float(np.linalg.norm(model[first] - model[second]))
            if model_mm <= 0.0:
                continue
            measured_mm = measured_px / px_per_mm
            ratios.append(measured_mm / model_mm)
    # Each usable observation contributes two ratios (outer + inner corners),
    # so this requires roughly a dozen independent views, matching the scale
    # of evidence the multi-view intrinsics fit itself already requires.
    if len(ratios) < 24:
        return None
    scale = float(np.median(ratios))
    lower, upper = _PLAUSIBLE_SCALE_RANGE
    if not lower <= scale <= upper:
        return None
    return scale


@dataclass(frozen=True, slots=True)
class IntrinsicsObservation:
    landmark_points_px: NDArray[np.float64]
    frame_size_px: tuple[int, int]
    yaw_deg: float
    pitch_deg: float
    face_center_normalized: NDArray[np.float64]
    facial_rotation_matrix: NDArray[np.float64] | None = None
    # NaN (not simply absent/None, to keep this a plain float column in the
    # serialized numeric run store) for observations captured before this
    # field existed, or where the iris was not detected in that frame.
    iris_diameter_px: float = math.nan
    # Rough, uncalibrated head-pose depth (mm) at capture time, from the
    # live estimator's fallback camera matrix -- intrinsics are not known
    # yet at this stage. Not metrically trustworthy on its own, but its
    # *relative* spread across observations is what AutomaticIntrinsicsSession
    # uses to require genuine near/far coverage rather than rotation alone
    # (see depth_coverage_mm): a "thin volume" of near-identical distances is
    # a known degenerate configuration for jointly separating focal length,
    # distance and object scale. NaN for observations captured before this
    # field existed, or where head-pose depth was unavailable.
    depth_mm: float = math.nan


@dataclass(frozen=True, slots=True)
class AutomaticIntrinsicsEstimate:
    intrinsics: CameraIntrinsics
    observation_count: int
    rejected_count: int
    rms_px: float
    p95_view_rms_px: float
    split_focal_difference_relative: float
    split_principal_point_difference_px: float
    focal_uncertainty_relative: float
    principal_point_uncertainty_px: float
    face_center_coverage_normalized: NDArray[np.float64]
    cross_holdout_p95_px: float
    rotation_agreement_median_deg: float
    rotation_agreement_p95_deg: float
    yaw_coverage_deg: float
    pitch_coverage_deg: float
    confidence: float
    # None means the canonical (unscaled) face model was used because too few
    # views carried a usable iris measurement, or the computed scale fell
    # outside the plausible physiological range; see personal_face_scale().
    personal_face_scale_applied: float | None = None


class AutomaticIntrinsicsSession:
    """Collect a short multi-view rigid-face sequence before gaze calibration."""

    def __init__(
        self,
        *,
        settle_seconds: float = 0.6,
        timeout_seconds: float = 18.0,
        min_samples: int = 36,
        minimum_interval_seconds: float = 0.06,
    ) -> None:
        self.settle_seconds = float(settle_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.min_samples = int(min_samples)
        self.minimum_interval_seconds = float(minimum_interval_seconds)
        self.observations: list[IntrinsicsObservation] = []
        self.complete = False
        self.timed_out = False
        self.failure_reason = ""
        # A user reading one combined "trace a circle and lean closer then
        # farther" instruction can satisfy it by only rotating -- rotation
        # alone still reaches the depth_coverage_mm requirement often enough
        # (via incidental depth changes from the rotation itself) to complete
        # without the user ever consciously leaning, defeating the point of
        # asking for it. Splitting into two sequential, single-purpose
        # instructions removes that ambiguity: "rotate" is shown until
        # rotation/image coverage are satisfied, then "depth" is shown for
        # whatever is still missing. This only changes which instruction
        # calibration_dialog.py displays; the completion requirement itself
        # (both coverages, checked in update() below) is unchanged.
        self.phase = "rotate"
        self._started = time.monotonic()
        self._last_timestamp = float("-inf")
        self._last_sequence = -1

    @property
    def coverage_deg(self) -> tuple[float, float]:
        if len(self.observations) < 2:
            return 0.0, 0.0
        poses = np.asarray(
            [[item.yaw_deg, item.pitch_deg] for item in self.observations], dtype=np.float64
        )
        span = np.ptp(poses, axis=0)
        return float(span[0]), float(span[1])

    @property
    def image_coverage(self) -> tuple[float, float]:
        if len(self.observations) < 2:
            return 0.0, 0.0
        centers = np.asarray(
            [item.face_center_normalized for item in self.observations], dtype=np.float64
        )
        span = np.ptp(centers, axis=0)
        return float(span[0]), float(span[1])

    @property
    def depth_coverage_mm(self) -> float:
        """Spread of the rough, uncalibrated capture-time depth (mm).

        Rotation alone lets focal length be recovered from perspective
        distortion of a known-shape object, but jointly separating focal
        length, distance and object *scale* (the bundle-adjustment path
        this coverage requirement exists for) additionally needs genuine
        near/far motion -- a "thin volume" of near-identical distances is a
        known degenerate configuration in camera calibration. Empirically,
        every session recorded before this requirement existed had only
        2.6-6.9% of its median distance in incidental depth spread from
        head bob alone (docs/RESEARCH_LOG.md), nowhere near enough.
        """
        depths = np.asarray(
            [item.depth_mm for item in self.observations if math.isfinite(item.depth_mm)],
            dtype=np.float64,
        )
        if len(depths) < 2:
            return 0.0
        return float(np.ptp(depths))

    @property
    def progress(self) -> float:
        yaw, pitch = self.coverage_deg
        coverage_x, coverage_y = self.image_coverage
        return min(
            1.0,
            len(self.observations) / self.min_samples,
            yaw / 18.0,
            pitch / 12.0,
            coverage_x / 0.05,
            coverage_y / 0.04,
            self.depth_coverage_mm / 60.0,
        )

    def restart_settle(self, now: float | None = None) -> None:
        self._started = time.monotonic() if now is None else float(now)

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete or self.timed_out:
            return
        current = time.monotonic() if now is None else float(now)
        elapsed = current - self._started
        if elapsed < self.settle_seconds:
            return
        if elapsed >= self.timeout_seconds:
            yaw, pitch = self.coverage_deg
            coverage_x, coverage_y = self.image_coverage
            self.timed_out = True
            self.failure_reason = (
                "automatic lens calibration lacked independent head views "
                f"(samples {len(self.observations)}/{self.min_samples}, "
                f"yaw {yaw:.1f}/18 deg, pitch {pitch:.1f}/12 deg, "
                f"image X {coverage_x:.1%}/5%, Y {coverage_y:.1%}/4%, "
                f"depth {self.depth_coverage_mm:.0f}/60 mm)"
            )
            return
        if (
            result is None
            or result.sequence <= self._last_sequence
            or result.timestamp_unix - self._last_timestamp < self.minimum_interval_seconds
        ):
            return
        self._last_sequence = result.sequence
        if result.face is None or result.head_pose.confidence < 0.08:
            return
        indices = SolvePnPHeadPoseEstimator.LANDMARK_INDICES
        if result.face.landmarks_pixels.shape[0] <= int(indices.max()):
            return
        height, width = result.source_bgr.shape[:2]
        points = np.asarray(result.face.landmarks_pixels[indices, :2], dtype=np.float64)
        if points.shape != (len(indices), 2) or not np.all(np.isfinite(points)):
            return
        center = np.mean(points, axis=0) / np.asarray([width, height], dtype=np.float64)
        iris_px = iris_diameter_px(result.face.landmarks_pixels)
        depth_mm = (
            float(result.head_pose.tz)
            if math.isfinite(result.head_pose.tz) and result.head_pose.tz > 0.0
            else math.nan
        )
        observation = IntrinsicsObservation(
            points.copy(),
            (int(width), int(height)),
            float(result.head_pose.yaw),
            float(result.head_pose.pitch),
            center,
            rotation_from_facial_transformation(result.face.transformation_matrix),
            iris_px if iris_px is not None else math.nan,
            depth_mm,
        )
        if self.observations:
            previous = self.observations[-1]
            pose_change = math.hypot(
                observation.yaw_deg - previous.yaw_deg,
                observation.pitch_deg - previous.pitch_deg,
            )
            center_change = float(
                np.linalg.norm(observation.face_center_normalized - previous.face_center_normalized)
            )
            # Do not let dozens of near-identical frames manufacture confidence.
            if pose_change < 0.35 and center_change < 0.003:
                return
        self.observations.append(observation)
        self._last_timestamp = result.timestamp_unix
        yaw, pitch = self.coverage_deg
        rotation_satisfied = bool(
            yaw >= 18.0
            and pitch >= 12.0
            and self.image_coverage[0] >= 0.05
            and self.image_coverage[1] >= 0.04
        )
        if self.phase == "rotate" and rotation_satisfied:
            self.phase = "depth"
        self.complete = bool(
            len(self.observations) >= self.min_samples
            and rotation_satisfied
            and self.depth_coverage_mm >= 60.0
        )


@dataclass(frozen=True, slots=True)
class _IntrinsicsFit:
    matrix: NDArray[np.float64]
    rms: float
    per_view_errors: NDArray[np.float64]
    focal_uncertainty_relative: float
    principal_point_uncertainty_px: float
    # Reprojection error of *only* the historically rigid 6-point subset
    # (nose, forehead, temples, cheeks), evaluated at the same fitted per-view
    # pose but restricted to those points, even though the fit itself used all
    # 11. Quality/outlier gating uses this instead of `per_view_errors`
    # because the eye-corner/chin points included in the fit for their
    # perspective information are individually less perfectly rigid and
    # legitimately carry a higher residual on their own (measured on a real
    # session: rigid-subset RMS ~2.6px vs eye/chin-subset RMS ~4.7px under the
    # same fit) -- mixing them into one quality number would either force
    # loosening the gate for everyone or reject good fits. See
    # docs/RESEARCH_LOG.md and _intrinsics_model_points().
    rigid_subset_per_view_errors: NDArray[np.float64]


def _fit_pinhole(
    observations: list[IntrinsicsObservation],
    image_size: tuple[int, int],
    object_scale: float = 1.0,
) -> _IntrinsicsFit:
    width, height = image_size
    # A face's true size is generally not the canonical model's. Scaling the
    # object points to this user's own measured size (personal_face_scale)
    # does NOT materially change the fitted focal length -- multi-view
    # calibration with free per-view rotation/translation identifies focal
    # length from the object's internal *shape*, independent of its absolute
    # scale, and absorbs a uniform scale error entirely into each view's
    # fitted translation.z instead (verified empirically; see the
    # corresponding test and docs/RESEARCH_LOG.md, which also corrects an
    # earlier, wrong hypothesis that this fixes a focal-length ambiguity).
    # It is applied anyway because it independently corrects the confirmed,
    # separate face-model-scale error that biases every reported per-view
    # distance and, more importantly, every live solvePnP XYZ estimate in
    # head_pose.py once personalized there too.
    scaled_model = _intrinsics_model_points() * float(object_scale)
    object_points = [scaled_model.astype(np.float32).copy() for _ in observations]
    image_points = [_intrinsics_image_points(item).astype(np.float32) for item in observations]
    focal = float(max(width, height))
    initial = np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_ZERO_TANGENT_DIST
        # A face occupies only the central image region, where focal length and
        # principal point are strongly correlated and the principal point is
        # effectively unidentifiable: it absorbs landmark noise instead of
        # measuring real sensor/lens decentring. Measured on a real recorded
        # session (docs/RESEARCH_LOG.md): letting it float moved the principal
        # point 67 px (9% of frame height) off centre while improving RMS by
        # only 5.4% (0.861 -> 0.817 px), and the solver still reported a
        # confident 14 px uncertainty for it. Sensor-to-lens decentring is a
        # manufacturing tolerance normally well under 2% of the frame, so a
        # 9% offset is far more likely to be fitted noise than real optics.
        # Constraining it leaves focal length better conditioned. A
        # checkerboard profile (scripts/calibrate_camera.py) still estimates
        # the principal point properly and takes precedence when available.
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    try:
        rms, matrix, distortion, rvecs, tvecs, intrinsic_std, _, per_view = (
            cv2.calibrateCameraExtended(
                object_points,
                image_points,
                image_size,
                initial,
                np.zeros(5, dtype=np.float64),
                flags=flags,
            )
        )
    except cv2.error as exc:
        raise ValueError("automatic pinhole solve failed") from exc
    per_view_errors = np.asarray(per_view, dtype=np.float64).reshape(-1)
    standard = np.asarray(intrinsic_std, dtype=np.float64).reshape(-1)
    focal_uncertainty = float(
        max(
            standard[0] / max(float(matrix[0, 0]), 1e-9),
            standard[1] / max(float(matrix[1, 1]), 1e-9),
        )
    )
    principal_uncertainty = float(math.hypot(standard[2], standard[3]))
    rigid_model = _rigid_model_points() * float(object_scale)
    rigid_positions = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
    rigid_errors = []
    for index in range(len(observations)):
        projected, _ = cv2.projectPoints(
            rigid_model, rvecs[index], tvecs[index], matrix, distortion
        )
        residual = np.linalg.norm(
            projected.reshape(-1, 2) - image_points[index][rigid_positions], axis=1
        )
        rigid_errors.append(float(np.sqrt(np.mean(residual**2))))
    return _IntrinsicsFit(
        np.asarray(matrix, dtype=np.float64),
        float(rms),
        per_view_errors,
        focal_uncertainty,
        principal_uncertainty,
        np.asarray(rigid_errors, dtype=np.float64),
    )


def _rotation_distance_degrees(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    relative = first.T @ second
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _pose_diagnostics(
    observations: list[IntrinsicsObservation],
    matrix: NDArray[np.float64],
    object_scale: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Held-out pose reconstruction and rotation-agreement diagnostics.

    solvePnP itself uses all 11 points -- more points make for a better-posed
    solve -- but the returned reprojection error is measured on the rigid
    6-point subset only, for the same reason `_fit_pinhole` gates on it: the
    eye-corner/chin points legitimately reproject less tightly on their own,
    and this reprojection error is compared directly against the rigid-only
    fit-quality gate in `estimate_automatic_intrinsics`.
    """
    rigid_model = _rigid_model_points() * float(object_scale)
    rigid_positions = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
    reprojection_errors = []
    rotation_errors = []
    for item in observations:
        model_points = _intrinsics_model_points() * float(object_scale)
        image_points = _intrinsics_image_points(item)
        rotation_guess = np.zeros((3, 1), dtype=np.float64)
        translation_guess = np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64)
        try:
            success, rotation, translation = cv2.solvePnP(
                model_points,
                image_points,
                matrix,
                np.zeros(5, dtype=np.float64),
                rotation_guess,
                translation_guess,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            continue
        if not success or float(translation[2, 0]) <= 1.0:
            continue
        projected, _ = cv2.projectPoints(
            rigid_model,
            rotation,
            translation,
            matrix,
            np.zeros(5, dtype=np.float64),
        )
        residuals = np.linalg.norm(projected.reshape(-1, 2) - image_points[rigid_positions], axis=1)
        reprojection_errors.append(float(np.sqrt(np.mean(residuals**2))))
        if item.facial_rotation_matrix is not None:
            pnp_rotation, _ = cv2.Rodrigues(rotation)
            rotation_errors.append(
                _rotation_distance_degrees(pnp_rotation, item.facial_rotation_matrix)
            )
    return (
        np.asarray(reprojection_errors, dtype=np.float64),
        np.asarray(rotation_errors, dtype=np.float64),
    )


def estimate_automatic_intrinsics(
    observations: list[IntrinsicsObservation], camera_index: int
) -> AutomaticIntrinsicsEstimate:
    """Estimate observable pinhole intrinsics and reject unstable solutions.

    Face-only motion does not reliably identify lens distortion because the
    face usually occupies the central image. Distortion therefore remains
    explicitly unobserved (zero in this pinhole model), never fitted to noise.
    Wide-angle cameras still require a checkerboard/known-pattern profile.
    """
    if len(observations) < 24:
        raise ValueError("automatic intrinsics need at least 24 independent face views")
    sizes = {item.frame_size_px for item in observations}
    if len(sizes) != 1:
        raise ValueError("camera resolution changed during automatic intrinsics capture")
    image_size = next(iter(sizes))
    poses = np.asarray([[item.yaw_deg, item.pitch_deg] for item in observations])
    coverage = np.ptp(poses, axis=0)
    if coverage[0] < 16.0 or coverage[1] < 10.0:
        raise ValueError(
            "automatic intrinsics are under-observed: more yaw and pitch diversity is required"
        )
    center_coverage = np.ptp(
        np.asarray([item.face_center_normalized for item in observations], dtype=np.float64),
        axis=0,
    )
    if center_coverage[0] < 0.04 or center_coverage[1] < 0.03:
        raise ValueError(
            "automatic principal point is under-observed: move the whole head around the image, "
            f"not only rotate it (coverage X {center_coverage[0]:.1%}/4%, "
            f"Y {center_coverage[1]:.1%}/3%)"
        )
    # Computed once, from the full observation set, before outlier rejection:
    # the scale estimate is already a robust median over dozens of ratios and
    # does not need the reprojection-based `kept` filter, and using one
    # consistent value across the initial/kept/split fits below keeps them
    # comparable to each other.
    face_scale = personal_face_scale(observations)
    object_scale = face_scale if face_scale is not None else 1.0
    initial_fit = _fit_pinhole(observations, image_size, object_scale)
    # Outlier rejection and the acceptance gate below both use the rigid-only
    # residual, not the full-11-point per_view_errors: the eye-corner/chin
    # points are included in the fit for their perspective information, not
    # because they are expected to reproject as tightly as the rigid subset,
    # so gating on the mixed residual would either reject good fits or force
    # loosening the gate for everyone. See _IntrinsicsFit.rigid_subset_per_view_errors.
    median = float(np.median(initial_fit.rigid_subset_per_view_errors))
    mad = float(np.median(np.abs(initial_fit.rigid_subset_per_view_errors - median))) * 1.4826
    limit = max(2.5, median + 3.5 * max(mad, 0.1))
    kept = [
        item
        for item, error in zip(observations, initial_fit.rigid_subset_per_view_errors, strict=True)
        if float(error) <= limit
    ]
    if len(kept) < 20:
        raise ValueError("too many rigid-face views failed the intrinsics reprojection check")
    fit = _fit_pinhole(kept, image_size, object_scale)
    splits = [_fit_pinhole(kept[offset::2], image_size, object_scale) for offset in (0, 1)]
    cross_errors = np.concatenate(
        (
            _pose_diagnostics(kept[1::2], splits[0].matrix, object_scale)[0],
            _pose_diagnostics(kept[::2], splits[1].matrix, object_scale)[0],
        )
    )
    if len(cross_errors) < max(12, len(kept) // 2):
        raise ValueError("automatic intrinsics failed held-out pose reconstruction")
    cross_p95 = float(np.percentile(cross_errors, 95))
    _, rotation_errors = _pose_diagnostics(kept, fit.matrix, object_scale)
    rotation_median = float(np.median(rotation_errors)) if len(rotation_errors) >= 12 else math.nan
    rotation_p95 = (
        float(np.percentile(rotation_errors, 95)) if len(rotation_errors) >= 12 else math.nan
    )
    focal_mean = float(np.mean([fit.matrix[0, 0], fit.matrix[1, 1]]))
    split_focal = abs(
        float(np.mean([splits[0].matrix[0, 0], splits[0].matrix[1, 1]]))
        - float(np.mean([splits[1].matrix[0, 0], splits[1].matrix[1, 1]]))
    ) / max(focal_mean, 1e-9)
    split_principal = float(np.linalg.norm(splits[0].matrix[:2, 2] - splits[1].matrix[:2, 2]))
    width, height = image_size
    fx, fy = float(fit.matrix[0, 0]), float(fit.matrix[1, 1])
    cx, cy = float(fit.matrix[0, 2]), float(fit.matrix[1, 2])
    rigid_rms = float(np.sqrt(np.mean(fit.rigid_subset_per_view_errors**2)))
    p95 = float(np.percentile(fit.rigid_subset_per_view_errors, 95))
    if not 0.45 * max(image_size) <= min(fx, fy) <= max(fx, fy) <= 3.0 * max(image_size):
        raise ValueError("automatic intrinsics produced implausible focal lengths")
    if not 0.7 <= fx / fy <= 1.3 or not (0.0 <= cx <= width and 0.0 <= cy <= height):
        raise ValueError("automatic intrinsics produced implausible pixel geometry")
    if rigid_rms > _RIGID_RMS_LIMIT_PX or p95 > _RIGID_P95_LIMIT_PX:
        raise ValueError(
            f"automatic intrinsics reprojection is too large ({rigid_rms:.2f}/{p95:.2f} px)"
        )
    if cross_p95 > max(_RIGID_P95_LIMIT_PX, p95 * 1.5):
        raise ValueError(
            "automatic intrinsics did not generalize to held-out face views "
            f"(cross-view P95 {cross_p95:.2f} px)"
        )
    if split_focal > 0.12 or split_principal > 0.08 * math.hypot(width, height):
        raise ValueError(
            "automatic intrinsics were not repeatable across interleaved views "
            f"(focal {split_focal:.1%}, principal {split_principal:.1f} px)"
        )
    if fit.focal_uncertainty_relative > 0.15:
        raise ValueError(
            "automatic focal length is weakly observable "
            f"(uncertainty {fit.focal_uncertainty_relative:.1%})"
        )
    principal_limit = 0.06 * math.hypot(width, height)
    if fit.principal_point_uncertainty_px > principal_limit:
        raise ValueError(
            "automatic principal point is weakly observable "
            f"(uncertainty {fit.principal_point_uncertainty_px:.1f}/{principal_limit:.1f} px)"
        )
    if math.isfinite(rotation_p95) and (rotation_median > 25.0 or rotation_p95 > 45.0):
        raise ValueError(
            "automatic intrinsics disagree with the independent facial rotation "
            f"({rotation_median:.1f}/{rotation_p95:.1f} deg)"
        )
    # The principal point is now constrained to the image centre in
    # _fit_pinhole, so its split repeatability and its reported uncertainty are
    # both identically zero and no longer measure anything. Leaving them in the
    # product would multiply by exp(0) = 1 twice and silently inflate the score
    # relative to the free-principal-point era purely by dropping penalties,
    # which is exactly the "confidence depends on how many diagnostics happened
    # to be reported" failure mode already documented in camera_extrinsics.py.
    # They are therefore removed rather than left vacuous. NOTE: this makes the
    # resulting number non-comparable with confidences recorded by earlier
    # versions; it is a relative quality score, and nothing currently gates on
    # an absolute threshold (see docs/RESEARCH_LOG.md).
    #
    # Uses rigid_rms, not fit.rms: fit.rms mixes in the eye-corner/chin points'
    # legitimately higher residual (they are fit for their perspective
    # information, not because they reproject as tightly as the rigid subset),
    # which would otherwise report a low confidence for an accurate fit purely
    # because it now uses more points -- the same reasoning as the acceptance
    # gate a few lines above, which already uses rigid_rms/p95 instead of
    # fit.rms/fit's own percentile.
    confidence = float(
        np.clip(
            math.exp(-rigid_rms / 2.0)
            * math.exp(-p95 / 3.0)
            * math.exp(-split_focal / 0.08)
            * math.exp(-fit.focal_uncertainty_relative / 0.10),
            0.0,
            1.0,
        )
    )
    intrinsics = CameraIntrinsics(
        camera_index=int(camera_index),
        calibration_width=int(width),
        calibration_height=int(height),
        matrix=fit.matrix,
        distortion=np.zeros(5, dtype=np.float64),
        rms_error=fit.rms,
        image_count=len(kept),
        per_view_errors=tuple(float(value) for value in fit.per_view_errors),
        rejected_image_count=len(observations) - len(kept),
        source="automatic-face-pinhole",
        confidence=confidence,
        # This is the whole point of computing personal_face_scale: it must
        # travel with the matrix it was fitted alongside so live head-pose
        # tracking (vision/head_pose.py) and the gaze-ray origin
        # (gaze/ethxgaze.py) apply the same personalization, not just the
        # one-time intrinsics fit above.
        face_scale=object_scale,
    )
    return AutomaticIntrinsicsEstimate(
        intrinsics,
        len(kept),
        len(observations) - len(kept),
        fit.rms,
        p95,
        split_focal,
        split_principal,
        fit.focal_uncertainty_relative,
        fit.principal_point_uncertainty_px,
        center_coverage,
        cross_p95,
        rotation_median,
        rotation_p95,
        float(coverage[0]),
        float(coverage[1]),
        confidence,
        face_scale,
    )
