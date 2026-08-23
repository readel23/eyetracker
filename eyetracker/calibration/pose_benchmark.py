from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eyetracker.calibration.interfaces import CalibrationModel
from eyetracker.calibration.mouth_model import mouth_state
from eyetracker.calibration.openness_model import mean_eye_openness
from eyetracker.calibration.points import CalibrationTarget
from eyetracker.calibration.profile import CalibrationMetrics
from eyetracker.calibration.session import (
    CALIBRATION_FRAME_MIN_CONFIDENCE,
    CalibrationSample,
)
from eyetracker.screen.geometry import MonitorGeometry
from eyetracker.vision.head_pose import head_pose_evidence_from_result
from eyetracker.vision.models import VisionResult


@dataclass(frozen=True, slots=True)
class PoseStep:
    key: str
    instruction: str

    def accepts(
        self,
        yaw: float,
        pitch: float,
        neutral_yaw: float = 0.0,
        neutral_pitch: float = 0.0,
        head_x: float = 0.0,
        head_y: float = 0.0,
        head_z: float = 0.0,
        neutral_x: float = 0.0,
        neutral_y: float = 0.0,
        neutral_z: float = 0.0,
        yaw_deadband_deg: float = 1.5,
        pitch_deadband_deg: float = 1.5,
        translation_deadband_mm: float = 5.0,
        depth_deadband_mm: float = 6.0,
        roll: float = 0.0,
        neutral_roll: float = 0.0,
        roll_deadband_deg: float = 1.5,
    ) -> bool:
        yaw -= neutral_yaw
        pitch -= neutral_pitch
        roll -= neutral_roll
        head_x -= neutral_x
        head_y -= neutral_y
        head_z -= neutral_z
        if self.key == "center":
            return abs(yaw) <= 7.0 and abs(pitch) <= 7.0
        if self.key == "eyes-wide":
            return abs(yaw) <= 7.0 and abs(pitch) <= 7.0
        if self.key == "mouth-move":
            return abs(yaw) <= 7.0 and abs(pitch) <= 7.0
        if self.key == "left":
            return -45.0 <= yaw <= -yaw_deadband_deg
        if self.key == "right":
            return yaw_deadband_deg <= yaw <= 45.0
        if self.key == "up":
            return -35.0 <= pitch <= -pitch_deadband_deg
        if self.key == "down":
            return pitch_deadband_deg <= pitch <= 35.0
        # Roll is the one head-motion axis with no leg of its own until now.
        # It still varied by 4-11 degrees in every recorded session, but only
        # as a by-product of turning the head, which left it ~0.9 correlated
        # with yaw and therefore unidentifiable: partialling yaw out of the
        # benchmark runs gave roll slopes scattered from -36 to +18 px/deg
        # (docs/RESEARCH_LOG.md). Measuring it on purpose is the only way to
        # know whether the small median is the truth or an artefact. A tilt
        # is only a tilt if the head does not turn at the same time, hence
        # the yaw/pitch guard, which mirrors the translation legs'.
        if self.key in {"tilt-left", "tilt-right"}:
            if abs(yaw) > 12.0 or abs(pitch) > 12.0:
                return False
            if self.key == "tilt-left":
                return -30.0 <= roll <= -roll_deadband_deg
            return roll_deadband_deg <= roll <= 30.0
        # Translation must be collected without a simultaneous head turn.
        # This stage models gaze robustness rather than camera extrinsics, so
        # a modest natural counter-rotation is valid input.  Retain only a
        # broad guard against substituting a turn for a translation; the
        # independent reverse pass still rejects a harmful correction.
        if abs(yaw) > 15.0 or abs(pitch) > 15.0:
            return False
        if self.key == "shift-left":
            return head_x <= -translation_deadband_mm
        if self.key == "shift-right":
            return head_x >= translation_deadband_mm
        if self.key == "shift-up":
            return head_y <= -translation_deadband_mm
        if self.key == "shift-down":
            return head_y >= translation_deadband_mm
        if self.key == "near":
            return head_z <= -depth_deadband_mm
        return head_z >= depth_deadband_mm


POSE_STEPS = (
    PoseStep("center", "Keep looking at the target with your head centered."),
    PoseStep("eyes-wide", "Keep looking at the target and open your eyes clearly wider."),
    PoseStep(
        "mouth-move",
        "Keep your eyes on the target and move your lips or speak silently.",
    ),
    PoseStep("left", "Keep looking at the target and turn your head slightly left."),
    PoseStep("right", "Keep looking at the target and turn your head slightly right."),
    PoseStep("up", "Keep looking at the target and tilt your head slightly up."),
    PoseStep("down", "Keep looking at the target and tilt your head slightly down."),
    PoseStep(
        "tilt-left",
        "Keep looking at the target and tip your head so your left ear moves toward "
        "your shoulder.",
    ),
    PoseStep(
        "tilt-right",
        "Keep looking at the target and tip your head so your right ear moves toward "
        "your shoulder.",
    ),
    PoseStep(
        "shift-left",
        "Keep facing the target and move your whole head left without turning it.",
    ),
    PoseStep(
        "shift-right",
        "Keep facing the target and move your whole head right without turning it.",
    ),
    PoseStep(
        "shift-up",
        "Keep facing the target and move your whole head upward without tilting it.",
    ),
    PoseStep(
        "shift-down",
        "Keep facing the target and move your whole head downward without tilting it.",
    ),
    PoseStep(
        "near",
        "Keep facing the target and move your whole head closer without tilting it.",
    ),
    PoseStep(
        "far",
        "Keep facing the target and move your whole head farther without tilting it.",
    ),
)


@dataclass(frozen=True, slots=True)
class PoseProtocolStep:
    """One measured leg of a continuous, independently validated manoeuvre."""

    pose: PoseStep
    pass_key: str
    maneuver_key: str
    maneuver_instruction: str


_POSE_BY_KEY = {step.key: step for step in POSE_STEPS}


def _protocol_step(
    key: str, pass_key: str, maneuver_key: str, instruction: str
) -> PoseProtocolStep:
    return PoseProtocolStep(_POSE_BY_KEY[key], pass_key, maneuver_key, instruction)


# Each factor is presented once. Alternating sides separate every selection
# capture from its training capture by a complete opposite-direction leg.
# This prevents adjacent frames from masquerading as an independent pass.
POSE_PROTOCOL = (
    _protocol_step(
        "center",
        "training",
        "neutral",
        "Look at the center naturally. Two short neutral measurements will be taken.",
    ),
    _protocol_step(
        "center",
        "selection",
        "neutral",
        "Look at the center naturally. Two short neutral measurements will be taken.",
    ),
    _protocol_step(
        "eyes-wide",
        "training",
        "eyes",
        "Keep looking at the center, open your eyes clearly wider, relax, then repeat once.",
    ),
    _protocol_step(
        "eyes-wide",
        "selection",
        "eyes",
        "Keep looking at the center, open your eyes clearly wider, relax, then repeat once.",
    ),
    _protocol_step(
        "mouth-move",
        "training",
        "mouth",
        "Keep looking at the center and move your lips naturally, relax, then repeat once.",
    ),
    _protocol_step(
        "mouth-move",
        "selection",
        "mouth",
        "Keep looking at the center and move your lips naturally, relax, then repeat once.",
    ),
    _protocol_step(
        "left",
        "training",
        "yaw",
        "Keep your eyes centered. Slowly turn left, right, left, then right once more.",
    ),
    _protocol_step(
        "right",
        "training",
        "yaw",
        "Keep your eyes centered. Slowly turn left, right, left, then right once more.",
    ),
    _protocol_step(
        "left",
        "selection",
        "yaw",
        "Keep your eyes centered. Slowly turn left, right, left, then right once more.",
    ),
    _protocol_step(
        "right",
        "selection",
        "yaw",
        "Keep your eyes centered. Slowly turn left, right, left, then right once more.",
    ),
    _protocol_step(
        "up",
        "training",
        "pitch",
        "Keep your eyes centered. Slowly tilt up, down, up, then down once more.",
    ),
    _protocol_step(
        "down",
        "training",
        "pitch",
        "Keep your eyes centered. Slowly tilt up, down, up, then down once more.",
    ),
    _protocol_step(
        "up",
        "selection",
        "pitch",
        "Keep your eyes centered. Slowly tilt up, down, up, then down once more.",
    ),
    _protocol_step(
        "down",
        "selection",
        "pitch",
        "Keep your eyes centered. Slowly tilt up, down, up, then down once more.",
    ),
    _protocol_step(
        "tilt-left",
        "training",
        "roll",
        "Keep your eyes centered. Slowly tip your head left, right, left, then right once more.",
    ),
    _protocol_step(
        "tilt-right",
        "training",
        "roll",
        "Keep your eyes centered. Slowly tip your head left, right, left, then right once more.",
    ),
    _protocol_step(
        "tilt-left",
        "selection",
        "roll",
        "Keep your eyes centered. Slowly tip your head left, right, left, then right once more.",
    ),
    _protocol_step(
        "tilt-right",
        "selection",
        "roll",
        "Keep your eyes centered. Slowly tip your head left, right, left, then right once more.",
    ),
    _protocol_step(
        "shift-left",
        "training",
        "translate-x",
        "Face center. Slide your head left, right, left, then right again without turning.",
    ),
    _protocol_step(
        "shift-right",
        "training",
        "translate-x",
        "Face center. Slide your head left, right, left, then right again without turning.",
    ),
    _protocol_step(
        "shift-left",
        "selection",
        "translate-x",
        "Face center. Slide your head left, right, left, then right again without turning.",
    ),
    _protocol_step(
        "shift-right",
        "selection",
        "translate-x",
        "Face center. Slide your head left, right, left, then right again without turning.",
    ),
    _protocol_step(
        "shift-up",
        "training",
        "translate-y",
        "Face center. Move your head up, down, up, then down again without tilting.",
    ),
    _protocol_step(
        "shift-down",
        "training",
        "translate-y",
        "Face center. Move your head up, down, up, then down again without tilting.",
    ),
    _protocol_step(
        "shift-up",
        "selection",
        "translate-y",
        "Face center. Move your head up, down, up, then down again without tilting.",
    ),
    _protocol_step(
        "shift-down",
        "selection",
        "translate-y",
        "Face center. Move your head up, down, up, then down again without tilting.",
    ),
    _protocol_step(
        "near",
        "training",
        "translate-z",
        "Face center. Move closer, farther, closer, then farther again without tilting.",
    ),
    _protocol_step(
        "far",
        "training",
        "translate-z",
        "Face center. Move closer, farther, closer, then farther again without tilting.",
    ),
    _protocol_step(
        "near",
        "selection",
        "translate-z",
        "Face center. Move closer, farther, closer, then farther again without tilting.",
    ),
    _protocol_step(
        "far",
        "selection",
        "translate-z",
        "Face center. Move closer, farther, closer, then farther again without tilting.",
    ),
)

# Eye-opening and mouth-expression guards did not improve ordinary-gaze live
# benchmarks, but added four measured legs and two instruction cards. Keep the
# motion factors that materially stabilize the RAW ray and skip those optional
# expression diagnostics in the default fast calibration.
FAST_POSE_PROTOCOL = tuple(
    step for step in POSE_PROTOCOL if step.pose.key not in {"eyes-wide", "mouth-move"}
)

POSE_DIRECTION_KEYS = (
    "center",
    "left",
    "right",
    "up",
    "down",
    "tilt-left",
    "tilt-right",
    "shift-left",
    "shift-right",
    "shift-up",
    "shift-down",
    "near",
    "far",
)
TRANSLATION_KEYS = (
    "shift-left",
    "shift-right",
    "shift-up",
    "shift-down",
    "near",
    "far",
)


@dataclass(frozen=True, slots=True)
class PoseCalibrationFrame:
    step_key: str
    sample: CalibrationSample
    pass_key: str = ""
    # Preserve the neural model output even after the accepted physical ray
    # corrector re-expresses ``sample`` for screen-model refitting.
    raw_gaze_origin: NDArray[np.float64] | None = None
    raw_gaze_direction: NDArray[np.float64] | None = None


def pose_coverage_degrees(frames: list[PoseCalibrationFrame]) -> tuple[float, float, float]:
    """Return actual yaw/pitch/roll coverage from the dedicated pose stage."""
    if not frames:
        return 0.0, 0.0, 0.0
    poses = np.asarray(
        [
            [frame.sample.head_yaw, frame.sample.head_pitch, frame.sample.head_roll]
            for frame in frames
        ],
        dtype=np.float64,
    )
    finite = np.all(np.isfinite(poses), axis=1)
    if not np.any(finite):
        return 0.0, 0.0, 0.0
    coverage = np.ptp(poses[finite], axis=0)
    return tuple(float(value) for value in coverage)


def translation_coverage_mm(
    frames: list[PoseCalibrationFrame], origin_scale: float = 1.0
) -> tuple[float, float, float]:
    """Return camera-coordinate head-origin coverage from held-target motion."""
    if not frames:
        return 0.0, 0.0, 0.0
    origins = np.asarray([frame.sample.gaze_origin for frame in frames], dtype=np.float64)
    finite = origins.shape[1:] == (3,) and np.all(np.isfinite(origins), axis=1)
    if not np.any(finite):
        return 0.0, 0.0, 0.0
    if not math.isfinite(origin_scale) or origin_scale <= 0.0:
        raise ValueError("origin scale must be positive and finite")
    coverage = np.ptp(origins[finite], axis=0) * float(origin_scale)
    return tuple(float(value) for value in coverage)


def pose_metrics_for_model(
    frames: list[PoseCalibrationFrame],
    model: CalibrationModel,
    target: CalibrationTarget,
) -> tuple[dict[str, float], dict[str, float]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for frame in frames:
        if frame.step_key not in POSE_DIRECTION_KEYS:
            continue
        prediction = np.asarray(model.predict(frame.sample.features), dtype=np.float64)
        if prediction.shape == (2,) and np.all(np.isfinite(prediction)):
            grouped.setdefault(frame.step_key, []).append(
                (float(prediction[0]), float(prediction[1]))
            )
    medians = {
        key: tuple(float(value) for value in np.median(np.asarray(points), axis=0))
        for key, points in grouped.items()
        if len(points) >= 2
    }
    errors = {
        key: math.hypot(point[0] - target.x, point[1] - target.y) for key, point in medians.items()
    }
    center = medians.get("center")
    drifts = (
        {
            key: math.hypot(point[0] - center[0], point[1] - center[1])
            for key, point in medians.items()
            if key != "center"
        }
        if center is not None
        else {}
    )
    return errors, drifts


def expression_metrics_for_model(
    frames: list[PoseCalibrationFrame],
    model: CalibrationModel,
    target: CalibrationTarget,
) -> tuple[dict[str, float], float]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for frame in frames:
        if frame.step_key not in {"center", "eyes-wide"}:
            continue
        prediction = np.asarray(model.predict(frame.sample.features), dtype=np.float64)
        if prediction.shape == (2,) and np.all(np.isfinite(prediction)):
            grouped.setdefault(frame.step_key, []).append(
                (float(prediction[0]), float(prediction[1]))
            )
    medians = {
        key: np.median(np.asarray(points, dtype=np.float64), axis=0)
        for key, points in grouped.items()
        if len(points) >= 2
    }
    errors = {
        key: math.hypot(float(point[0]) - target.x, float(point[1]) - target.y)
        for key, point in medians.items()
    }
    center = medians.get("center")
    wide = medians.get("eyes-wide")
    drift = (
        math.hypot(float(wide[0] - center[0]), float(wide[1] - center[1]))
        if center is not None and wide is not None
        else float("nan")
    )
    return errors, drift


def mouth_metrics_for_model(
    frames: list[PoseCalibrationFrame],
    model: CalibrationModel,
    target: CalibrationTarget,
) -> tuple[dict[str, float], float]:
    selected = [
        PoseCalibrationFrame(
            "eyes-wide" if frame.step_key == "mouth-move" else frame.step_key,
            frame.sample,
        )
        for frame in frames
        if frame.step_key in {"center", "mouth-move"}
    ]
    errors, drift = expression_metrics_for_model(selected, model, target)
    if "eyes-wide" in errors:
        errors["mouth-move"] = errors.pop("eyes-wide")
    return errors, drift


def should_accept_expression_refinement(
    baseline_spatial: CalibrationMetrics,
    candidate_spatial: CalibrationMetrics,
    baseline_errors: dict[str, float],
    baseline_drift: float,
    candidate_errors: dict[str, float],
    candidate_drift: float,
) -> bool:
    if not all(
        math.isfinite(value)
        for value in (
            baseline_drift,
            candidate_drift,
            *baseline_errors.values(),
            *candidate_errors.values(),
        )
    ):
        return False
    if {"center", "eyes-wide"} - baseline_errors.keys() or {
        "center",
        "eyes-wide",
    } - candidate_errors.keys():
        return False
    baseline_spatial_score = baseline_spatial.median_error_px + 0.25 * baseline_spatial.p95_error_px
    candidate_spatial_score = (
        candidate_spatial.median_error_px + 0.25 * candidate_spatial.p95_error_px
    )
    if candidate_spatial.p95_error_px > baseline_spatial.p95_error_px * 1.05:
        return False
    if candidate_spatial_score > baseline_spatial_score * 1.03:
        return False
    if candidate_errors["center"] > baseline_errors["center"] + 8.0:
        return False
    baseline_score = baseline_errors["eyes-wide"] + baseline_drift
    candidate_score = candidate_errors["eyes-wide"] + candidate_drift
    return candidate_score <= baseline_score * 0.80


def should_accept_pose_refinement(
    baseline_spatial: CalibrationMetrics,
    candidate_spatial: CalibrationMetrics,
    baseline_errors: dict[str, float],
    baseline_drifts: dict[str, float],
    candidate_errors: dict[str, float],
    candidate_drifts: dict[str, float],
) -> bool:
    if not all(
        len(values) >= minimum
        for values, minimum in (
            (baseline_errors, 5),
            (candidate_errors, 5),
            (baseline_drifts, 4),
            (candidate_drifts, 4),
        )
    ):
        return False
    spatial_baseline = baseline_spatial.median_error_px + 0.25 * baseline_spatial.p95_error_px
    spatial_candidate = candidate_spatial.median_error_px + 0.25 * candidate_spatial.p95_error_px
    if not math.isfinite(spatial_candidate):
        return False
    if candidate_spatial.p95_error_px > baseline_spatial.p95_error_px * 1.05:
        return False
    # A pose correction is evaluated on deliberately moved-head frames while
    # the spatial holdout was captured near neutral. Permit a small bounded
    # neutral-session fluctuation when the independent pose gain is large.
    # The old 3% gate rejected a 74 -> 79 px live change even though its
    # held-out maximum drift fell from 788 to 194 px.
    if spatial_candidate > max(spatial_baseline * 1.07, spatial_baseline + 8.0):
        return False
    baseline_max_error = max(baseline_errors.values())
    candidate_max_error = max(candidate_errors.values())
    baseline_max_drift = max(baseline_drifts.values())
    candidate_max_drift = max(candidate_drifts.values())
    if candidate_max_error > baseline_max_error * 1.05:
        return False
    if candidate_max_drift > baseline_max_drift * 1.05:
        return False
    baseline_pose_score = baseline_max_error + baseline_max_drift
    candidate_pose_score = candidate_max_error + candidate_max_drift
    return candidate_pose_score <= baseline_pose_score * 0.90


class PoseRobustnessSession:
    def __init__(
        self,
        monitor: MonitorGeometry,
        # Doubled from 0.25/0.40s for the same reason the main calibration
        # session's window was doubled (calibration_dialog.py, "Doubled from
        # 0.45s"): RAW gaze noise is temporally correlated over ~250-300ms
        # (docs/RESEARCH_LOG.md, Finding 9), so FAST_POSE_PROTOCOL's short
        # window under-averages each held pose. This directly affects
        # HeadPoseCompensatedCalibrationModel's bidirectional cross-pass gate
        # (calibration_dialog.py's should_accept_pose_refinement path): if
        # the two passes disagree because each is a noisy, under-averaged
        # sample rather than because the underlying pose-leakage pattern is
        # itself unstable, the gate correctly rejects a correction that a
        # better-averaged capture might have passed. Needs end-to-end
        # validation via a fresh calibration once a camera is available, not
        # just this reasoning by analogy -- same caveat as the main session's
        # own doubling.
        settle_seconds: float = 0.50,
        # Each leg's error is summarized by the median of its accepted frames,
        # and that median is the noisiest thing in this whole stage. Measured
        # over the recorded sessions, its scatter follows 175/sqrt(k) px for k
        # accepted frames, and the correction's own held-out worst-leg error
        # follows the same law at roughly 570/sqrt(k) px:
        #
        #     frames per leg   4     6     8    12   (all, ~12-15)
        #     held-out worst  294   257   199   151   143  px
        #
        # At the previous 8-sample floor a leg carried about 12 frames, so the
        # correction was being fitted against a target whose own repeat
        # measurement moved by ~50 px -- comparable to the entire still-head
        # error. Neither ridge strength nor a physically paired basis closed
        # that gap (scripts/check_pose_generalization.py,
        # check_pose_axis_pairing.py); only more evidence per leg does. Tripling
        # it predicts ~95 px in place of ~143. The cost is roughly 45 seconds
        # of extra pose stage, which is the honest price of the accuracy.
        collect_seconds: float = 1.80,
        min_samples: int = 24,
        min_confidence: float = CALIBRATION_FRAME_MIN_CONFIDENCE,
        prior_center_motion_samples: Sequence[CalibrationSample] = (),
    ) -> None:
        self.monitor = monitor
        self.target = CalibrationTarget(
            monitor.pixel_width / 2.0, monitor.pixel_height / 2.0, "pose-center"
        )
        self.settle_seconds = settle_seconds
        self.collect_seconds = collect_seconds
        self.min_samples = min_samples
        self.min_confidence = float(min_confidence)
        # One card per factor, with outbound training and reverse-trajectory
        # validation. This retains a true temporal holdout without showing the
        # user the same eleven instructions twice.
        self.steps = list(FAST_POSE_PROTOCOL)
        self.step_index = 0
        self.settling = True
        self.complete = False
        self.errors: dict[str, float] = {}
        self.median_points: dict[str, tuple[float, float]] = {}
        self.achieved_pose: dict[str, tuple[float, float]] = {}
        self.achieved_roll: dict[str, float] = {}
        self.neutral_pose: tuple[float, float] | None = None
        self.neutral_roll: float | None = None
        self.neutral_translation: tuple[float, float, float] | None = None
        self.neutral_openness: float | None = None
        self.neutral_mouth: NDArray[np.float64] | None = None
        self.training_samples: list[CalibrationSample] = []
        self.training_frames: list[PoseCalibrationFrame] = []
        self.held_out_frames: list[PoseCalibrationFrame] = []
        self._points: list[tuple[float, float]] = []
        self._poses: list[tuple[float, float, float]] = []
        self._translations: list[tuple[float, float, float]] = []
        self._openness: list[float] = []
        self._mouth_states: list[NDArray[np.float64]] = []
        self._frames: list[PoseCalibrationFrame] = []
        self._phase_started = time.monotonic()
        self._settle_duration = settle_seconds
        self._last_sequence = -1
        self._last_capture_status = "waiting for a new frame"
        # solvePnP translation is expressed in the uncalibrated monocular face
        # model scale.  Motion thresholds below are physical millimetres, so
        # deltas must use the independently estimated origin scale.  Applying
        # the scale to absolute coordinates would shift the neutral reference;
        # only measured deltas are scaled.
        self._translation_scale = float(monitor.camera_origin_scale)
        # A horizontally mirrored camera stream reverses the observed yaw
        # convention; some capture backends also reverse pitch after an image
        # orientation transform.  Infer both signs from the first explicitly
        # instructed excursion instead of assuming a backend convention.
        self._yaw_convention = 0.0
        self._pitch_convention = 0.0
        self._yaw_convention_evidence: list[float] = []
        self._pitch_convention_evidence: list[float] = []
        self._last_yaw_convention_delta: float | None = None
        self._last_pitch_convention_delta: float | None = None
        # "left"/"up" lock the sign convention from whatever consistent
        # excursion they see, trusting that the user actually moved the
        # instructed physical direction -- there is no way to tell a
        # correctly-signed backend convention from a user who moved the
        # wrong way during that specific leg. "right"/"down" independently
        # confirm: they must reach a real excursion whose raw sign is the
        # *opposite* of the leg that locked the convention. Reaching it even
        # once settles the axis permanently; only a leg that never reaches it
        # while repeatedly sitting at the locked leg's own extreme means both
        # legs measured the same physical direction.
        self._roll_convention = 0.0
        self._roll_convention_evidence: list[float] = []
        self._last_roll_convention_delta: float | None = None
        self._yaw_confirm_expected_seen = False
        self._pitch_confirm_expected_seen = False
        self._roll_confirm_expected_seen = False
        self._yaw_confirm_contradicting_frames = 0
        self._pitch_confirm_contradicting_frames = 0
        self._roll_confirm_contradicting_frames = 0
        self._neutral_pose_noise_deg = np.asarray([0.5, 0.5], dtype=np.float64)
        self._neutral_roll_noise_deg = 0.5
        self._neutral_translation_noise_mm = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
        self.reused_center_motion_count = self._reuse_center_motion_training(
            prior_center_motion_samples
        )

    def _reuse_center_motion_training(self, samples: Sequence[CalibrationSample]) -> int:
        """Reuse prior centre-fixation translation without leaking into holdout."""
        usable = [
            sample
            for sample in samples
            if abs(float(sample.target_x) - self.target.x) <= 1.0
            and abs(float(sample.target_y) - self.target.y) <= 1.0
            and np.asarray(sample.gaze_origin).shape == (3,)
            and np.all(np.isfinite(sample.gaze_origin))
        ]
        if len(usable) < 25:
            return 0
        origins = np.asarray([sample.gaze_origin for sample in usable], dtype=np.float64)
        coverage = np.ptp(origins, axis=0)
        # These are observability requirements, not coordinate corrections.
        # They match the minimum parallax needed by the joint extrinsics fit.
        if coverage[0] < 35.0 or coverage[1] < 25.0:
            return 0
        reusable_keys = {"shift-left", "shift-right", "shift-up", "shift-down"}
        if coverage[2] >= 45.0:
            reusable_keys.update({"near", "far"})
        center = np.median(origins, axis=0)
        half_span = np.maximum(coverage * 0.5, 1e-9)
        frames: list[PoseCalibrationFrame] = []
        counts = {key: 0 for key in TRANSLATION_KEYS}
        for sample, origin in zip(usable, origins, strict=True):
            relative = (origin - center) / half_span
            if "near" not in reusable_keys:
                relative[2] = 0.0
            # Neutral samples contain no directional information.  Assigning
            # them to whichever tiny noisy component happens to be largest
            # biases the per-axis correction.
            if float(np.max(np.abs(relative))) < 0.25:
                continue
            dominant = int(np.argmax(np.abs(relative)))
            if dominant == 0:
                key = "shift-left" if relative[0] < 0.0 else "shift-right"
            elif dominant == 1:
                key = "shift-up" if relative[1] < 0.0 else "shift-down"
            else:
                key = "near" if relative[2] < 0.0 else "far"
            raw_origin = (
                sample.gaze_origin
                if sample.neural_raw_gaze_origin is None
                else sample.neural_raw_gaze_origin
            )
            raw_direction = (
                sample.gaze_direction
                if sample.neural_raw_gaze_direction is None
                else sample.neural_raw_gaze_direction
            )
            frames.append(
                PoseCalibrationFrame(
                    key,
                    sample,
                    "reused-training",
                    np.asarray(raw_origin, dtype=np.float64).copy(),
                    np.asarray(raw_direction, dtype=np.float64).copy(),
                )
            )
            counts[key] += 1
        # A one-sided or diagonal-only trajectory does not replace the
        # explicit bidirectional training legs.
        if any(counts[key] < 3 for key in reusable_keys):
            return 0
        self.training_frames.extend(frames)
        self.steps = [
            step
            for step in self.steps
            if not (step.pass_key == "training" and step.pose.key in reusable_keys)
        ]
        return len(frames)

    @property
    def step(self) -> PoseStep:
        return self.protocol_step.pose

    @property
    def protocol_step(self) -> PoseProtocolStep:
        return self.steps[min(self.step_index, len(self.steps) - 1)]

    @property
    def maneuver_key(self) -> str:
        return self.protocol_step.maneuver_key

    @property
    def maneuver_instruction(self) -> str:
        return self.protocol_step.maneuver_instruction

    @property
    def progress(self) -> float:
        if self.complete:
            return 1.0
        fraction = (
            0.0
            if self.settling
            else min(
                1.0,
                len(self._points) / self.min_samples,
                self._motion_extent_fraction(),
            )
        )
        return (self.step_index + fraction) / len(self.steps)

    def _neutral_translation_xyz(self) -> tuple[float, float, float]:
        values = self.neutral_translation
        if values is None:
            return 0.0, 0.0, 0.0
        if len(values) == 2:
            return float(values[0]), float(values[1]), 0.0
        return float(values[0]), float(values[1]), float(values[2])

    def _motion_extent_fraction(self) -> float:
        """Return progress toward the required sweep extent for this step."""
        if self.step.key in {"center", "eyes-wide", "mouth-move"}:
            return 1.0
        neutral_yaw, neutral_pitch = self.neutral_pose or (0.0, 0.0)
        neutral_x, neutral_y, neutral_z = self._neutral_translation_xyz()
        if self.step.key in {"tilt-left", "tilt-right"}:
            if not self._poses:
                return 0.0
            neutral_roll = self.neutral_roll or 0.0
            rolls = np.asarray(self._poses, dtype=np.float64)[:, 2]
            canonical_roll = neutral_roll + (rolls - neutral_roll) * (self._roll_convention or 1.0)
            reached = (
                max(0.0, neutral_roll - float(np.min(canonical_roll)))
                if self.step.key == "tilt-left"
                else max(0.0, float(np.max(canonical_roll)) - neutral_roll)
            )
            return min(1.0, reached / 8.0)
        if self.step.key in {"left", "right", "up", "down"}:
            if not self._poses:
                return 0.0
            poses = np.asarray(self._poses, dtype=np.float64)
            yaw_convention = self._yaw_convention or 1.0
            pitch_convention = self._pitch_convention or 1.0
            canonical_yaw = neutral_yaw + (poses[:, 0] - neutral_yaw) * yaw_convention
            canonical_pitch = neutral_pitch + (poses[:, 1] - neutral_pitch) * pitch_convention
            values = {
                "left": max(0.0, neutral_yaw - float(np.min(canonical_yaw))) / 10.0,
                "right": max(0.0, float(np.max(canonical_yaw)) - neutral_yaw) / 10.0,
                "up": max(0.0, neutral_pitch - float(np.min(canonical_pitch))) / 8.0,
                "down": max(0.0, float(np.max(canonical_pitch)) - neutral_pitch) / 8.0,
            }
            return min(1.0, values[self.step.key])
        if not self._translations:
            return 0.0
        translations = np.asarray(self._translations, dtype=np.float64)
        # Convert monocular solvePnP deltas to physical millimetres before
        # comparing them with observability requirements.
        translations = (
            np.asarray([neutral_x, neutral_y, neutral_z], dtype=np.float64)
            + (translations - np.asarray([neutral_x, neutral_y, neutral_z], dtype=np.float64))
            * self._translation_scale
        )
        values = {
            "shift-left": max(0.0, neutral_x - float(np.min(translations[:, 0]))) / 25.0,
            "shift-right": max(0.0, float(np.max(translations[:, 0])) - neutral_x) / 25.0,
            "shift-up": max(0.0, neutral_y - float(np.min(translations[:, 1]))) / 20.0,
            "shift-down": max(0.0, float(np.max(translations[:, 1])) - neutral_y) / 20.0,
            "near": max(0.0, neutral_z - float(np.min(translations[:, 2]))) / 25.0,
            "far": max(0.0, float(np.max(translations[:, 2])) - neutral_z) / 25.0,
        }
        return min(1.0, values[self.step.key])

    @property
    def pass_key(self) -> str:
        return self.protocol_step.pass_key

    @property
    def yaw_convention_conflict(self) -> bool:
        """True when "right" never turned opposite to what "left" measured."""
        return (
            not self._yaw_confirm_expected_seen
            and self._yaw_confirm_contradicting_frames >= self._CONFLICT_CONTRADICTING_FRAMES
        )

    @property
    def pitch_convention_conflict(self) -> bool:
        """True when "down" never tilted opposite to what "up" measured."""
        return (
            not self._pitch_confirm_expected_seen
            and self._pitch_confirm_contradicting_frames >= self._CONFLICT_CONTRADICTING_FRAMES
        )

    @property
    def roll_convention_conflict(self) -> bool:
        """True when the second tilt leg never tipped the opposite way."""
        return (
            not self._roll_confirm_expected_seen
            and self._roll_confirm_contradicting_frames >= self._CONFLICT_CONTRADICTING_FRAMES
        )

    # Counting *consecutive wrong-signed frames* to detect a same-direction
    # mistake cannot work here, no matter how high the threshold, because
    # the confirming leg's own instruction asks for an oscillation: "Slowly
    # turn left, right, left, then right once more" is presented once and
    # spans both the "left" and the "right" legs. During the "right" leg the
    # user therefore genuinely passes through -- and dwells at -- the left
    # extreme, and the leg additionally *starts* with the head still parked
    # where the previous leg left it (the intra-manoeuvre settle window is
    # 0.20 s). Both produce long runs of frames carrying the locked leg's own
    # sign on a completely correct session. Raising the run length from 3 to
    # 5 samples (0.17 s at 30 Hz) did not fix that; measured sessions kept
    # flagging a false conflict and thereby silently discarded the entire
    # head-motion correction, which offline replay shows is worth roughly a
    # 4x reduction of the worst head-turn error (docs/RESEARCH_LOG.md).
    #
    # What actually distinguishes the two cases is whether the confirming leg
    # ever reaches the opposite excursion at all. A user following the
    # instruction reaches it within the first seconds; a user who moved the
    # same physical way twice never does (and cannot complete the leg, since
    # `accepts()` gates on the canonical sign). So: reaching the expected
    # excursion once settles the axis permanently, and a conflict is declared
    # only from sustained evidence that the leg is sitting at the *locked*
    # leg's extreme without ever having reached the opposite one. The flag is
    # derived rather than latched, so a late genuine excursion clears it.
    _CONFLICT_CONTRADICTING_FRAMES = 60
    # Relief valve for a leg that cannot reach `min_samples`; see `update`.
    _RELIEF_SECONDS = 12.0
    _RELIEF_MIN_SAMPLES = 8

    def accepts(
        self,
        yaw: float,
        pitch: float,
        head_x: float = 0.0,
        head_y: float = 0.0,
        head_z: float = 0.0,
        roll: float = 0.0,
    ) -> bool:
        if self.step.key == "center" and self.neutral_pose is None:
            # A camera below or above the display gives an upright user a
            # non-zero camera-relative pitch. Capture that comfortable pose
            # instead of forcing the user to align with the optical axis.
            return abs(yaw) <= 30.0 and abs(pitch) <= 30.0
        neutral_yaw, neutral_pitch = self.neutral_pose or (0.0, 0.0)
        neutral_roll = self.neutral_roll or 0.0
        neutral_x, neutral_y, neutral_z = self._neutral_translation_xyz()
        yaw_delta = yaw - neutral_yaw
        pitch_delta = pitch - neutral_pitch
        roll_delta = roll - neutral_roll
        # The instruction itself supplies the missing semantic observation:
        # during the first "left"/"up" leg, a sufficiently large measured
        # excursion tells us which numeric sign that physical direction has.
        # Waiting beyond the measured neutral noise avoids locking onto jitter.
        yaw_detection = max(float(self._neutral_pose_noise_deg[0]) * 4.0, 3.0)
        pitch_detection = max(float(self._neutral_pose_noise_deg[1]) * 4.0, 3.0)
        if self.step.key == "left" and self._yaw_convention == 0.0:
            if abs(yaw_delta) >= yaw_detection and yaw_delta != self._last_yaw_convention_delta:
                self._last_yaw_convention_delta = yaw_delta
                self._yaw_convention_evidence.append(math.copysign(1.0, yaw_delta))
                self._yaw_convention_evidence = self._yaw_convention_evidence[-3:]
                if (
                    len(self._yaw_convention_evidence) == 3
                    and len(set(self._yaw_convention_evidence)) == 1
                ):
                    self._yaw_convention = -self._yaw_convention_evidence[-1]
            else:
                if abs(yaw_delta) < yaw_detection:
                    self._yaw_convention_evidence.clear()
                    self._last_yaw_convention_delta = None
        if (
            self.step.key == "right"
            and self._yaw_convention != 0.0
            and abs(yaw_delta) >= yaw_detection
        ):
            if math.copysign(1.0, yaw_delta) == self._yaw_convention:
                self._yaw_confirm_expected_seen = True
            else:
                self._yaw_confirm_contradicting_frames += 1
        if self.step.key == "up" and self._pitch_convention == 0.0:
            if (
                abs(pitch_delta) >= pitch_detection
                and pitch_delta != self._last_pitch_convention_delta
            ):
                self._last_pitch_convention_delta = pitch_delta
                self._pitch_convention_evidence.append(math.copysign(1.0, pitch_delta))
                self._pitch_convention_evidence = self._pitch_convention_evidence[-3:]
                if (
                    len(self._pitch_convention_evidence) == 3
                    and len(set(self._pitch_convention_evidence)) == 1
                ):
                    self._pitch_convention = -self._pitch_convention_evidence[-1]
            else:
                if abs(pitch_delta) < pitch_detection:
                    self._pitch_convention_evidence.clear()
                    self._last_pitch_convention_delta = None
        if (
            self.step.key == "down"
            and self._pitch_convention != 0.0
            and abs(pitch_delta) >= pitch_detection
        ):
            if math.copysign(1.0, pitch_delta) == self._pitch_convention:
                self._pitch_confirm_expected_seen = True
            else:
                self._pitch_confirm_contradicting_frames += 1
        roll_detection = max(self._neutral_roll_noise_deg * 4.0, 3.0)
        if self.step.key == "tilt-left" and self._roll_convention == 0.0:
            if abs(roll_delta) >= roll_detection and roll_delta != self._last_roll_convention_delta:
                self._last_roll_convention_delta = roll_delta
                self._roll_convention_evidence.append(math.copysign(1.0, roll_delta))
                self._roll_convention_evidence = self._roll_convention_evidence[-3:]
                if (
                    len(self._roll_convention_evidence) == 3
                    and len(set(self._roll_convention_evidence)) == 1
                ):
                    self._roll_convention = -self._roll_convention_evidence[-1]
            elif abs(roll_delta) < roll_detection:
                self._roll_convention_evidence.clear()
                self._last_roll_convention_delta = None
        if (
            self.step.key == "tilt-right"
            and self._roll_convention != 0.0
            and abs(roll_delta) >= roll_detection
        ):
            if math.copysign(1.0, roll_delta) == self._roll_convention:
                self._roll_confirm_expected_seen = True
            else:
                self._roll_confirm_contradicting_frames += 1
        canonical_yaw = neutral_yaw + yaw_delta * (self._yaw_convention or 1.0)
        canonical_pitch = neutral_pitch + pitch_delta * (self._pitch_convention or 1.0)
        canonical_roll = neutral_roll + roll_delta * (self._roll_convention or 1.0)
        scaled_head_x = neutral_x + (head_x - neutral_x) * self._translation_scale
        scaled_head_y = neutral_y + (head_y - neutral_y) * self._translation_scale
        scaled_head_z = neutral_z + (head_z - neutral_z) * self._translation_scale
        pose_deadband = np.maximum(self._neutral_pose_noise_deg * 3.0, 1.5)
        translation_deadband = max(
            float(np.max(self._neutral_translation_noise_mm[:2])) * 3.0,
            5.0,
        )
        depth_deadband = max(float(self._neutral_translation_noise_mm[2]) * 3.0, 6.0)
        return self.step.accepts(
            canonical_yaw,
            canonical_pitch,
            neutral_yaw,
            neutral_pitch,
            scaled_head_x,
            scaled_head_y,
            scaled_head_z,
            neutral_x,
            neutral_y,
            neutral_z,
            float(pose_deadband[0]),
            float(pose_deadband[1]),
            translation_deadband,
            depth_deadband,
            canonical_roll,
            neutral_roll,
            max(self._neutral_roll_noise_deg * 3.0, 1.5),
        )

    def accepts_result(self, result: VisionResult) -> bool:
        if not self.accepts(
            result.head_pose.yaw,
            result.head_pose.pitch,
            result.head_pose.tx,
            result.head_pose.ty,
            result.head_pose.tz,
            result.head_pose.roll,
        ):
            return False
        if self.step.key != "eyes-wide":
            if self.step.key != "mouth-move":
                return True
            if self.neutral_mouth is None or result.calibration_features is None:
                return False
            current = np.asarray(mouth_state(result.calibration_features), dtype=np.float64)
            delta = np.abs(current - self.neutral_mouth)
            return bool(np.all(np.isfinite(current)) and (delta[0] >= 0.025 or delta[1] >= 0.035))
        if self.neutral_openness is None or result.calibration_features is None:
            return False
        openness = float(mean_eye_openness(result.calibration_features))
        required_delta = max(0.018, abs(self.neutral_openness) * 0.12)
        return bool(np.isfinite(openness) and openness >= self.neutral_openness + required_delta)

    def relative_translation_mm(self, result: VisionResult) -> NDArray[np.float64]:
        """Return live head displacement in calibrated physical millimetres."""
        neutral = np.asarray(self._neutral_translation_xyz(), dtype=np.float64)
        current = np.asarray(
            [result.head_pose.tx, result.head_pose.ty, result.head_pose.tz],
            dtype=np.float64,
        )
        return (current - neutral) * self._translation_scale

    @property
    def capture_status(self) -> str:
        return self._last_capture_status

    def _capture_rejection_reason(self, result: VisionResult) -> str | None:
        point = result.screen_point
        if point is None:
            return "no physical screen intersection"
        if not point.calibrated:
            return "the residual gaze model is not active"
        if not math.isfinite(point.corrected_x) or not math.isfinite(point.corrected_y):
            return "the gaze point is not finite"
        if result.confidence < self.min_confidence:
            return f"confidence {result.confidence:.2f} is below {self.min_confidence:.2f}"
        if result.blink:
            return "blink detected"
        if result.calibration_features is None:
            return "calibration features are unavailable"
        if result.gaze is None:
            return "physical gaze ray is unavailable"
        if not self.accepts_result(result):
            neutral_yaw, neutral_pitch = self.neutral_pose or (0.0, 0.0)
            relative = self.relative_translation_mm(result)
            return (
                f"requested motion not reached: yaw "
                f"{result.head_pose.yaw - neutral_yaw:+.1f} deg, pitch "
                f"{result.head_pose.pitch - neutral_pitch:+.1f} deg, "
                f"XYZ {relative[0]:+.0f}/{relative[1]:+.0f}/{relative[2]:+.0f} mm"
            )
        return None

    def update(self, result: VisionResult | None, now: float | None = None) -> None:
        if self.complete:
            return
        current_time = time.monotonic() if now is None else now
        elapsed = current_time - self._phase_started
        if self.settling:
            if elapsed >= self._settle_duration:
                self.settling = False
                self._phase_started = current_time
            return
        if result is not None and result.sequence > self._last_sequence:
            self._last_sequence = result.sequence
            rejection = self._capture_rejection_reason(result)
            if rejection is None:
                point = result.screen_point
                assert point is not None
                assert result.calibration_features is not None
                assert result.gaze is not None
                # Pose drift belongs to the calibration model, not to the
                # temporal filter's residual motion from the previous stage.
                self._points.append((point.corrected_x, point.corrected_y))
                self._poses.append(
                    (result.head_pose.yaw, result.head_pose.pitch, result.head_pose.roll)
                )
                self._translations.append(
                    (result.head_pose.tx, result.head_pose.ty, result.head_pose.tz)
                )
                self._openness.append(float(mean_eye_openness(result.calibration_features)))
                self._mouth_states.append(
                    np.asarray(mouth_state(result.calibration_features), dtype=np.float64)
                )
                neural_ray = result.gaze.raw_ray or result.gaze.ray
                sample = CalibrationSample(
                    features=result.calibration_features.copy(),
                    target_x=self.target.x,
                    target_y=self.target.y,
                    weight=max(0.05, result.confidence) ** 2 * 0.75,
                    confidence=result.confidence,
                    head_yaw=result.head_pose.yaw,
                    head_pitch=result.head_pose.pitch,
                    head_roll=result.head_pose.roll,
                    head_distance_mm=result.head_pose.tz,
                    # `sample` represents the input of the next pipeline stage.
                    # If personal camera-space calibration is active, preserve
                    # that corrected ray here and keep the neural ray only in
                    # the explicit raw_* diagnostic fields below.
                    gaze_origin=np.asarray(result.gaze.ray.origin, dtype=np.float64).copy(),
                    gaze_direction=np.asarray(result.gaze.ray.direction, dtype=np.float64).copy(),
                    neural_raw_gaze_origin=np.asarray(neural_ray.origin, dtype=np.float64).copy(),
                    neural_raw_gaze_direction=np.asarray(
                        neural_ray.direction, dtype=np.float64
                    ).copy(),
                    head_pose_evidence=head_pose_evidence_from_result(result),
                )
                self._frames.append(
                    PoseCalibrationFrame(
                        self.step.key,
                        sample,
                        self.pass_key,
                        raw_gaze_origin=np.asarray(neural_ray.origin, dtype=np.float64).copy(),
                        raw_gaze_direction=np.asarray(
                            neural_ray.direction, dtype=np.float64
                        ).copy(),
                    )
                )
                self._last_capture_status = (
                    f"frame accepted; samples {len(self._points)}/{self.min_samples}, "
                    f"extent {self._motion_extent_fraction():.0%}"
                )
            else:
                self._last_capture_status = rejection
        elapsed = current_time - self._phase_started
        # Tripling `min_samples` to steady each leg's median also triples the
        # exposure to a leg that simply cannot reach it -- a user whose frames
        # are being rejected for confidence or blink has no way out, since
        # nothing else ends a leg. Past this relief window a leg that has
        # covered its full motion extent and gathered the old eight-sample
        # floor is accepted rather than leaving the user stuck; its median is
        # noisier, and the cross-pass gates that consume it already refuse a
        # correction built on evidence that does not reproduce.
        relieved = (
            elapsed >= self._RELIEF_SECONDS
            and len(self._points) >= self._RELIEF_MIN_SAMPLES
            and self._motion_extent_fraction() >= 1.0
        )
        if relieved or (
            elapsed >= self.collect_seconds
            and len(self._points) >= self.min_samples
            and self._motion_extent_fraction() >= 1.0
        ):
            median = np.median(np.asarray(self._points), axis=0)
            self.median_points[self.step.key] = (float(median[0]), float(median[1]))
            self.errors[self.step.key] = math.hypot(
                float(median[0]) - self.target.x, float(median[1]) - self.target.y
            )
            pose_median = np.median(np.asarray(self._poses), axis=0)
            self.achieved_pose[self.step.key] = (float(pose_median[0]), float(pose_median[1]))
            self.achieved_roll[self.step.key] = float(pose_median[2])
            held_out_pass = self.pass_key == "selection"
            if self.step.key == "center" and not held_out_pass:
                self.neutral_pose = (float(pose_median[0]), float(pose_median[1]))
                self.neutral_roll = float(pose_median[2])
                pose_values = np.asarray(self._poses, dtype=np.float64)
                noise = np.maximum(
                    np.median(np.abs(pose_values - pose_median), axis=0) * 1.4826,
                    0.25,
                )
                self._neutral_pose_noise_deg = noise[:2]
                self._neutral_roll_noise_deg = float(noise[2])
                translation_values = np.asarray(self._translations, dtype=np.float64)
                translation_median = np.median(translation_values, axis=0)
                self.neutral_translation = (
                    float(translation_median[0]),
                    float(translation_median[1]),
                    float(translation_median[2]),
                )
                self._neutral_translation_noise_mm = np.maximum(
                    np.median(np.abs(translation_values - translation_median), axis=0)
                    * 1.4826
                    * self._translation_scale,
                    0.5,
                )
                self.neutral_openness = float(np.median(np.asarray(self._openness)))
                self.neutral_mouth = np.median(np.asarray(self._mouth_states), axis=0)
            if held_out_pass:
                self.held_out_frames.extend(self._frames)
            else:
                self.training_frames.extend(self._frames)
                self.training_samples.extend(frame.sample for frame in self._frames)
            previous_maneuver = self.maneuver_key
            self.step_index += 1
            self._points.clear()
            self._poses.clear()
            self._translations.clear()
            self._openness.clear()
            self._mouth_states.clear()
            self._frames.clear()
            self._phase_started = current_time
            self.settling = True
            self.complete = self.step_index >= len(self.steps)
            self._settle_duration = (
                0.20
                if not self.complete and self.maneuver_key == previous_maneuver
                else self.settle_seconds
            )

    def schedule_retry(self, step_key: str, now: float | None = None) -> None:
        """Append one failed motion direction without repeating the whole block."""
        matching = [step for step in POSE_STEPS if step.key == step_key]
        if not matching or step_key in {"center", "eyes-wide", "mouth-move"}:
            raise ValueError("motion retry requires a directional motion step")
        if not self.complete:
            raise RuntimeError("motion retry can only be scheduled after the current block")
        self.steps.append(
            PoseProtocolStep(
                matching[0],
                "selection",
                f"retry-{step_key}",
                matching[0].instruction,
            )
        )
        self.complete = False
        self.settling = True
        self._settle_duration = self.settle_seconds
        self._phase_started = time.monotonic() if now is None else now

    def restart_settle(self, now: float | None = None) -> None:
        """Restart settling after the instruction card hid the center target."""
        if self.settling and not self.complete:
            self._phase_started = time.monotonic() if now is None else now

    def feedback(self, result: VisionResult | None) -> str:
        if result is None:
            return self.step.instruction
        accepted = self.accepts_result(result)
        if self.step.key == "eyes-wide" and not accepted:
            state = "open your eyes wider"
        elif self.step.key == "mouth-move" and not accepted:
            state = "move your lips more clearly"
        elif self.step.key in TRANSLATION_KEYS and not accepted:
            state = "move farther without turning"
        elif accepted and self._motion_extent_fraction() < 1.0:
            state = "continue moving smoothly farther"
        else:
            state = "pose detected" if accepted else "move a little farther"
        neutral_yaw, neutral_pitch = self.neutral_pose or (0.0, 0.0)
        relative_translation = self.relative_translation_mm(result)
        translation = (
            f", relative X {relative_translation[0]:+.0f} mm, "
            f"Y {relative_translation[1]:+.0f} mm, "
            f"Z {relative_translation[2]:+.0f} mm"
            if self.step.key in TRANSLATION_KEYS
            else ""
        )
        capture = (
            f" Samples {len(self._points)}/{self.min_samples}, "
            f"extent {self._motion_extent_fraction():.0%}."
        )
        return (
            f"{self.step.instruction}  Relative yaw "
            f"{result.head_pose.yaw - neutral_yaw:+.1f} deg, relative pitch "
            f"{result.head_pose.pitch - neutral_pitch:+.1f} deg{translation} - {state}."
            f"{capture}"
        )

    @property
    def drifts(self) -> dict[str, float]:
        center = self.median_points.get("center")
        if center is None:
            return {}
        return {
            key: math.hypot(point[0] - center[0], point[1] - center[1])
            for key, point in self.median_points.items()
            if key in POSE_DIRECTION_KEYS and key != "center"
        }

    @property
    def pose_errors(self) -> dict[str, float]:
        return {key: value for key, value in self.errors.items() if key in POSE_DIRECTION_KEYS}
