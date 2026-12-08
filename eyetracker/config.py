from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_model_path() -> Path:
    configured = os.getenv("OPENGAZE_FACE_LANDMARKER_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


# A gaze model fine-tuned on one person, written by
# scripts/export_personal_gaze_model.py. Off by default: it is per-user and
# per-camera, unlike the shipped checkpoint, and offline evidence of exactly
# this shape has twice failed to survive a live session in this project
# (docs/RESEARCH_LOG.md, Findings 33 and 38). Turn it on only to measure it
# against the stock model on the same machine, and delete the file to revert.
def _personal_gaze_enabled() -> bool:
    """Read the switch from the environment so an A/B needs no code edit.

    Comparing a fine-tuned model against the stock one has to be two runs on
    the same machine minutes apart, and asking someone to edit a constant
    between them invites forgetting which run was which.
    """
    return os.getenv("OPENGAZE_PERSONAL_GAZE", "").strip().lower() in {"1", "true", "yes", "on"}


def personal_gaze_model_path() -> Path:
    return Path.home() / "AppData" / "Local" / "OpenGaze" / "personal_gaze_model.safetensors"


def default_gaze_model_path() -> Path:
    configured = os.getenv("OPENGAZE_GAZE_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    # Checked before the shipped file so that enabling the flag needs no other
    # change, and so that a missing personal file silently falls back rather
    # than failing to start.
    personal = personal_gaze_model_path()
    if _personal_gaze_enabled() and personal.is_file():
        return personal
    return Path(__file__).resolve().parent.parent / "models" / "eth_xgaze_resnet18.safetensors"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    max_probe_index: int = 8
    # Continuous auto-exposure/gain/white-balance hunting is a live,
    # unaddressed source of gaze noise: RAW gaze error was measured earlier
    # to be temporally correlated over ~250-300ms (docs/RESEARCH_LOG.md,
    # Finding 9), matching typical AGC/AE convergence timescales, and no
    # code anywhere in this project locks any camera control -- capture ran
    # in full auto the whole time. Letting auto-exposure/WB converge once at
    # startup, then locking them for the rest of the session, targets this
    # directly. Toggleable because CAP_PROP_AUTO_EXPOSURE's semantics are
    # backend- and driver-dependent and known to be unreliable through
    # OpenCV's MSMF backend on Windows specifically (this project's primary
    # backend) -- CameraManager verifies the lock actually took effect
    # rather than trusting cv2's own (often falsely successful) return
    # value, but a driver that silently ignores the request entirely still
    # needs a way to fall back to always-auto.
    lock_exposure: bool = True


@dataclass(frozen=True, slots=True)
class VisionConfig:
    model_path: Path = field(default_factory=default_model_path)
    min_face_detection_confidence: float = 0.55
    min_face_presence_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    landmarker_input_max_width: int = 640
    eye_crop_size: tuple[int, int] = (224, 224)
    blur_reference_variance: float = 120.0
    # Confidence is a quality score, not a binary visibility switch. Live
    # webcam captures on the reference setup are consistently useful around
    # 0.10-0.16; the former 0.15 gate therefore hid almost every valid point.
    minimum_gaze_confidence: float = 0.05


@dataclass(frozen=True, slots=True)
class GazeConfig:
    enabled: bool = True
    backend: str = "eth-xgaze"
    model_path: Path = field(default_factory=default_gaze_model_path)
    device: str = "auto"
    image_size: tuple[int, int] = (224, 224)
    normalized_focal_length: float = 960.0
    normalized_distance_mm: float = 600.0
    # Cancels a measured, model-side defect: the ETH-XGaze checkpoint's
    # normalized-frame output should be invariant to pure head translation
    # (geometry requires only -0.00008 deg/mm) but actually swings
    # -0.019 deg/mm, which drags the predicted point against the head at
    # ~1.19 px per mm of travel, same sign in 14/14 recorded sessions.
    # Subtracting `gain * beta` from camera-frame gaze yaw, where beta is the
    # purely geometric camera->face-centre angle, cancels it: residual drift
    # falls 1.19 -> 0.385 px/mm (-68%) across those sessions. This is a
    # property of one fixed checkpoint, not of a user, which is why a shared
    # constant is appropriate rather than a per-session fit. Zero disables
    # the correction and restores the previous behaviour.
    # See docs/RESEARCH_LOG.md, 2026-08-21.
    face_angle_correction_gain: float = -0.30
    # The same defect on the pitch axis. Vertical and depth head motion
    # could not be separated in recorded captures, but the combined
    # geometric angle beta_pitch = atan2(-face_y, face_z) explains the
    # residual with one coefficient, same sign in 14/14 sessions
    # (pooled R^2 = 0.91): residual slope falls 13.59 -> 2.61 px/deg (-81%)
    # across those sessions. Its static/motion safety margin is smaller
    # than the yaw correction's (4.4x vs 12.7x), so watch static accuracy
    # after enabling it live. Zero disables it.
    # See docs/RESEARCH_LOG.md, 2026-08-21.
    face_pitch_correction_gain: float = 0.27


@dataclass(frozen=True, slots=True)
class ScreenConfig:
    pixel_width: int = 1920
    pixel_height: int = 1080
    physical_width_mm: float = 531.0
    physical_height_mm: float = 299.0
    camera_placement: str = "bottom-center"
    camera_gap_mm: float = 12.0
    camera_offset_x_mm: float = 0.0
    camera_offset_y_mm: float = 161.5
    camera_offset_z_mm: float = 0.0
    monitor_yaw_deg: float = 0.0
    monitor_pitch_deg: float = 0.0
    monitor_roll_deg: float = 0.0
    camera_yaw_deg: float = 0.0
    camera_pitch_deg: float = 0.0
    camera_roll_deg: float = 0.0
    overlay_mode: str = "dot"
    min_overlay_confidence: float = 0.05


# One Euro's steady-state cutoff decides how much of the estimate's
# within-fixation wander reaches the cursor, and it barely affects how quickly
# the cursor follows a saccade, because the filter widens its own cutoff in
# proportion to the signal's speed. Measured over 45 benchmark runs
# (docs/RESEARCH_LOG.md, Finding 63), min_cutoff 0.1 with beta 0.004 takes the
# wander from 11.9 px to 5.1 px -- steadier in every one of the 45 -- for one
# millisecond of extra lag on a target jump.
#
# Those values are not the default. The recordings that measured them contain no
# target jump smaller than 300 px, and a low cutoff slows small movements by
# construction, which is what reading and moving between nearby controls are
# made of. That cost is real, unmeasured, and can only be judged live.
def _filter_parameter(name: str, default: float) -> float:
    """Read one filter constant from the environment, ignoring nonsense.

    Per parameter rather than as a single preset, so the whole measured trade
    curve can be walked live instead of choosing its answer in advance. A value
    that will not parse falls back to the shipped one rather than preventing
    startup: this is a comfort setting, not a correctness one.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if 0.0 < value <= 100.0 else default


@dataclass(frozen=True, slots=True)
class FilteringConfig:
    enabled: bool = True
    backend: str = "one-euro"
    min_cutoff: float = field(
        default_factory=lambda: _filter_parameter("OPENGAZE_FILTER_MIN_CUTOFF", 1.2)
    )
    # One Euro operates in physical millimeters, not display pixels.
    beta: float = field(default_factory=lambda: _filter_parameter("OPENGAZE_FILTER_BETA", 0.012))
    derivative_cutoff: float = 1.0
    process_noise: float = 900.0
    measurement_noise: float = 225.0


@dataclass(frozen=True, slots=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    filtering: FilteringConfig = field(default_factory=FilteringConfig)
