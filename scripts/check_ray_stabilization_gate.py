"""Why is physical-ray stabilization rejected on real sessions?

`PoseConsistentRayCorrector` corrects camera-space gaze angles as a
function of head pose -- exactly where the measured leak lives (see
`check_normalized_output_vs_head_pitch.py`: the ETH-XGaze checkpoint's
normalized-frame output swings up to 4 deg with head rotation while
geometry requires no change at all). On the recorded sessions the live
dialog reports "not repeatable across both passes" and drops it.

This replays `_decide_ray_stabilization` from a recorded run and prints
which clause of the gate each gain fails, so the rejection can be
attributed rather than guessed at.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector
from eyetracker.screen.geometry import MonitorGeometry

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
POSE_P95_LIMIT_PX = 180.0
POSE_STAGE_LIMIT_PX = 140.0
REQUIRED_GAIN = 0.10
REGRESSION_TOLERANCE = 0.05
GAINS = (1.0, 0.75, 0.50, 0.25)
RELATIVE_CAPS = "--relative-caps" in sys.argv


def monitor_from(meta):
    g = meta["geometry"]
    return MonitorGeometry(
        pixel_width=g["pixel_width"],
        pixel_height=g["pixel_height"],
        physical_width_mm=g["physical_width_mm"],
        physical_height_mm=g["physical_height_mm"],
        camera_offset_mm=np.asarray(g["camera_offset_mm"], np.float64),
        monitor_rotation_deg=np.asarray(g["monitor_rotation_deg"], np.float64),
        camera_rotation_deg=np.asarray(g["camera_rotation_deg"], np.float64),
        camera_origin_scale=g["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(g["gaze_bias_rotation"], np.float64),
    )


def score(metrics):
    return metrics[0] + 0.35 * metrics[1] + 0.20 * metrics[2]


def clause_failures(baseline, candidate):
    failures = []
    if score(candidate) > score(baseline) * (1.0 - REQUIRED_GAIN):
        failures.append(f"gain {score(baseline):.0f}->{score(candidate):.0f}")
    for index, name in ((0, "median"), (1, "p95"), (2, "stage")):
        if candidate[index] > baseline[index] * (1.0 + REGRESSION_TOLERANCE) + 2.0:
            failures.append(f"{name} {baseline[index]:.0f}->{candidate[index]:.0f}")
    p95_cap = POSE_P95_LIMIT_PX if RELATIVE_CAPS else POSE_P95_LIMIT_PX
    stage_cap = POSE_STAGE_LIMIT_PX
    if RELATIVE_CAPS:
        p95_cap = max(p95_cap, baseline[1])
        stage_cap = max(stage_cap, baseline[2])
    if candidate[1] > p95_cap:
        failures.append(f"p95cap {candidate[1]:.0f}>{p95_cap:.0f}")
    if candidate[2] > stage_cap:
        failures.append(f"stagecap {candidate[2]:.0f}>{stage_cap:.0f}")
    return failures


for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=True) as a:
        if "pose_raw_gaze_directions" not in a.files or len(a["pose_features"]) == 0:
            continue
        meta = json.loads(str(a["metadata_json"]))
        steps = np.asarray(a["pose_steps"])
        passes = np.asarray(a["pose_passes"])
        features = np.asarray(a["pose_features"], np.float64)
        origins = np.asarray(a["pose_gaze_origins"], np.float64)
        directions = np.asarray(a["pose_gaze_directions"], np.float64)
        raw_origins = np.asarray(a["pose_raw_gaze_origins"], np.float64)
        raw_directions = np.asarray(a["pose_raw_gaze_directions"], np.float64)

    monitor = monitor_from(meta)
    frames = [
        SimpleNamespace(
            step_key=str(steps[i]),
            sample=SimpleNamespace(
                features=features[i], gaze_origin=origins[i], gaze_direction=directions[i]
            ),
            raw_gaze_origin=raw_origins[i],
            raw_gaze_direction=raw_directions[i],
        )
        for i in range(len(steps))
    ]
    train = [f for f, p in zip(frames, passes, strict=True) if p == "training"]
    hold = [f for f, p in zip(frames, passes, strict=True) if p == "selection"]
    if len(train) < 25 or len(hold) < 25:
        continue

    try:
        base_train = PoseConsistentRayCorrector.center_error_metrics(
            train, monitor, use_preserved_raw=False
        )
        base_hold = PoseConsistentRayCorrector.center_error_metrics(
            hold, monitor, use_preserved_raw=False
        )
    except ValueError as exc:
        print(f"{path.name}: {exc}")
        continue
    print(
        f"\n{path.name}  baseline median/p95/worst-stage px"
        f"  train {base_train[0]:.0f}/{base_train[1]:.0f}/{base_train[2]:.0f}"
        f"  hold {base_hold[0]:.0f}/{base_hold[1]:.0f}/{base_hold[2]:.0f}"
    )
    for gain in GAINS:
        try:
            forward = PoseConsistentRayCorrector.fit_from_frames(
                train, monitor, gain=gain, use_preserved_raw=False
            )
            reverse = PoseConsistentRayCorrector.fit_from_frames(
                hold, monitor, gain=gain, use_preserved_raw=False
            )
            forward_metrics = PoseConsistentRayCorrector.center_error_metrics(
                hold, monitor, forward, use_preserved_raw=False
            )
            reverse_metrics = PoseConsistentRayCorrector.center_error_metrics(
                train, monitor, reverse, use_preserved_raw=False
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"  gain {gain:4.2f}: fit failed ({exc})")
            continue
        failures = [
            *(f"fwd:{item}" for item in clause_failures(base_hold, forward_metrics)),
            *(f"rev:{item}" for item in clause_failures(base_train, reverse_metrics)),
        ]
        print(
            f"  gain {gain:4.2f}  fwd {forward_metrics[0]:5.0f}/{forward_metrics[1]:5.0f}/"
            f"{forward_metrics[2]:5.0f}   rev {reverse_metrics[0]:5.0f}/{reverse_metrics[1]:5.0f}/"
            f"{reverse_metrics[2]:5.0f}   "
            + ("PASS" if not failures else "fail " + ", ".join(failures))
        )
