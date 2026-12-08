"""Would head-motion refinement actually help, on the sessions where the
live app skipped it?

The live app disables the whole head-pose correction whenever
`yaw_convention_conflict`/`pitch_convention_conflict` fires. This replays
the correction offline from the recorded pose frames: fit on one pass,
evaluate on the independent opposite pass, and report the per-direction
error/drift before and after.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.pose_benchmark import pose_metrics_for_model
from eyetracker.calibration.pose_model import HeadPoseCompensatedCalibrationModel
from eyetracker.calibration.ray_model import stabilized_screen_factories

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
FAMILY = sys.argv[1] if len(sys.argv) > 1 else "ray-appearance-20"


def frames_from(features, steps, passes, want_pass):
    out = []
    for f, s, p in zip(features, steps, passes, strict=True):
        if p != want_pass:
            continue
        out.append(SimpleNamespace(step_key=str(s), sample=SimpleNamespace(features=f)))
    return out


def summarise(errors, drifts):
    keys = ("center", "left", "right", "up", "down")
    return " ".join(f"{k}={errors.get(k, float('nan')):6.0f}" for k in keys) + (
        f" | maxdrift={max(drifts.values()) if drifts else float('nan'):6.0f}"
    )


print(f"family: {FAMILY}")
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        if "pose_features" not in a.files or len(a["pose_features"]) == 0:
            continue
        tr_f = np.asarray(a["training_features"], np.float64)
        tr_t = np.asarray(a["training_targets"], np.float64)
        tr_w = np.asarray(a["training_weights"], np.float64)
        p_f = np.asarray(a["pose_features"], np.float64)
        p_s = np.asarray(a["pose_steps"])
        p_p = np.asarray(a["pose_passes"])
        p_t = np.asarray(a["pose_targets"], np.float64)
    target = SimpleNamespace(x=float(np.median(p_t[:, 0])), y=float(np.median(p_t[:, 1])))
    try:
        base = stabilized_screen_factories()[FAMILY]()
        base.fit(tr_f, tr_t, tr_w)
    except Exception as exc:  # noqa: BLE001
        print(f"{path.name}: base fit failed ({exc})")
        continue
    train = frames_from(p_f, p_s, p_p, "training")
    hold = frames_from(p_f, p_s, p_p, "selection")
    if len(train) < 20 or len(hold) < 20:
        print(f"{path.name}: too few pose frames ({len(train)}/{len(hold)})")
        continue
    tgt = np.asarray([target.x, target.y], np.float64)
    base_h = pose_metrics_for_model(hold, base, target)
    base_t = pose_metrics_for_model(train, base, target)
    print(f"\n{path.name}  passes train={len(train)} hold={len(hold)}")
    print(f"  base  hold  {summarise(*base_h)}")
    print(f"  base  train {summarise(*base_t)}")
    for gain in (1.0, 0.5):
        try:
            fwd = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                base, train, tgt, basis_order=1
            ).scaled(gain)
            rev = HeadPoseCompensatedCalibrationModel.fit_from_frames(
                base, hold, tgt, basis_order=1
            ).scaled(gain)
        except Exception as exc:  # noqa: BLE001
            print(f"  gain {gain}: fit failed ({exc})")
            continue
        print(f"  g{gain} hold  {summarise(*pose_metrics_for_model(hold, fwd, target))}")
        print(f"  g{gain} train {summarise(*pose_metrics_for_model(train, rev, target))}")
