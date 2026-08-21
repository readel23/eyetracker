"""Is the left-worse-than-right 25-point-benchmark edge asymmetry (first
noticed 2026-08-20, one still-head test: left column 73-122px vs right
column 24-92px) a stable, reproducible property across sessions?

Mirrors the methodology that resolved the lens-distortion question
(compare_distortion_vs_width.py): check cross-session sign/magnitude
consistency before proposing any fix. Result (21 real benchmark runs,
2026-08-13 through 2026-08-20, TRUE final via model.predict -- see the
methodology note below): 14 left-worse, 7 right-worse, mean diff +3.6px,
with magnitude swinging +48 to -108px session to session including sign
reversals on the same day -- does not replicate. See docs/RESEARCH_LOG.md,
2026-08-20 entries "the left/right benchmark edge asymmetry does not
replicate across sessions" and the later "methodology bug found and
fixed" correction. Conclusion: the original single-session finding was
very likely an instance of the already-documented 2.2x run-to-run
instability (Finding 1), not a new systematic effect. Kept as a reusable
stability check, not because this specific question is still open.

Methodology note: the "final" side uses the deserialized model's own
`.predict(features)` (via `metadata["model"]`), NOT ray-plane intersection
of the stored `gaze_direction`/`gaze_origin` fields -- those are only the
RAY-SPACE-corrected ray, before the screen-space model stack
(bias/head-pose/eye-openness/mouth-expression/online-residual/adaptive).
An earlier version of this script used ray intersection and understated
how much of the correction stack actually ran; see the log entry above.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.calibration.model import calibration_model_from_dict
from eyetracker.screen.geometry import MonitorGeometry

RUNS_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "benchmarks" / "runs"


def load_run(path):
    with np.load(path, allow_pickle=False) as a:
        needed = ("features", "targets")
        if any(k not in a.files for k in needed):
            return None
        metadata = json.loads(str(a["metadata_json"]))
        features = np.asarray(a["features"], dtype=np.float64)
        targets = np.asarray(a["targets"], dtype=np.float64)
    geometry = metadata.get("geometry")
    model_dict = metadata.get("model")
    if geometry is None or model_dict is None:
        return None
    try:
        model = calibration_model_from_dict(model_dict)
    except Exception:
        return None
    monitor = MonitorGeometry(
        pixel_width=geometry["pixel_width"], pixel_height=geometry["pixel_height"],
        physical_width_mm=geometry["physical_width_mm"], physical_height_mm=geometry["physical_height_mm"],
        camera_offset_mm=np.asarray(geometry["camera_offset_mm"], dtype=np.float64),
        monitor_rotation_deg=np.asarray(geometry["monitor_rotation_deg"], dtype=np.float64),
        camera_rotation_deg=np.asarray(geometry["camera_rotation_deg"], dtype=np.float64),
        camera_origin_scale=geometry["camera_origin_scale"],
        gaze_bias_rotation=np.asarray(geometry["gaze_bias_rotation"], dtype=np.float64),
    )
    return features, targets, model, monitor


per_session = []
for path in sorted(RUNS_DIR.glob("benchmark-*.npz")):
    # Exclude 2026-08-12 recordings: a full week before this research
    # session's own baseline commit (96f0423, 2026-08-19) and every fix in
    # docs/RESEARCH_LOG.md since -- pooling them with current-system data
    # would compare across two different systems as if they were one.
    if path.name < "benchmark-20260813":
        continue
    loaded = load_run(path)
    if loaded is None:
        continue
    features, targets, model, monitor = loaded
    cx = monitor.pixel_width / 2.0

    left_final, right_final = [], []
    for i in range(len(targets)):
        tx, ty = targets[i]
        if abs(tx - cx) < cx * 0.15:
            continue  # skip near-center column, keep only genuine left/right targets
        prediction = np.asarray(model.predict(features[i]), dtype=np.float64)
        if prediction.shape != (2,) or not np.all(np.isfinite(prediction)):
            continue
        err = float(np.hypot(prediction[0] - tx, prediction[1] - ty))
        (left_final if tx < cx else right_final).append(err)

    if len(left_final) < 3 or len(right_final) < 3:
        continue

    lf, rf = np.median(left_final), np.median(right_final)
    per_session.append((path.name, lf, rf))
    print(
        f"{path.name}: n_left={len(left_final):2d} n_right={len(right_final):2d}  "
        f"final L={lf:6.1f} R={rf:6.1f} (L-R={lf-rf:+6.1f})"
    )

print(f"\n{len(per_session)} sessions with usable left/right target data.")
diffs_final = [p[1] - p[2] for p in per_session]
print(
    f"final (TRUE, model.predict) L-R diff: {sum(1 for d in diffs_final if d > 0)} sessions "
    f"left-worse, {sum(1 for d in diffs_final if d < 0)} right-worse. "
    f"mean diff = {np.mean(diffs_final):+.1f}px"
)
