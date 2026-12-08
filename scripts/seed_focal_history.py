"""Seed the per-camera focal-length history from stored calibration runs.

`CameraCalibrationStore` pools the last accepted automatic focal lengths so
a quantity that scales the whole metric geometry stops moving 26% between
sittings. It starts empty, so the first calibrations after that change get
no pooling -- but every past run already stored the estimate it accepted,
so the history can be filled in from them.

Reads the accepted automatic intrinsics out of each calibration run, oldest
first, and records them for the camera and capture resolution that run
used. Runs whose intrinsics did not come from the automatic solver are
skipped. Re-running is safe in the sense that it appends: the store keeps
only its own tail, so a second run just re-seeds the same tail. Pass
--dry-run to see what it would record.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.camera.calibration import CameraCalibrationStore, CameraIntrinsics

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
DRY_RUN = "--dry-run" in sys.argv

store = CameraCalibrationStore()
print(f"store: {store.path}")
recorded = 0
for path in sorted(RUNS.glob("calibration-*.npz")):
    try:
        with np.load(path, allow_pickle=True) as archive:
            if "metadata_json" not in archive.files:
                continue
            meta = json.loads(str(archive["metadata_json"]))
    except (OSError, ValueError):
        continue
    context = meta.get("context") or {}
    entry = context.get("camera_intrinsics") or {}
    if entry.get("source") != "automatic-face-pinhole":
        continue
    matrix = np.asarray(entry.get("matrix"), dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        continue
    intrinsics = CameraIntrinsics(
        matrix=matrix,
        distortion=np.asarray(entry.get("distortion", np.zeros(5)), dtype=np.float64),
        rms_error=float(entry.get("rms_error", 1.0)),
        image_count=max(int(entry.get("image_count", 0)), 1),
        calibration_width=int(entry["calibration_width"]),
        calibration_height=int(entry["calibration_height"]),
        camera_index=int(context.get("camera_index", 0)),
    )
    print(
        f"  {path.name}  camera {intrinsics.camera_index}"
        f" {intrinsics.calibration_width}x{intrinsics.calibration_height}"
        f"  fx {matrix[0, 0]:.0f}"
    )
    if not DRY_RUN:
        store.record_automatic_estimate(intrinsics)
    recorded += 1

print(f"\n{'would record' if DRY_RUN else 'recorded'} {recorded} estimates")
if not DRY_RUN and recorded:
    seeded = CameraIntrinsics(
        matrix=np.asarray([[1600.0, 0.0, 640.0], [0.0, 1524.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(5),
        rms_error=1.0,
        image_count=1,
        calibration_width=1280,
        calibration_height=720,
        camera_index=0,
    )
    print(
        f"camera 0 at 1280x720 now pools "
        f"{store.automatic_history_length(seeded)} estimates; "
        f"median focal {store.pooled_automatic(seeded).matrix[0, 0]:.0f} px"
    )
