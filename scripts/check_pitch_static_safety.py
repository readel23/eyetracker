"""Safety check for the beta_pitch correction, mirroring
check_face_angle_static_safety.py exactly: does beta_pitch stay
near-constant while the head is static (so the correction reduces to a
constant offset the personal calibration absorbs), or does it wander
enough during ordinary use to inject noise?
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
CORRECTION_GAIN = 0.27


def beta_pitch_for(prefix: str, archive) -> np.ndarray | None:
    o_key = f"{prefix}_neural_raw_gaze_origins" if f"{prefix}_neural_raw_gaze_origins" in archive.files else f"{prefix}_raw_gaze_origins"
    if o_key not in archive.files:
        return None
    origins = np.asarray(archive[o_key], dtype=np.float64)
    if len(origins) < 8:
        return None
    return np.degrees(np.arctan2(-origins[:, 1], origins[:, 2]))


def main() -> None:
    print(f"{'session':44s} {'static beta_p sd':>17s} {'pose beta_p sd':>15s} {'static px':>11s}")
    static_spreads, pose_spreads, static_px = [], [], []
    for path in sorted(RUNS.glob("calibration-*.npz")):
        if path.name < "calibration-20260819":
            continue
        with np.load(path, allow_pickle=False) as a:
            metadata = json.loads(str(a["metadata_json"]))
            geometry = metadata.get("geometry")
            if geometry is None:
                continue
            static_sources = [
                values
                for values in (
                    beta_pitch_for("validation", a),
                    beta_pitch_for("raw_confirmation", a),
                )
                if values is not None
            ]
            pose_values = beta_pitch_for("pose", a)
        if not static_sources or pose_values is None:
            continue
        static_values = np.concatenate(static_sources)
        static_sd = float(np.std(static_values))
        pose_sd = float(np.std(pose_values))
        mm_per_px = geometry["physical_width_mm"] / geometry["pixel_width"]
        moved_px = float(
            np.tan(np.radians(static_sd * abs(CORRECTION_GAIN))) * 750.0 / mm_per_px
        )
        static_spreads.append(static_sd)
        pose_spreads.append(pose_sd)
        static_px.append(moved_px)
        print(f"{path.name:44s} {static_sd:17.2f} {pose_sd:15.2f} {moved_px:11.1f}")

    print()
    print(f"{len(static_spreads)} sessions")
    print(f"beta_pitch spread, head static : median {np.median(static_spreads):.2f} deg")
    print(f"beta_pitch spread, pose motion : median {np.median(pose_spreads):.2f} deg")
    print(f"ratio (motion / static)        : {np.median(pose_spreads)/np.median(static_spreads):.1f}x")
    print()
    print(
        f"residual screen motion the correction can inject while the head is "
        f"static: median {np.median(static_px):.1f} px (1 sigma)"
    )


if __name__ == "__main__":
    main()
