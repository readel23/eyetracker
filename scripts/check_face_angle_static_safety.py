"""Safety check for the beta-proportional gaze correction.

The correction adds `c * beta` to camera-frame gaze yaw, where beta is the
camera->face-centre angle. Its benefit is under head motion (beta varies).
Its risk is on static accuracy: if beta also varied a lot while the head is
still, the correction would inject noise into exactly the condition the
tracker is normally used in.

The argument for safety is that with a static head beta is near-constant,
so the correction becomes a constant angular offset -- and a constant
offset is fully absorbed by the personal screen calibration fitted on top.
This script checks that argument quantitatively instead of assuming it:
compares the spread of beta during the static calibration/validation
phases against its spread during deliberate pose motion, and converts the
static spread into the screen pixels it would actually move.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.vision.face_model import FACE_CENTER_MODEL_MM

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
CORRECTION_C = -0.30


def betas_for(prefix: str, archive, face_scale: float):
    t_key = f"{prefix}_head_pose_translation_vectors_mm"
    r_key = f"{prefix}_head_pose_rotation_vectors"
    p_key = f"{prefix}_head_pose_evidence_present"
    if t_key not in archive.files or r_key not in archive.files:
        return None
    translations = np.asarray(archive[t_key], dtype=np.float64)
    rotations = np.asarray(archive[r_key], dtype=np.float64)
    if p_key in archive.files:
        present = np.asarray(archive[p_key], dtype=np.bool_)
        translations, rotations = translations[present], rotations[present]
    if len(translations) < 8:
        return None
    values = np.empty(len(translations), dtype=np.float64)
    for i in range(len(translations)):
        rotation, _ = cv2.Rodrigues(rotations[i])
        centre = translations[i] + rotation @ (FACE_CENTER_MODEL_MM * face_scale)
        values[i] = np.degrees(np.arctan2(centre[0], centre[2]))
    return values


def main() -> None:
    print(f"{'session':44s} {'static beta sd':>15s} {'pose beta sd':>14s} {'static px':>11s}")
    static_spreads, pose_spreads, static_px = [], [], []
    for path in sorted(RUNS.glob("calibration-*.npz")):
        if path.name < "calibration-20260819":
            continue
        with np.load(path, allow_pickle=False) as a:
            metadata = json.loads(str(a["metadata_json"]))
            geometry = metadata.get("geometry")
            if geometry is None:
                continue
            intr = metadata.get("context", {}).get("camera_intrinsics")
            face_scale = float(intr["face_scale"]) if intr and "face_scale" in intr else 1.0
            static = [
                values
                for values in (
                    betas_for("validation", a, face_scale),
                    betas_for("raw_confirmation", a, face_scale),
                )
                if values is not None
            ]
            pose = betas_for("pose", a, face_scale)
        if not static or pose is None:
            continue
        static_values = np.concatenate(static)
        static_sd = float(np.std(static_values))
        pose_sd = float(np.std(pose))
        # What a 1-sigma static beta wobble would move on screen, after the
        # correction scales it by |c|. Small-angle at the working distance.
        mm_per_px = geometry["physical_width_mm"] / geometry["pixel_width"]
        moved_px = float(
            np.tan(np.radians(static_sd * abs(CORRECTION_C))) * 750.0 / mm_per_px
        )
        static_spreads.append(static_sd)
        pose_spreads.append(pose_sd)
        static_px.append(moved_px)
        print(f"{path.name:44s} {static_sd:15.2f} {pose_sd:14.2f} {moved_px:11.1f}")

    print()
    print(f"{len(static_spreads)} sessions")
    print(f"beta spread, head static : median {np.median(static_spreads):.2f} deg")
    print(f"beta spread, pose motion : median {np.median(pose_spreads):.2f} deg")
    print(f"ratio (motion / static)  : {np.median(pose_spreads)/np.median(static_spreads):.1f}x")
    print()
    print(
        f"residual screen motion the correction can inject while the head is "
        f"static: median {np.median(static_px):.1f} px (1 sigma)"
    )
    print(
        "For comparison, the defect being removed is ~1.19 px/mm, i.e. ~48 px "
        "at 40 mm of ordinary head motion."
    )


if __name__ == "__main__":
    main()
