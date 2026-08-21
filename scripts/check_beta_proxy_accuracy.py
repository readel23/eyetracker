"""Benchmark bundles don't store raw head_pose_rotation/translation vectors,
so face_center (needed for exact beta) can't be reconstructed there. But
every bundle type stores the gaze ray ORIGIN, which is eye_center (per
ethxgaze.py: `ray=GazeRay(origin=eye_center, ...)`). face_center and
eye_center are both fixed anthropometric points in the same head-local
frame, so their camera-frame difference is a small, mostly-rotation-only
vector -- this checks whether beta computed from origin alone
(atan2(origin_x, origin_z)) is close enough to the exact
face-center-based beta, and specifically whether the SLOPE under
translation (what the correction actually needs) matches, using the
pose-benchmark data where both are available.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.vision.face_model import FACE_CENTER_MODEL_MM

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

diffs, slope_true, slope_proxy = [], [], []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260819":
        continue
    with np.load(path, allow_pickle=False) as a:
        needed = (
            "pose_steps", "pose_raw_gaze_origins",
            "pose_head_pose_translation_vectors_mm", "pose_head_pose_rotation_vectors",
            "pose_head_pose_evidence_present",
        )
        if any(k not in a.files for k in needed):
            continue
        metadata = json.loads(str(a["metadata_json"]))
        intr = metadata.get("context", {}).get("camera_intrinsics")
        face_scale = float(intr["face_scale"]) if intr and "face_scale" in intr else 1.0
        steps = np.asarray([str(s) for s in a["pose_steps"]])
        present = np.asarray(a["pose_head_pose_evidence_present"], dtype=np.bool_)
        sel = np.isin(steps, ("center", "shift-left", "shift-right")) & present
        if sel.sum() < 25:
            continue
        origins = np.asarray(a["pose_raw_gaze_origins"], dtype=np.float64)[sel]
        head_t = np.asarray(a["pose_head_pose_translation_vectors_mm"], dtype=np.float64)[sel]
        head_r = np.asarray(a["pose_head_pose_rotation_vectors"], dtype=np.float64)[sel]

    beta_true, beta_proxy, hx = [], [], []
    for i in range(len(origins)):
        rotation, _ = cv2.Rodrigues(head_r[i])
        face_center = head_t[i] + rotation @ (FACE_CENTER_MODEL_MM * face_scale)
        beta_true.append(np.degrees(np.arctan2(face_center[0], face_center[2])))
        beta_proxy.append(np.degrees(np.arctan2(origins[i, 0], origins[i, 2])))
        hx.append(head_t[i, 0])
        diffs.append(beta_true[-1] - beta_proxy[-1])

    if max(hx) - min(hx) < 20:
        continue
    st = float(np.polyfit(hx, beta_true, 1)[0])
    sp = float(np.polyfit(hx, beta_proxy, 1)[0])
    slope_true.append(st)
    slope_proxy.append(sp)
    print(f"{path.name}: d(beta_true)/dx={st:+.4f}  d(beta_proxy)/dx={sp:+.4f}  ratio={sp/st:.3f}")

diffs = np.asarray(diffs)
print(f"\nabsolute beta offset (true - proxy): median {np.median(diffs):+.2f} deg, "
      f"std {np.std(diffs):.2f} deg  (a per-frame constant would be fine; a growing one would not)")
ratios = np.asarray(slope_proxy) / np.asarray(slope_true)
print(f"slope ratio (proxy/true) across {len(ratios)} sessions: median {np.median(ratios):.3f}, "
      f"range [{ratios.min():.3f},{ratios.max():.3f}]")
