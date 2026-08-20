"""Compare the existing automatic-intrinsics solver against the experimental
bundle-adjustment solver (intrinsics_bundle_adjustment.py) on every recorded
session that has genuine near/far depth coverage.

Per the user's explicit evaluation criteria (docs/RESEARCH_LOG.md): judge by
physical consistency -- implied distance accuracy where a session's own
tape-measured ground truth is known, and face_scale stability across
sessions -- not raw reprojection RMS, which a solver with more free
parameters can shrink without being more correct.

Usage:
    python scripts/compare_intrinsics_ba.py

Reads only already-recorded calibration bundles; makes no live camera calls.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.calibration.automatic_intrinsics import (
    IntrinsicsObservation,
    estimate_automatic_intrinsics,
)
from eyetracker.calibration.intrinsics_bundle_adjustment import (
    fit_intrinsics_bundle_adjustment,
)
from eyetracker.vision.face_model import EYE_CENTER_MODEL_MM
from eyetracker.vision.head_pose import SolvePnPHeadPoseEstimator

DEPTH_GATE_MM = 60.0
RUNS_DIR = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

# Fill in any session's tape-measured ground truth (mm) reported live, if
# known, to compute implied-distance accuracy. Keyed by filename.
KNOWN_TRUE_DISTANCE_MM: dict[str, float] = {
    "calibration-20260820-071819-274345.npz": 690.0,
    "calibration-20260820-074351-099617.npz": 680.0,
    "calibration-20260820-075213-821085.npz": 710.0,
    "calibration-20260820-081534-389617.npz": 700.0,
}


def _load_observations(path: Path) -> tuple[list[IntrinsicsObservation], tuple[int, int]] | None:
    with np.load(path, allow_pickle=False) as a:
        if "intrinsics_landmark_points_px" not in a.files:
            return None
        ipoints = np.asarray(a["intrinsics_landmark_points_px"], dtype=np.float64)
        if len(ipoints) < 24:
            return None
        isizes = np.asarray(a["intrinsics_frame_sizes_px"], dtype=np.int32)
        iposes = np.asarray(a["intrinsics_initial_yaw_pitch_deg"], dtype=np.float64)
        icenters = np.asarray(a["intrinsics_face_centers_normalized"], dtype=np.float64)
        irots = np.asarray(a["intrinsics_facial_rotation_matrices"], dtype=np.float64)
        ipresent = np.asarray(a["intrinsics_facial_rotation_present"], dtype=np.bool_)
        iiris = (
            np.asarray(a["intrinsics_iris_diameter_px"], dtype=np.float64)
            if "intrinsics_iris_diameter_px" in a.files
            else np.full(len(ipoints), np.nan)
        )
        idepth = (
            np.asarray(a["intrinsics_depth_mm"], dtype=np.float64)
            if "intrinsics_depth_mm" in a.files
            else np.full(len(ipoints), np.nan)
        )
    if len(set(map(tuple, isizes))) != 1:
        return None
    image_size = (int(isizes[0, 0]), int(isizes[0, 1]))
    observations = [
        IntrinsicsObservation(
            ipoints[i],
            image_size,
            float(iposes[i, 0]),
            float(iposes[i, 1]),
            icenters[i],
            irots[i] if ipresent[i] else None,
            float(iiris[i]),
            float(idepth[i]),
        )
        for i in range(len(ipoints))
    ]
    return observations, image_size


def _eye_distance_mm(
    matrix: np.ndarray, face_scale: float, path: Path
) -> float | None:
    """Median eye-center distance over the session's own raw_confirmation
    frames, re-solved with the given intrinsics -- comparable across both
    solvers, and to a tape measurement where known.
    """
    with np.load(path, allow_pickle=False) as a:
        key = "raw_confirmation_head_pose_landmark_points_px"
        if key not in a.files:
            return None
        pts = np.asarray(a[key], dtype=np.float64)
    rigid = SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS
    # RIGID_POINT_POSITIONS is deliberately NOT scaled by face_scale here --
    # matching head_pose.py's actual live behaviour since "Stop extrapolating
    # eye-corner face_scale onto the nose/forehead/temple/cheek pose solve"
    # (docs/RESEARCH_LOG.md). Scaling it, as an earlier version of this
    # script did, silently reintroduces exactly the -12/-19% bias that fix
    # removed from production; only the small (~40mm) eye-centre offset,
    # which is the region face_scale is actually measured from, is scaled.
    model_points = SolvePnPHeadPoseEstimator.MODEL_POINTS[rigid]
    eye_offset = EYE_CENTER_MODEL_MM * face_scale
    distances = []
    for i in range(len(pts)):
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            model_points,
            pts[i][rigid],
            matrix,
            np.zeros(5),
            np.zeros((3, 1)),
            np.asarray([[0.0], [0.0], [600.0]]),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            rot, _ = cv2.Rodrigues(rvec)
            eye = tvec.reshape(3) + rot @ eye_offset
            distances.append(float(np.linalg.norm(eye)))
    return float(np.median(distances)) if distances else None


def main() -> None:
    rows = []
    for path in sorted(RUNS_DIR.glob("calibration-*.npz")):
        loaded = _load_observations(path)
        if loaded is None:
            continue
        observations, image_size = loaded
        depths = np.asarray([o.depth_mm for o in observations], dtype=np.float64)
        depths = depths[np.isfinite(depths)]
        depth_spread = float(np.ptp(depths)) if len(depths) >= 2 else 0.0
        if depth_spread < DEPTH_GATE_MM:
            continue

        # Old solver: the real estimate_automatic_intrinsics(), including its
        # outlier-rejection pass and quality gates -- not the raw _fit_pinhole
        # helper directly, which skips that filtering and is not what a live
        # session actually uses. Comparing BA against a weaker, unfiltered
        # baseline would not be a fair test.
        try:
            old_estimate = estimate_automatic_intrinsics(observations, camera_index=0)
            old_fx = float(old_estimate.intrinsics.matrix[0, 0])
            old_fy = float(old_estimate.intrinsics.matrix[1, 1])
            old_object_scale = old_estimate.intrinsics.face_scale
            old_dist = _eye_distance_mm(old_estimate.intrinsics.matrix, old_object_scale, path)
        except Exception as exc:  # noqa: BLE001
            old_fx = old_fy = old_object_scale = old_dist = None
            old_error = str(exc)
        else:
            old_error = ""

        # Bundle adjustment.
        try:
            ba = fit_intrinsics_bundle_adjustment(observations, image_size)
            ba_fx, ba_fy = float(ba.matrix[0, 0]), float(ba.matrix[1, 1])
            ba_dist = _eye_distance_mm(ba.matrix, ba.face_scale, path)
        except Exception as exc:  # noqa: BLE001
            ba_fx = ba_fy = ba_dist = None
            ba_scale = None
            ba_error = str(exc)
        else:
            ba_scale = ba.face_scale
            ba_error = ""

        true_mm = KNOWN_TRUE_DISTANCE_MM.get(path.name)
        rows.append(
            {
                "name": path.name,
                "depth_spread": depth_spread,
                "true_mm": true_mm,
                "old_fx": old_fx,
                "old_fy": old_fy,
                "old_scale": old_object_scale,
                "old_dist": old_dist,
                "old_error": old_error,
                "ba_fx": ba_fx,
                "ba_fy": ba_fy,
                "ba_scale": ba_scale,
                "ba_dist": ba_dist,
                "ba_rigid_rms": ba.rigid_rms_px if ba_error == "" else None,
                "ba_iris_rms": ba.iris_residual_rms if ba_error == "" else None,
                "ba_error": ba_error,
            }
        )

    if not rows:
        print(f"No sessions with >= {DEPTH_GATE_MM:.0f}mm recorded depth spread found.")
        return

    def fmt(v, spec=".1f"):
        return format(v, spec) if isinstance(v, (int, float)) and math.isfinite(v) else "-"

    print(
        f"{'session':42s} {'depthZ':>7s} {'true':>6s} | "
        f"{'old_fx':>7s} {'old_fy':>7s} {'old_sc':>6s} {'old_d':>6s} {'old_err%':>8s} | "
        f"{'ba_fx':>7s} {'ba_fy':>7s} {'ba_sc':>6s} {'ba_d':>6s} {'ba_err%':>7s} {'rigidRMS':>8s} {'irisRMS':>7s}"
    )
    for r in rows:
        old_err_pct = (
            100.0 * (r["old_dist"] / r["true_mm"] - 1.0)
            if r["old_dist"] and r["true_mm"]
            else float("nan")
        )
        ba_err_pct = (
            100.0 * (r["ba_dist"] / r["true_mm"] - 1.0)
            if r["ba_dist"] and r["true_mm"]
            else float("nan")
        )
        print(
            f"{r['name']:42s} {fmt(r['depth_spread'], '.0f'):>7s} "
            f"{fmt(r['true_mm'], '.0f'):>6s} | "
            f"{fmt(r['old_fx']):>7s} {fmt(r['old_fy']):>7s} {fmt(r['old_scale'], '.3f'):>6s} "
            f"{fmt(r['old_dist'], '.0f'):>6s} {fmt(old_err_pct, '+.1f'):>8s} | "
            f"{fmt(r['ba_fx']):>7s} {fmt(r['ba_fy']):>7s} {fmt(r['ba_scale'], '.3f'):>6s} "
            f"{fmt(r['ba_dist'], '.0f'):>6s} {fmt(ba_err_pct, '+.1f'):>7s} "
            f"{fmt(r['ba_rigid_rms'], '.2f'):>8s} {fmt(r['ba_iris_rms'], '.2f'):>7s}"
        )
        if r["old_error"]:
            print(f"    old solver error: {r['old_error']}")
        if r["ba_error"]:
            print(f"    BA error: {r['ba_error']}")

    print(f"\n{len(rows)} sessions with >= {DEPTH_GATE_MM:.0f}mm depth spread compared.")
    old_fx_vals = [r["old_fx"] for r in rows if r["old_fx"]]
    ba_fx_vals = [r["ba_fx"] for r in rows if r["ba_fx"]]
    old_scale_vals = [r["old_scale"] for r in rows if r["old_scale"]]
    ba_scale_vals = [r["ba_scale"] for r in rows if r["ba_scale"]]
    if len(old_fx_vals) >= 2:
        print(
            f"old fx: range {min(old_fx_vals):.0f}-{max(old_fx_vals):.0f} "
            f"({100*(max(old_fx_vals)/min(old_fx_vals)-1):.1f}% spread)"
        )
    if len(ba_fx_vals) >= 2:
        print(
            f"BA  fx: range {min(ba_fx_vals):.0f}-{max(ba_fx_vals):.0f} "
            f"({100*(max(ba_fx_vals)/min(ba_fx_vals)-1):.1f}% spread)"
        )
    if len(old_scale_vals) >= 2:
        print(
            f"old face_scale: range {min(old_scale_vals):.3f}-{max(old_scale_vals):.3f}"
        )
    if len(ba_scale_vals) >= 2:
        print(
            f"BA  face_scale: range {min(ba_scale_vals):.3f}-{max(ba_scale_vals):.3f}"
        )


if __name__ == "__main__":
    main()
