"""Is the face-model mismatch systematic, or a quirk of one recording?

`check_personal_face_model.py` found, on a single 143-frame image dataset,
that personalizing the six rigid solvePnP anchors halves mean reprojection
error (1.75 -> 0.92 px) and cuts its correlation with head yaw (+0.59 ->
+0.25), moving the pose by 4.05 degrees of yaw with 1.25 degrees of spread.
One recording is not enough to act on.

The numeric run store carries the same evidence for far more frames, and
without images: every calibration run persists the exact rigid landmark
correspondences per frame (`HeadPoseEvidence`, kept deliberately so that
geometry regressions stay reproducible without retaining biometric imagery).
The pose stage alone contributes about 1100 frames per session, swinging
every axis to its extreme -- which is the ideal excitation for separating a
shape error from a pose.

Runs the same personalization on each session's pose-stage landmarks and
reports whether the improvement and the anchor shape reproduce. Anchors that
land in the same place across independent sessions are this user's face.
Anchors that scatter are fitting noise, and the single-dataset result was a
coincidence.

The pose shift is split into its constant part, which the personal
calibration absorbs because it is fitted afterwards, and its spread, which
is the only part that could account for head-motion error.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from check_personal_face_model import (
    CANONICAL,
    LANDMARKS,
    RIGID,
    euler_of,
    personalize,
    reprojection,
)

from eyetracker.camera.calibration import CameraIntrinsics

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"
PREFIX = "pose"


def intrinsics_from(meta):
    stored = meta.get("camera_intrinsics") or meta.get("intrinsics")
    if not stored:
        return None
    return CameraIntrinsics(
        camera_index=0,
        calibration_width=int(stored["calibration_width"]),
        calibration_height=int(stored["calibration_height"]),
        matrix=np.asarray(stored["matrix"], dtype=np.float64),
        distortion=np.asarray(stored["distortion"], dtype=np.float64),
        rms_error=0.0,
        image_count=1,
        face_scale=float(stored.get("face_scale", 1.0)),
    )


shapes = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260823-08":
        continue
    with np.load(path, allow_pickle=True) as archive:
        key = f"{PREFIX}_head_pose_landmark_points_px"
        if key not in archive.files or len(archive[key]) == 0:
            continue
        meta = json.loads(str(archive["metadata_json"]))
        points = np.asarray(archive[key], dtype=np.float64)
        present = np.asarray(archive[f"{PREFIX}_head_pose_evidence_present"], dtype=bool)
        sizes = np.asarray(archive[f"{PREFIX}_head_pose_frame_sizes_px"], dtype=np.int64)

    intrinsics = intrinsics_from(meta.get("context", {}) or meta)
    if intrinsics is None:
        continue
    width, height = int(sizes[0, 0]), int(sizes[0, 1])
    scaled = intrinsics.scaled(width, height)
    camera_matrix, distortion = scaled.matrix, scaled.distortion

    observations = [row[RIGID] for row in points[present]]
    if len(observations) < 100:
        continue
    anchors, canonical_poses, poses, keep = personalize(observations, camera_matrix, distortion)
    observations = [observations[index] for index in keep]

    angles = euler_of(canonical_poses)
    yaw = np.abs(angles[:, 0] - np.median(angles[:, 0]))
    before = reprojection(CANONICAL, canonical_poses, observations, camera_matrix, distortion)
    after = reprojection(anchors, poses, observations, camera_matrix, distortion)
    shift = euler_of(poses) - angles

    print(f"\n{path.name}   {len(observations)} pose-stage frames")
    print(
        f"  reprojection {before.mean():.2f} -> {after.mean():.2f} px"
        f"   correlation with |yaw| {np.corrcoef(yaw, before.mean(axis=1))[0, 1]:+.2f}"
        f" -> {np.corrcoef(yaw, after.mean(axis=1))[0, 1]:+.2f}"
    )
    for index, axis in enumerate(("yaw", "pitch", "roll")):
        values = shift[:, index]
        print(
            f"    {axis:<6s} constant {np.median(values):+6.2f} deg"
            f"   5-95 spread {np.percentile(values, 95) - np.percentile(values, 5):5.2f} deg"
        )
    shapes.append(anchors - CANONICAL)

if len(shapes) >= 2:
    stacked = np.asarray(shapes)
    print(f"\nanchor displacement from canonical across {len(shapes)} sessions, mm")
    print(f"  {'landmark':>10s}{'mean |d|':>10s}{'session spread':>16s}")
    for index, name in enumerate(LANDMARKS):
        magnitudes = np.linalg.norm(stacked[:, index], axis=1)
        spread = float(
            np.max(np.linalg.norm(stacked[:, index] - stacked[:, index].mean(0), axis=1))
        )
        print(f"  {name:>10d}{magnitudes.mean():10.2f}{spread:16.2f}")
    print(
        "\n'session spread' is the largest distance any session's anchor sits"
        "\nfrom the across-session mean. Small against 'mean |d|' means the"
        "\nsessions agree on this user's face rather than fitting noise."
    )
