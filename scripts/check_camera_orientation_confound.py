"""Is the "automatic-screen-facing-orientation" camera rotation a real
measurement of how the camera is physically mounted, or is it just
re-measuring where the user's head happened to sit?

`_screen_facing_head_rotation` (camera_extrinsics.py:185) inverts the
solvePnP head-to-camera rotation captured while the UI asks the user to
"face the panel squarely", and treats the result as the camera->monitor
rotation. That is only valid if the head truly faces the panel normal. If
instead users naturally orient toward wherever they are looking (or simply
sit off-axis from the camera), the inverted rotation absorbs the
camera->eye viewing angle, and the reported "camera tilt" becomes a
restatement of head position rather than an independent measurement of
mount orientation.

Decisive test: for every recorded session, compare the ESTIMATED camera
pitch/yaw against the geometric angle from the camera to the user's own
measured eye/face position. If the estimate is a genuine mount
measurement, it should be roughly CONSTANT across sessions for one
physically fixed camera, and uncorrelated with where the user sat. If it
tracks the camera->eye angle session by session, it is confounded.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

RUNS = Path.home() / "AppData" / "Local" / "OpenGaze" / "calibration_runs"

rows = []
for path in sorted(RUNS.glob("calibration-*.npz")):
    if path.name < "calibration-20260813":
        continue
    with np.load(path, allow_pickle=False) as a:
        metadata = json.loads(str(a["metadata_json"]))
        geometry = metadata.get("geometry")
        extr = metadata.get("camera_extrinsics")
        if geometry is None or extr is None:
            continue
        # Head/eye position: use the recorded head-pose translations from the
        # foundation "center" frames, which is exactly the data the
        # orientation estimator itself consumed.
        key = "foundation_center_head_pose_translation_vectors_mm"
        if key not in a.files:
            continue
        translations = np.asarray(a[key], dtype=np.float64)
        present_key = "foundation_center_head_pose_evidence_present"
        if present_key in a.files:
            present = np.asarray(a[present_key], dtype=np.bool_)
            translations = translations[present]
        if len(translations) < 4:
            continue

    camera_rotation = np.asarray(geometry["camera_rotation_deg"], dtype=np.float64)
    source = str(extr.get("source", ""))
    # Median head position in CAMERA coordinates (solvePnP frame).
    head_cam = np.median(translations, axis=0)
    # Angle from the camera's optical axis to the head.
    pitch_to_head = float(np.degrees(np.arctan2(-head_cam[1], head_cam[2])))
    yaw_to_head = float(np.degrees(np.arctan2(head_cam[0], head_cam[2])))
    rows.append(
        (
            path.name,
            source,
            float(camera_rotation[0]),
            float(camera_rotation[1]),
            yaw_to_head,
            pitch_to_head,
            float(head_cam[2]),
        )
    )

print(f"{'session':46s} {'est_yaw':>8s} {'est_pitch':>10s} {'->head_yaw':>11s} {'->head_pitch':>13s}")
for name, source, est_yaw, est_pitch, yaw_h, pitch_h, dist in rows:
    print(
        f"{name:46s} {est_yaw:+8.1f} {est_pitch:+10.1f} {yaw_h:+11.1f} {pitch_h:+13.1f}"
    )

if len(rows) >= 3:
    est_pitch = np.array([r[3] for r in rows])
    head_pitch = np.array([r[5] for r in rows])
    est_yaw = np.array([r[2] for r in rows])
    head_yaw = np.array([r[4] for r in rows])
    print()
    print(f"n = {len(rows)} sessions, one physically fixed camera")
    print(f"estimated pitch: mean {est_pitch.mean():+.1f}  std {est_pitch.std():.2f} deg  range [{est_pitch.min():+.1f},{est_pitch.max():+.1f}]")
    print(f"camera->head pitch: mean {head_pitch.mean():+.1f}  std {head_pitch.std():.2f} deg")
    if est_pitch.std() > 1e-6 and head_pitch.std() > 1e-6:
        print(f"  correlation(estimated pitch, camera->head pitch) = {np.corrcoef(est_pitch, head_pitch)[0,1]:+.3f}")
        print(f"  mean |estimated - camera->head| = {np.mean(np.abs(est_pitch - head_pitch)):.2f} deg")
    print(f"estimated yaw:   mean {est_yaw.mean():+.1f}  std {est_yaw.std():.2f} deg")
    print(f"camera->head yaw:   mean {head_yaw.mean():+.1f}  std {head_yaw.std():.2f} deg")
    if est_yaw.std() > 1e-6 and head_yaw.std() > 1e-6:
        print(f"  correlation(estimated yaw, camera->head yaw) = {np.corrcoef(est_yaw, head_yaw)[0,1]:+.3f}")
        print(f"  mean |estimated - camera->head| = {np.mean(np.abs(est_yaw - head_yaw)):.2f} deg")
