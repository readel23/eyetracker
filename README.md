# OpenGaze Desktop

OpenGaze Desktop is a local-first, open-source eye tracker for Windows that estimates where
one person is looking on a single monitor with an ordinary webcam. It separates head pose,
appearance-based 3D gaze estimation, physical screen projection, personal calibration, and
temporal filtering instead of mapping iris coordinates directly to pixels.

Status: V1 feature-complete and ready for real-camera accuracy validation. Accuracy depends on
the camera, lighting, display geometry, user, and calibration. The application reports measured
error rather than claiming a universal accuracy number.

## Privacy

- Camera streams are opened only after the explicit **Start diagnostics** action or the explicit
  **Rescan cameras** action; rescan briefly probes each device and does not retain frames.
- Frames stay in RAM by default and are never uploaded.
- CSV recording is explicit opt-in and stores coordinates/quality/head pose, not video.
- Developer dataset capture is a separate explicit opt-in action and displays a second consent
  warning because it stores identifiable camera/face/eye images on disk.
- Passive click correction is explicit opt-in and observes only left-click coordinates while on.
- Model inference, calibration, filtering, recording, and heatmap generation are local.
- Every completed calibration automatically stores a compressed numeric diagnostic run (features,
  targets, rays, geometry, and metrics, but no camera frames or face/eye images) under
  `%LOCALAPPDATA%\OpenGaze\calibration_runs`. This makes accuracy regressions reproducible without
  retaining biometric imagery.
- A failed calibration stores the same numeric-only partial evidence with its exact failure reason,
  rather than leaving only a screenshot. RAW selection, fresh confirmation, and rejected-candidate
  confirmation remain separate datasets so offline replay cannot accidentally train on its test.

## Implemented pipeline

```text
OpenCV camera thread -> latest frame only
MediaPipe Face Landmarker -> face, eye and iris landmarks
rigid-anchor solvePnP -> yaw, pitch, roll and head translation
camera undistortion + full-face pose-normalized warp -> ETH-XGaze ResNet-18
neural RAW gaze ray -> stable lens + screen-center anchor observations
screen-facing center head pose -> measured camera-to-monitor orientation
guided X/Y/depth translations -> XYZ/scale observability and axis consistency
lens anchor + guided center rays -> camera XYZ with solvePnP metric scale preserved
two independent RAW holdouts -> accept or roll back the physical-ray model
camera-to-monitor transform -> physical monitor-plane intersection
adaptive head-pose leakage correction -> bounded residual screen mapper
One Euro X/Y filtering -> desktop overlay / CSV recorder
```

The Qt UI is never used for ML inference. Capture and vision run in separate workers and stale
camera frames are overwritten to prioritize latency.

## V1 features

- 720p/1080p camera selection and 30/60 FPS requests;
- CUDA with a CUDA-enabled PyTorch installation, CPU/ONNX Runtime fallback;
- optional checkerboard-derived webcam matrix/distortion shared by solvePnP and gaze normalization,
  with calibrated-resolution scaling and a per-camera JSON store;
- replaceable `FaceLandmarker`, `HeadPoseEstimator`, `GazeEstimator`, `CalibrationModel`, and
  `TemporalFilter` interfaces;
- a two-anchor physical foundation before any 2D mapping: first look into the camera lens to
  record the optical-centre constraint, then look at screen centre to provide a second
  non-collinear observation. Because screen-centre direction in camera coordinates depends on the
  still unknown extrinsics, this acquisition stage validates only measured dispersion, temporal
  drift and separation; it never evaluates against fallback XYZ or applies a provisional bias.
  Unstable anchors are re-recorded individually. Both retained anchors enter the later joint
  camera/bias solve. Monocular face distance remains explicitly labelled estimated until
  checkerboard intrinsics are available;
- 25-point spiral personal calibration with blink/quality rejection, 0.90 seconds of visible
  aiming and 0.90 seconds of collection per target. Its outer ring sits at 4% rather than 8%, so
  taskbar/menu and side-icon regions are calibrated directly;
- one seven-point model-selection validation and one final report-only test; inconsistent
  fixations can still be remeasured, but the normal path does not add adaptive target passes;
- camera-to-monitor yaw/pitch is never applied from neutral face/head orientation: that mixes the
  user's unobserved physical eye location and comfortable pose with camera tilt. Such a value is
  diagnostic only. Manual geometry is the fallback until an automatic candidate passes a
  multipoint physical RAW holdout; automatic values never overwrite the manual controls;
- independent selection is restricted to bounded physical-ray models after the foundation. The
  optional low-rank appearance residual retains an 80% physical-RAW guard; legacy pure-appearance
  and screen-space head-pose models cannot bypass or overwrite the physical basis.
  Every target is collapsed before fitting so repeated video frames do not become fake degrees of
  freedom; selection weights median, mean, P95, and within-fixation P90 instability.
  The bounded appearance candidate compresses the 512-value ResNet representation and retains a
  20% residual contribution, which can reduce illumination-sensitive error without replacing RAW.
  The geometric iris candidate uses a
  pixel-isotropic eye basis and normalizes both axes by eye width, so changing eyelid aperture does
  not rescale its gaze cue. The dense appearance candidate compresses the 512-value ResNet
  representation to at most 20 target-centroid components, preventing video frames from becoming
  fake independent degrees of freedom. Expression-guard candidates preserve their primary model in the calibrated
  aperture range and smoothly switch to geometric iris outside it;
- 7 unseen validation targets with mean, median, P95, millimeter, angular, center, edge, and corner
  errors. A 0.60-second target-settle gate excludes the transition frames measured in live runs.
  Its clock restarts after every 2.5-second instruction card, so reading time can never consume
  the settle interval. Before fitting, a target-balanced consistency audit removes and remeasures
  up to two grossly inconsistent fixation targets instead of allowing one premature corner sample
  to distort the whole screen;
- bounded global recentering from the seven-point selection pass; after physical-ray family
  selection, that completed holdout is folded into the final fit. The later report-only test
  remains untouched and cannot tune the model;
- head-turn/translation calibration remains a mandatory independent stage. It is fitted after the
  accepted personal camera-space ray, uses separate training and reverse-trajectory holdouts, and
  is rolled back unless both directions improve. When the earlier center-parallax stage was
  needed, its physically labelled translation frames replace only the repeated translation
  training legs; all reverse-trajectory translation holdouts remain mandatory and independent.
  Wider safe capture intervals and automatic progression reduce the need to hold an exact angle
  without deleting head-pose correction;
- an interactive live 3D scene showing the real-size/tilted monitor plane, camera pose/frustum,
  face and separate eye positions, the genuinely uncorrected red neural RAW ray, orange
  foundation/stabilized physical ray,
  cyan FINAL calibrated point, their correction deltas, and the white filtered display position;
- separate reproducible 25-point benchmark with mean/median/P90/P95/angular metrics;
  the first standard grid may perform one explicit dense physical-ray refinement when the
  20 px target is missed. A second run automatically switches to a disjoint shifted 25-point
  grid, is report-only, and can never tune the model again. Each run stores per-point residuals
  plus a numeric feature/ray replay under `%LOCALAPPDATA%\OpenGaze\benchmarks\runs`;
- OPEN/CLOSING/CLOSED/OPENING blink states and confidence from face, eyes, blur, pose range, and
  gaze model. Live display gating is 0.05 because measured valid webcam frames on the reference
  setup occupy roughly 0.10-0.16; confidence still controls weighting and invalid/blink rejection;
- One Euro filtering in physical millimeters (therefore independent of display resolution), with
  raw, corrected, and filtered coordinates preserved;
- independent calibration/pose validation measures the unfiltered corrected point, preventing
  saccade lag from being mislearned as a regional spatial error;
- config-selectable One Euro or constant-velocity Kalman temporal filtering;
- click-through overlay modes: off, dot, trail, and full debug, including separately measured
  capture/vision rates, total latency, and cumulative latest-frame drops;
- opt-in asynchronous CSV recording, fixation detection, replay parser, and PNG heatmap export;
- opt-in high-confidence passive click correction with weight 0.03 and conservative drift bias;
  it is enabled only after independent validation rates the base calibration GOOD or FAIR. Every
  click update is transactional: it is rolled back unless it reduces the local error with a bounded
  step, and its serialized rollback snapshot owns independent center/residual/weight arrays.
- developer dataset mode with 25 known targets, original frames, normalized faces, both eyes,
  landmarks, head pose, features, metadata, and explicit partial-session status;
- offline comparison of personal calibration models and multiple ETH-XGaze-compatible checkpoints
  on exactly the same recorded frames.
- confidence-weighted binocular fusion primitive for future independent per-eye backends, including
  graceful temporary loss of either eye. The personal binocular-iris candidate learns separate
  head-relative visual axes and physical origins for the left and right eye. It may become active
  only after winning the independent RAW holdout and a fresh confirmation; otherwise the exact
  two-anchor foundation is restored and rechecked.

## Install and run

Python 3.11 or 3.12 and Windows are recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,dev]"
python scripts\download_models.py
.\.venv\Scripts\python.exe -m eyetracker
```

On Windows you can also launch `run_opengaze.cmd`; it deliberately uses the project `.venv`
instead of whichever older Python happens to be first on `PATH`. If an error mentions
`typing.Self`, the command was run under Python 3.10 or older.

On Windows, DirectML is an optional alternative that can use a DirectX 12 GPU without a
CUDA-enabled PyTorch build. Install exactly one ONNX Runtime variant in a fresh environment:

```powershell
python -m pip install -e ".[directml,dev]"
```

`device="auto"` prefers ONNX CUDA, then DirectML, then CUDA PyTorch, and finally CPU. Explicit
`--device directml` is available in both inference benchmark commands. The DirectML execution
path uses sequential execution, disables memory-pattern optimization, and is called from one
vision worker as required by the provider.

If the camera is blocked, enable desktop camera access in **Windows Settings -> Privacy &
security -> Camera**.

Before tracking, enter the visible panel width and height (without bezels). The lens and screen-center
fixations alone cannot identify six camera extrinsic degrees of freedom, so they are never used to
invent camera XYZ or tilt. After the 25 labelled screen targets, a short center-fixation stage records
neutral, left, right, up, down, nearer, and farther eye-origin positions. During the independently
captured center anchor the user deliberately faces the monitor squarely; the inverse rigid head pose
provides the otherwise missing camera-to-monitor orientation without assuming an eye height.
Opposite X/Y translations independently check that orientation, while the short opposite-depth
pair improves camera-depth conditioning. Because the physical length of a free head movement is
not independently known, it cannot identify a new metric multiplier: calibrated rigid-face
solvePnP remains the distance scale instead of letting gaze error rescale the head. The lens fixation, the separately
captured screen-center fixation, calibrated intrinsics, and measured parallax then estimate
camera-to-monitor translation and personal angular bias with the measured rotation held fixed.
The explicit center-anchor rays have the target-balanced statistical
weight of one labelled target, independent of capture FPS. Interleaved
subsets must agree and the independent RAW selection plus fresh RAW confirmation must pass before
the estimate is persisted. The stored result is fingerprinted to the exact camera matrix and
distortion model. Manual XYZ/yaw/pitch/roll remain only a visible fallback/debug input when these
observability or quality gates fail.

### Optional webcam intrinsics calibration

For the best geometry, print a checkerboard with 9 x 6 inner corners, measure one square, and run:

```powershell
python scripts\calibrate_camera.py --list-cameras
python scripts\calibrate_camera.py --camera 0 --width 1280 --height 720 `
  --columns 9 --rows 6 --square-mm 25 --samples 20
```

Hold the board at varied positions, angles, and distances; press Space only when every corner is
detected. The command uses the same signal-aware Media Foundation/DirectShow fallback as the app,
reports per-view reprojection errors, automatically removes grossly bad views, and writes nothing
if Escape cancels. Run it for the exact Camo lens, crop/zoom, focus, and capture resolution; repeat
it whenever any of those settings changes. Profiles are stored at
`%LOCALAPPDATA%\OpenGaze\cameras\intrinsics.json`. The **Use saved lens calibration** checkbox
controls whether the matching matrix is loaded. Turn it off after changing the Camo lens,
crop, or zoom to use safe approximate intrinsics without deleting the saved profile. The choice
is remembered; `OPENGAZE_USE_SAVED_INTRINSICS=0` also disables loading. Override the profile file
with `OPENGAZE_CAMERA_CALIBRATION`.

## Recommended workflow

1. Select the camera by its Windows device name. Virtual devices such as **Camo**,
   **Camera (NVIDIA Broadcast)**, and **OBS Virtual Camera** are shown by name without opening
   their streams. Start the virtual-camera source first, then press **Start diagnostics**; camera
   selection alone intentionally does not start preview. On Windows, OpenGaze tries Media
   Foundation and DirectShow and keeps the first backend that returns a non-black stream. This
   avoids Camo's valid-but-black DirectShow output while preserving DirectShow-only cameras.
   The selected backend appears below the preview. Use the **Русский / English** selector in the
   header; the choice is saved for the next run.
2. Enter the visible screen width/height. Leave **Automatic camera geometry** enabled. OpenGaze
   first attempts its held-out multi-view rigid-face pinhole estimate; a matching checkerboard
   profile remains the higher-confidence path for lenses with observable distortion. Camera
   side/gap/XYZ values act
   as the safe fallback if automatic fitting is rejected.
   Check that face/eye crops, pose, confidence, FPS, and latency are stable. For a manual override,
   open **Advanced camera geometry**; offsets are measured from screen center (X right, Y down,
   Z toward the user). **Open 3D scene** displays the current monitor/camera pose before tracking
   and adds the live face, eyes, gaze vector, physical hit, and calibrated hit while tracking.
3. Press **Calibrate gaze**. Look at the main targets naturally; ordinary small head movement is
   accepted and down-weighted instead of freezing progress. Only extreme outlier poses are rejected.
   Before each independent calibration factor, a centered instruction card appears for 2.5
   seconds and calibration sampling pauses. Read it first; after it
   disappears, the measurement screen contains only the target and a thin progress bar. Look at
   all 25 spiral targets without deliberately moving your head.
4. During the center physical anchor, face the monitor straight rather than turning only your eyes.
   During the automatic camera-geometry card, keep looking at the center and follow the six short
   prompts: move the whole head left, right, up, down, nearer, and farther without turning it. Each endpoint is
   accepted automatically from measured displacement; opposing pairs check the independently
   measured camera orientation, and the depth pair identifies metric scale and camera depth. Continue through
   the shortened factor-sweep benchmark. Five cards
   cover neutral pose, yaw, pitch, horizontal translation, and
   vertical translation. Each motion alternates both sides twice; the first pair trains and the
   second pair independently selects the correction. Safe one-sided ranges accept natural
   overshoot instead of requiring an exact angle. Direction changes happen under the same target. On translation stages,
   move your whole head without turning it; these frames teach translation compensation and provide
   camera-position parallax. A final nine-point report-only test follows all tuning. Nominal total
   time is about 95-125 seconds (the 25-point stage's collection window was doubled to 0.90s per
   target, see docs/RESEARCH_LOG.md Finding 9) when the requested head motions are completed
   promptly. The
   moving-target stage is intentionally not used because target motion and
   personal eye-response delay can introduce uncertain labels.
   After physical-ray stabilization, the screen mapper is selected again on the independent
   holdout because its input coordinate system has changed. Candidate selection includes
   within-fixation P90 stability and rejects a mapper that makes the stationary pointer
   substantially noisier than the stabilized pre-calibration projection. A uniform late-session
   offset is applied only when it improves one pass and then survives a fresh confirmation pass.
5. Review median/P95, region errors, angular error, pose coverage, and pose drift.
6. Use the overlay. Run **25-point benchmark** when comparing changes to hardware or software.
   Judge a setup from at least three complete runs and compare their median and P95 distribution;
   do not select the single best run.
7. Optionally record CSV, export a heatmap, or enable passive correction after calibration quality
   reaches GOOD or FAIR. Passive correction observes stable left clicks as weak reference points;
   it never moves the system cursor and is not intended to repair a poor base calibration.

Every completed 25-point benchmark is appended to
`%LOCALAPPDATA%\OpenGaze\benchmarks\history.jsonl` with monitor geometry, calibration model,
accuracy, processing/total latency median and P95, achieved capture/vision rates, and cumulative
frame drops, so changes can be compared over time rather than judged visually.

Calibration profiles are stored at `%LOCALAPPDATA%\OpenGaze\profiles\default.json`. A profile is
ignored if display geometry, camera/index resolution, camera intrinsics, or gaze checkpoint no
longer match. This prevents a visually plausible but invalid profile from being reused after a
hardware/model change. Checkpoint matching uses SHA-256 content, not only its filename or
timestamp. Override the profile path with `OPENGAZE_PROFILE_PATH`.

Every completed calibration also saves a version-14 numeric-only replay bundle to
`%LOCALAPPDATA%\OpenGaze\calibration_runs\calibration-*.npz`. It contains the feature vectors,
known targets, confidence weights, separately preserved neural RAW and corrected gaze rays,
selected model, geometry, validation/pose data, capture timestamps, the exact post-filter
display coordinates, and continuous settling/collection traces around independent target changes
needed to diagnose accuracy offline. Analysis tools migrate older feature matrices by
`feature_names` (including the former 538-column schema) rather than by column position. It
contains no image pixels. These files can be deleted
without affecting the active calibration profile.

The entered physical lens anchor and relative camera rotation are stored separately at
`%LOCALAPPDATA%\OpenGaze\geometry\automatic.json`. It is reused only when camera index, capture
resolution, display resolution, physical panel size, and monitor reference rotation all match. Override that path with
`OPENGAZE_GEOMETRY_PATH`.

The live distance is prefixed with `≈` when camera intrinsics are unavailable. A monocular frame
does not provide an absolute millimeter scale without a calibrated focal length; the displayed
value is then useful for relative forward/backward motion, not as a tape-measure reading.

Model paths can be overridden with:

```powershell
$env:OPENGAZE_FACE_LANDMARKER_MODEL = "D:\models\face_landmarker.task"
$env:OPENGAZE_GAZE_MODEL = "D:\models\eth_xgaze_resnet18.safetensors"
```

## CSV and heatmaps

CSV contains timestamp, raw/corrected/filtered X/Y, aggregate and per-eye confidence, full head
pose/translation, blink, and validity. `eyetracker.recording.replay.iter_recording()` provides a
typed replay iterator. Heatmaps use only valid samples above the confidence threshold. Use
**Developer -> Replay gaze CSV...** for a full-screen, original-timing replay (Space pauses, R
restarts), or run `python scripts\replay_session.py recording.csv --speed 1.0`.

## Developer datasets and model comparison

With tracking active, choose **Developer -> Collect gaze image dataset...**. The action requires a
second confirmation because the resulting `session_*` directory contains identifiable images.
Each session contains `metadata.json`, `samples.csv`, and `frames/`, `face/`, `left_eye/`,
`right_eye/`, and `features/` directories. Escape keeps the collected data but marks the session
as incomplete. Dataset schema v3 also stores the exact camera intrinsics and gaze-normalization
context so offline checkpoint comparisons replay the capture geometry rather than silently using
defaults.

Compare all calibration models with target-level holdout (never a random frame-level split):

```powershell
python -m benchmarks.compare_calibration datasets\session_YYYYMMDD_HHMMSS
```

Run the reproducible numeric regression suite on calibration and 25-point benchmark bundles:

```powershell
$runs = Get-ChildItem "$env:LOCALAPPDATA\OpenGaze\calibration_runs\*.npz"
python -m benchmarks.regression_suite --baseline .\benchmarks\best.json `
  --output .\benchmarks\candidate.json $runs.FullName
```

The evaluator never reports training frames as accuracy. Calibration families are selected by
inner target-held-out CV and then scored on the separately recorded final validation. Reports
separate neural RAW, corrected physical intersection, spatial-model output, and the actually
displayed post-filter cursor; include physical, angular, center/edge/corner, pre/post-filter
stability, frame cadence, 90%-step settling latency, filter-added latency, yaw/pitch/roll,
translation, distance and combined-motion
buckets; and fingerprint the numeric inputs. A baseline comparison refuses a different dataset set
and exits with code 2 when median, P95, a region, a pose bucket, or pose drift exceeds the declared
statistical regression margin. Use `--promote-baseline` only after reviewing a passing report.
Old bundles that did not preserve a separate neural RAW ray remain usable, but are explicitly marked
`raw_available: false` and cannot prove RAW-model improvement.

Compare two or more ETH-XGaze-compatible checkpoints on the exact same frames and head poses:

```powershell
python -m benchmarks.compare_gaze datasets\session_YYYYMMDD_HHMMSS `
  --model baseline=models\eth_xgaze_resnet18.safetensors `
  --model candidate=D:\models\candidate.safetensors
```

Both commands report accuracy and latency in machine-readable CSV form. Gaze checkpoint
comparison gives every checkpoint its own calibration selected on development targets, then reports
accuracy only on a disjoint target-held-out test set. It also reports inference FPS, recorded
yaw/pitch coverage, and within-target pose drift.
During dataset capture, keep looking at each target while gently moving your head so those pose
metrics have both neutral and moved samples to compare.

## Verification

The evidence and remaining live-hardware acceptance gates are tracked in
[`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md).

```powershell
python -m pytest -q
python -m ruff check eyetracker tests benchmarks
python -m ruff format --check eyetracker tests benchmarks
python -m benchmarks.gaze_inference --device cpu --iterations 100
python -m benchmarks.full_pipeline path\to\face.jpg --device cpu --iterations 100
```

The inference benchmark measures only the gaze backend on a synthetic 720p frame. On CPU, the
first model load creates a content-addressed, gitignored ONNX cache beside the downloaded
checkpoint; subsequent starts load that cache directly through ONNX Runtime without constructing
the PyTorch network. CUDA keeps the PyTorch
path and requires a CUDA-enabled PyTorch wheel selected from PyTorch's official installer. The full-pipeline
benchmark letterboxes a local face image to 720p and also measures MediaPipe landmarks, head pose,
eye crops, gaze, screen projection, filtering, and debug rendering. The live UI reports actual
capture, processing, total latency, and achieved vision rate for the user's camera and machine. A
real-camera calibration/benchmark is still required before judging accuracy.

## Models and licenses

The downloader retrieves pinned, SHA-256-verified versions of Google's MediaPipe Face Landmarker
and the MIT-published ETH-XGaze ResNet-18 checkpoint from `hysts/ptgaze`. Model binaries are
gitignored and are not redistributed by this project. The ETH-XGaze training-data/commercial-use
caveat is documented in `models/THIRD_PARTY_MODELS.md`. That caveat applies to the downloaded
model weights, not to this project's source code.

V1 intentionally supports one person and one monitor. It does not implement eye-controlled mouse
input, blink clicking, a virtual keyboard, cloud processing, or custom gaze-network training.

## Contributing

Bug reports, accuracy reports from real cameras, and pull requests are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, test commands, and what to include
in an accuracy report. Please report security or privacy problems privately as described in
[SECURITY.md](SECURITY.md).

## License

OpenGaze Desktop source code is licensed under the [Apache License 2.0](LICENSE). See
[NOTICE](NOTICE) for attribution. Third-party models downloaded at runtime keep their own licenses;
see [models/THIRD_PARTY_MODELS.md](models/THIRD_PARTY_MODELS.md).
