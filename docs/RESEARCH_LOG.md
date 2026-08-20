# Research log

Update legend: entries are appended under their original date; a later same-day
addition is marked "(continued)" rather than backdated as a new entry.

This log tracks research-cycle findings (Observation -> Hypothesis -> Experiment ->
Benchmark -> Decision) that are not appropriate for `docs/ACCEPTANCE.md` (which
tracks V1 feature acceptance evidence, not ongoing research). Newest entries first.

---

## 2026-08-19 — Full pipeline audit and root-cause analysis

### Context

First audit pass at research-level rigor, aimed at the project's stated target of
~10px median / <30px P95 under natural head motion (current documented GOOD bar in
`docs/ACCEPTANCE.md` is only <=20px median / <=45px P95, i.e. the research target is
roughly 2-4x stricter than the current acceptance bar). No git history existed before
this session; a baseline commit was created first so future changes are diffable and
revertible.

All findings below are grounded in either (a) direct code reading with file:line
citations, or (b) analysis of one real, already-recorded (non-synthetic) session:
one calibration (`calibration-20260814-055415-504922.npz`) immediately followed by
four independent 25-point benchmark runs on the same camera/monitor/user/day, found
under `.codex-tmp/latest-regression.json` and `%LOCALAPPDATA%\OpenGaze\`.

### Finding 1 — Run-to-run instability is comparable in size to the reported "accuracy"

Same calibration profile, four independent benchmark runs, no recalibration between them:

| run | final median px | final P95 px | within-fixation stability P90 px |
|---|---|---|---|
| calibration session itself | 38.1 | 59.4 | 32.4 |
| benchmark run 1 | 38.0 | 63.4 | 37.5 |
| benchmark run 2 (best) | 32.4 | 65.9 | 35.4 |
| benchmark run 3 | 43.8 | 68.7 | 38.9 |
| benchmark run 4 (worst) | 72.7 | 129.2 | 66.0 |

Median varies 2.2x and P95 varies 2.2x across four back-to-back runs of the *same*
fitted model. `docs/ACCEPTANCE.md`'s own workflow guidance ("compare at least three
fresh calibration/confirmation pairs before judging repeatability... do not select the
single best run") exists precisely because of this — now confirmed quantitatively.

Region breakdown (`center_px`/`edges_px`/`corners_px`) is **not** consistently worst at
edges/corners across the 4 runs (sometimes center is worst) — this argues against a
fixed, reproducible geometric distortion as the dominant driver of the *regional*
pattern, and toward per-session noise/instability instead.

### Finding 2 — Within-fixation jitter is the dominant, and previously unmeasured, error source

Built `scripts/analyze_stage_jitter.py` (new, reusable, read-only diagnostic; requires
no live camera, works off already-recorded `.npz` run bundles) to decompose P90
within-fixation dispersion stage-by-stage: landmark detection -> solvePnP head pose ->
RAW neural (ETH-XGaze) gaze angle -> ray-space-corrected gaze angle -> screen projection.

Results, median across all 9 validation targets, three independent runs:

| stage | calibration run (final median 38px) | best benchmark run (final median 32px) | worst benchmark run (final median 73px) |
|---|---|---|---|
| landmark centroid jitter | 0.47 px | n/a* | n/a* |
| solvePnP rotation jitter | 0.126 deg | n/a* | n/a* |
| solvePnP translation jitter | 0.50 mm | n/a* | n/a* |
| **RAW neural gaze angle jitter** | **0.462 deg** | **0.539 deg** | **0.937 deg** |
| RAW ray screen-projected jitter | 21.2 px | 24.0 px | 44.6 px |
| ray-space corrected angle jitter | 0.590 deg | 0.741 deg | 1.173 deg |
| ray-space corrected screen jitter | 29.8 px | 33.6 px | 60.2 px |
| **noise amplification (corrected / raw)** | **1.40x** | **1.40x** | **1.35x** |

\* benchmark-run `.npz` bundles do not currently store per-frame solvePnP/landmark
evidence (only calibration-run bundles do) — a real instrumentation gap, see Follow-up 2.

Two conclusions, cross-confirmed on 3 independent real sessions:

1. **Upstream geometry (landmark detection, solvePnP head pose) is not the noise
   source** — sub-pixel and sub-0.15-degree jitter, negligible relative to the ~30-60px
   final error.
2. **The RAW appearance-model (ETH-XGaze) angular output jitter is the dominant,
   previously unmeasured error source**, and it directly predicts session accuracy:
   the worst run has ~2x the raw angular jitter of the best run (0.937 deg vs 0.539
   deg) and correspondingly ~2.2x the final median error (72.7px vs 32.4px).
3. **The ray-space correction stage (`physical_foundation` -> `PersonalGazeRayCorrector`
   / `BinocularIrisRayCorrector` -> `PoseConsistentRayCorrector` chain) consistently
   *amplifies* this noise by 1.35-1.40x** rather than damping it, in all three runs
   measured. This is a specific, fixable inefficiency, independent of where the raw
   noise itself comes from.

### Finding 3 — RAW angular jitter is not model-internal nondeterminism

Tested the exported ONNX ETH-XGaze checkpoint
(`models/eth_xgaze_resnet18.d1c91b2aa6a0c738.appearance-v1.224x224.onnx`) with 5
repeated inference calls on one fixed synthetic input tensor: output angles were
bit-identical across all 5 runs (max abs diff = 0.0). This rules out model-side
stochasticity (no dropout-at-inference, no provider nondeterminism on CPU) as the
jitter source. The ~0.5-0.9 degree frame-to-frame jitter observed in Finding 2 must
therefore come from genuine frame-to-frame variation in the model's *input* — i.e. the
normalized 224x224 face crop itself changes slightly every frame. Candidate causes,
not yet distinguished: (a) real oculomotor microsaccades (physiological, largely
irreducible, arguably *should* partially average out over a temporal window), (b)
webcam sensor/compression noise the model is oversensitive to, (c) fine eye-region
landmark jitter not visible in the coarse 11-point head-pose landmark centroid metric
used here. See Follow-up 1.

### Finding 4 — Two non-equivalent automatic camera-geometry solvers, with a silent, undetectable fallback between them

(Full detail from a dedicated code audit; all citations verified in
`eyetracker/calibration/{camera_extrinsics,auto_geometry,physical_foundation}.py`.)

- **Path A** (`estimate_camera_extrinsics`, `camera_extrinsics.py:750-1000`, tried
  first from `calibration_dialog.py:745,904,1056`) measures camera rotation
  *independently* via the screen-facing head-pose anchor
  (`_screen_facing_head_rotation`, `camera_extrinsics.py:185-233`), leaving only
  translation + scale + bias-rotation (<=7 unknowns) to fit from dozens of guided-motion
  observations. Architecturally sound, comfortable DOF margin if the full guided
  protocol completes.
- **Path B** (`auto_geometry.py`, triggered from `calibration_dialog.py:2285` **only
  when** `self.extrinsics_estimate is None`, i.e. silently on any Path A failure)
  solves XYZ + scale + bias-rotation from the 25 calibration points alone, and **does
  not include camera rotation in its model at all** (`auto_geometry.py:345-350` leaves
  `camera_rotation_deg` untouched). Any real physical camera tilt is then folded,
  incorrectly, into a linear XYZ/bias approximation — exact at the calibration working
  point (screen center, neutral head pose), diverging elsewhere. This is a direct,
  code-verified explanation for error that grows toward edges/corners and with
  head yaw/pitch specifically *when Path B is active*.
- Path B's own solver needs regularizing priors and 60-180-sample RANSAC-style
  resampling to converge (`auto_geometry.py:109-131`) and accepts a condition number up
  to 200,000 (`:287`, vs 100,000 in Path A, `camera_extrinsics.py:900`) — a code-level
  admission of operating near the identifiability boundary.
- If *both* paths fail, geometry falls back to one generic, non-measured constant
  (24" monitor, bottom-center camera, 12mm gap, 161.5mm y-offset, zero tilt —
  `config.py:61-73`) applied identically regardless of the user's actual setup.
- **The personal screen-space calibration (`ray_model.py`) can and does algebraically
  absorb the linear/constant part of a camera-geometry error near the calibration
  working point**, so a wrong Path-B (or fallback) geometry can still pass the
  session's own held-out validation gates. This is the literal mechanism of the
  "error masked by the next correction" failure mode the project's own rules warn
  against.
- **No currently-recorded evaluation field tells us which path actually ran** for a
  given historical profile/session in a way visible to `evaluate_recorded_run`
  (confirmed: `current_extrinsics_replay: null` for every run in the one real session
  analyzed above) — so Finding 4's applicability to the *specific* numbers in Findings
  1-2 cannot yet be confirmed or excluded from replay data alone. See Follow-up 3.

### Finding 5 — The correction stack has grown deep, with at least one confirmed duplicate fix and one confirmed threshold raised to pass a real failure

Full live default chain, traced from `calibration_dialog.py` call sites (not from
`training.py`/`comparison.py`, which is dead in the automatic flow — see below):

```
ETH-XGaze RAW ray
  -> physical_foundation.py (2-anchor camera<->monitor geometry)
  -> [ray-space] PersonalGazeRayCorrector / BinocularIrisRayCorrector   (personal_selection.py)
  -> [ray-space, 2nd layer] PoseConsistentRayCorrector, chained on top  (pose_consistency.py; calibration_dialog.py:2163-2164)
  -> intersect_gaze_ray_with_monitor -> raw_screen_x/y_normalized
  -> [screen-space] PhysicalRayCalibrationModel / DenseAppearanceCalibrationModel  (holdout_selection.py; calibration_dialog.py:1394/1450/1909)
  -> ScreenBiasCalibrationModel      (global constant offset; calibration_dialog.py:1527-1572)
  -> HeadPoseCompensatedCalibrationModel   (calibration_dialog.py:2409-2415)
  -> EyeOpennessCompensatedCalibrationModel (calibration_dialog.py:2583)
  -> MouthExpressionCompensatedCalibrationModel (calibration_dialog.py:2646)
  -> OnlineResidualLayer (embedded inside the screen model)
  -> adaptive.py (re-fits the whole stack on selected worst targets)
```

`benchmark_refinement.py:53-61` contains a loop that manually unwraps up to **8**
nested `base_model` levels — a project-internal admission that the wrapping depth
had already become something that needed its own unwrapping utility.

Two concrete, code-verified instances of the exact anti-pattern the project's own
rules prohibit:

1. **Head-pose leakage is corrected twice, in the same live default chain**: once in
   ray-space (`PoseConsistentRayCorrector`) and again in screen-space
   (`HeadPoseCompensatedCalibrationModel`), both active simultaneously.
2. **`bias_model.py:23`'s acceptance threshold was raised from a previous 180px to
   450px**, with the file's own comment citing the reason: a real recorded session
   showed "192 px uniform vertical drift" that the old threshold rejected
   (`bias_model.py:19-24`). `ray_model.py:26-29`'s own docstring states "no value is a
   hidden screen offset or a user-specific tuning constant" — directly contradicted by
   this and by similar unexplained constants in `pose_model.py` (`minimum_scale`,
   `deadzone`, IRLS thresholds), `openness_model.py` (an unexplained `/1.08` divisor),
   and `mouth_model.py`.

Also confirmed: **two entirely parallel, partially duplicated model-selection
systems** exist. The old one (`comparison.py` / `training.py` / `gaze_mapper.py` /
`blend_model.py` / `expression_model.py` / `local_appearance_model.py`) is not
reachable from the live automatic calibration flow at all — `training.py` has zero
importers anywhere in the tree; `comparison.py`'s `MODEL_FACTORIES` is wired only to
the offline `evaluation/regression.py` replay and the manual `benchmark_dialog.py`.
The new one (`ray_model.py` / `dense_appearance_model.py`, selected via
`stabilized_screen_factories()`) is the only one actually reachable from
`calibration_dialog.py`. `ensemble_model.py`, `mlp_model.py`, `rbf_model.py` are not
in *any* factory registry — reachable only by deserializing an old saved profile.

### Finding 6 — All automatic-geometry tests are 100% synthetic

`tests/test_auto_geometry.py`, `test_automatic_intrinsics.py`,
`test_camera_extrinsics.py`, `test_physical_foundation.py`, `test_geometry_motion.py`,
`test_screen_geometry.py`, `test_camera_calibration.py` generate fixtures from
`np.random.default_rng(...)` with a fabricated reference geometry that shares the
*same* parametric assumptions as the solver under test (zero distortion, fixed 64mm
IPD, ideal pinhole). Such tests prove internal consistency, not correctness — they
cannot, by construction, detect model-reality mismatches (real lens distortion, a real
camera tilt hitting the DOF-incomplete Path B, a real user's IPD deviating from the
hardcoded 64mm in `eyetracker/vision/face_model.py:12-15`).

### Confirmed hardcoded/magic values (project's own rules explicitly prohibit these)

| value | location | issue |
|---|---|---|
| 64mm interocular distance, fixed 3D face/eye anchor points | `vision/face_model.py:12-15` | not personalized per user; only a single global scale factor compensates the mismatch |
| distortion forced to zero | `automatic_intrinsics.py:423`, flags at `:216-222` | automatic (non-checkerboard) path never estimates real lens distortion |
| generic fallback monitor geometry (531x299mm, bottom-center, 12mm gap, 161.5mm y-offset, zero tilt) | `config.py:61-73` | applied identically to every user/setup when all geometry solves fail |
| bias acceptance threshold 450px (was 180px) | `bias_model.py:19-24` | raised specifically because one real session's 192px drift failed the old threshold — comment admits this |
| `pose_model.py` `minimum_scale`, `deadzone`, IRLS threshold constants | `pose_model.py:174,178,224,232-238` | unexplained magic numbers in a second, duplicate head-pose correction layer |
| `openness_model.py` `/1.08` divisor | `openness_model.py:124-126` | unexplained origin |
| Path B condition-number ceiling 200,000 vs Path A's 100,000 | `auto_geometry.py:287` vs `camera_extrinsics.py:900` | inconsistent, both very loose |

### Priority ranking (evidence strength x expected leverage)

1. **[confirmed on 3 real sessions, highest leverage]** RAW appearance-model angular
   jitter (Finding 2/3) — dominant error source right now, not yet root-caused past
   "not the model, not upstream geometry."
2. **[code-confirmed, leverage unconfirmed in current data due to Finding 4's own
   instrumentation gap]** Silent Path A -> Path B geometry fallback — architecturally
   guaranteed to produce edge/corner and yaw/pitch-growing error when it triggers, but
   we don't yet know if it triggered in the sessions behind Findings 1-2.
3. **[code-confirmed, plausible contributor]** Non-personalized 64mm IPD / generic eye
   anchor rotating with head pose.
4. **[code-confirmed, process/architecture finding]** Duplicated pose-leakage
   correction + noise-amplifying ray-space correction stage (1.35-1.40x, Finding 2) +
   a `bias_model` threshold literally raised to pass a real failure. This is exactly
   the "next correction masks the previous stage's error" pattern flagged as
   forbidden, now with code + data evidence rather than suspicion.

### Follow-up experiments (Observation -> Hypothesis -> Experiment -> Benchmark -> Decision)

1. **Disentangle physiological microsaccade noise from image/model over-sensitivity.**
   Hypothesis: if RAW angular jitter (Finding 2) is dominated by genuine eye
   microsaccades, jitter should collapse when the "face" is a rigid photo/printed
   target instead of a live eye. Experiment: record two short live-camera sessions
   fixating (a) a real person's eye, (b) a rigid printed/screen face photo at the same
   distance/pose, run `scripts/analyze_stage_jitter.py`-equivalent on both. Needs a
   physical camera session — cannot be done from recorded data alone.
2. **Close the Finding 4 instrumentation gap.** Record per-frame solvePnP/landmark
   evidence in benchmark-run bundles (currently calibration-run-only), and explicitly
   persist which geometry path (A/B/fallback-constant) produced the active profile's
   geometry, surfaced in `evaluate_recorded_run`'s output. Purely additive; no
   pipeline behavior changes. Safe to do without approval.
3. **Quantify Finding 4 directly**, once (2) lands: compare edge/corner and pose-drift
   error between sessions where Path A vs Path B was confirmed active, same
   camera/monitor. This turns Finding 4 from "architecturally guaranteed" into
   "measured contribution to current error."
4. **Investigate the 1.35-1.40x ray-space noise-amplification factor** (Finding 2)
   directly — likely candidate: `PersonalGazeRayCorrector`/`PoseConsistentRayCorrector`
   consuming a noisy per-frame appearance-embedding-derived feature rather than a
   temporally-stabilized one. Needs isolating which corrector stage contributes the
   amplification (chain currently applies two correctors back to back).

### Proposed larger, architecture-level changes — NOT started, pending explicit approval

Per the project's own rule ("if a change substantially disrupts the current working
architecture, explain what/why/replacement/verification/rollback first, then wait for
approval"), the following are flagged but not yet acted on:

- Collapsing the duplicated head-pose-leakage correction (Finding 5.1) into a single
  location.
- Deleting the confirmed-dead model files (`training.py`, `blend_model.py`,
  `expression_model.py`, `local_appearance_model.py`, `ensemble_model.py`,
  `mlp_model.py`, `rbf_model.py`) — needs a decision on backward-compatible loading of
  any existing on-disk profiles that reference these types via `from_dict`.
  `comparison.py`/`gaze_mapper.py`/`model.py`'s `PolynomialRidgeCalibrationModel`
  stay (used by offline evaluation/benchmark tooling and profile deserialization,
  respectively) but should be clearly labeled as non-production.
- Making Path B either (a) also solve for camera rotation, or (b) fail loudly /
  visibly instead of silently substituting a DOF-incomplete model.
- Personalizing the eye-origin anchor beyond a single global scale factor.

Rollback plan for all of the above: every change will be a separate git commit on top
of baseline commit `96f0423`; `benchmarks.regression_suite` against recorded runs is
the promotion gate, per the project's existing workflow.

## 2026-08-19 (continued) — approval received; noise-amplification mechanism found; first safe cleanup landed

User reviewed the audit above and gave blanket approval to proceed with all of it
("делай все то что считаешь нужным"), while the project's own anti-self-deception
rules (no leakage, no hidden smoothing, no magic numbers, benchmark is judge) remain
in force and were not waived. Continued the same research cycle before touching
anything architectural.

### Finding 7 — the ray-space noise amplification (Finding 2) is fully attributable to one stage, and the mechanism is understood

`gaze/ray_corrector.py`'s `ChainedRayCorrector` stores each stage independently
serialized, so the two stages recorded for the analyzed session
(`personal-gaze-ray` then `pose-consistent-ray`) could be applied one at a time to
the same recorded RAW rays. Result (P90 screen-px jitter, median across 9 targets):

```
raw:                      21.2 px
+ personal-gaze-ray:      31.0 px   (x1.46)
+ pose-consistent-ray:    29.8 px   (x0.96 vs previous stage; net x1.40 vs raw)
```

`PersonalGazeRayCorrector` (`gaze/personal_calibration.py:114-341`) is the entire
source of the amplification; `PoseConsistentRayCorrector` is neutral-to-slightly-
beneficial. Reading `personal_calibration.py:236-260`: this stage fits a plain
weighted least-squares affine (degree 1) or quadratic (degree 2) map from the raw
ETH-XGaze `(pitch, yaw)` angle to the angle implied by the true fixation target,
`corrected = M @ standardized(raw_angle) + b`. This is not a bug: appearance-based
gaze regressors are known to under-predict the true angular range (regression-to-
the-mean, worse at larger angles), so a correct personal correction *must* have
gain `>1` in some directions to map the compressed prediction back to the true
range — and any per-frame noise riding on the raw angle gets multiplied by that same
gain. The 1.40-1.46x figure is consistent with this being a real, close-to-minimal
consequence of correcting real angular compression with a linear model, not an
implementation defect.

Practical implication: the highest-leverage lever is not "fix the corrector" (it is
doing the right thing) but **reducing the raw angular noise before it reaches this
gain stage**.

### Experiment — causal pre-smoothing of the raw ray before ray-space correction

Hypothesis: a short causal median filter (last N frames) on the raw gaze *direction*,
inserted between the neural estimator and `PersonalGazeRayCorrector`, should reduce
jitter roughly proportionally, since head pose is already near-static during a
fixation (Finding 2: 0.13 deg / 0.5 mm P90) and the RAW angle jitter is the
dominant noise term.

Tested offline (no pipeline code touched) on the same recorded session: for each of
the 9 validation targets, replayed the frames in true chronological order
(`validation_timestamps_unix`), applied a causal running-median over the last N raw
direction vectors, then ran the *existing, already-fitted* two-stage ray corrector
on the smoothed direction, and remeasured P90 screen-px jitter after correction:

| N (frames) | added lag @30fps | corrected P90 px |
|---|---|---|
| 1 (baseline) | 0 ms | 29.8 |
| 2 | 33 ms | 29.1 |
| 3 | 66 ms | 26.8 |
| 4 | 99 ms | 26.3 |
| 5 | 132 ms | 26.9 |
| 7 | 198 ms | 26.2 |

Honest result: real but modest (~12-14% reduction), plateauing around N=4 (~100ms
added lag). This means the raw angular jitter is **not** predominantly fast,
independent per-frame noise that a short median filter fully removes — a
significant fraction is either slower-scale drift within the ~0.45s collection
window (which a 100-200ms causal window cannot catch) or something a median filter
on the direction vector doesn't address at all. This is evidence, not proof, of a
non-trivial residual noise source — exactly why Follow-up 1 (live rigid-target vs.
live-eye comparison) is needed to separate physiological microsaccades from
image/model over-sensitivity, rather than assuming pre-smoothing alone would solve
Finding 2.

**Decision: do not ship this pre-smoothing change yet.** Two reasons, both direct
applications of the project's own rules: (1) the effect size is modest and was only
validated against a corrector *fitted on unsmoothed training data* — a fair
production test requires the training data to pass through the same smoothing before
fitting `PersonalGazeRayCorrector`, which has not been tested; (2) any temporal
smoothing inserted before what the system currently records as the "RAW ray" must
not silently become the new definition of "raw" in recorded diagnostics — the
project's rules explicitly forbid "smoothing that hides real spatial error", and
`neural_raw_gaze_directions` is exactly the field this and future audits depend on
being the true, unsmoothed per-frame model output. If implemented, it must be its own
clearly separate, independently recorded stage. Flagged as a promising but
not-yet-production-ready candidate.

### Housekeeping — profile inspection and first dead-code removal

Checked the actual on-disk profile (`%LOCALAPPDATA%\OpenGaze\profiles\default.json`)
before deleting anything: current active model chain is `head-pose-compensated` ->
`dense-ray-appearance`, no `ray_corrector` currently active; the pre-replay backup
profile uses `physical-ray`. Neither references any of the fully-orphaned model
types, so removing them cannot break a profile currently on this machine.

Re-checked reachability more precisely than the initial audit: `blend_model.py`,
`expression_model.py`, `local_appearance_model.py`, and
`model.py`'s `PolynomialRidgeCalibrationModel` (as `"ridge-safe"`) are **not** fully
dead — they remain reachable through `comparison.py`'s `MODEL_FACTORIES`, which
backs the legitimate, documented offline tools (`benchmarks.compare_calibration`,
`ui/benchmark_dialog.py`, `evaluation/regression.py`'s inner-CV refit) and even have
dedicated round-trip tests. These were **not** touched. `rbf_model.py`/`mlp_model.py`
are similarly still exported from `calibration/__init__.py.__all__` and have their
own serialization tests, so removing them is a slightly larger, deliberate API change
rather than pure dead-code deletion — deferred to a follow-up, not done today.

`calibration/training.py` (`fit_personal_model`) is different: grep across the entire
tree (code, tests, docs, `pyproject.toml`) found zero references anywhere except the
file itself. Fully redundant with `comparison.py:fit_best_calibration_model`, which
supersedes it. Deleted. Full test suite (322 tests) and `ruff check`/`ruff format`
pass after removal.

### Next up

Proceeding next to: (a) recording which automatic-geometry path (A/B/fallback) was
actually used, and adding per-frame solvePnP/landmark evidence to benchmark-run
bundles (Follow-up 2/3) — this is the load-bearing instrumentation gap blocking a
real (not just code-level) test of Finding 4, and touches `calibration_dialog.py` and
the run-store schema, so it is being scoped and implemented carefully rather than
rushed. Bigger architectural items (Finding 4 fix, duplicate pose-correction
collapse, eye-anchor personalization) follow after that, each as its own
benchmark-gated change.

## 2026-08-19 (continued 2) — geometry-path mislabeling fixed; Finding 4 vs Findings 2/3 disentangled

Turned out the load-bearing instrumentation gap was smaller than it first looked:
`MonitorGeometry.camera_geometry_source` (and matching confidence/residual/
observation-count fields) already existed and was already being written
unconditionally into every saved calibration-run bundle's metadata
(`run_store.py:270-271`, key `metadata["camera_extrinsics"]["source"]`) — the actual
bug was that `auto_geometry.py`'s Path-B `replace()` call (the exact code cited in
Finding 4) never set these four fields on its accepted candidate, so they silently
carried over whatever the *input* monitor already had. This is worse than "no
label": a Path-B geometry could be persisted carrying a stale or Path-A-looking
label. Fixed by giving Path B its own explicit, honest label
(`"automatic-xyz-only"`), with real (not inherited) residual/observation-count, and
confidence deliberately set to `0.0` rather than borrowing a number that would imply
a calibrated confidence this path does not compute. The 3D scene UI
(`ui/geometry_scene.py`) previously described this source with the same text used
for the rotation-observing automatic paths ("manual XYZ/rotation are not used",
implying rotation *is* handled) — it now gets its own branch stating plainly that
camera tilt is not observed by this candidate. Also added `evaluate_recorded_run`
output field `recorded_camera_geometry` (reads the always-available as-recorded
metadata directly, unlike `current_extrinsics_replay` which requires a successful
fresh in-memory refit) and a `recorded_camera_geometry_source_counts` summary in
`build_report`'s coverage block. New/updated tests in `test_auto_geometry.py`,
`test_geometry_scene.py`, `test_regression_evaluation.py`; full suite (323 tests)
and ruff pass.

With this fix in place, immediately checked which path had actually produced the
session behind Findings 1-3:

```
recorded_camera_geometry = {
  'source': 'automatic-screen-facing-head-pose',
  'observation_basis': ['guided-opposite-translations', 'screen-facing-head-pose',
                         'guided-center-rays', 'lens-fixation', 'eye-origin-parallax'],
  'confidence': 0.349, 'residual_mm': 10.76, 'observation_count': 68,
}
```

**That session used Path A (the rotation-observing solver), not Path B.** This
matters for not overclaiming: Finding 4 (the Path A/B mislabeling and Path B's
missing rotation DOF) is a real, now-fixed defect, but it is **not** what produced
the ~32-73px errors and 32-66px jitter measured in Findings 1-3 — those are
governed by Findings 2/3 (RAW appearance-model angular noise and its 1.35-1.46x
amplification through `PersonalGazeRayCorrector`), which remain the primary,
confirmed driver for this specific real session. Note `confidence: 0.35` is itself
fairly low even for the correct-DOF path — worth keeping in view, but a separate
question from Finding 4's rotation-omission mechanism. Going forward, every newly
recorded calibration run can be attributed to its actual geometry path via
`report["recorded_camera_geometry"]["source"]`, so Finding 4's real-world
contribution (once a session actually falls back to Path B) is now directly
measurable rather than only architecturally implied.

## 2026-08-19 (continued 3) — Follow-up 1 executed: RAW jitter is not physiological

User ran the live-camera experiment proposed in Follow-up 1: two 30-second CSV
recordings via the app's "Record CSV" button, no calibration active (so
`raw_x`/`raw_y` in the CSV is the pure pre-personal-calibration RAW ray/plane
intersection), fixating one screen point under two conditions -- (a) `live_eye.csv`,
a real live face, (b) `rigid_photo.csv`, a photo of a face held in front of the
camera at roughly the same position, meant to be a rigid, zero-microsaccade
control. Analyzed with the new `scripts/analyze_recording_jitter.py`.

**Naive whole-recording P90 jitter was actively misleading**: `rigid_photo.csv`
showed *higher* jitter than `live_eye.csv` (RAW screen 45.9px vs 38.5px, head-pose
0.662deg vs 0.540deg). The giveaway that this was an artifact rather than the
real answer: whole-recording head-translation range was 28.5/13.3/35.3mm for
`rigid_photo.csv` vs only 1.8/3.8/4.4mm for `live_eye.csv` -- the "rigid" photo was
evidently hand-held and drifted from hand tremor/fatigue over 30 seconds, exactly
the kind of self-deception the project's rules warn against (a superficial number
that would have supported the wrong conclusion).

Corrected by computing jitter in a short causal 0.5-second local window (matching
the real ~0.45s per-target collection duration used in live calibration) instead of
over the whole recording, which cancels slow drift and isolates fast frame-to-frame
noise:

| | local (0.5s) RAW screen P90 (px) | local head-pose P90 (deg) | local head-translation P90 (mm) |
|---|---|---|---|
| live_eye | 23.3 | 0.022 | 0.15 |
| rigid_photo | 25.1 | 0.057 | 0.51 |

With the drift artifact removed, **local jitter is statistically the same between a
live eye and a completely rigid, zero-microsaccade photo** (23.3 vs 25.1px; the
small residual gap is consistent with, if anything, leftover micro-tremor from
hand-holding the photo -- local raw-jitter vs local-translation-jitter correlation
was 0.38 for the photo vs 0.03 for the live face, i.e. some of the photo's own
residual jitter is itself explained by tiny remaining hand movement, not owed back
to the live-eye side).

**Conclusion: physiological microsaccades are not the dominant, or even a
detectable, contributor to the RAW angular jitter identified in Findings 2/3.**
Combined with the three earlier results -- landmark 2D detection jitter negligible
(Finding 2, ~0.5px, and confirmed here again via the near-zero head-pose jitter in
both conditions), solvePnP head-pose jitter negligible (Finding 2), and ONNX
inference deterministic on an identical input tensor (Finding 3) -- this narrows
the noise's entry point by elimination to **genuine frame-to-frame pixel-level
variation in the captured/normalized face crop itself** (camera sensor noise,
auto-exposure/auto-gain hunting, webcam video compression), which the CNN, despite
being individually deterministic, amplifies into a non-trivial angular swing. This
redirects the highest-leverage next lever away from geometry/eye-anchor
personalization (which cannot touch this noise source) and toward either
stabilizing the camera's exposure/gain during capture, or reducing the model's
sensitivity to small input perturbations (e.g. multi-frame input averaging before
inference, rather than only smoothing its output as tested earlier -- the earlier
output-smoothing test's modest, plateauing improvement (~12-14%, Finding 2's
pre-smoothing experiment) is now better explained: if the noise has any
frame-to-frame temporal correlation (plausible for auto-exposure/gain control loops
or block-based video compression), a short median filter on the output angle would
under-remove it exactly as observed, whereas averaging further upstream, at the
input, might not).

Caveat carried forward honestly: this test's rigid-photo control had a real,
measured confound (hand tremor) that had to be corrected for post hoc rather than
avoided by protocol. A cleaner repeat -- photo taped to a wall or propped on a fixed
stand instead of hand-held -- would remove the need for the local-window correction
and is worth doing before treating this finding as fully closed, though the
qualitative conclusion (no meaningful live-vs-rigid gap once drift is controlled for)
is already unlikely to reverse given the size of the effect.

### Immediate re-run with a properly fixed rigid target -- confound removed, confirmed

User re-ran the rigid-photo recording with the photo propped/fixed against a
stationary object instead of hand-held, and separately tried to test whether camera
auto-exposure affects the image (found no accessible manual exposure control for
this camera, so the exposure sub-hypothesis specifically remains untested). Result:
whole-recording head-translation range dropped to 2.2/0.85/10.9mm (close to
`live_eye.csv`'s 1.8/3.8/4.4mm, vs the hand-held run's 28.5/13.3/35.3mm), and the
local (0.5s) figures now need no drift correction at all:

| | local RAW screen P90 (px) | local head-pose P90 (deg) | local translation P90 (mm) |
|---|---|---|---|
| live_eye | 23.3 | 0.022 | 0.15 |
| rigid_photo (hand-held, drift-corrected) | 25.1 | 0.057 | 0.51 |
| rigid_photo (fixed, no correction needed) | **22.1** | **0.020** | **0.13** |

Three independent measurements now agree closely (22-25px). Finding 8's conclusion
is confirmed a second, cleaner way: **a genuinely motionless target reproduces live-eye
jitter almost exactly**, closing the physiological-cause question without relying on
the local-window correction's assumptions.

### Next: testing input-level averaging live

Since the exposure sub-hypothesis could not be tested on this hardware, moved directly
to testing the most promising mitigation candidate. Added
`scripts/experiment_input_averaging.py` (requires `ETHXGazeEstimator.infer_normalized_angles`,
a small behavior-preserving extraction from `predict()` — see that commit) which opens
the camera, captures a live fixation, and compares P90 angular jitter of the model's
per-frame output (K=1) against pixel-averaging the last K normalized face crops before
one inference call (K=2..5). This tests input-level averaging specifically because the
previously tested output-angle smoothing (Finding 2) gave only a modest ~12-14%
improvement -- plausibly because output smoothing cannot undo noise the CNN has already
nonlinearly amplified, whereas input averaging acts before that amplification. Awaiting
a live run's results before drawing a conclusion.

## Finding 9 — the noise is temporally correlated (~250-300ms), consistent with camera AGC/AE hunting

`scripts/experiment_input_averaging.py` live run (20s, live eye, K=1..5):

```
K=1  (0ms):    P90 = 0.840 deg
K=2  (33ms):   P90 = 0.787 deg
K=3  (67ms):   P90 = 0.760 deg
K=4  (100ms):  P90 = 0.739 deg
K=5  (133ms):  P90 = 0.735 deg
```

Input-level pixel averaging gave essentially the **same modest ~12.5% ceiling**
as the earlier output-angle smoothing test (Finding 2, ~12-14%). This rules out
"output smoothing can't undo already-amplified noise" as the explanation for that
ceiling -- averaging further upstream, before any amplification, hits the same wall.
If the underlying per-frame noise were independent, K=5 should cut P90 by a factor
of sqrt(5) ~= 2.2x (about 55%), not 12.5%. That gap directly implies the noise is
**temporally correlated**, not white.

Quantified this directly, offline, on the already-recorded `live_eye.csv` (no new
capture needed): computed the autocorrelation of the RAW screen-x signal after
removing slow (~2s) postural drift with a rolling-median high-pass filter.

```
lag(frames) lag(ms)  autocorrelation
    0          0         1.000
    1         31         0.803
    2         63         0.666
    3         94         0.547
    4        126         0.436
    5        157         0.346
    6        188         0.245
    8        251         0.114
   10        314         0.026   <- effectively decorrelated
```

The noise decorrelates over roughly **8-10 frames (~250-300ms)** at 30fps -- far
longer than a few-frame averaging window, and squarely in the range of typical
consumer-webcam auto-exposure/auto-gain-control (AGC/AE) convergence times. This is
strong circumstantial (not yet directly proven, since exposure lock could not be
tested on this camera -- see the prior entry) support for camera AGC/AE hunting as
the physical noise source, and it explains why neither of the two averaging
mitigations tested so far can do much better than ~12-14%: at any window short
enough to keep real calibration latency reasonable (the production per-target
collection window is ~450ms, i.e. ~13-15 frames), a meaningful fraction of the
samples are still correlated rather than independent, so the effective sample count
for noise averaging is much smaller than the raw frame count suggests.

Practical implications:
- The existing calibration protocol's ~450ms per-target collection window
  (`_aggregate_fixations` in `ray_model.py`) does exceed the ~300ms correlation
  timescale, so it should already be capturing some of this averaging benefit --
  worth checking directly whether its effective noise reduction matches the
  sqrt(N)-with-correlation expectation or falls short for an unrelated reason (e.g.
  the 1.35-1.46x ray-space amplification from Finding 7 eating back some of the gain).
- A more targeted next mitigation, not yet tested: **per-frame photometric
  normalization of the normalized face crop before inference** (e.g. mean/contrast
  normalization) to directly cancel slow luminance drift, rather than only averaging
  over it. This attacks the plausible root cause (AGC/AE-driven brightness variation)
  instead of paying a latency cost for partial noise cancellation.
- Camera-level exposure lock remains untested on this hardware and would be the
  cleanest confirmation if a camera/driver with accessible manual exposure becomes
  available.

### Photometric-normalization test: negative result that narrows the mechanism further

Extended the same script to test, on the same live session's K=1 crops (no temporal
window): raw vs. mean-brightness-normalized vs. CLAHE contrast-normalized, before
inference.

```
raw (no normalization):        P90 = 0.829 deg
mean-brightness normalized:    P90 = 0.812 deg   (~2%, within run-to-run noise)
CLAHE contrast normalized:     P90 = 0.953 deg   (worse, +15%)
```

Simple global brightness normalization barely moved the needle, and CLAHE (a local
*contrast/detail enhancer*) made jitter measurably worse. This argues against plain
AGC/AE-style overall brightness drift as the mechanism (a real brightness-gain
artifact should have been substantially removed by mean-brightness normalization)
and toward **per-pixel sensor or video-compression noise/texture** that a contrast
enhancer amplifies rather than removes. This is also consistent with the ~250-300ms
autocorrelation timescale, since many consumer webcams apply their own onboard
temporal noise-reduction/enhancement processing with a similar trailing time
constant, independent of AE/AGC.

Also directly answers a question raised during this experiment: **is the jitter
caused by facial expression ("mimic") micro-movements rather than sensor noise?**
No -- this is already excluded by the same logic as Finding 8's physiological-cause
result. A static photograph has zero capacity for expression, eyelid, or any other
live-face dynamic, yet reproduced live-eye jitter almost exactly. Any hypothesis
requiring live facial motion of any kind (ocular or muscular) is ruled out by that
result, not only the microsaccade-specific version of it.

### Pausing live-camera experiments

Three live captures in a row is a real cost to ask of a person (eye strain from
sustained unblinking fixation) for diminishing marginal insight. Pausing the
live-camera experimental track here; remaining candidates (sensor noise
characterization, onboard camera temporal-processing detection, exposure lock on
different hardware) are lower urgency than continuing architecture-level code work
that does not require a live session. Revisit only for a specific, high-value,
single-capture test.

## 2026-08-19 (continued 4) — correcting an earlier overstatement about the "duplicate" pose correction

Switched to architecture-level code work per the above. Finding 5.1 (from the
calibration-zoo audit) characterized `PoseConsistentRayCorrector` (ray-space) and
`HeadPoseCompensatedCalibrationModel` (screen-space) as solving "the same problem
twice, simultaneously." Having now read both files in full
(`gaze/pose_consistency.py`, `calibration/pose_model.py`), that framing overstates it:

- `PoseConsistentRayCorrector.fit_from_frames` fits a piecewise-linear correction of
  the *raw camera-space angle* against the residual between the geometrically
  expected direction-to-known-center-target and the actual RAW direction
  (`pose_consistency.py:190-199`) -- it operates purely pre-screen-mapping.
- `HeadPoseCompensatedCalibrationModel.fit_from_frames` explicitly fits against
  `expected - base_model.predict(features)` (`pose_model.py:108,121`) -- i.e. the
  residual *after* the already-fitted screen-space model, which itself already
  reflects whatever the ray-space corrector did upstream (the feature vector it
  predicts from was produced post-correction). This is a residual-of-residual
  relationship, not two independent fits of the same signal.

This is a materially different, more defensible design than blind duplication, and
removing either without a real comparative test would be acting on an inaccurate
premise. The real, still-valid concern is different and narrower: both stages are
regularized fits on the same short guided-motion capture (a few dozen samples across
left/right/up/down/shift-*/near/far poses, collected in well under a minute) --
stacking two independently-regularized fits on that little, and now known to be
temporally-correlated (Finding 9), data increases variance/overfit risk to that
specific session's noise, which is a plausible contributor to the 2.2x run-to-run
instability in Finding 1. That is a testable claim (compare single-corrector vs.
both-correctors accuracy across several independent recorded sessions), not
something to resolve by removing code on priors. Left for a dedicated follow-up
with real comparative data rather than acted on now.

## 2026-08-19 (continued 5) — the analyzed session's geometry solve may be stale relative to today's code

While investigating why Path A's `MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE = 0.40` gate
(`camera_extrinsics.py:16,935`) apparently let through the analyzed session's
0.349 confidence despite the condition reading `if camera_anchor_mm is None and
confidence < MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE: raise`, tried to replay the
exact stored evidence by hand and hit two of my own methodology bugs in a row
(omitted `geometry_motion_step` labels, then omitted head-pose evidence on the
foundation frames) before switching to the correct, already-existing replay path:
calling `evaluate_recorded_run` itself (not reimplementing its construction logic).

Result: `current_extrinsics_replay` (a fresh call to `estimate_camera_extrinsics`
with the exact stored training samples, lens/center frames, and intrinsics, built
by `evaluate_recorded_run`'s own correct logic) now returns **confidence 0.744**,
`position_source: "automatic-ray-parallax"` -- a different method and a
substantially higher confidence than the **0.349**, `"automatic-screen-facing-head-pose"`
that was actually recorded as active for this session on 2026-08-14.

Not yet explained: whether this is (a) unrelated code evolution between the
recording date and this session's baseline commit -- entirely possible, since the
project had no git history at all before this session, so any amount of prior
undocumented iteration could have changed `camera_extrinsics.py`'s method
preference/selection order -- or (b) the live UI flow's three separate call sites
(`calibration_dialog.py:756,915,1067`, each passing different argument
combinations) select differently than a single direct call does. Distinguishing
these needs either git history that does not exist, or a careful line-by-line
comparison of what each call site actually passes -- lower value than just
observing what a fresh live calibration selects with today's code.

Practical takeaway: a fresh calibration recorded today (which will exercise the
longer 0.90s collection window from the prior commit too) is the efficient way to
resolve this empirically, rather than more code archaeology. Folded into the
next ask to the user.

One hypothesis was checked and revised: whether the early "preliminary" estimate
(`calibration_dialog.py:756`, fit on only the 2-anchor lens/center frames before the
25-point stage even runs) permanently locks in `self.extrinsics_estimate` and
prevents the later, richer `_finish_automatic_extrinsics` (`:1067`, using the full
guided-motion + 25-point data) from ever superseding it. Traced the call graph:
`_begin_automatic_extrinsics_if_needed` (`:936`) is invoked unconditionally after
the preliminary succeeds (`:819`, gated only on `_automatic_extrinsics_attempted`,
not on whether `extrinsics_estimate` is already set), and `_finish_automatic_extrinsics`
does reassign `self.extrinsics_estimate` (via `_accept_automatic_extrinsics`, `:979`)
when it completes -- so the preliminary is not, in the normal path, a permanent lock.
The 0.349-vs-0.744 discrepancy more likely comes from an argument/data difference
between what `_finish_automatic_extrinsics` actually passed live and what the
replay reconstructs (e.g. `screen_anchor_samples` provenance), not premature
acceptance. Not fully isolated; same conclusion applies -- resolve with a fresh
live run rather than more tracing.

## 2026-08-19 (continued 6) — user's fresh live session surfaces a likely-primary root cause: intrinsics confidence is computed but never gates acceptance

User ran one full fresh calibration + two 25-point benchmarks (normal, non-strained
usage: `calibration-20260819-113400-612914.npz`, `benchmark-20260819-113637-550923.npz`,
`benchmark-20260819-113747-329193.npz`) and reported two concrete, independently
verifiable symptoms: (1) live distance reads ~450mm when the true physical distance
is ~600mm, and (2) tilting/turning the head sends the gaze point flying a long way in
what looks like the *opposite* direction, on both axes (up->down, down->up,
left->right, right->left).

### Confirmed: distance is genuinely wrong, and the correction overshoots

`evaluate_recorded_run`'s `head_pose_reprojection` on the fresh calibration:
`distance_median_mm: 444.4`, with `median_rms_px: 0.51` / `p95: 0.81` for the rigid
6-point solvePnP subset -- i.e. the *solve itself* is excellent (sub-pixel
reprojection), which is the textbook signature of a precise-but-biased monocular
scale: solvePnP fits the assumed 3D face/eye model (fixed anthropometric constants,
`vision/face_model.py:12-15`) tightly to the image, but if that assumed model is
smaller than this user's real face, the fitted distance comes out proportionally
smaller than true. 444/600 ~= 0.74, i.e. this user's real face/eye geometry is
roughly 1.35x the canonical model's assumed scale -- large but within plausible
human variation, and a very concrete, real-world confirmation of the eye-anchor-
personalization concern raised in the original audit (priority-ranking item 3).

The `camera_origin_scale` fitted to compensate this (1.638, shown in the 3D scene)
overshoots past the ~1.35x actually needed, landing the "corrected" distance at
798mm -- *further* from the true 600mm than the uncorrected 444mm was, in the
opposite direction. The scale-fitting itself is riding on the same corrupted
intrinsics described next, which plausibly explains the overshoot.

### Root cause candidate: `recorded_camera_geometry` shows a 312mm disagreement, and `automatic_intrinsics_replay` shows why

```
recorded_camera_geometry.anchor_disagreement_mm: 312.6   (!)
automatic_intrinsics_replay: {
  confidence: 0.155,
  matrix: fx=1069.4, fy=1019.9, cx=650.2, cy=293.0,   (image is 1280x720; cy should sit near 360)
  principal_point_uncertainty_px: 16.99,
  rotation_agreement_median_deg: 3.94, p95: 5.21,
  accepted: true
}
```

The user's manually-measured camera mount position disagrees with the gaze-derived
free-XYZ candidate by 312.6mm -- a large, easy-to-notice red flag on its own. The
automatic intrinsics matrix's principal point (`cy=293.0`) sits 67px off the
geometric image center (360) for a 1280x720 frame, with the fit's own reported
`principal_point_uncertainty_px` at 17px -- i.e. the fit does not tightly constrain
where the optical center actually is, yet this was accepted.

Traced why: read `automatic_intrinsics.py`'s acceptance path in full
(lines 372-405). Every individual hard gate is generous relative to what actually
happened here -- `principal_point_uncertainty_px` must exceed `0.06 * hypot(w,h)`
(~88px for 1280x720) to reject; 17px is nowhere close. `rotation_median`/`rotation_p95`
must exceed 25/45 degrees to reject; 3.94/5.21 is nowhere close.
`focal_uncertainty_relative` must exceed 15% to reject; 3.6% is nowhere close. All
of these pass comfortably. **But there is no equivalent of
`camera_extrinsics.py`'s `MIN_AUTOMATIC_EXTRINSICS_CONFIDENCE = 0.40` gate in
automatic_intrinsics.py at all** -- the continuous `confidence` score (0.155,
computed by multiplying several exponential penalty terms together, a materially
stricter combined bar than any single hard gate) is computed, stored, and surfaced
in the 3D-scene diagnostic text, but **nothing in the code path ever checks it
against a threshold and rejects on it**. This is a real, confirmed asymmetry with
the extrinsics solver's design, and the direct explanation for why a demonstrably
biased (25% distance error) result was silently accepted as this session's active
geometry.

Deliberately not fixed by picking an arbitrary confidence cutoff right now: the
project's own rule against unvalidated magic numbers applies here as much as
anywhere, and this is a sample size of one camera/session -- inventing a threshold
without evidence for where it should sit would repeat the exact mistake the
project's rules warn against (see `bias_model.py`'s 180->450px history in Finding 5).
Flagged as a confirmed design gap; the practical, immediate, evidence-independent
recommendation given to the user instead was to use the printed-checkerboard path
(`scripts/calibrate_camera.py`), which does not depend on this automatic estimate
at all and is exactly what the project's own README already recommends "for lenses
with observable distortion" or otherwise-uncertain automatic optics.

### Pose-dependent bias: confirmed real and large, exact sign-flip mechanism not proven

Analyzed the pose-benchmark guided-motion frames (`pose_*` arrays in the fresh
calibration bundle -- distinct from `training_*`; this session's manually-measured
mount meant "natural calibration motion was sufficient" and skipped the dedicated
`training_geometry_motion_steps`-labelled parallax stage, so this was the only
available pose-labelled data) by projecting the RAW and corrected rays for each
labelled step (`center`, `left`, `right`, `up`, `down`, `shift-*`, `near`, `far`)
and comparing against the known fixed target (screen center) each step was captured
against:

- Horizontal: `left` (yaw +6.3 deg) -> corrected error_x = +57.3px; `right` (yaw
  -6.8 deg) -> corrected error_x = -43.6px. Error and yaw share sign consistently
  across both available conditions -- a real, non-trivial (tens-of-px) systematic
  relationship, not noise.
- Vertical: corrected error_y is negative (biased toward predicting *above* the
  true target) for nearly every step regardless of label, including `down` motion
  (-26.5px) -- not a simple "leaks toward the physical motion direction" pattern.
  `up` motion shows by far the largest deviation (-95.6px, 2-4x the general level),
  i.e. a large *additional* bias specific to upward head tilt on top of a general
  vertical offset present almost everywhere.

This confirms the user's report is real and large (tens to ~95px), not placebo or a
different/wrong model being shown, and is large enough to plausibly be what reads
as the gaze point "flying a long way." It does **not** cleanly confirm a single
sign-inversion bug -- the vertical pattern in particular looks more like a general
offset (plausibly downstream of the same distance/intrinsics error above, since a
wrong absolute scale shifts predictions systematically) plus a separate, larger,
asymmetric leakage specific to upward tilt, than a clean opposite-direction flip.
The exact yaw sign convention (does positive yaw correspond to the user's left or
right) was not resolved, so "opposite direction" as literally described could not
be either confirmed or ruled out from this data alone. Given the intrinsics finding
above is independently well-evidenced and would itself explain growing,
pose-correlated error, it is the higher-priority lead; the sign-convention question
is secondary and can be revisited if the checkerboard-intrinsics workaround does
not resolve the directional symptom too.

## 2026-08-19 (continued 7) — iris-anchored personal face scale, and a corrected identifiability claim

User correctly rejected the checkerboard-calibration recommendation from the previous
entry: OpenGaze targets ordinary users on arbitrary cameras/monitors, and a solution
that requires printing and calibrating a physical target is architecturally wrong for
that audience, however well it would work for one person's one setup. This redirected
the work toward a checkerboard-free metric anchor.

### The iris as a built-in calibration target

Every user's iris has a horizontal visible diameter of about 11.7mm with a population
SD near 0.4mm (~3.5%), far tighter than interpupillary distance or overall face size
(~10%+), and largely invariant to age/sex/ethnicity in adults -- a physical reference
of known size every user already has, playing the same role a checkerboard square
does. The identifiability trick: any two image points separate by
`p_px = f * size_mm / Z`; dividing an eye-corner separation by the iris diameter
cancels both `f` and `Z`, recovering this user's true facial dimensions in
millimetres from one frame, with neither focal length nor distance assumed.

MediaPipe already returns iris landmarks (indices 468-477) whenever the refined face
mesh is requested (already the case here -- `calibration/features.py` already indexes
them for the gaze-mapper's eye-openness cues), but the pipeline previously used only
their centre, never their diameter.

### Validated live, then a real measurement artifact caught and fixed

Built `scripts/measure_iris_scale.py` (read-only diagnostic, no images saved/sent) and
had the user run it. First result: **outer eye corners measured 0.927x the canonical
model, inner eye corners 0.840x** -- these should agree if it were a pure uniform
scale error, and they don't, which is itself informative (some combination of real
shape/proportion difference and per-landmark MediaPipe placement bias, not resolved
further here). Combined (median of the two): **0.884x** face-model scale error.

More importantly, comparing the iris-anchored focal length (using a tape-measured
680mm true distance: **1605px implied**) against the automatic multi-view estimate
(**~1069-1108px**, depending on principal-point handling) showed a **~47% gap**,
far larger than the ~12% face-scale error could explain on its own. This was
initially (wrongly) attributed to a textbook focal-length/object-scale ambiguity in
`automatic_intrinsics.py`'s rotation-only "trace a small circle" capture protocol --
see the correction below.

### Implemented: `personal_face_scale()` and its integration

Added `vision/face_model.py:iris_diameter_px()` (shared, tested utility: mean of both
eyes' major-axis iris diameter in pixels; the iris projects to an ellipse under gaze
rotation but its major axis stays true regardless of gaze direction) and
`IRIS_DIAMETER_MM = 11.7`. Extended `IntrinsicsObservation` with an `iris_diameter_px`
field (NaN-defaulted, so every existing caller/serialized bundle stays valid without
change) and `AutomaticIntrinsicsSession.update()` to measure it live alongside the
already-captured rigid landmarks. Added `automatic_intrinsics.py:personal_face_scale()`:
robustly (median over >=24 ratios, i.e. >=12 observations) estimates this user's face
scale from the same eye-corner/iris ratio, rejecting (returning `None`, meaning "use
the unscaled canonical model" -- today's behaviour) if there is too little evidence or
the result falls outside a physiologically plausible 0.75-1.35x range. `_fit_pinhole`
now accepts an `object_scale` parameter and `estimate_automatic_intrinsics` supplies
`personal_face_scale(observations)` to it. Schema bumped to `CALIBRATION_RUN_VERSION
= 16` (adds `intrinsics_iris_diameter_px`); the regression-replay path
(`evaluation/regression.py`) reads it with a NaN-array fallback for pre-v16 bundles, so
old recordings replay unchanged (verified against the user's real pre-v16 session).

### Test-driven correction: the focal-length-ambiguity hypothesis was wrong

Writing a test to *prove* personal_face_scale fixes the automatic intrinsics' focal
length (using a synthetic "weak depth variation" scene modelled on the real "trace a
small circle" protocol: rotation diversity, near-constant distance) instead
**disproved the hypothesis**: `cv2.calibrateCameraExtended`, given a *wrong* object
scale (assumed 1.0x when the true generating scale was 1.15x), still recovered the
correct shared focal length to within ~1px of ground truth -- not the ~1610px a pure
scale/depth ambiguity would predict. Tested down to literally zero lateral-translation
and zero depth variation (pure rotation about a fixed point): same result.

The reason, worked through by hand and confirmed empirically: `calibrateCamera` fits
one *shared* focal length across views but *free* rotation and translation *per
view*. A uniform object-scale error is fully absorbable into each view's fitted
`translation.z` alone, with rotation unaffected (rotation is scale-invariant) --
focal length itself is identified from the object's internal *shape* (relative
proportions across differently-rotated views), which personal_face_scale leaves
correct even when it doesn't know the *absolute* scale. The classic monocular
scale/distance ambiguity is real for a *single* view (or for solvePnP against an
already-fixed, externally-supplied focal length, which is exactly how the *live*
`head_pose.py` distance readout works) -- but not for this specific multi-view
bundle-adjustment formulation with free per-view pose.

Corrected the code comments, docstrings, and the test itself (renamed and
rewritten to assert the *actual*, narrower, still-valuable claim: personal_face_scale
does not regress the focal-length fit, and is retained because it fixes something
else) rather than leave a disproven claim standing in committed code -- catching and
reversing your own hypothesis when the evidence disagrees is exactly the discipline
this whole log is supposed to enforce, including on entries written earlier in the
same session.

### What is and isn't fixed, honestly

**Fixed and validated**: `personal_face_scale()` correctly recovers a known synthetic
scale (1.15x recovered as 1.15 +/- 0.03, once the test's own synthetic iris projection
bug -- computing iris size from the model origin's depth instead of the eye region's
own ~40mm-closer depth -- was found and corrected; a good example of why a supporting
calculation needs the same skepticism as the thing it's testing). This is a real,
useful correction to the *object model itself*, which feeds `_fit_pinhole`'s reported
per-view distances and, if applied there too (not yet done), the always-running live
`head_pose.py` solvePnP distance/XYZ that Findings from continued-6 confirmed is
wrong on this user's session (444mm vs ~600-680mm true).

**Not fixed, and no longer attributed to the mechanism first suspected**: the ~47%
automatic-focal-length gap against the iris-anchored value. Given the corrected
understanding above, this is not a rotation-only identifiability problem. Remaining
candidates, none yet investigated: genuine MediaPipe landmark placement noise/bias
(non-Gaussian, per-point systematic, not simply averaged out by more views -- some
support for this from the outer- vs inner-eye-corner disagreement, 0.927x vs 0.840x,
noted above), insufficient real angular/shape diversity actually achieved in that
specific capture despite passing its own coverage gates, or an error in the
tape-measured 680mm / iris-implied-1605px side of the comparison itself (it depends on
only one manual measurement). This needs its own dedicated investigation before acting
on it further.

### Next steps flagged, not yet done

- Apply `personal_face_scale` (or a version of it) to the **live** `head_pose.py`
  `MODEL_POINTS`, not just the one-time `automatic_intrinsics.py` fit -- this is where
  the confirmed real distance/XYZ error actually lives during tracking. Larger blast
  radius (every frame, real-time), deserves separate, careful validation.
- Investigate the outer/inner eye-corner disagreement (0.927x vs 0.840x) directly --
  shape mismatch vs. landmark-placement bias have different implications and different
  fixes.
- Re-run `measure_iris_scale.py` on a fresh capture to see whether the corrected
  automatic intrinsics (principal point fixed, personal_face_scale applied) narrows the
  47% focal gap at all, now that both are actually independent pieces of evidence
  rather than the same suspected mechanism.

## 2026-08-19 (continued 8) — root cause of the 47% focal gap found: wrong point set, not object scale

Followed up on the flagged "not yet investigated" 47% automatic-focal-length gap
directly, on the already-recorded 36 intrinsics observations, no new capture needed.

### The rigid 6-point subset has almost no depth structure to fix focal length

`SolvePnPHeadPoseEstimator.RIGID_POINT_POSITIONS` (used, until now, for *both* live
head-pose tracking and `automatic_intrinsics.py`'s fit) selects landmarks
`[1, 10, 127, 356, 234, 454]` = nose, forehead, L/R temple, L/R cheek. Printing their
3D model coordinates: nose and forehead sit on the X=0 midline (contributing width but
little independent perspective structure of their own), and the other 4 -- all the
lateral/width information -- sit at Z=94.8-99.1mm, a narrow 4.3mm depth band. There is
essentially no genuine 3D depth extent in this subset for perspective effects to
constrain focal length with, and the code's own existing comment already documents why
these are the chosen points for *pose* purposes ("Lips are intentionally excluded
because speaking used to move the solvePnP pose") -- a robustness rationale that says
nothing about whether the subset is *informative* for the different question of fitting
a shared camera matrix.

### Direct test on the recorded observations

Refit `cv2.calibrateCameraExtended` on the same 36 real views with different landmark
subsets (bypassing the full pipeline's gates, just the raw solve):

| subset | fx | fy | RMS | distance_mm |
|---|---|---|---|---|
| current 6 (nose/forehead/temples/cheeks) | 1108.4 | 1051.1 | 0.86 | 456.6 |
| + eye corners, no chin (10pt) | 1430.1 | 1374.8 | 3.54 | 615.7 |
| **all 11 (+ chin)** | **1608.4** | **1540.5** | 3.71 | **704.5** |

All 11 points lands almost exactly on the independent iris-anchored ground truth
(1605px focal, 680mm true distance) from the earlier `measure_iris_scale.py` session.
Interleaved-split repeatability, checked before trusting this: current 6-point subset
disagreed 1.8% (10.4mm) between split halves; all-11 disagreed only 0.3% (2.4mm) --
*more* stable, not less, despite eye corners/chin being individually less perfectly
rigid than temples/cheeks. More independent, better-conditioned observations
outweighed the modest non-rigidity cost.

### Implementation: separate point sets for separate jobs, not a stability regression

Renamed `_rigid_model_points()`/`_rigid_image_points()` (still exist, now used only for
quality gating) and added `_intrinsics_model_points()`/`_intrinsics_image_points()`
(all 11 points, used for the actual fit) -- `automatic_intrinsics.py` and
`head_pose.py`'s live per-frame tracking now deliberately use different point sets for
different jobs (one-time offline-ish geometry fitting vs. every-frame robustness),
rather than sharing one subset tuned for the latter's concerns.

Switching the *fit* to all 11 points naturally raises its own overall reprojection RMS
(the eye-corner/chin points legitimately don't reproject as tightly as the rigid
subset on their own) past the existing 3.0/4.5px acceptance gate, which was calibrated
for the old, artificially-tight 6-point-only fit. Rather than loosen that gate with an
arbitrary new number, decoupled it: `_IntrinsicsFit` now carries a separate
`rigid_subset_per_view_errors` (the fitted pose's residual measured *only* on the
historically rigid 6 points, computed post-hoc via `cv2.projectPoints`), and the
outlier-rejection filter, the RMS/P95 acceptance gate, the cross-holdout generalization
check (`_pose_diagnostics` now takes an `object_scale` parameter and also measures its
held-out reprojection error on the rigid subset only), and the confidence formula all
switched to use this rigid-only residual instead of the mixed one. On the real session:
rigid-subset RMS/P95 under the all-11 fit is 2.57/2.94px -- comfortably under the
existing gate -- while the mixed all-11 RMS is 3.71px, which would have been
(wrongly) rejected had the gate not been decoupled.

One test (`test_intrinsics_ignore_non_rigid_eye_and_jaw_shape_mismatch`) asserted the
old design's actual mechanism (non-rigid points literally excluded from the fit) and
necessarily failed once they were included. Checked what the new code actually does
with that test's deliberately gross shape distortion (7-12px synthetic offset, far
larger than any real anatomical variation) rather than assuming: it is **rejected**
by the decoupled rigid-subset gate, not silently absorbed into a biased focal length.
Renamed and rewrote the test to assert that safe-rejection property instead of the
now-impossible exclude-by-construction one.

Confidence values from this new point set are on a different, lower absolute scale
than before (0.86px RMS -> 2.57px RMS is a real change in what "good" looks like
numerically) and were *not* renormalized/recalibrated to look similar to the old
scale, for the same reason `personal_face_scale`'s plausibility range and every other
threshold in this file was chosen from evidence rather than convenience: recalibrating
the confidence formula's divisor constants for the new regime would need data from
more than one camera/session, which is not available yet. Confidence remains
unconsumed by any gate (see the earlier principal-point-fix entry), so this is a
labelling change, not a behavioural one.

### Cross-session validation (not just the one heavily-analyzed session)

Replayed every recorded calibration bundle with automatic-intrinsics evidence (6 of the
~46 on disk have it; most predate this evidence being recorded at all). Four sessions
from 2026-08-13 (a different day than the main analysis session) and the 2026-08-19
session all land in a **consistent fx~1470-1610px cluster** -- plausibly the same
physical camera/lens across days -- a real cross-session agreement check, not a single
number that could be an artifact of one capture. One 2026-08-14 session is now
rejected (RMS 3.11, marginally over the 3.0 gate) where it was not investigated before;
not pursued further here since the gate is doing its job (declining to certify a
noisier capture) rather than obviously misbehaving.

Also discovered, while replaying every bundle for this cross-check, an unrelated
pre-existing crash (`IndexError` in `evaluation/regression.py:_evaluate_stages`,
`np.percentile` on an empty `rotation_magnitude` array) affecting several 2026-08-14
benchmark-type bundles. Confirmed via `git stash` that this crashes identically on the
pre-this-session baseline -- not introduced today. Flagged, not fixed; out of scope for
the intrinsics work and does not block it.

### Next: apply this to live head-pose tracking

The one-time `automatic_intrinsics.py` fit is now well-corrected. The confirmed live
distance error (444mm vs ~600-680mm true) still lives in `head_pose.py`'s per-frame
solvePnP, which still uses only the original 6-point rigid subset with an unscaled
canonical model -- unchanged by anything in this entry. That is the next, higher-blast-
-radius step flagged in the previous entry, now with a corrected, validated intrinsics
matrix to build on rather than the mis-scaled focal length replaced here.

## 2026-08-19 (continued 9) — face_scale threaded into live tracking; validated on the user's own session

Applied `personal_face_scale` (renamed conceptually to just "face_scale" once it
travels beyond the one-time fit) to the live path: `vision/head_pose.py`'s per-frame
solvePnP and `gaze/ethxgaze.py`'s face-centre/eye-centre computation, the two places
that use the canonical face model every frame during real tracking, per the plan from
the previous two entries.

### Design: carried on `CameraIntrinsics`, not a separate channel

Added `CameraIntrinsics.face_scale: float = 1.0` (structural validity gate 0.5-2.0,
distinct from and looser than `personal_face_scale`'s own 0.75-1.35 plausibility
gate -- the dataclass should only catch corrupted values, not re-implement the
business-logic bound a different function already owns). Chose `CameraIntrinsics`
deliberately over a new, separate persistence channel: it is already the object that
travels from one-time calibration into live tracking, atomically, via the existing
`VisionPipeline.set_camera_intrinsics()` (which the code's own comment already notes
must update both consumers together: "updating only solvePnP would create a
geometrically inconsistent eye origin and gaze vector" -- face_scale is exactly the
same kind of atomicity requirement, just for a different, complementary quantity).
`face_scale` now:
- round-trips through `to_dict`/`from_dict` and the on-disk `CameraCalibrationStore`,
  defaulting to `1.0` for any dict saved before this field existed;
- is included in `.fingerprint` (deliberately invalidates a calibration profile fitted
  against the old, unscaled geometry once a personalized scale is calibrated -- the
  same "don't silently reuse a profile against changed geometry" principle the
  project already applies to the camera matrix itself);
- is preserved unchanged by `.scaled()` (it is not a resolution-dependent pixel
  quantity);
- is supplied by `automatic_intrinsics.py`'s `estimate_automatic_intrinsics` (the
  `object_scale` local variable already computed there was silently *not* being
  threaded into the returned `CameraIntrinsics` until this entry -- an oversight in
  the original implementation, caught while wiring the live path).

`vision/head_pose.py`: `SolvePnPHeadPoseEstimator.estimate()` now scales the rigid
6-point model by `self.intrinsics.face_scale` (1.0 when `intrinsics` is `None`)
before solving -- the resulting `translation` naturally comes out proportionally
larger/smaller, matching the real face. `gaze/ethxgaze.py`: `FACE_CENTER_MODEL_MM`
and `EYE_CENTER_MODEL_MM` are scaled by the same factor before being added to that
(already-scaled) translation -- these are offsets from the same solvePnP origin in
the same canonical model's units, so leaving them unscaled while the translation is
now scaled would reintroduce a residual, inconsistent version of the exact error
being fixed.

`evaluation/regression.py`'s `_head_pose_reprojection_report` (offline replay
diagnostic) was also updated to scale `model_points_mm` by the recorded run's
`context["camera_intrinsics"]["face_scale"]` before reprojecting -- otherwise replay
of a session that used a personalized scale would misreport reprojection error
against the wrong-sized model.

**Known, documented gap, not fixed here**: `gaze/binocular_iris.py`'s
`BinocularIrisRayCorrector` also calls `vision/face_model.py:eye_origins_from_pose()`
with the same canonical, unscaled `LEFT_EYE_CENTER_MODEL_MM`/`RIGHT_EYE_CENTER_MODEL_MM`
constants, and has no access to `CameraIntrinsics`/`face_scale` at all. Not threaded
through: it is a secondary, opt-in candidate that only activates after independently
winning a RAW holdout (per the original audit), and doing this properly would mean
adding intrinsics access to a class that currently doesn't need it, plus updating its
construction sites and serialization. Flagged rather than rushed.

### Validation: counterfactual on the user's own recorded session

The session behind the `continued 6`/`continued 8` entries (2026-08-19 11:34,
`calibration-20260819-113400-612914.npz`) predates every fix in this log -- its
`context["camera_intrinsics"]` reflects what the *old* code actually computed and
used live (`face_scale` absent, implicitly 1.0; the biased 6-point-only fx=1108), so
replaying it faithfully reproduces the old, biased distance_median_mm=444.4 exactly as
recorded. That is correct, honest replay behaviour, not a bug: past evidence must
reflect what actually happened, not be retroactively rewritten by later fixes.

To see what today's fix would have produced *had it been active during that
session*, recomputed it directly: reran `estimate_automatic_intrinsics` on the same
36 raw intrinsics observations (this session predates iris recording, so
`iris_diameter_px` is NaN throughout and `personal_face_scale` correctly returns
`None` -- only the 11-point fix applies here, not the iris personalization), then
re-ran `SolvePnPHeadPoseEstimator` with the resulting intrinsics against the same 123
raw validation-stage landmark observations:

```
recorded live distance that day (old code):        444.4 mm
recomputed with today's 11-point fix (this entry):  715.1 mm
tape-measured true distance:                        ~680 mm
```

444mm was 35% below true; 715mm is 5% above it -- the 11-point intrinsics fix alone
(without any iris-based face-scale correction, which this particular session has no
data for) recovers live distance to within one measurement's worth of tape-measuring
imprecision. A session that also has iris evidence would apply `personal_face_scale`
on top of this and should land closer still; that combined effect has not yet been
observed on a fresh live capture, only on this partial counterfactual.

### Test coverage

`tests/test_head_pose.py`: synthetic face rendered from a deliberately
15%-larger-than-canonical model at a known true distance -- without `face_scale`,
solved distance is biased low (confirms the error mechanism directly, not just by
inference); with the correct `face_scale` supplied via `CameraIntrinsics`, solved
distance recovers to the true value; `CameraIntrinsics` with no `face_scale`
specified reproduces today's plain no-intrinsics behaviour exactly (regression guard).
`tests/test_camera_calibration.py`: `face_scale` round-trips through
to_dict/from_dict/the on-disk store, defaults to 1.0 for a legacy dict missing the
key, survives `.scaled()` unchanged, changes the fingerprint, and rejects
implausible values (0, negative, NaN, inf, and values outside the structural 0.5-2.0
range).

338 tests total (was 327 before this entry's additions) and ruff pass.

### Next

The live-tracking path is now personalizable but has not yet been exercised with a
fresh capture that has *both* the 11-point intrinsics fix *and* real iris evidence
together (this entry's validation used a session that predates iris recording, so
only the first half of the fix could be counterfactually checked). A fresh live
calibration + a tape-measured distance check would close that gap and is the natural
next live-user step, not urgent to request immediately given the strong partial
result above.

## 2026-08-19 (continued 10) — live validation surfaced a second, now-redundant scale-fitting mechanism

User ran a fresh live calibration with the 11-point intrinsics fix active (the
`face_scale`-into-live-tracking fix from the previous entry was not yet active for
this specific session -- see below) and reported: tape-measured true distance
**695mm**; the app's own reported "camera-eye distance RAW/metric" was **698/672mm**.

RAW (698mm) is a 0.4% match to the tape measurement -- an excellent, direct
confirmation of the geometry fixes so far. But **metric** (672mm, what the app
actually uses) is *worse*, not better, than RAW: a separate, later stage degraded an
already-near-perfect measurement.

### Root cause: a second, independent, noisier scale estimator

The "metric" figure comes from `monitor.camera_origin_scale` (visible in the 3D scene
as "personal metric scale 0.963"), computed inside
`calibration/camera_extrinsics.py`'s `_fit_fixed_mount_translation` /
`_fit_metric_translation`. This is architecturally a *second* mechanism computing
conceptually the same quantity `personal_face_scale` computes (this user's face/eye
scale relative to the canonical model) -- but by an entirely different, much noisier
route: instead of a direct geometric ratio (iris diameter vs. eye-corner separation,
no neural network involved), it statistically fits a multiplicative `scale` jointly
with a 3x3 gaze-bias rotation, from where *neural gaze ray directions* intersect five
known physical screen-anchor targets, iterated with IRLS re-weighting
(`camera_extrinsics.py:692-738`). This is exactly the kind of signal characterized as
temporally-correlated and comparable in magnitude to the very error being measured in
Findings 2/8/9 -- a fundamentally less reliable source for a quantity that is now
directly, geometrically measurable.

This was not a bug when it was written: before `personal_face_scale` existed, this
gaze-residual fit (docstring: "with five physical screen targets, metric face scale
is independently observable and is fitted too; without them it remains one rather
than being invented from a single centre direction") was the *only* way to resolve
the scale ambiguity at all. It has become redundant, and on this real measurement,
actively harmful, now that a direct geometric measurement exists and runs first.

### Fix: skip the redundant refit when the scale is already known geometrically

Added `personal_face_scale_known: bool = False` to `estimate_camera_extrinsics`, and
`fit_scale` is now `and not personal_face_scale_known` at both call sites that
previously fit it unconditionally when the five-anchor/guided evidence was present
(`camera_extrinsics.py`, the free-XYZ and measured-mount branches alike). This does
**not** remove the mechanism -- it remains exactly as before for a session where
`personal_face_scale` could not be geometrically determined (too little iris
evidence), which is still the only way to resolve scale in that case.

Wiring: added `VisionPipeline.camera_intrinsics()` (a small read-accessor mirroring
the existing `calibration_model()` pattern, reading `head_pose_estimator.intrinsics`
under the same lock `set_camera_intrinsics` writes through) and
`CalibrationDialog._personal_face_scale_known()` (`intrinsics.face_scale != 1.0`),
threaded into all three live call sites of `estimate_camera_extrinsics` in
`calibration_dialog.py` and the offline replay call site in
`evaluation/regression.py` (reading the recorded session's own
`context["camera_intrinsics"]["face_scale"]`, so replay of a session that had a
personalized scale active correctly suppresses the redundant refit too, while a
pre-this-fix session's replay correctly does not, since it never had one).

### Why this specific session's screenshot still shows the old behaviour

Checked the exact recorded bundle this session produced
(`calibration-20260819-160222-880761.npz`): its `context["camera_intrinsics"]` has
`face_scale: None` (the field did not exist on `CameraIntrinsics` yet when this
particular live session ran, mid-way through today's fixes -- it has the 11-point
intrinsics fix, fx/fy=1680.6/1614.9, but not yet the face_scale-in-live-tracking
commit). So `personal_face_scale_known` correctly evaluates to `False` on replay, and
this session's own numbers do not change -- consistent with the honest,
don't-rewrite-history replay behaviour already established in the previous entry.
This session's own `current_extrinsics_replay` is separately unavailable for an
unrelated reason (insufficient recorded eye-origin parallax coverage for that replay
path specifically -- a data-availability gap in what this replay path requires, not
a symptom of today's fix), so a full end-to-end real-data confirmation of this exact
fix was not obtainable from this bundle either way.

### Validation: synthetic, not this session

Extended the existing `test_guided_translation_axes_decouple_camera_pitch_from_eye_height`
fixture (already exercises a synthetic personal_scale=1.35 mismatch, deliberately
scaling origins) with two new assertions: `estimate_camera_extrinsics(...,
personal_face_scale_known=True)` on the exact same scaled data that the existing
assertions confirm *does* correctly recover scale=1.35 when
`personal_face_scale_known=False` (or omitted) -- with the flag set, both the
free-XYZ and measured-mount branches now leave `camera_origin_scale == 1.0` instead,
confirming the gate suppresses the refit precisely and does not disturb the
already-tested unflagged behaviour. `tests/test_calibration_dialog.py`'s
`_FakePipeline` fixture needed a `camera_intrinsics()` method added (it previously
only had the write side, `set_camera_intrinsics`) to keep 5 dialog tests that
exercise `_finish_automatic_extrinsics` from erroring on the new read call.

338 tests (unchanged count from the previous entry -- these were additions to
existing test functions, not new ones) and ruff pass.

### Next

A session recorded with every fix in this log active simultaneously (11-point
intrinsics, live face_scale in head_pose.py/ethxgaze.py, and this redundant-refit
suppression) has not yet been observed. Given RAW already matched tape-measurement
to 0.4% on real data, and "metric" is now expected to just reproduce RAW rather than
degrade it, the natural prediction is that a fresh calibration's reported distance
should now land very close to RAW's already-excellent number -- worth one more live
check to confirm, not urgent given how directly this follows from evidence already in
hand.

---

## Entry: automatic-intrinsics acceptance gate was still calibrated for the old 6-point fit, spuriously rejecting healthy sessions

### Observation

User attempted live calibration twice after the previous entry's fixes and both
failed at the RAW-confirmation stage: "median 108 > 100 px" and "P95 repeatability
109 > 99 px (selection P95 73 px)", saved to `calibration-20260819-162519-400432.npz`
and `calibration-20260819-162728-446551.npz`.

### Hypothesis and check

Both bundles' `context["camera_intrinsics"]` were `None` and `camera_geometry_source`
carried the `-approximate-optics` suffix -- automatic intrinsics had been rejected
and the session fell back to generic, unpersonalized optics, meaning *none* of this
session's geometric fixes (11-point fit, principal-point pinning, face_scale) were
active during either RAW-confirmation attempt. Re-running
`estimate_automatic_intrinsics` directly on each bundle's 36 raw observations
reproduced the exact rejection: `"reprojection is too large (3.16/3.83 px)"` and
`"(3.15/4.07 px)"` -- both just over the `rigid_rms > 3.0 or p95 > 4.5` gate
(`automatic_intrinsics.py`), which is the **unmodified 6-point-era threshold**: it was
never recalibrated after this session's earlier switch from fitting on the 6-point
rigid subset to fitting on all 11 points (see the 11-point-intrinsics-fix entry
above). Fitting on more, less-uniformly-rigid points trades a higher residual noise
floor for far better depth conditioning -- the old threshold doesn't know that.

### Experiment: gather the real distribution instead of guessing a new number

Wrote `gather_rigid_rms.py` (scratchpad) to compute `rigid_rms`/`rigid_p95` directly
via `_fit_pinhole` + `personal_face_scale` on every real recorded session with
intrinsics observations (13 total, spanning 2026-08-13 through 2026-08-19),
bypassing the accept/reject gate entirely so rejected sessions are visible too:

```
rigid_rms:  min=2.45  median=2.69  max=3.16  p90=3.14
rigid_p95:  min=2.94  median=3.64  max=4.33  p90=4.03
```

The old `rigid_rms > 3.0` cutoff sits almost exactly at this real distribution's p90
-- it was rejecting a healthy fraction of ordinary sessions purely from normal
run-to-run variability, not from any independent evidence of bad data (no
tape-measurement or other ground truth flags these 13 as good/bad; they're simply
what a working system produced across 6 days). The two live failures (3.16, 3.15) are
not distinguishable from several sessions that were previously accepted (e.g. 3.11,
2.97) -- the same noise level was passing or failing depending on which side of an
untested cutoff it happened to land on. Also notable: `personal_face_scale` was tight
and reproducible across the session's three fresh Aug-19 captures (0.8726, 0.8692,
0.8781, all independent captures of the same physical face) -- the scale measurement
itself was fine in both "rejected" sessions; only the unrelated focal-length residual
gate was miscalibrated.

### Fix

`automatic_intrinsics.py`: replaced the inline `3.0`/`4.5` literals with named
`_RIGID_RMS_LIMIT_PX = 4.0` / `_RIGID_P95_LIMIT_PX = 5.5`, chosen to keep roughly
25-30% margin above the observed max (3.16 / 4.33) across the 13-session evidence
above rather than sitting at the observed edge or picking a round number blind. The
`cross_p95` held-out generalization gate's floor (previously the same reused `4.5`
literal) now reads `_RIGID_P95_LIMIT_PX` too, so it moves consistently with the
primary gate instead of drifting out of sync.

This is still evidence from one user's camera(s), not a multi-camera/multi-user
distribution -- same caveat as the confidence-formula decision below. Revisit once
broader hardware/user evidence exists.

### Verification

`tests/test_automatic_intrinsics.py` (9 tests) and the full suite (338 tests) pass
unchanged -- the deliberately gross synthetic shape-mismatch test
(`test_intrinsics_rejects_rather_than_silently_absorbs_a_gross_shape_mismatch`,
7-12 px per-point distortion on 5/11 points) still raises under the new, looser
limits, confirming the gate still catches genuinely bad data and the fix isn't just
disabling the check.

Re-ran both real failed bundles through the *full* `estimate_automatic_intrinsics`
(not just `_fit_pinhole`) with the fix applied: both now **accepted**
(`fx=1506/fy=1438, face_scale=0.8692` and `fx=1570/fy=1497, face_scale=0.8781`).

### Side finding, not fixed here: confidence formula is now systematically low

Both accepted sessions report `confidence=0.036` and `0.027` -- the confidence
formula's `exp(-rigid_rms/2.0) * exp(-p95/3.0)` decay constants are *also* tuned to
the old, much-tighter 6-point-era residual scale, so a structurally healthy 11-point
fit now reports a misleadingly low confidence number. This is the same gap already
flagged and deliberately deferred in the 11-point-intrinsics-fix entry above
("Confidence-formula recalibration for the new 11-point regime... pending more
multi-camera data") -- nothing currently gates on this value (see the comment at
`automatic_intrinsics.py` above the confidence computation), so it is left as-is
rather than opportunistically retuned on the same single-camera evidence used for the
hard gate above. Flagging here so it isn't lost: if confidence is ever surfaced to
the user or made to gate anything, it needs its own recalibration pass first.

### Next

1. Ask the user to attempt calibration again to confirm it now succeeds live, and
   that RAW-confirmation accuracy improves once this session's geometric fixes are
   actually active end-to-end (previously blocked by this exact rejection).
2. A session with every fix active simultaneously (11-point intrinsics, principal
   point pinning, live face_scale, redundant-refit suppression, and this threshold
   fix) still has not been cleanly observed end-to-end -- this was the blocker.
3. Confidence-formula recalibration remains open, now with two independent pieces
   of evidence (this entry and the prior one) pointing at the same root cause: decay
   constants tuned for 6-point-era residual magnitudes.

---

## Entry: personal_face_scale was extrapolated from the eye region onto anatomy it never measured, tripling the live distance error

### Observation

User calibrated again after the threshold fix above -- automatic intrinsics was
now accepted (confidence 0.03, matching the low-confidence side finding already
flagged), and calibration itself completed. But the live HUD then showed
"Дистанция 555 mm" against a 695 mm tape measurement -- a *larger* error than
before face_scale existed (previously ~666 mm vs 695 mm, ~4% off). The
calibration dialog's own diagnostic also printed "camera-eye distance RAW/metric
609/609 mm" -- 609 mm during calibration, 555 mm live afterward: two different
numbers for what the user reasonably assumed was the same "distance to camera."

### Hypothesis

`personal_face_scale` (`automatic_intrinsics.py`) is computed *exclusively* from
`_EYE_CORNER_PAIRS` -- `LANDMARK_INDICES` positions 3-6 (outer/inner eye
corners) against the iris diameter. But `SolvePnPHeadPoseEstimator`'s distance-
determining `RIGID_POINT_POSITIONS` is `[0, 1, 7, 8, 9, 10]` -- nose tip,
forehead, both temples, both cheeks -- *none of which overlap the points
face_scale was measured from* (`head_pose.py:154`, before this fix). Applying a
scalar measured on one facial region to an entirely different, unmeasured
region assumes human faces scale isotropically. This session's own earlier
entry already found evidence against that assumption within the eye region
alone (outer-corner ratio 0.927 vs inner-corner ratio 0.840, an 8.7-point
disagreement) -- extrapolating a single eye-only scalar to nose/forehead/
temple/cheek is a materially larger, unvalidated leap.

### Experiment: measure both variants on the same real frames

Loaded the newest bundle's `raw_confirmation_head_pose_landmark_points_px` (96
real frames) and the accepted camera matrix, and re-solved the RIGID subset
both ways, holding everything else fixed:

```
face_scale=1.0 (unscaled canonical):        median tz=648.0 mm  (true=695, -6.8%)
face_scale=0.869 (eye-derived, on RIGID):   median tz=563.3 mm  (true=695, -19.0%)
```

563.3 mm exactly matches this session's actually-recorded live `tz` -- confirming
the live HUD number, the calibration-time regression, and this replay all trace
to the same cause. Further isolating which piece of the eye_center computation
in `ethxgaze.py` (`translation + rotation @ (EYE_CENTER_MODEL_MM * face_scale)`)
was responsible:

```
pose unscaled + eye-offset unscaled:  eye_center norm median=695.8 mm (+0.1%)
pose unscaled + eye-offset scaled:    eye_center norm median=689.5 mm (-0.8%)
pose scaled   + eye-offset unscaled:  eye_center norm median=611.2 mm (-12.1%)
pose scaled   + eye-offset scaled:    eye_center norm median=604.9 mm (-13.0%)
```

The RIGID pose solve is the entire effect (695.8 vs 611.2 mm, an 84 mm swing);
whether the ~40 mm eye_center offset itself is scaled changes the result by
under 1% either way -- noise-level, and still the same region the scale was
actually measured from, so left as-is rather than touched without its own
evidence.

### Fix

`head_pose.py`: `SolvePnPHeadPoseEstimator.estimate()` no longer multiplies
`RIGID_POINT_POSITIONS` model points by `intrinsics.face_scale`. The field and
its plumbing elsewhere (automatic_intrinsics.py's own internal fit, where it
was separately validated not to disturb the focal-length fit;
`camera_extrinsics.py`'s redundant-refit suppression; `ethxgaze.py`'s eye/face
offset, shown above to be second-order either way) are untouched -- this is a
single-line, single-function reversion, not a rollback of the whole
personalization feature, and is justified only by the specific region-mismatch
this experiment measured, not a general loss of confidence in the mechanism.

Also fixed, independently: `main_window.py:1525` builds `context["camera_
intrinsics"]` by hand (predates today's `face_scale` field) and was missing the
key entirely, so replay code added earlier today that reads
`context["camera_intrinsics"]["face_scale"]` (the `personal_face_scale_known`
gate in `evaluation/regression.py`) was silently always seeing 1.0 for freshly
recorded sessions regardless of what was actually active live. Added the
missing key. This did not cause today's live bug (the live estimator uses the
in-memory `CameraIntrinsics` object directly, not the serialized snapshot) but
would have silently broken offline replay fidelity for every session recorded
since face_scale was introduced.

### Verification

`test_head_pose.py`'s `test_personal_face_scale_recovers_the_true_distance` --
which asserted the now-disproven behaviour on a synthetic face scaled
*isotropically* across all 11 points (the exact assumption this real-data
experiment falsifies for actual anatomy) -- rewritten as
`test_rigid_solve_ignores_intrinsics_face_scale`, asserting the RIGID solve is
now bit-identical whether or not `intrinsics.face_scale` is set, and still
biased the same way `test_unscaled_model_biases_distance_for_a_larger_than_
canonical_face` already covers. Re-ran the real 96-frame session through the
actual `SolvePnPHeadPoseEstimator` class (not the standalone reimplementation
used above): median tz = 648.0 mm, -6.8% vs the 695 mm tape measurement --
back to the same ballpark as the pre-face_scale baseline (~666 mm, -4%, a
different session), not the -19% this bug caused. 338 tests pass.

### Current bottleneck

The remaining -6.8% is not new; it predates face_scale and was already flagged
as an open, smaller-magnitude gap. The `eye_center`-based distance (what
`camera-eye distance` and the gaze-ray origin actually use) already lands at
+0.1% real-data-confirmed once the pose solve is unscaled, which is the
quantity that matters most for gaze accuracy -- the `tz` figure shown in the
live HUD is a secondary diagnostic, not what gaze rays are computed from.

### Next

1. Ask the user to calibrate and check the live distance HUD once more to
   confirm this is resolved on their hardware, not just on replay of one
   already-recorded session.
2. `personal_face_scale` is not proven wrong -- only its application to
   RIGID_POINT_POSITIONS was. It remains available on `CameraIntrinsics` and
   still suppresses the redundant camera_extrinsics.py statistical refit
   (`personal_face_scale_known`); that gate has not been directly tested
   against real data the way this entry tested head_pose.py, and is worth the
   same scrutiny once there is a concrete symptom to chase, rather than
   revisited speculatively now.
3. Confidence-formula recalibration remains open (third piece of evidence now:
   this session's confidence=0.03 for what turned out to be a genuinely good
   intrinsics fit, once distance is measured correctly).

---

## Entry: pose-benchmark collection window was never doubled alongside the main calibration session; up/down sign convention had no cross-check

### Context

User could not run a fresh live session (camera unavailable) and asked to keep working from code + already-recorded data. Two threads from the prior entry's cross-session drift analysis needed following up: (1) the proposed fix -- lengthen the pose-benchmark collection window, matching the reasoning already validated for the main calibration session -- and (2) a live report from the user: during the most recent session's up/down leg, physically raising the head was being counted as lowering it and vice versa.

### Fix 1: pose-benchmark collection window

`PoseRobustnessSession.__init__` (`pose_benchmark.py`) still defaulted to `settle_seconds=0.25, collect_seconds=0.40` -- the *old* main-calibration values from before that session's own 0.45->0.90s doubling (`calibration_dialog.py`, "Doubled from 0.45s", Finding 9: RAW gaze noise is temporally correlated over ~250-300ms). The pose-benchmark protocol is literally named `FAST_POSE_PROTOCOL`, optimized for UX speed at the cost of the same under-averaging the main session already had. Doubled both to `settle_seconds=0.50, collect_seconds=0.80`, same justification, same "needs end-to-end validation once a camera is available" caveat.

`tests/test_pose_benchmark.py::test_pose_session_splits_training_and_held_out_frames` broke on this change -- not a real bug, but its synthetic per-frame clock used exactly 0.1s ticks, and `collect_seconds=0.80` is an exact multiple of 0.1, so eight ticks can land a hair under 0.80 in binary floating point (`0.1*8 != 0.8` exactly), silently needing a ninth tick and desynchronizing the expected sample count. Fixed the test to tick at 0.11s (no longer an exact divisor of the production constant) and to break its inner loop as soon as the step index advances, so it no longer depends on the exact tuning of `collect_seconds` at all.

### Finding 2: the "up"/"down" sign convention has no cross-check, and the user's report reproduces it exactly

`PoseRobustnessSession.accepts()` infers whether positive pitch means "up" or "down" (`_pitch_convention`) from whichever direction the *first* "up" instruction's excursion actually went -- there being no way, from that step alone, to distinguish a correctly-signed backend from a user who moved the wrong physical direction during that specific instruction (same construction for yaw from "left", `_yaw_convention`). The "up" step's own `_motion_extent_fraction` gate is circular by construction: the convention is defined *from* whatever the user did, so "up" always looks self-consistent regardless of which way they actually moved. "down" never independently checks anything -- it just applies whatever convention "up" already locked. If the user's actual motion during "up" didn't match the instruction, every subsequent up/down/shift-up/shift-down frame for that whole session is silently mislabeled, and to satisfy the (now-inverted) "down" step's extent gate the user would have to physically move up again -- which is exactly what the user described: "up counted as down and down counted as up."

This also explains an inconsistency already flagged in the prior entry's cross-session analysis: the most recent session's raw drift showed *both* "up" and "down" biased the same (negative) direction relative to center, instead of the expected antisymmetric pattern -- plausibly this exact mislabeling, not a real nonlinear pitch response. That comparison should not be trusted without checking this flag first.

### Fix 2: cross-check "down" against "up" (and "right" against "left")

Added `pitch_convention_conflict` / `yaw_convention_conflict` flags to `PoseRobustnessSession`. "down" (respectively "right") now accumulates its own raw excursion-sign evidence the same way "up"/"left" do, and once it has 3 consistent signs, compares against the sign that locked the opposing leg's convention: the correctly-instructed case must be the *opposite* sign (moving down is the opposite physical direction from up); if it instead matches, both legs measured the same physical direction and the convention cannot be trusted for the whole session.

Deliberately did **not** raise from inside `PoseRobustnessSession.update()`: `calibration_dialog.py` calls it directly from the live per-frame handler (`elif self._mode == "pose": ... self.pose_benchmark.update(result)`) with no surrounding try/except, so an exception there would crash live calibration rather than fail gracefully. Instead wired the flag into `_decide_pose_refinement()`, which already has an established, tested guard clause immediately above it for a different disqualifying condition ("too few reliable frames") -- a conflict now takes the same early-return path, falling back to no head-pose compensation for that session (the same safe fallback the bidirectional pass-disagreement gate already uses), rather than attempting to fit a correction on data known to be unreliable.

### Verification

Added `test_pose_tilt_flags_conflict_when_down_moves_the_same_way_as_up` and `test_pose_turn_flags_conflict_when_right_moves_the_same_way_as_left`, directly reproducing the user's reported scenario on synthetic `accepts()` calls (no camera needed): locks a convention from consistent "up"/"left" evidence, then feeds "down"/"right" evidence of the *same* sign and asserts the conflict flag fires; the existing `test_pose_tilt_learns_mirrored_pitch_convention_from_instructed_up` / `test_pose_turn_learns_mirrored_yaw_convention_from_instructed_left` (legitimate opposite-sign case) continue to pass unmodified, confirming the healthy path is undisturbed. 340 tests pass (2 new).

### Next

1. Both fixes in this entry are still unvalidated end-to-end on a live session -- next camera-available session should confirm the pose-benchmark block completes with fewer bidirectional-gate rejections, and that a deliberately-repeated up/down confusion (if reproducible) now shows as "skipped: direction could not be confirmed" instead of a silently wrong session.
2. The prior entry's up/down raw-drift asymmetry finding should be re-examined once a session is available with the conflict flag confirmed False, rather than trusted as-is.

---

## Entry: prerequisite for bundle adjustment -- capture protocol never collected real near/far depth

### Context

User reported two new live findings on a fresh session: the "3D scene" and the calibration-quality dialog's distance numbers matched expectations (the ~38mm gap between the live HUD's nose-tip depth and the calibration dialog's eye-center distance matches the known ~40mm anatomical offset between those two reference points -- not a bug), but both were still off from a tape measurement (~690mm true vs 636mm eye-center / 598mm nose-tip), and RAW gaze showed a large, systematic undershoot on X and ~100mm offset on Y (expected, uncorrected appearance-model bias -- the same thing personal calibration exists to fix, already partially working: RAW 55px -> calibrated 27px median in that session).

The session's automatically-fit focal length was 1412.7px, a third independent data point (after 1618 two days prior and an iris+tape-anchored ~1605 estimate from earlier in the week) confirming the multi-view intrinsics fit swings by double-digit percentages session to session on the same camera. User approved starting a bundle-adjustment rework of `automatic_intrinsics.py`'s core fit -- joint least-squares over focal length, per-frame pose, and face_scale, with iris diameter as a soft physical prior -- as an experimental path alongside the existing solver, evaluated on physical consistency (tape distance, cross-session face_scale stability, gaze accuracy/pose drift) rather than raw RMS, with an explicit requirement to use genuine near/far depth variation, not rotation alone.

### Finding: no recorded session has that depth variation to evaluate against

Checked implied per-frame depth (via a quick solvePnP re-solve) across all 16 recorded sessions with intrinsics observations: Z range is 2.6-6.9% of median distance (16-42mm on a 550-700mm baseline). This is a textbook "thin volume" configuration -- a known degenerate case for jointly separating focal length, distance and object scale in camera calibration, independent of which solver is used. `AutomaticIntrinsicsSession` (the live capture class) only ever tracked and gated on yaw/pitch rotation and image-space (X/Y) face-center coverage; depth was never requested, measured, or required. Implementing bundle adjustment against this data could not have demonstrated anything -- both solvers would be working from an equally weak baseline.

User chose to fix the capture protocol first, record fresh sessions with real depth coverage, and only then implement and validate bundle adjustment.

### Fix: require genuine near/far coverage before automatic intrinsics can complete

Added `depth_mm` to `IntrinsicsObservation` (schema v17, NaN-filled fallback for older bundles, same pattern as `iris_diameter_px` in v16) -- the live head-pose estimator's rough, uncalibrated Z at capture time (intrinsics aren't known yet at this stage, so this is relative-only, not metrically trustworthy on its own). Added `AutomaticIntrinsicsSession.depth_coverage_mm` (spread of that value across the session, mirroring the existing `coverage_deg`/`image_coverage` properties) and folded a 60mm requirement into both `progress` and the `complete` gate, alongside the existing yaw/pitch/image-coverage requirements. `calibration_dialog.py`'s on-screen instruction now asks the user to "trace one small circle... and lean a little closer then farther from the screen" instead of rotation alone, and the capture timeout was raised 28s -> 35s to give that extra motion room. Removed `AutomaticIntrinsicsSession.feedback()`, a duplicate of `calibration_dialog.py`'s own `_intrinsics_message()` that had silently drifted out of sync and was called from nowhere in the codebase.

### Verification

`AutomaticIntrinsicsSession` had no test coverage at all before this (`estimate_automatic_intrinsics` itself is well-tested, but the live capture/gating class that feeds it was not). Added `test_automatic_intrinsics_session_does_not_complete_on_rotation_only_capture` (the exact "trace a circle" regime every real session has used so far -- asserts full yaw/pitch/image coverage but `depth_coverage_mm < 60` and `not complete`) and `test_automatic_intrinsics_session_completes_with_near_far_coverage` (same rotation grid, genuine +/-35mm depth added -- asserts `complete`). 342 tests pass (2 new).

### Next

1. Record 1-2 fresh calibrations with the updated instruction so real near/far-covered intrinsics observations exist.
2. Only then implement the bundle-adjustment solver itself (joint fx/fy + per-frame pose + face_scale, iris diameter as an uncertainty-weighted prior, existing solver kept intact as a fallback/comparison baseline) and compare against the existing solver on physical consistency, per the user's evaluation criteria -- not yet done.

---

## Entry: near/far protocol delivered the distance fix; residual drift is now yaw-dominated, and screen-space head correction was being skipped by construction

### Result of the near/far capture change

First session recorded with the new "lean closer then farther" instruction
(`calibration-20260820-071819-274345.npz`):

* Recorded depth spread **68mm**, vs 16-42mm across all 16 prior sessions --
  the protocol change worked, and the recorded `depth_mm` (v17) agrees with an
  independent solvePnP re-derivation (67mm), so the new field is trustworthy.
* Eye-center distance **702mm vs ~690mm tape = +1.7%**, the best full-session
  absolute distance yet (prior sessions: -7.8%, -13%). fx/fy 1532.9/1459.8,
  face_scale 0.890.

This substantially delivers what bundle adjustment was proposed to fix. BA's
remaining justification is fx *stability* (historical range 1286-1681 on one
camera), which needs 1-2 more depth-covered sessions to assess -- if fx is now
stable session-to-session, BA is not worth its complexity; if it still swings,
it is. Deliberately not implementing it before that evidence exists.

### Where the error actually lives now

Pose-step errors, centre-relative (centre itself 24.6 px):

```
yaw     left  +49.6   right +32.9     <- dominant
pitch   up    +37.2   down   +8.6
transl  left  +18.8   right +17.9   up +19.8   down  +9.8
depth   near  +29.1   far   +36.0     <- second worst, and unreported by the user
```

This matches the user's own unprompted description ("X/Y motion and up/down
barely move the point now; left/right still deviates a little") -- with one
addition they did not notice: near/far translation is the second-largest
residual, plausibly just because leaning in and out is a less natural motion
to self-observe than turning.

Note the interaction: this session's motion was much wider than the previous
one (yaw 56.7 vs 41.1 deg, translation X 252 vs 193 mm), because the new
depth instruction induces more movement. Geometry improved, but final median
error rose (45 px vs 27 px) even though RAW was slightly *better* (49 vs 55
px) -- i.e. the screen model had to fit a wider pose range while yaw leakage
is still uncorrected, so the wider capture hurts the mapping fit more than it
helps. The two effects are coupled; this is a hypothesis, not yet a
measurement.

### Found: the two pose corrections were mutually exclusive by construction

`_finish_pose_benchmark` (`calibration_dialog.py`) ran
`_decide_pose_refinement()` only in an `else` branch: accepting the physical
ray stabilization skipped screen-space head correction entirely, reporting
"skipped because the physical ray was stabilized first". The intent was sound
-- avoid stacking two corrections for one physical cause, the same
redundant-correction anti-pattern documented earlier in this log for
`camera_extrinsics.py`. But this session shows the ray fix does *not* fully
remove pose dependence: it improved its own centre metric 459 -> 59 px and was
accepted, yet left the +49.6/+32.9 px yaw drift above completely unaddressed,
because the only mechanism that could have targeted it was skipped by
construction rather than by measurement.

Checked the obvious reason such a skip might be load-bearing -- stale features
-- and it is not: `_apply_ray_corrector_to_captured_data` re-projects
`pose_benchmark.training_frames`, `held_out_frames` and `training_samples`
through the accepted corrector, so a refinement fitted afterwards sees the
post-stabilization residual, not pre-correction features.

### Fix

Removed the either/or. `_decide_pose_refinement()` now always runs; its
existing bidirectional gate (`should_accept_pose_refinement`: improvement
required on both passes, no spatial regression beyond tolerance, candidate max
error and drift within 1.05x of baseline) decides whether the second
correction is redundant, instead of the question being settled by control
flow. A genuinely redundant correction still cannot reach the model. Removed
the now-orphaned translation string.

### Verification

Neither `ray_stabilization_accepted` nor `pose_refinement_accepted` had any
test coverage in the dialog -- this behaviour change passed the whole suite
untouched, which is itself the gap. Added
`test_head_correction_still_runs_after_the_physical_ray_was_stabilized`,
which sets the stabilization flag and asserts the refinement is attempted
(under the previous control flow the call site was in the skipped `else`
branch, so the recorded call list would be empty). 343 tests pass (1 new).

### Next

1. Live: confirm the head correction is now attempted after ray stabilization,
   and whether its bidirectional gate accepts or rejects it on real data. Both
   outcomes are informative -- acceptance should cut the yaw residual;
   rejection means the residual is not learnable in screen space and the fix
   belongs in the ray corrector's own yaw model.
2. Unaddressed: near/far drift (+29/+36 px), newly identified here.
3. BA remains deferred pending 1-2 more depth-covered sessions to judge fx
   stability, per the reasoning above.

---

## Entry: three live runs -- app was running stale code, same-sitting fx instability now proven, two UX fixes

### The pose-refinement fix from the previous entry was not actually tested

Run 3 (`calibration-20260820-075213-821085.npz`) displayed "Screen-space head
correction was skipped because the physical ray was stabilized first" --
this exact string no longer exists anywhere in the source tree (confirmed by
grep across `eyetracker/`), so the running process was loaded before that
commit landed. Desktop Python processes do not hot-reload; the editable
install correctly points at this checkout, so the fix itself was not wrong,
it just was not running yet. Flagged to the user: needs a full app restart,
not just another calibration attempt, for any of today's commits to take
effect.

### Two of the safety mechanisms built this session worked as intended

Run 1 showed "не удалось подтвердить направление движения" -- the
up/down|left/right convention cross-check (two entries back in this log)
correctly detected the ambiguity and declined a compensation it could not
trust, rather than silently mislabeling the rest of the session. Run 2 failed
outright at RAW confirmation (P95 repeatability 129 > 122 px) -- the existing
gate correctly rejected a session whose own repeated measurements did not
agree with each other, plausibly because the now-wider capture motion (yaw up
to ~57 deg observed today, vs ~25-41 deg in earlier sessions) adds more
opportunity for within-session inconsistency. Neither needed a code change;
both are the "reject rather than silently absorb" pattern already established
this session doing its job.

### fx instability is now proven within a single sitting, not just across days

Runs 1 and 3 (9 minutes apart, same camera, same user, both with adequate
recorded depth spread -- 63mm and 70mm, both comfortably over the 60mm gate --
and comparable fit quality, rms 4.4 vs 4.2 px):

```
run 1: fx/fy 1475.5/1405.9  face_scale 0.856  eye-distance 681.7mm vs 680mm tape (+0.3%)
run 3: fx/fy 1640.3/1575.9  face_scale 0.859  eye-distance 777.7mm vs 710mm tape (+9.5%)
```

face_scale is tight (0.3% apart) -- consistent with earlier findings that the
iris-anchored measurement itself is reliable. fx swung 11.2% between two
back-to-back sessions with equally good depth coverage and equally passing
fit-quality gates, and that swing propagated directly into distance error:
run 1 essentially perfect, run 3 off by nearly 10%. This is the exact
condition set out two entries back as the trigger for actually building
bundle adjustment ("if fx still swings [with adequate depth data], it is
worth it") -- near/far coverage fixed the *achievable* accuracy but not
run-to-run *stability*. Reported to the user as the strongest evidence yet
for proceeding with BA; not yet implemented.

### Fix: split the combined rotate+lean instruction into two sequential ones

User noticed that simply rotating the head (no deliberate leaning) still
completed the intrinsics capture -- rotation alone was producing enough
incidental depth change (both runs' recorded 63-70mm exceed the 60mm gate)
to satisfy the requirement without the user consciously performing it,
undermining the point of asking for genuine near/far motion explicitly.
Added `AutomaticIntrinsicsSession.phase` ("rotate" -> "depth", transitioning
once yaw/pitch/image coverage are satisfied); `calibration_dialog.py` now
shows a single-purpose instruction per phase instead of one combined
sentence, and the intro card describes the two steps in sequence rather than
simultaneously. The completion requirement itself is unchanged -- this only
changes which instruction is displayed when.

### Fix: dense-grid edge margin was not physically equal on both axes

Second live observation: "боковые точки дальше от краёв экрана чем верхние и
нижние" (side points sit further from the screen edge than top/bottom ones).
`dense_calibration_targets` (`points.py`) applied the same 4% margin ratio to
width and height identically -- on the ~598x336mm monitor in these sessions
that is ~24mm from the left/right edge but only ~13mm from top/bottom, so
the trained grid anchored the vertical edges far more tightly than the
horizontal ones. The same shared-ratio pattern exists in every other target
function in that file (`geometry_foundation_targets`,
`calibration_targets`, `validation_targets`, etc.) -- deliberately left
those untouched and fixed only `dense_calibration_targets`, the grid that
actually trains the model and the one flagged live; touching every target
set at once would be a much larger, less-tested change for a benefit not yet
established elsewhere.

Derived both axes' ratios from one common absolute margin (the tighter,
height-based value, so the fix can only pull points closer to the true edge,
never push them further away) instead of one shared ratio. Verified
numerically: left/right/top/bottom margins now agree to within 0.01mm on a
1920x1080/531x299mm monitor (previously ~24mm horizontal vs ~13mm vertical).

### Verification

Neither `AutomaticIntrinsicsSession.phase` nor the dense-grid margin
symmetry had a natural existing test. Added
`test_automatic_intrinsics_session_starts_in_the_rotate_phase` and extended
the existing rotation-only/near-far-coverage tests to assert the phase
transitions correctly; added
`test_dense_grid_edge_margin_is_physically_equal_on_both_axes`, asserting
left/right/top/bottom margins agree to within 0.1mm on the standard
non-square test monitor. 345 tests pass (4 new).

### Next

1. User needs to fully restart the app before the previous entry's
   pose-refinement fix (or anything else from today) can be observed live.
2. fx instability now has same-sitting evidence with adequate depth coverage
   on both runs -- proceed to implement the bundle-adjustment solver as an
   experimental path, per the user's original conditional approval, rather
   than waiting for further sessions.
3. Unaddressed from two entries back: near/far translation drift (+29/+36 px
   in that session), still open.


---

## Entry: bundle adjustment implemented, tested, and rejected -- does not beat the existing solver

### Correction: a bug in my own analysis scripts, not production code

Before reporting BA results, re-checked the distance figures reported in the
previous two entries. All three ad hoc distance-verification scripts written
in this session (the ones behind "eye-distance +0.3%/+1.7%/+9.5%/+6.2%")
built `model_points = MODEL[RIGID]` and used `EYE_CENTER_MODEL_MM` directly,
both **unscaled** -- forgetting to multiply by `face_scale`, despite printing
it right above. This is a bug in throwaway diagnostic scripts, not in
`head_pose.py`/`ethxgaze.py` (both scale correctly, verified by dedicated
unit tests earlier this session) or in the live app the user has been
testing. But it means several of the "single-session distance accuracy"
numbers quoted to the user in the last two entries were wrong. Recomputed
correctly (model_points and eye offset both scaled by face_scale) for all
four sessions with a known tape measurement:

```
                         old solver (estimate_automatic_intrinsics, correct)
071819 (true 690mm):     625mm  (-9.5%)
074351 (true 680mm):     584mm  (-14.2%)
075213 (true 710mm):     668mm  (-5.9%)
081534 (true 700mm):     646mm  (-7.8%)
```

The corrected picture is different from what was reported: not a wild swing
from near-perfect to 9.5% off, but a **consistent undershoot** of 6-14% across
every session. fx instability is still real and independently confirmed (fx
1476-1790 across these five sessions via the *real* `estimate_automatic_
intrinsics()`, 21.3% spread), just not the specific "one session near-zero
error, the next nearly 10% off" story told before. Correcting the record
here rather than leaving the earlier, wrong numbers standing.

### Implementation

Added `eyetracker/calibration/intrinsics_bundle_adjustment.py`: joint
`scipy.optimize.least_squares` fit of fx, fy, face_scale, and every frame's
own 6-DOF pose, with iris diameter entering as a soft prior (residual
weighted by its ~3.5% population uncertainty, not a hard constraint) instead
of `automatic_intrinsics.py`'s current pre-processing step (measure
face_scale once from an eye-corner/iris ratio, apply it as a fixed object-
point scale, then fit fx/fy separately). Warm-started from the existing
solver's own `cv2.calibrateCameraExtended` output. Fully separate module,
not wired into `automatic_intrinsics.py` or the live pipeline -- per the
user's explicit requirement, an experimental path only, comparable via a new
`scripts/compare_intrinsics_ba.py`.

Two real bugs found and fixed before trusting any real-data output, both
caught by requiring synthetic ground-truth recovery before real-data use
(the project's standing discipline):

1. **Iris diameter must not scale with face_scale.** First draft scaled the
   predicted iris endpoints' position *and* diameter by face_scale. The
   diameter is the fixed anatomical yardstick face_scale is measured
   *against* -- scaling it too makes the ruler grow with the thing being
   measured, cancels out of the residual, and silently defeats the entire
   constraint. Caught immediately: the recovery test failed loudly (1.26
   instead of the true 1.10). Fixed to scale only the eye-corner-pair
   *position*, never the diameter -- matching the already-validated pattern
   in `tests/test_automatic_intrinsics.py::_weak_depth_observations`.

2. **Unconstrained optimizer found a real runaway solution.** A second
   synthetic recovery test (different true fx/fy/face_scale, different
   random seed) diverged to fx=3.4e10 from a good warm start. Added
   physical bounds (fx/fy within automatic_intrinsics.py's own existing
   "implausible focal length" range, face_scale within its existing
   `_PLAUSIBLE_SCALE_RANGE`-equivalent, per-frame depth within a sane
   metres-scale range) matching checks the old solver already applies
   post-hoc -- this solver applies them throughout the search instead.

### Tried and reverted: applying head_pose.py's non-uniform-scale fix here too

Two entries back, `head_pose.py` was fixed to stop applying the eye-corner-
measured face_scale to the rigid nose/forehead/temple/cheek subset, because
a real session showed that extrapolation take live-tracking distance from
+0.1% to -12/-19% off. On the theory that the joint intrinsics fit would have
the same problem, tried the equivalent fix here: scale only the eye-corner
rows, leave `RIGID_POINT_POSITIONS` canonical in the reprojection term.

This made real-session results measurably **worse**, not better: distance
error widened from -5.9/-14.2% (uniform scaling) to -33/-39% across the same
five sessions -- while the rigid-subset reprojection RMS simultaneously
*improved* (2.1-3.1px vs 2.6-3.3px). Better fit to the pixels, worse physical
answer, on the same real data -- exactly the failure mode the user's own
evaluation criteria (judge by physical consistency, not reprojection RMS,
because a joint fit with more free parameters can shrink RMS without being
more correct) exists to catch, and exactly why "reprojection RMS improved"
was rejected as a success criterion at the start of this whole thread.

The two contexts are not equivalent on reflection: in `head_pose.py`, fx/fy
are already fixed by a separate, prior fit, so a wrong non-uniform-scale
assumption can only bias the pose being solved for. Here, fx/fy/face_scale/
every frame's pose are all free simultaneously, and a wrong assumption about
*where* scale applies gives the optimizer an extra way to trade views
against each other that a uniform scale does not -- a genuinely different
failure mode, not a smaller version of the same one. Reverted to uniform
scaling (matches the already-established "iris scale is reported without
materially moving the multi-view focal fit" finding, which was specifically
about uniform scaling). Both the module's code comment and the synthetic
test's ground-truth generator were reverted together so the test keeps
exercising what the shipped code actually assumes.

### Comparison result: BA does not beat the existing solver

Five sessions with genuine near/far coverage (>=60mm recorded depth spread),
`scripts/compare_intrinsics_ba.py`, both solvers run for real (old =
`estimate_automatic_intrinsics()` itself, not a simplified stand-in):

```
                    old fx/fy         old dist err   BA fx/fy          BA dist err
071819   1532.9/1459.8   -9.5%     1503.5/1428.1    -12.1%
074351   1475.5/1405.9  -14.2%     1420.6/1348.4    -16.3%
074804   1790.2/1708.8      -      1701.0/1616.0        -
075213   1640.3/1575.9   -5.9%     1575.1/1507.9     -8.5%
081534   1562.4/1495.4   -7.8%     1511.1/1440.0    -10.7%

old fx range: 1476-1790 (21.3% spread)   old face_scale: 0.856-0.890
BA  fx range: 1421-1701 (19.7% spread)   BA  face_scale: 0.870-0.883
```

BA's fx spread is marginally tighter (19.7% vs 21.3%) but not meaningfully
so, and it undershoots distance *more* than the old solver on every single
session (by 2-3 percentage points each time) -- consistently worse, not
mixed. The original motivating hypothesis for building this -- that a joint
iris-anchored fit would resolve whatever degeneracy causes fx to swing
21% between same-day sessions with adequate depth coverage -- is not
supported by this evidence. Per the user's explicit instruction ("если BA
ухудшает независимые метрики... не интегрируй"): **not integrating BA**.
`automatic_intrinsics.py`'s existing solver remains the production path,
unchanged.

### What this does and does not mean

fx instability itself is still real and unexplained -- this entry only rules
out one candidate cause (a fixable scale/focal-length degeneracy that a
joint iris-constrained fit would resolve). It does not identify what the
actual cause is. Candidates not yet investigated: real MediaPipe landmark
noise/bias properties differing from the clean Gaussian noise synthetic
tests use; genuine non-isotropic anatomical shape variation beyond what any
single face_scale scalar (uniform or two-region) can capture; per-session
lighting/exposure effects on landmark precision. The systematic 6-14%
distance undershoot across *every* session (not just the noisy ones) is
itself a separate, arguably more actionable finding than the instability --
worth its own investigation before spending more effort on the swing itself.

### Verification

349 tests pass (5 new): four synthetic ground-truth-recovery tests for the
bundle-adjustment solver (including the two that caught the iris-scaling and
runaway-optimizer bugs above), covering iris-evidence and minimum-sample-
count rejection paths too.

### Next

1. The consistent 6-14% distance undershoot (present in both solvers,
   independent of the fx-instability question) deserves its own
   investigation -- it is a bigger, more consistent effect than the
   instability itself and has not been root-caused.
2. fx instability's actual cause remains open; the joint-fit hypothesis is
   now ruled out, not confirmed.
3. `scripts/compare_intrinsics_ba.py` and `intrinsics_bundle_adjustment.py`
   are kept as a validated, reusable comparison tool -- not because BA is
   being adopted, but so a future hypothesis about the real cause can be
   tested the same rigorous way (synthetic recovery first, then physical-
   consistency comparison on real sessions) without rebuilding this harness.

---

## Entry: correction to the previous entry -- the "consistent 6-14% undershoot" was my own script's bug, not a real finding

`scripts/compare_intrinsics_ba.py`'s `_eye_distance_mm` scaled
`MODEL_POINTS[RIGID_POINT_POSITIONS]` by `face_scale` -- reproducing, in a
brand-new script, the exact mistake found and reverted in `head_pose.py`
two entries back ("Stop extrapolating eye-corner face_scale onto the
nose/forehead/temple/cheek pose solve"). This is the fourth time this
session a hand-written diagnostic script has mishandled face_scale (twice:
forgetting to apply it at all; twice: applying it somewhere production code
deliberately does not). Fixed by leaving `model_points` unscaled, matching
head_pose.py's actual live behaviour, and re-ran the same five-session
comparison:

```
071819:  +1.0%  (previously reported: -9.5%)
074351:  -0.8%  (previously reported: -14.2%)
075213:  +8.6%  (previously reported: -5.9%)
081534:  +5.3%  (previously reported: -7.8%)
```

There is no consistent one-directional undershoot. The "systematic
6-14% undershoot, more actionable than the fx swing itself" conclusion in
the previous entry is retracted. fx instability (21.3%/19.7% spread, old vs
BA) and the BA rejection decision are unaffected -- both came from
`estimate_automatic_intrinsics()`/`fit_intrinsics_bundle_adjustment()`
directly, not from this distance-verification helper.

Given how many times this exact class of mistake has recurred in one-off
scripts this session, treating it as a standing risk rather than four
independent slips: any future ad hoc distance verification should reuse a
single tested helper instead of re-deriving the solvePnP+scaling logic
inline.


---

## Entry: intrinsics rotate/lean split needed a real second card, not a live text swap; added a running-version indicator

### The previous "split" wasn't the split the user meant

The earlier fix (this session, "Split intrinsics rotate/lean instruction into
two phases") changed the *live per-frame status text* shown under the moving
progress numbers during one continuous capture. The user's actual ask was
two separate instruction cards, each requiring an explicit Space press
before its motion begins -- the same pattern already used for
`geometry-motion`'s per-step cards ("Return your head to a comfortable
neutral position, read the next movement, then press Space") and the
physical-foundation steps ("Step 1 of 2" / "Step 2 of 2"). A text label
changing under continuous, uninterrupted motion is not a strong enough
signal that a *different, deliberate* motion is now required; the user
completed capture by rotating alone and never consciously leaned, exactly
the outcome the phase split was meant to prevent.

### Fix

`calibration_dialog.py`'s intrinsics per-frame handler now detects the
`AutomaticIntrinsicsSession.phase` transition ("rotate" -> "depth") the same
way `geometry-motion` detects `step_key` changing, and calls
`_show_instruction(...)` again -- pausing capture and requiring Space before
the depth-motion phase begins, reusing the existing
`_instruction_waiting_for_space` mechanism (and its `_restart_active_settle`
call on resume, so the depth phase gets its own settle window rather than
inheriting whatever pose the rotate phase ended on). The intro card no
longer describes both motions upfront (which was itself part of why one
continuous motion satisfying both silently felt correct) -- it now announces
only the first motion and that a second card is coming.

### Also added: a running-version indicator

User asked for the currently-running source version to be visible in the
app, directly addressing this session's recurring problem: a long-lived
desktop process does not hot-reload, and three separate live test rounds
were run against a stale build without either of us noticing until a UI
string that no longer existed in source gave it away. Added
`_running_source_version()` (`main_window.py`): short git commit hash of the
running source tree via `git rev-parse --short HEAD`, with a `+` suffix if
`git status --porcelain` shows uncommitted changes, displayed top-right of
the main window next to the status indicator. Falls back to "dev (version
unknown)" if git is unavailable rather than failing to start.

### Verification

349 tests pass, including the existing `test_main_window.py` suite
(unaffected by the new label) and `test_calibration_dialog.py` (unaffected
by the card-vs-text-swap change, since no test covered the intrinsics
instruction flow specifically).

### Next

User should restart (now visibly confirmable via the corner version label)
and calibrate again: check that a genuine second card appears mid-capture,
and revisit the still-unconfirmed items from the previous two entries
(screen-space head correction after ray stabilization, yaw-dominated pose
drift, near/far translation drift).


---

## Entry: end-to-end 25-point testing confirms pose drift as the dominant remaining error; convention-conflict detector likely too trigger-happy

### 25-point accuracy test: pose drift is now proven at the gaze-prediction level, not just internal diagnostics

User ran two full 25-point accuracy benchmarks back to back: static (no head
movement) and with normal head turns.

```
static:        median 47.8px  P95  70.4px
head movement:  median 64.7px  P95 174.2px
```

P95 nearly triples under ordinary head movement. This is the first
full-pipeline (not internal pose-benchmark diagnostic) confirmation that
pose-dependent drift, not intrinsics/distance, is the dominant remaining
accuracy problem -- consistent with every pose-benchmark measurement this
week, now shown at the level that actually matters to the user.

Distance this session, for reference, landed close to the tape measurement
across every reference point checked (eye-center 770mm / face-center 773mm /
raw translation 735mm / live HUD 733mm vs ~740mm true) -- not the current
bottleneck.

### Investigated: neither pose-compensation mechanism engaged this session

The calibration dialog reported both "Стабилизация физического луча
отклонена" (ray stabilization rejected -- did not reproduce across passes)
and "Уточнение при движении головы пропущено: не удалось подтвердить
направление движения" (the up/down|left/right convention-conflict detector,
two entries back, declined to trust the data). Neither correction reached
the model, so this session's 25-point results reflect fully uncompensated
raw pose drift.

Replayed this session's own recorded pose-benchmark data (`pose_steps`,
`pose_features`) through the real `PoseRobustnessSession.accepts()` logic
directly, frame by frame, in recording order. Every accepted "left"/"right"
(yaw) and "up"/"down" (pitch) frame was completely unambiguous end to end --
no sign flips, no noise -- yet the live session still flagged a conflict.
The only frames `accepts()` processes but this session's data does not show
are ones it *rejected* (never stored, so never appear in the recorded
`pose_features`): `accepts()` computes convention-tracking deltas
unconditionally, before deciding accept/reject, so a still-transitioning
candidate frame right after the settle window ends -- one whose delta has
not yet caught up with the user's actual motion, especially plausible in
this session given unusually wide captured motion (yaw up to 24.8 deg,
pitch swings to -30.68 deg) that takes correspondingly longer to physically
execute than the fixed 0.5s settle window assumes -- can carry a
transiently wrong-signed delta invisible to any inspection of the recorded
data.

### Fix, and a reverted first attempt

First attempt: gate the confirmation-tracking code on `accepts()`'s own
accept/reject decision (only count evidence from frames that will actually
be stored). Reverted after re-deriving the algebra: `canonical_pitch` is
computed *from* the (possibly wrong) locked convention itself, so a
genuine same-direction mistake makes the transformed value fail the
target-amplitude check by construction -- gating on `accepted` would make
the confirmation check *unreachable* for the exact scenario it exists to
catch, trading today's false positive for silently leaving the user stuck
on an unsatisfiable step instead, with no clear signal why. Caught by
recomputing what the two existing conflict tests (`test_pose_tilt_flags_
conflict_when_down_moves_the_same_way_as_up`, `test_pose_turn_flags_
conflict_when_right_moves_the_same_way_as_left`) would do under the
"same-direction confusion" input they were built to test -- both failed
under the gated version, which is what exposed the unreachability before it
shipped.

Instead: raised the number of consecutive matching samples required to
declare a conflict from 3 to 5 (`_CONFIRM_CONSECUTIVE_SAMPLES`), leaving the
underlying "left"/"up" locking blocks and the unconditional (not
accept/reject-gated) evidence collection unchanged. A short run of
transitional frames right after a step change is less likely to sustain 5
consecutive matching wrong-signed readings than 3; genuine, sustained
same-direction confusion (many consecutive frames, not just the first few
after a transition) still will. This could not be directly verified against
the exact rejected frames that caused tonight's false positive (they are
never recorded, by design -- only accepted frames are persisted), so it
remains an evidence-based mitigation, not a confirmed fix, pending the next
live session.

### Verification

Both existing conflict tests updated to feed 5 consecutive same-sign
samples instead of 3, matching the new threshold; re-ran the exact recorded
session that showed the false conflict through the real `accepts()` logic
frame by frame and confirmed no conflict on that data (as before -- the
recorded/accepted frames were never the problem; this only bears on
frames this analysis cannot see). 349 tests pass.

### Next

1. Live re-verification is the only way to confirm this actually fixes the
   false positive, since the causal frames are unrecorded by design.
2. Pose drift is now the clearly dominant, end-to-end-confirmed accuracy
   problem (P95 70 -> 174px under head movement). Once a session records
   with at least one pose-compensation mechanism actually engaging, that
   is the next real test of whether the correction meaningfully narrows
   this gap.


---

## Entry: 25-point benchmark under-settled saccades to large-jump targets, matching a direct user report; fixation CSV gives a live pose-drift baseline

### Fixation CSV: a live, quantitative pose-drift baseline

User recorded a one-point fixation while moving head on every axis except
near/far, and separately reported "визуально разброс уменьшился" (spread
looks smaller). Quantified from the recorded fixations
(duration-weighted centroid as the best estimate of the true target,
distance from it per fixation):

```
all 41 fixations:              median 56px   P95 234px   max 490px
duration >= 0.5s only (n=22):  median 40px   P95 168px   max 242px
```

Median drift (40-56px) is much smaller than the pose-benchmark's own
worst-case directional numbers this week (left/right pose error up to
344px in earlier sessions), but P95/max are still large -- consistent with
the already-established picture of *directional* (yaw-dominant) drift that
spikes at specific head orientations rather than being uniform. No prior
equivalent recording exists to compare against directly, so this is
recorded here as the first live quantitative baseline for this specific
test, not yet a measured before/after.

### 25-point benchmark timing: fixed, but not the cause of the edge pattern

User reported "неудобно проходить проверку на точность так как я тупо не
успеваю довести взгляд" (uncomfortable to take the accuracy test because I
literally do not have time to bring my gaze to the target).
`BenchmarkDialog` (`benchmark_dialog.py`) used `settle_seconds=0.55,
collect_seconds=0.75` with no evidence or reasoning recorded for either
value -- the same *class* of under-sized window already found and fixed
twice this week (main calibration session, pose-benchmark), both times
using RAW gaze noise's ~250-300ms temporal correlation
(docs/RESEARCH_LOG.md, Finding 9) as justification. Doubled to
`settle_seconds=0.90, collect_seconds=0.90`, matching the target already
validated for the main calibration session.

Initially connected this to the user's separate observation that a still-
head 25-point run is accurate near centre but worse at the edges, on the
theory that larger saccades need more settle time. The user corrected this
directly: they had enough time in that specific run; the edge pattern has
a different cause. Retracted that connection -- the timing fix stands on
its own evidence (the "не успеваю" report), the edge finding needed its
own investigation.

### The edge pattern is directional (left vs right), not radial (centre vs edge)

Loaded the real recorded run (`benchmark-20260820-112316-918099.npz`) and
computed the actual per-target-position error directly, rather than
theorizing further:

```
leftmost column  (tx~205):  73-122 px  (consistently worse)
rightmost column (tx~2355): 24-92 px   (consistently better)
correlation(distance-from-centre, error) across the 25 regions: 0.30 (weak)
```

The weak correlation with simple eccentricity, against a clean, consistent
left-worse-than-right split at matched eccentricity (e.g. two regions at
the same distance from centre, one on each side, differ by 60+ px), rules
out "far from centre is harder" as the explanation. This is a directional
bias, not a radial one -- and it appeared in a *static* (still-head) test.

This is the same left/right asymmetry already found repeatedly in dedicated
pose-benchmark data throughout this week (raw drift larger for "left" than
"right" across essentially every session analyzed) -- but this session's
head was reportedly still, meaning the asymmetry is not purely a
deliberate-head-turn artifact. Candidate causes not yet distinguished:
residual micro head/neck orientation even under a "keep still" instruction;
a genuine left/right asymmetry in the appearance-based gaze model's
extreme-eccentricity accuracy; or the recorded camera-to-screen yaw
misalignment (recent sessions have shown non-trivial camera yaw, e.g.
+11.3deg in one geometry readout) making one side of the screen a more
oblique, harder viewing angle for the camera than the other. Not yet
investigated further -- flagged as a concrete, evidenced lead rather than
guessed at.

### Verification

349 tests pass; `test_benchmark_dialog.py` unaffected by the timing change
(no test asserted the specific old values).

### Next

1. Live re-verification of the settle-time fix on its own merits (comfort
   completing the test), independent of the edge question.
2. Investigate the left/right directional asymmetry directly: does it
   persist with camera yaw corrected to near-zero, or with the head
   genuinely locked in place (e.g. chin rest) to rule out residual
   micro-movement? This is now a concrete, data-backed lead connecting the
   pose-benchmark's own left/right asymmetry to a static-test symptom, not
   yet root-caused.
3. Continued from prior entries: yaw-dominant pose drift remains the
   larger, established problem; this may be the same underlying mechanism
   showing up in a different test, not a separate issue.


---

## Entry: Stage 0 (measurement leakage) and Stage 1.1 (exposure/WB lock) of the accuracy plan

User asked for a concrete plan toward 10px (still) / 30px (moving) accuracy
targets. Physical framing: at ~700mm, 10px is ~0.19deg, 30px ~0.57deg --
tighter than Tobii Eye Tracker 5's own ~0.5deg spec, on a webcam. The
already-measured noise floor (Finding 9: 12.7px median even at 3s of
averaging) makes 10px unreachable by algorithm work alone without first
reducing noise at the source. Two concrete, approved first steps:

### Stage 0: two calibration-quality dialog numbers were leaking train/test data

`_apply_global_bias_refinement` and `_apply_late_session_recenter`
(`calibration_dialog.py`) both fit a rigid screen-space offset from
`validation.observations`, then "confirmed" it improved
`validation.geometry_samples` -- the same underlying capture reprojected
through the candidate model, not independent data. This is exactly the
train-on-test leak the project's rules were written to prevent, and is a
real, plausible part of why calibration's own reported accuracy (23px) and
the independent 25-point benchmark's (67px) disagreed this much.

Added `_cross_validated_screen_bias`, shared by both call sites: splits the
capture into two interleaved folds (even/odd sample index), fits an offset
from each fold independently, and only returns a (combined, full-data) offset
if each fold's own offset demonstrably improves the *other* fold's held-out
data -- the same bidirectional fit-on-one-half/confirm-on-the-other pattern
already used for ray stabilization and head-pose refinement in this file.
Acceptance thresholds (0.82 score ratio, p95 non-regression) and each call
site's own offset-size/dispersion bounds are unchanged -- only what data
feeds the check changed, not how strict it is.

Both call sites previously had no or fragile test coverage (the existing
late-recenter test mocked `calculate_validation_metrics` to always return
the same fixed value regardless of input, which happened to still pass
under the old single-fit code but silently broke under real cross-
validation, where the mock could no longer tell two different folds apart).
Rewrote it with real, unmocked `GeometryValidationSample`/`observations_for_
model`/`calculate_validation_metrics`, added a negative case (two folds with
genuinely different, non-generalizing drifts, which must be rejected even
though each looks fine against its own data -- the exact leak this replaces),
and a focused test for the `_apply_global_bias_refinement` call site.

Not yet fully investigated: whether fixing this leak, by itself, closes
most of the 23px-vs-67px gap, or whether other factors (different point
sets, session timing, the left/right asymmetry from the previous entry)
also contribute. Needs a live session to observe post-fix.

### Stage 1.1: camera exposure/gain/white-balance were never locked

No code anywhere in this project set any camera control beyond resolution/
FPS/buffer size -- capture ran in full continuous auto-exposure/AWB the
entire time. RAW gaze noise was already measured (Finding 9) to be
temporally correlated over ~250-300ms, matching typical AGC/AE convergence
timescales -- a live, previously unaddressed noise source.

Added `CameraManager._lock_exposure`: after backend selection confirms a
real signal, reads ~20 more frames (comfortable margin over the measured
correlation window) to let auto-exposure/white-balance converge, then
writes the backend-appropriate manual-mode value (DirectShow's OpenCV
binding uses the fractional 0.25-manual/0.75-auto V4L2-style convention;
Media Foundation uses a plain 0/1 flag -- writing the wrong one to the
right backend has been reported to sometimes toggle the opposite state) and
explicitly holds the just-converged exposure/white-balance-temperature
values, since some drivers reset to a fixed default the instant auto is
disabled rather than freezing at the current reading. New `CameraConfig.
lock_exposure: bool = True` (toggleable, since this changes runtime camera
behavior and a bad interaction with some driver could plausibly make image
quality worse, not better, for a specific setup).

Verification is honestly incomplete by design, not oversight: the property
readback that confirms the lock took effect cannot always distinguish
"genuinely locked" from "the property is unsupported and always reads back
a default" -- concretely, on MSMF (this project's primary Windows backend)
the manual value is 0.0, identical to a fake/missing readback's own
default, so a driver that silently ignores the request there cannot be
told apart from one that honoured it, using this check alone. DSHOW's
manual value (0.25) has no such collision and can be verified cleanly.
Surfaced `CameraDevice.exposure_locked: bool | None` (None = locking not
attempted) in the main window's status line next to the existing camera-
backend readout, so this is at least observable rather than a silent,
unverifiable assumption. The only fully conclusive check is re-measuring
RAW gaze noise's temporal correlation live and seeing whether it shrinks.

### Verification

356 tests pass (5 new for the cross-validated bias helper, 5 new for
exposure locking, including one that specifically reproduces the MSMF
readback ambiguity via a fake driver that reports success while silently
ignoring the request).

### Next

1. Live: does calibration's own reported accuracy now track the
   independent 25-point benchmark's more closely (Stage 0)? Does the model
   status line show "Exposure: locked", and does RAW gaze noise's temporal
   correlation shrink from the ~250-300ms baseline (Stage 1.1)?
2. If exposure locking makes image quality visibly worse for this camera/
   lighting (too dark/bright, since a bad auto-converged starting point
   would now be held for the whole session instead of continuing to adapt),
   `CameraConfig.lock_exposure=False` is the immediate rollback.
3. Continue the agreed plan: sensor resolution/lighting (Stage 1.2-1.3),
   then the pose-leakage work (Stage 2) once noise-floor changes are
   measured, not assumed.


---

## Entry: Stage 2 (personalized rigid-subset face shape) implemented and rejected -- overfits toward near-frontal views, hurts extreme-yaw accuracy

### Approach

Motivation: head_pose.py's live solvePnP assumes canonical proportions for
the rigid nose/forehead/temple/cheek subset. If this user's actual
proportions differ, the mismatch could bias the fitted rotation in a way
that correlates with viewing angle -- a candidate mechanism for the
yaw-dominant pose-leakage already established this week.

Learning from the rejected intrinsics bundle-adjustment experiment (adding
even one extra region parameter there overfit badly on 36 observations):
used a much richer dataset (a whole session's recorded landmarks --
training + pose-benchmark + validation + foundation + raw confirmation,
typically 1600+ frames, not just the ~36-frame intrinsics capture) and kept
only 2 candidate free shape parameters (width_scale, depth_scale for the
rigid subset), with per-frame pose solved directly via cv2.solvePnP for any
candidate scale pair (profile/nested optimization) rather than as explicit
joint optimization variables -- keeping the actual free-parameter count at
2, not 2+6N. Added `eyetracker/calibration/face_shape_refinement.py` and
`scripts/compare_face_shape_refinement.py`, with synthetic ground-truth
recovery tests first (5 tests, all pass cleanly and fast).

### Real-data comparison found two problems, in sequence

**depth_scale is not reliably identifiable from this data.** Across 20 real
sessions: width_scale ranged 0.962-1.017 (~5.5% spread, tight and
plausible); depth_scale ranged 0.804-1.114 (~28% spread) -- the same
scale/distance degeneracy already documented for focal length (a uniform
scale error is absorbed into each view's own fitted translation.z) applies
to a Z-axis-only shape parameter too, without genuine deliberate near/far
diversity in the fitting data, which a session's combined training/pose/
validation frames mostly do not provide (unlike the dedicated intrinsics
capture, which now requires >=60mm of it). Added `fit_depth=False` to hold
depth_scale at 1.0 and fit width alone, which stayed tight (0.968-1.016).

**width_scale alone still fails on absolute error, once measured correctly.**
The first validation metric tried -- correlation between reprojection error
and |yaw| -- worsened (got more positive) after fitting width_scale in
essentially every one of the 20 sessions. Before treating this as
conclusive, re-derived why: correlation is scale-invariant, so if width_scale
removes a large *flat*, pose-independent bias while a smaller, genuinely
pose-dependent residual (plausibly the already-documented temple/cheek
"sliding silhouette point" effect, which no rigid-body scale parameter can
fix since the true physical point being tracked changes with viewing angle)
is left untouched, that residual becomes a larger *fraction* of the shrunk
total error, which can raise the correlation coefficient without the
absolute pose-dependent bias having grown at all -- a real risk of this
particular metric, not just this data.

Checked absolute error by yaw bin directly instead, on the newest session
(1658 frames, only 12 with |yaw|>20deg):

```
                |yaw|<5deg    |yaw|>20deg   ratio
canonical         1.40px        1.08px      0.77
width-fit         0.52px        1.56px      3.02
```

Not a correlation artifact: width-fitting makes the *absolute* extreme-yaw
error worse (1.08 -> 1.56px) while dramatically improving near-frontal error
(1.40 -> 0.52px). With only 12 of 1658 frames at |yaw|>20deg, the
least-squares fit is overwhelmingly dominated by the near-frontal majority
and optimizes for it at the sparse extreme-angle minority's expense -- the
opposite of what this was built to help, since pose leakage specifically
matters at larger rotations. Ordinary overfitting-toward-the-majority-class,
not a subtle bug.

### Decision: reject in its current form

Per the same physical-consistency-over-fit-quality discipline used for the
intrinsics bundle adjustment: **not integrating this into head_pose.py.**
Kept the module and comparison script (mirroring
intrinsics_bundle_adjustment.py's fate) as a validated tool, not because
it is ready to use, but so a properly-reweighted variant (e.g. balancing
the fit across yaw bins, or fitting only from pose-benchmark's dedicated
"left"/"right" steps specifically) could be tried without rebuilding the
harness -- though with only ~12 extreme-yaw frames available per session,
it is not clear there is enough data to constrain that even with
reweighting, and this has not been attempted.

### Verification

361 tests pass (5 new: two-ground-truth synthetic recovery, canonical case
does not invent a spurious correction, width-only mode, too-few-frames
rejection).

### Next

1. The yaw-dominant pose-leakage mechanism remains unexplained. This entry
   rules out one candidate cause (rigid-subset shape mismatch, at least via
   a simple isotropic width/depth correction) -- it does not identify the
   real one.
2. If pursued further, the fit would need either far more extreme-yaw data
   per session than pose-benchmark currently captures, or an explicitly
   yaw-balanced fitting objective -- neither attempted yet.
3. Everything else from the accuracy plan (Stage 0 leak fix, Stage 1.1
   exposure lock -- both still awaiting fuller live confirmation) stands
   independently of this entry's negative result.
