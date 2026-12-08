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

## 2026-08-20 (continued) — investigated lens distortion as a new lead; found it is mostly the same width mismatch from the previous entry, viewed through a different diagnostic

### Motivation

`automatic_intrinsics.py` has always assumed zero lens distortion (flagged
early in this week's planning as never independently tested, since a
face-only capture cannot reliably constrain distortion coefficients on its
own). After the face-shape refinement above was rejected, checked whether
uncorrected real distortion -- not a face-shape artifact -- could be a
separate, still-unexplained contributor to the yaw-dominant pose-leakage
and/or the session-to-session focal-length instability.

### Experiment 1 — pooled reprojection residuals show a real, non-random pattern

Built `check_lens_distortion.py` (scratchpad): for every real session with
usable intrinsics data, re-solved each observation's pose against its
session's own accepted (zero-distortion) matrix via solvePnP, reprojected,
and pooled the per-point residual (predicted - observed) by radial distance
from image centre. Across 11,528 pooled points from all real sessions:
positive radial residual (predicted farther from centre than observed) at
small radius (~+0.5 to +1.05px, r<100px), crossing near zero around
r=119-135px, negative (predicted closer than observed) at large radius
(~-0.5 to -0.72px, r=148-319px). `correlation(radius, radial_residual) =
-0.178` -- small in absolute terms but clearly non-zero and monotonic
across bins, not noise.

### Experiment 2 — the pattern is stable across sessions and has a directional skew

Built `check_distortion_stability.py`: computed the same radius-vs-residual
correlation per session (not pooled) to check whether this is a stable,
hardware-linked property or session-specific noise, and split residuals by
side of frame (left/right/top/bottom) to check whether the pattern is
radially symmetric (consistent with real lens distortion) or has an X/Y
skew (which would point elsewhere).

- **24 of 25 sessions show the same (negative) correlation sign**, spanning
  a full week (2026-08-13 through 2026-08-20) -- strong evidence this is a
  stable, reproducible property, not session-to-session noise.
- **Directional split is not radially symmetric**: left +0.282px / right
  -0.279px (X pulled *outward*, observed points more spread out in X than
  the zero-distortion model predicts), top -0.396px / bottom +0.357px (Y
  pulled *inward*, observed points closer together in Y than predicted).
  Real lens distortion (barrel/pincushion) affects X and Y symmetrically,
  since it is a function of radius alone -- an X-outward/Y-inward split is
  not that signature.

### Experiment 3 — decisive test: does the already-known width mismatch explain it?

The X/Y asymmetry immediately suggested a connection to the previous
entry's finding: `width_scale` (rigid temple/cheek/nose/forehead subset)
sits at 0.97-0.98, tight and stable across sessions -- i.e. this user's
face is narrower in X than the canonical model, in exactly the axis where
Experiment 2 found the anomaly. Both distortion scripts had pose-solved
against the *canonical* (isotropic-scaled only, no separate width axis)
model, so a real width-specific shape error would leak into their residuals
looking exactly like this.

Built `check_distortion_vs_width.py` (scratchpad): for 20 real sessions
with enough recorded landmark history, fit `width_scale` per session
(reusing `face_shape_refinement.fit_rigid_shape_scales`, `fit_depth=False`,
matching the previous entry's already-validated tool) and compared the same
radial-correlation and directional-asymmetry metrics using the canonical
rigid model vs. the width-corrected rigid model, on the same frames:

```
                          canonical   width-corrected
mean |radial correlation|   0.306        0.102   (~3x smaller)
mean |left| + |right|       0.965        0.124   (~8x smaller)
mean |top| + |bottom|       1.706        0.186   (~9x smaller)
```

A single free parameter already fit and characterized in the previous
entry removes 3-9x of the signal across every metric, on a completely
different dataset (thousands of frames from each session's full landmark
history, not the ~36-frame dedicated intrinsics capture) and a different
diagnostic (pose-solve reprojection residual, not the intrinsics fit
itself). A magnitude reduction this large and this consistent across 20
independent sessions is not explainable by coincidence.

### Decision: this is not a new, independent lens-distortion finding

**Conclusion: the "distortion-like" pattern found in Experiments 1-2 is
overwhelmingly the same rigid-subset width mismatch already found, fit, and
evaluated in the previous entry -- not independent evidence of real lens
distortion.** Building a persistent, pooled-across-sessions distortion
correction (the natural next step considered for a genuinely
hardware-linked pattern) would be modelling the same already-rejected
shape-mismatch signal a second time, under a different name.

A small residual survives width correction (mean |radial correlation| 0.102,
not zero) -- plausibly some mix of: real `depth_scale` error (held at 1.0
here; the previous entry found depth_scale genuinely unstable/
unidentifiable from this kind of data, 28% cross-session spread), the
already-documented temple/cheek "sliding silhouette point" effect (no rigid
scale parameter can fix a landmark whose true tracked surface point changes
with viewing angle), or a small genuine distortion contribution -- but it is
now clearly a minor factor, not the dominant explanation, and not
distinguishable from noise with the tools built so far.

### Verification

Read-only analysis scripts against real recorded data; no production code
changed. No new tests (nothing shipped).

### Next

1. The yaw-dominant pose-leakage mechanism remains fundamentally
   unexplained after ruling out: normalization math bugs, head-pose
   confidence degradation, rigid-subset isotropic width/depth shape
   correction (previous entry -- overfits toward near-frontal), and now
   independent lens distortion (this entry -- turned out to be the same
   width-mismatch signal). Not pursuing a pooled distortion-coefficient fit
   given this result.
2. Both rejected leads (face-shape correction, distortion correction) failed
   for the *same underlying reason*: a simple least-squares fit on
   available data is dominated by the near-frontal majority and does not
   have enough extreme-yaw frames to constrain a correction that helps
   where pose-leakage actually matters. This is now a recurring pattern
   worth treating as the real blocker, not a property of any one candidate
   fix -- if pursued further, needs either explicit yaw-balanced/reweighted
   fitting or deliberately more extreme-yaw capture, neither attempted yet.
3. Live re-verification still outstanding for Stage 0 (cross-validated bias
   fix) and Stage 1.1 (exposure lock) from two entries ago.
4. Other still-open items, untouched this entry: the left/right directional
   (not radial) 25-point-benchmark edge-accuracy asymmetry, and the near/far
   translation drift (+29/+36px).

## 2026-08-20 (continued 2) — the left/right benchmark edge asymmetry does not replicate across sessions; folded back into the already-documented run-to-run instability

### Motivation

The previous entry's still-head 25-point-benchmark test showed left column
73-122px vs. right column 24-92px -- directional, not radial (weak 0.30
correlation with distance-from-center). Applied the exact methodology that
had just resolved the lens-distortion question in the entry above
(cross-session sign-consistency check first, before proposing any fix) to
find out whether this is a stable, systematic bias or a one-off.

### Experiment

Built `check_lr_asymmetry_stability.py` (scratchpad): for every recorded
benchmark run (21 sessions with usable left/right target data, spanning
2026-08-13 through 2026-08-20), split targets into left-of-centre /
right-of-centre (excluding the near-centre column), computed median error
for each side using both the final (post-personal-calibration) screen point
and, where recorded, the RAW pre-calibration ray/plane intersection.

```
final (calibrated) L-R diff:  12 sessions left-worse,  9 right-worse
                               mean diff = +6.1px, range -33.6 to +71.6px
```

### Decision: not a stable pattern -- does not replicate

Unlike the distortion investigation (24/25 sessions same sign), the sign
here is close to a coin flip (12 vs. 9) and the magnitude swings both
directions by tens of pixels session to session, including sign reversals
between sessions recorded on the same day. This does not meet the bar the
project's own rules require before treating a pattern as a real, fixable
bias rather than noise -- **the single still-head test that first surfaced
this was very likely an instance of the already-documented run-to-run
instability (Finding 1, 2026-08-19: 2.2x median-error swing across four
back-to-back runs of the same fitted model), not a new systematic
left/right effect.**

Not pursuing this as its own investigation. Closed.

### Verification

Read-only analysis against 21 real recorded benchmark runs; no production
code changed.

### Next

Removes one item from the open-questions list without needing a fix. The
raw (pre-calibration) column in the same output was not usable for this
question -- pre-personal-calibration ray/plane-intersection error is
dominated by whatever global rotation/scale the personal fit has not yet
removed (400-500px typical), which swamps any smaller optical left/right
effect; four of the 2026-08-14 15:46-15:50 runs also show `raw == final`
exactly, meaning `neural_raw_gaze_directions` was not usefully distinct in
those particular bundles. Neither issue affects the conclusion above, which
rests on the final (calibrated) column across all 21 sessions.

## 2026-08-20 (continued 3) — correcting the exposure-lock claim, and a reframe: noise is no longer the binding constraint; the pose leakage is inside the neural output

### Correction first: the "~4x noise improvement from exposure lock" claim was wrong

The Stage 1.1 entry reported that 450ms-window dispersion dropped from a
"previously-established ~29.6px baseline" to ~7.8-8.2px on the first
session recorded after the exposure lock landed, calling it a ~3.7-4x
improvement. **That comparison was invalid and the claim is retracted.**

It compared a *window-averaged* dispersion against a *per-frame* baseline.
Averaging reduces dispersion by construction, so the comparison measured
the averaging, not the exposure lock. Demonstrated directly on one pre-fix
and one post-fix session, same data, same metric:

```
                              per-frame P90    window-averaged P90
pre-fix  (111920, 16:19)         0.592 deg          0.120 deg
post-fix (122054, 17:20)         0.555 deg          0.123 deg
```

The ~5x drop appears equally on the *pre-fix* session. It is the averaging.

Also corrected: an earlier statement in this session that all of today's
recorded sessions predate the exposure-lock commit. Bundle filenames are
UTC; file mtimes are local (+0500). Commit 3bf914c landed 17:06:50 local
== 12:06:50 UTC, so `calibration-20260820-121636` (17:16 local) and
`-122054` (17:20 local) are genuinely post-fix.

### Measured: the exposure lock has no detectable effect on raw angular noise

Built `check_noise_floor_prepost.py` (scratchpad): P90 within-dwell angular
dispersion of the RAW neural gaze direction, measured identically on all 30
recorded sessions, grouping frames into contiguous dwell runs (same target
AND inter-frame gap <1s).

```
before exposure lock: n=28  median 0.609 deg  (today's pre-fix runs: 0.488-0.592)
after  exposure lock: n=2   median 0.534 deg  (0.525, 0.544)
```

The two post-fix values sit inside the ordinary spread of the same day's
pre-fix sessions. n=2 is small, but the effect size is indistinguishable
from zero, so a *large* improvement is ruled out even at this sample size.
Not rolling the lock back -- it is harmless, principled, and removes a real
uncontrolled variable -- but it is recorded as **no measured benefit**, not
as a win.

Instrumentation gap found while checking this: `CameraDevice.exposure_locked`
is surfaced only in the UI status line and is **never written into the run
bundle**, so whether exposure was actually locked cannot be verified from
recorded data at all. Same class of gap as Finding 4's. Worth closing.

### The reframe: noise is already under the accuracy budget

Converting the measured noise into screen pixels at the real working
distance (~700mm, 2560x1440 over 598x336mm, 0.2336 mm/px):

```
per-frame RAW P90        0.555 deg  ->  29.0 px
window-averaged P90      0.123 deg  ->   6.4 px
project target (10px)               ->   0.191 deg
```

The calibration protocol already aggregates over a 0.90s per-target window,
so **the noise contribution to a dwell-based measurement is ~6px -- already
inside the 10px target.** Meanwhile real measured benchmark error is
57-111px. Noise therefore accounts for roughly 5-10% of the error budget,
not the bulk of it.

This retires the entire noise-reduction track (input averaging, output
smoothing, photometric normalization, exposure lock) as the primary lever.
Every one of those experiments capped out at ~12-14% of a quantity that
turns out to be a minor term. The per-frame 29px still matters for *live
feel* (a per-frame output is what the user sees moving), but it is not what
blocks the accuracy target.

### Where the pose leakage actually originates: the neural output, not the geometry

Built `check_pose_leak_stage.py` (scratchpad). The pose-benchmark phase is
ideal for this: the user fixates ONE known target (screen centre) while
deliberately rotating the head, so any error varying with head yaw at fixed
gaze is pose leakage by construction. Pooled 6,122 frames across all
sessions with the needed arrays, comparing the RAW neural output against
the final corrected output:

```
RAW (neural output):        corr(yaw, error_x) = +0.727   slope = +16.2 px/deg
  yaw [-45,-10)  median error_x = -387.4 px
  yaw [ -3, +3)  median error_x =  -69.2 px
  yaw [+10,+45)  median error_x = +168.9 px

CORRECTED (final):          corr(yaw, error_x) = +0.431   slope =  +7.2 px/deg
  yaw [-45,-10)  median error_x = -117.8 px
  yaw [ -3, +3)  median error_x =   -1.7 px
  yaw [+10,+45)  median error_x =  +85.7 px
```

**The pose dependence is present, and large, in the RAW ETH-XGaze output
itself -- upstream of all geometry.** This is a known weakness of
appearance-based gaze estimators (the normalized crop does not fully cancel
head pose), and it decisively explains why *both* previously-rejected
candidate fixes failed: personalized face shape and lens distortion both
targeted the geometry stage, which is not where the leakage enters. Two
negative results, one shared root cause, now identified.

The existing correction stack removes about 55% of it (16.2 -> 7.2 px/deg)
and drives near-frontal bias to ~-1.7px, which is genuinely good. The
residual 7.2 px/deg is what remains: at 10deg of yaw that is ~72px, which
matches the magnitude of the user-reported "gaze point flies away" symptom.

Note the data imbalance that also explains the Stage 2 overfitting result
from a different angle: 3,876 of 6,122 pooled frames sit at |yaw|<3deg,
against only 261+318 beyond +/-10deg. Any unweighted fit is dominated by
the near-frontal bulk.

### The second gap: the fitted model does not transfer to an independent run

In-session at neutral pose the corrected bias is ~-1.7px. But on
*independent, later* benchmark runs, pooled over 15,732 calibrated frames
from 21 runs:

```
gaze eccentricity (0=centre, 1=corner)   median error   P90
  [0.0,0.2)  n= 1213                        57.2 px    129.0 px
  [0.2,0.4)  n= 3683                        79.1 px    184.0 px
  [0.4,0.6)  n= 4553                        87.9 px    331.3 px
  [0.6,0.8)  n= 4941                       111.5 px    293.9 px
  [0.8,1.2)  n= 1342                       106.2 px    556.9 px
```

Even at screen centre -- the easiest possible condition -- an independent
run shows 57px median, against ~0 bias in-session. Checked and excluded the
obvious confound: error is flat across the dwell (63.6 / 61.4 / 67.9 /
65.3px in successive 0.2s slices since target onset), so this is not
saccade/settling contamination, it is steady-state systematic error.

This is the quantitative form of Finding 1's 2.2x run-to-run instability,
and it is now the single largest unexplained gap in the project: **the model
fits its own session almost perfectly and loses ~57px of that the moment it
is asked to generalize to a fresh run.**

### Verification

All read-only analysis over 30 real calibration sessions and 21 real
benchmark runs. No production code changed in this entry.

### Next -- revised priorities, in leverage order

1. **Why the model does not transfer between runs** (0 -> 57px at centre).
   Largest single gap, entirely unexplained, and it caps every other
   improvement: no amount of pose or noise work matters if a fresh run
   gives back 57px. Candidates to separate on recorded data: changed
   working distance/head position between sessions, geometry drift,
   or genuine overfitting of the deep correction stack.
2. **Residual neural pose leakage** (7.2 px/deg after correction). Now
   known to originate in the appearance model, so the fix must be a
   pose-conditioned correction fit on data that actually spans pose --
   not further geometry work. Blocked today by data imbalance
   (3876 near-frontal frames vs ~580 beyond +/-10deg).
3. **Do both pose-correction stages actually help?** Flagged as testable on
   2026-08-19 and still untested; 30 sessions is now ample. Cheap, and it
   directly informs (1) via the overfitting hypothesis.
4. **Record `exposure_locked` into the run bundle** so the lock's state is
   verifiable from recorded data.
5. Near/far translation drift (+29/+36px) -- still untouched.

## 2026-08-20 (continued 4) — correcting the "0 -> 57px" framing; the session-transfer gap is real but moderate, and is not primarily a whole-stack overfitting story

### Correcting the previous entry's headline number

The previous entry's eccentricity-bucketed comparison used *in-session*
validation bias (~-1.7px, from the pose-benchmark's fixed-centre-target
metric) against *pooled-across-all-independent-runs* benchmark error
(57px at centre) to frame item 1 as "0 -> 57px". That compared two
different metrics on two different sample populations and overstated the
gap. Redone properly, apples-to-apples: same calibration session's own
held-out `validation_gaze_directions` (final, post-full-stack, already
excluded from the fit) vs. the benchmark run recorded a few minutes later
in the *same sitting* on the *same saved profile* (14 paired sessions,
<=15 minutes apart), bucketed identically by gaze eccentricity:

```
              in-session validation      same-sitting benchmark
center            36.2px (n=177)              58.9px (n=2154)
mid                61.8px (n=363)              86.5px (n=7101)
edge               81.0px (n=1079)             114.2px (n=8724)
```

Real gap, consistently ~1.4-1.6x (not 0 -> anything), across all three
buckets and 14 independent session pairs. Retracting the "0 -> 57px"
framing; the number to use going forward is this table.

### Testing the leading hypothesis: does the correction stack overfit as a whole?

Both calibration and benchmark bundles store RAW (pre-personal-calibration)
and FINAL (post-full-8-stage-stack) predictions for the same points, so the
stack's own before/after delta can be compared on two held-out sample sets
without reconstructing every intermediate layer of the nested model chain
(`base_model` chain documented in Finding 5).

```
                          RAW -> FINAL                    relative reduction
in-session validation   376.6px -> 52.4px (n=981)              -86.1%
same-sitting benchmark  393.4px -> 73.2px (n=12923)             -81.4%
```

**The relative noise reduction transfers almost fully** (86.1% vs 81.4%,
not a collapse). This weighs against "the whole multi-stage correction
stack overfits" as the dominant mechanism -- if it were, relative
improvement on the independent set would be expected to drop much more
sharply. Decomposing the absolute gap: RAW error itself is ~4.5% higher on
the independent benchmark (393 vs 377px, plausibly a few minutes' worth of
real postural/lighting drift between end-of-calibration and start-of-
benchmark); applying the in-session 86.1% reduction to that slightly worse
RAW input would predict ~54.7px, but the actual benchmark final error is
73.2px -- a real ~34% relative residual gap remains after accounting for
the raw-input difference, but it is a minority effect, not the >2x
collapse the original "0 -> 57px" framing implied.

### Decision: down-weight this as the top-priority item

The residual ~34% relative transfer gap is real and still open, but the
aggregate raw-vs-final comparison cannot localize which of the ~8 stages
contributes it (could be one late, high-variance stage such as
`OnlineResidualLayer` or the `adaptive.py` worst-target refit, rather than
uniform overfitting across the whole chain) -- would need per-stage
replay to isolate, not attempted here. Given the magnitude comparison,
this is smaller and less solidly diagnosed than the neural-output pose
leakage found in the same investigation session (16.2 px/deg RAW, 7.2
px/deg after correction -- tens to 100+ px at real head rotations, and the
mechanism is fully identified, not just bounded). Re-ranking priority
accordingly.

### Verification

Read-only analysis, 9 sessions with usable paired data (of 14 candidate
pairs; 5 excluded for missing RAW validation fields or empty arrays in one
early bundle) and their same-sitting benchmark runs. No production code
changed.

### Next -- re-ranked

1. **Neural-output pose leakage** (7.2 px/deg residual after correction,
   mechanism identified in the previous entry) is now the clearer, larger,
   better-diagnosed lead. Needs a pose-conditioned correction fit on
   yaw-balanced data; blocked today by the 3876-near-frontal-vs-~580-
   extreme-yaw imbalance already noted.
2. If pursued further, localize the residual ~34% session-transfer gap to
   a specific stage via per-stage replay (reusing the `base_model`-chain
   unwrapping pattern already used in `benchmark_refinement.py`), rather
   than assuming it is spread uniformly across the stack.
3. Do both ray-space pose-correction stages actually help, still untested
   with real comparative data (flagged 2026-08-19).
4. Record `exposure_locked` into the run bundle.
5. Near/far translation drift (+29/+36px) -- still untouched.

## 2026-08-20 (continued 5) — methodology bug found and fixed: today's "final" numbers were measuring an intermediate pipeline stage, not the true output

### The bug

Every analysis script written earlier today (`check_pose_leak_stage.py`,
`check_benchmark_lr_asymmetry.py`, `check_session_transfer_gap.py`,
`check_correction_transfer.py`) treated `intersect_gaze_ray_with_monitor()`
applied to the stored `gaze_direction`/`gaze_origin` fields as "the final,
fully-corrected screen prediction." It is not.

Tracing `validation.py:222-244`: `GeometryValidationSample.gaze_origin`/
`gaze_direction` are set from `captured_ray = result.gaze.ray` (or
`neural_raw_ray` when `preserve_neural_raw_ray` is set) -- and `gaze.ray`
is the ray **after** the ray-space correctors (`PersonalGazeRayCorrector`/
`PoseConsistentRayCorrector`) but **before** ray-plane intersection feeds
into the screen-space model stack (`ScreenBiasCalibrationModel`,
`HeadPoseCompensatedCalibrationModel`, `EyeOpennessCompensatedCalibrationModel`,
`MouthExpressionCompensatedCalibrationModel`, `OnlineResidualLayer`,
`adaptive.py` -- the full chain from Finding 5, 2026-08-19). Intersecting
this ray and calling it "final" silently skips every screen-space stage,
**including `HeadPoseCompensatedCalibrationModel`, the stage specifically
built to remove head-pose leakage** -- directly inflating any pose-leakage
measurement taken this way, and equally distorting any comparison that
labelled it "corrected" or "final."

The true final prediction requires calling the deserialized model's own
`.predict(features)` on the stored per-frame `features` array -- exactly
what `observations_for_model()` in `validation.py` already does internally
for the project's own cross-validated refit logic, which this session's
ad-hoc scripts should have reused instead of reimplementing ray
intersection. Confirmed both calibration and benchmark bundles store the
full deserializable model at `metadata["model"]` (`calibration_model_from_dict`),
so this is fixable without any new instrumentation.

### Corrected numbers

**Pose leakage** (`check_pose_leak_stage.py`, rerun as v2, 20 sessions,
5,902 pooled pose-benchmark frames):

```
                                                  corr(yaw,err_x)   slope (px/deg)
RAW (neural output)                                  +0.717            +15.94   (unchanged -- never affected)
RAY-CORRECTED ONLY (today's earlier mistaken "final")+0.407             +6.66   (this is what was reported as 7.2 px/deg)
TRUE FINAL (model.predict, all screen-space stages)  +0.344             +4.97   (the real number)
```

The core finding survives -- pose leakage is real, large, and enters at
the RAW neural-output stage, upstream of all geometry -- but the residual
after the complete pipeline is **4.97 px/deg, not 7.2**. The situation is
better than previously reported, not worse. At |yaw|>10deg the true final
median error is -54.6/+49.3px (previously mis-stated as -117.8/+85.7px,
which was the ray-only intermediate).

**Left/right benchmark asymmetry** (`check_benchmark_lr_asymmetry.py`,
rerun, 21 sessions): 14 left-worse / 7 right-worse (was 12/9), mean diff
+3.6px (was +6.1px). Conclusion unchanged -- still far from the 24/25
stability the real distortion finding showed, magnitude still swings
+48 to -108px session to session with sign reversals. Does not replicate;
the "does not replicate" verdict is, if anything, slightly reinforced by
the corrected numbers, not overturned.

**Session-transfer gap** (`check_session_transfer_gap.py` /
`check_correction_transfer.py`, rerun, 8 paired sessions with usable
model-deserialization):

```
                    in-session validation      same-sitting benchmark
center                  36.0px (n=106)              54.9px (n=1415)
mid                     38.0px (n=221)              60.8px (n=4768)
edge                    47.0px (n=654)              65.1px (n=5617)
```

Absolute error at mid/edge dropped substantially versus the earlier
(ray-only) numbers (61.8->38.0px, 81.0->47.0px in-session) -- the
screen-space stages help more at higher eccentricity/pose, consistent with
the pose-leakage finding. The relative in-session-to-benchmark gap is
essentially unchanged (~1.4-1.5x either way), so that conclusion stands.

RAW->FINAL relative improvement: in-session -88.2% (was -86.1%),
same-sitting benchmark -84.3% (was -81.4%) -- gap between the two actually
narrowed slightly (3.9 points vs 4.7 points). The "not primarily a
whole-stack-overfitting story" conclusion is, like the LR-asymmetry
verdict, reinforced rather than overturned by the fix.

### What this changes and what it doesn't

No conclusion from today's entries flips sign. Every corrected number is
smaller than what was reported, in the direction of the system performing
somewhat better than stated, not worse -- this was a measurement bug
inflating apparent error by stopping the pipeline one stage early, not a
newly discovered regression. The priority ranking from the previous entry
is unchanged: neural-output pose leakage remains the largest, best-
diagnosed lead (4.97 px/deg residual is still large -- ~50px at 10deg of
yaw -- even if smaller than first stated).

Practical lesson, worth keeping explicit: this project's own
`observations_for_model()` already exists precisely to re-score a
candidate model against held-out `GeometryValidationSample`s correctly.
Every ad-hoc analysis script that needs "the model's actual prediction"
should call `model.predict(sample.features)` (as that function does) or
reuse it directly, never reconstruct a screen point from stored ray
fields via `intersect_gaze_ray_with_monitor()` -- those ray fields are
explicitly an intermediate, pre-screen-model quantity, not the pipeline's
output.

### Verification

Re-ran all four affected analyses against the same real recorded data,
now via `calibration_model_from_dict(metadata["model"]).predict(features)`
(0 deserialization failures across 20 calibration sessions + 21 benchmark
runs). No production code changed -- this was purely an analysis-script
bug in scratchpad tooling written earlier today.

### Next

Unchanged from the previous entry's re-ranking, now on corrected numbers:
1. Neural-output pose leakage (4.97 px/deg true-final residual) --
   highest-leverage, best-diagnosed lead. Needs a pose-conditioned
   correction fit on yaw-balanced data; blocked by the near-frontal/
   extreme-yaw data imbalance already noted.
2. Do both ray-space pose-correction stages actually help -- still
   untested with real comparative data, and now safe to test correctly
   using `model.predict()` rather than ray intersection.
3. Localizing the residual session-transfer gap to a specific pipeline
   stage, if pursued further.
4. Record `exposure_locked` into the run bundle.
5. Near/far translation drift (+29/+36px) -- still untouched.

### Addendum — a second bug caught while fixing scripts in place: pre-baseline (2026-08-12) sessions must be excluded from stability checks

While rewriting `check_benchmark_lr_asymmetry.py` and
`check_session_transfer_gap.py` in place to use `model.predict()` (see
above), relaxing the field requirements (dropping the now-unneeded RAW
fields from the load filter) incidentally let in 5-7 sessions recorded on
2026-08-12 -- a full week before this research session's own baseline
commit (`96f0423`, 2026-08-19) and every fix documented since. Pooling
them with current-system data changed the LR-asymmetry verdict
substantially (14 left-worse/7 right-worse, +3.6px -> 20/8, +8.6px)
purely from mixing two different code eras together.

Fixed by explicitly excluding `< "...-20260813"` in both scripts (the
2026-08-12 sessions also happen to lack `neural_raw_gaze_*`/
`pose_raw_gaze_*` fields, which is why `check_pose_leak_stage.py` and
`check_correction_transfer.py` were unaffected -- their own field
requirements excluded 2026-08-12 incidentally; that was accidental
correctness, not a designed safeguard, so the exclusion is now explicit in
both fixed scripts rather than left to depend on schema drift). Rerun
confirms the numbers already recorded in the main correction entry above
are the correct, clean ones (21 sessions, 14/7, +3.6px for LR asymmetry;
8 pairs for the transfer gap) -- no further change to any conclusion.

## 2026-08-20 (continued 6) — attacking pose leakage directly: two negative results, one strong retroactive validation of already-shipped work, and one independently-rediscovered known bug

### Motivation

Instructed to keep pushing until finding or landing a real, large improvement. The clearest, best-diagnosed lever from today's earlier work is the neural-output pose leakage (RAW +15.94 px/deg, TRUE-final residual +4.97 px/deg). Investigated four concrete hypotheses for improving on it.

### Hypothesis 1 (negative): is `HeadPoseCompensatedCalibrationModel`'s bidirectional acceptance gate too strict?

12 of 20 real sessions have NO active pose-compensation stage at all -- the gate (`should_accept_pose_refinement`, `pose_benchmark.py:506-547`) rejected it. Refit the rejected candidate for each of these 13 sessions (using ALL of that session's own pose-benchmark frames, not just the gate's internal forward/reverse split) and evaluated on the session's own held-out validation set and same-sitting benchmark -- data the gate itself never saw.

Result: median change **-1.0%** (4 sessions helped >3%, 2 hurt >3%, 7 neutral). Not a systematic free win being left on the table. The gate's conservatism is, on the whole, justified by real held-out evidence, not overly cautious.

### Hypothesis 2 (negative, but informative): would a cross-session shrinkage-regularized linear yaw correction beat the existing mechanism?

The RAW yaw-dependence slope is remarkably stable across sessions (21/21 same sign, median +15.77 px/deg, correlation mostly 0.6-0.9, see `check_raw_slope_stability.py`) -- pitch->error_y is much weaker and noisier (median +4.51 px/deg, only 17/21 same sign), confirming the leak is genuinely yaw-dominant, matching the user's own very first observation this segment. This stability looked like it should support a simple, robust, population-informed linear correction with far more statistical power than the sparse 5-direction guided protocol.

Built and tested `test_shrinkage_yaw_correction.py`: for every session, replaced any existing pose correction with `pre_pose_model.predict(f) - slope*(yaw - neutral_yaw)`, trying population-median slope, session's-own slope, and a correlation-weighted blend. Result: **worse on in-session validation (+3.3% to +6.2% median across variants)**, mixed-to-modestly-better on same-sitting benchmark (-2.4% to -5.5%).

Traced the failure mechanism on the worst outlier (`calibration-20260813-152134`, own-variant showed a false-looking +103% regression): the experiment had **discarded an already-good existing pose correction** for that session (36.5px with it vs 59.0px without) and replaced it with a near-zero-informative self-fit (correlation 0.06 for that specific session). Fixing that by anchoring `neutral_yaw` to the much larger, more stable training-frame pool (instead of the sparse pose-benchmark "center" step) did not fix the deeper issue: on sessions with a narrow validation-yaw range, a small neutral-point estimation error, multiplied by a ~16-26 px/deg slope, creates a large near-constant spurious offset across most validation frames. **This is exactly the failure mode `pose_model.py`'s own code comment already documents having learned from and fixed** ("the former intercept learned the center residual a second time, shifted every static target... only residual *change* relative to the center pose is identifiable"). The existing mechanism's conservatism (deadzone, clip bounds, no free intercept, bidirectional cross-validated gate) is well-engineered, not naive -- a naive standalone replacement does not beat it without reproducing the same care already built in.

### Localizing the session-transfer gap to specific stage transitions

Extended today's earlier session-transfer-gap finding (in-session ~44px vs same-sitting benchmark ~62px, true-final) by walking the model chain outside-in (`chain[d].predict()` for each unwrap depth gives exactly "prediction as of that stage") and comparing in-session vs same-sitting-benchmark error at each stage, WITHIN each session (`check_per_stage_transfer_v2.py` -- the first pooled-across-different-session-populations version was discarded as confounded).

Two transitions stood out:
- `PhysicalRayCalibrationModel -> ScreenBiasCalibrationModel` (no pose stage in between, n=2 pre-Stage-0 sessions): in-session **-29.7%** median but same-sitting benchmark **+14.6%** median -- classic overfitting signature.
- `DenseAppearanceCalibrationModel -> HeadPoseCompensatedCalibrationModel` (n=1, `calibration-20260814-174319`): in-session -1.4% (near neutral) but same-sitting benchmark **+46.2%** -- large, concerning.

### The +46.2% case is an already-known, already-fixed bug, independently rediscovered

Inspected `calibration-20260814-174319-872589.npz`'s actual pose-compensation coefficients: shape `(26, 2)`, which decodes to `basis_order=2` (quadratic terms included: 1 + 2*5 linear + C(5,2) cross + 5 squared = 26). But the live fitting code at `calibration_dialog.py:2557` explicitly restricts fitting to `for basis_order in (1,)` only, with a code comment citing "the 2026-08-14 numeric replay showed a 90 px sign-changing overshoot only 4 degrees from neutral" as the reason quadratic was disabled. This session is timestamped 2026-08-14 17:43 -- the same day, and very plausibly the actual session (or a same-day sibling) behind that fix. **This is not a new bug: it is the exact, already-diagnosed-and-fixed quadratic-overshoot problem, independently rediscovered today via a completely different methodology** (same-sitting-benchmark transfer-gap analysis vs the original "numeric replay"). A useful cross-confirmation that the earlier fix was real and necessary, not new information requiring action.

### Retroactive validation: Stage 0's cross-validated bias fix demonstrably prevents real regressions

The `PhysicalRayCalibrationModel -> ScreenBiasCalibrationModel` overfitting signature above is exactly what Stage 0 (`_cross_validated_screen_bias`, landed 2026-08-20 17:06:50, commit `3bf914c`) was built to fix -- but no post-fix session yet has a paired same-sitting benchmark to check it directly (both post-fix calibrations today have no benchmark within 15 minutes). Instead, reimplemented Stage 0's exact fitting/acceptance logic standalone (`check_old_vs_new_bias.py`) and applied it **retroactively** to 4 real pre-Stage-0 sessions that have both a stored `ScreenBiasCalibrationModel` stage and a same-sitting benchmark, comparing the OLD (live, pre-fix) offset against the NEW cross-validated offset on the same underlying data:

```
                                    OLD bias              NEW (cross-validated) bias
calibration-20260813-154343:  bench 56.6->72.3 (+27.7%)   bench 56.6->70.7 (+25.0%, still bad but less so)
calibration-20260814-055415:  bench 45.6->46.2 (+1.3%)    bench 45.6->47.4 (+4.0%, similar)
calibration-20260819-113400:  bench 53.5->57.0 (+6.5%)    REJECTED -- correctly keeps no-bias (53.5px)
calibration-20260820-091959:  bench 59.9->61.6 (+2.8%)    REJECTED -- correctly keeps no-bias (59.9px)
```

**2 of 4 real historical sessions show the OLD method accepted a bias that measurably hurt independent accuracy; the NEW cross-validated method correctly rejects both of those specific cases**, avoiding regressions of +6.5% and +2.8% that the old code would have shipped. This upgrades Stage 0's evidence status from "single-session, encouraging, not yet a controlled comparison" (as recorded when it landed) to a genuine, quantified, multi-session retroactive confirmation using real independent held-out ground truth -- the strongest evidence this project has had for any single fix this week.

### Decision

No new production code changed in this entry. Two candidate improvements (gate loosening, standalone shrinkage correction) were tested rigorously and rejected on real held-out evidence -- pursuing either further would very likely waste effort chasing something the data does not support. The `174319` anomaly required no action (already fixed). Stage 0's fix required no changes (independently confirmed to already be working as intended) -- but its evidence base is now much stronger, and should be cited as such going forward rather than as a single-session result.

### Honest status: no new "huge win" landed today, but real ground was covered

Explicitly told the user this session's mandate was to find or land a large improvement. This extended push did not surface one. What it did produce: strong retroactive confirmation of an already-shipped fix, a clean rejection of two plausible-looking but unsupported hypotheses (saving future effort), and independent cross-validation of an already-fixed bug via a new methodology. The pose-leakage residual (+4.97 px/deg) remains open; both obvious quick levers on the existing mechanism (loosen the gate, add a population-informed correction) are now known not to work, so a real further improvement likely needs either (a) a genuinely different modeling approach for the pose correction, not a variant of the current one, or (b) a capture-protocol change to get more extreme-yaw data, which needs a live session.

### Next

1. The pose-leakage residual is not solvable by tweaking the existing correction mechanism further -- both obvious levers tested negative. A real fix needs a different approach (e.g., correcting the RAW neural output's pose-dependence before it enters the rest of the pipeline, rather than compensating for it downstream) or more/better capture data. Neither attempted yet.
2. Live re-verification of Stage 0 now carries much higher expected value given today's retroactive confirmation -- worth prioritizing once a fresh calibration+benchmark pair exists.
3. Near/far translation drift (+29/+36px): checked whether it shares the same root cause as yaw leakage (the pose-compensation gate's ~60% rejection rate) -- it does; sessions with near/far pose-benchmark data show the same all-or-nothing 5-dimensional correction (accepted ~40% of the time, matching the overall rate), so Hypothesis 1's negative finding (gate is not overly strict) applies here too. No separate depth-specific investigation performed beyond this.
4. Record `exposure_locked` into the run bundle -- still open, unrelated to this entry.

## 2026-08-21 — fixed a structural blind spot: every model-selection holdout was checking only the center ~60% of the screen

### Root cause

User ran the first calibration+benchmark pair recorded since Stage 0
(cross-validated bias) and the exposure lock landed (2026-08-20 17:06:50).
Live-verifying that session (`calibration-20260821-101129-943356.npz` +
two same-sitting benchmarks) surfaced a new, independent structural issue:
`validation_targets`, `final_validation_targets`, and
`rescue_validation_targets` (`eyetracker/calibration/points.py`) all used
hardcoded fractions clustering within roughly a 20-26% margin from each
edge (e.g. x-ratios 0.20-0.80). The actual training grid
(`dense_calibration_targets`, the live 25-point spiral) reaches within
~2-4% of every edge -- a deliberate, previously-documented fix
("the old eight-percent margin never taught the model the taskbar/menu
strip"). So the model is trained across the full screen, but every single
acceptance decision built on `self.validation` -- bias refinement
(`_apply_global_bias_refinement`), the pose-compensation gate
(`_decide_pose_refinement`/`should_accept_pose_refinement`), adaptive
rescue triggering, model selection -- was graded and gated using a holdout
that structurally never sampled the outer ~40% of the screen by area.

Confirmed this is not cosmetic: bucketing the fresh session's error by
target eccentricity showed 31-66px inside the validation holdout's own
range (ecc <=0.75) vs 108.6px at ecc 0.75-1.2 (n=216 benchmark frames) --
exactly the zone every acceptance gate could not see. Checked and ruled
out the obvious confound (different target-count/distribution between the
9-point validation set and 25-point benchmark): reweighting the benchmark
to the validation grid's own eccentricity mix still gives 93.8px, barely
different from the unweighted 97.6px -- the gap is not a sampling
artifact.

### Fix

Rewrote all three functions to take an explicit `margin_ratio` parameter
(matching the pattern `calibration_targets` -- unused live, kept only for
a disjointness test -- already established in this same module) instead
of inventing a new constant: 0.085 / 0.095 / 0.105 across the three
functions. Chosen to be meaningfully tighter than the old ~0.20-0.26 while
staying safely above the already-established "keeps the marker visible"
floor (~0.04-0.06, per `dense_calibration_targets`'/`geometry_foundation_targets`'
own margin comments), and to avoid colliding exactly with
`calibration_targets`' own 0.1 margin or with `dense_calibration_targets`'
specific ratios (checked directly: dense x-ratios
{0.0225, 0.2613, 0.5, 0.7387, 0.9775}, y-ratios {0.04, 0.27, 0.5, 0.73,
0.96} for the test monitor -- no overlap with 0.085/0.095/0.105).
Region-string naming preserved exactly ("center" / "...-left"/"...-right"
-> corner bucket / "...-edge"/"mid-side" -> edge bucket in
`calculate_validation_metrics`), so downstream region-based reporting is
unaffected.

`_reuse_raw_confirmation_for_screen_selection` (an existing fast path that
reuses the RAW-validation pass's own samples as the screen-model holdout
when eligible) reads `self.validation.geometry_samples` from whichever of
these functions ran -- traced the flow and confirmed it needs no separate
change; it automatically inherits the wider coverage.

`untouched_final_test_targets` and `drift_confirmation_targets` were not
touched -- both are explicitly documented "report-only, never participate
in model decisions" and already reach 0.12-0.18 margins, wider than
anything being fixed here.

### Verification

Full suite (361 tests) and `ruff check`/`ruff format` pass unchanged --
`test_target_sets_use_distinct_validation_locations` (which asserts no
position collisions between calibration/dense/validation/final/rescue
grids) passes with the new margins.

This change could **not** be pre-validated against already-recorded
sessions the way earlier fixes this week were: it changes which screen
positions get shown to the user during live validation, so no historical
`.npz` bundle contains gaze predictions at the new, tighter-margin
coordinates. Per the project's own discipline (benchmark/recorded data is
the ultimate judge), this needs a fresh live calibration to confirm its
real effect, not just code-level review.

### Honest risk this creates

Widening the holdout will make its own reported error look worse (more
honestly) and will change acceptance decisions across the board: bias
refinement, pose compensation, and adaptive rescue all compare against a
now-harder, more representative baseline. This could mean fewer
corrections get accepted at first (since the bar is measured against a
tougher, wider-coverage test) even where they would help -- the opposite
failure mode from what this fix targets. Needs to be watched for on the
next live session, not just assumed to be strictly better because the
measurement is more honest.

### Next

1. Live: run a fresh calibration + benchmark and confirm this changes what
   it should -- reported validation accuracy should now track the
   independent benchmark much more closely (the whole point), without
   under-accepting genuinely useful corrections.
2. Still queued from the same live-verification session: the
   `ray-affine` (independent holdout, 33px) vs `ray-local` (adaptive,
   45px) model-selection question, frame drops (94-111 at 30.7Hz during
   benchmarks), and recording `exposure_locked` into the run bundle.

## 2026-08-21 (continued) — the remaining four items from the live-verification session: two explained as non-bugs, one fixed, one already covered

Followed up on every item flagged when live-verifying the first
post-Stage-0 session (`calibration-20260821-101129-943356.npz` + two
same-sitting benchmarks).

### `ray-affine` (33px) -> `ray-local` (45px) model-selection switch: not a separate bug

Traced `select_model_on_independent_holdout` (`holdout_selection.py`): it
always re-fits every model family fresh from `self.all_samples` and picks
whichever scores best on the CURRENT holdout -- it has no "keep the
previous choice unless meaningfully better" comparison built in by design.
The two numbers seen live came from two different calls: the first
selection reused the accepted RAW-confirmation holdout
(`_reuse_raw_confirmation_for_screen_selection`), the second ran after
adaptive-rescue samples had been added to `self.all_samples` and used
`final_validation_targets()` -- one of the three holdout functions this
session's main fix (below) widened. Not a distinct defect: the switch is
exactly the kind of decision the widened-holdout fix already improves,
since both selection points will now grade candidates on a more
representative sample of the screen going forward.

### Frame drops (94 -> 111 during the two benchmarks): not a bug, a cumulative counter

`VisionPipeline._dropped_frames` (`vision/pipeline.py:53`) is initialized
once in `__init__` and never reset per session or per benchmark run --
confirmed by reading the whole file for any reset call, finding none. The
two numbers reported live are a running total since the app started
tracking, not a fresh count per benchmark; the +17 delta over roughly two
minutes is unremarkable given capture/vision FPS were both essentially
nominal (30.7/30.9 Hz against a 30 fps camera). No action taken.

### 732mm -> 770mm distance discrepancy: two different, correctly-labeled anatomical points, not an error

Traced `_face_eye_points_world` (`ui/geometry_scene.py:64-102`): "Raw
solvePnP translation norm" is `norm(pose.translation_vector)` -- the
distance from the camera to solvePnP's own coordinate origin (near the
eye/nose anchor points used for the pose solve). "Geometry-scaled face
distance" is `norm(translation + head_rotation @ FACE_CENTER_MODEL_MM)` --
the distance to a *different* anthropometric point, `FACE_CENTER_MODEL_MM`,
offset from that anchor by a fixed, rotation-independent vector (rotation
preserves vector norms, so the ~38mm gap is exactly the physical distance
between the two named reference points, not scale error). Both labels
already say what they measure; there is nothing to fix. Retracting this
from the open-issues list.

### `exposure_locked` recording: fixed

Added to `MainWindow._start_tracking()`'s post-start status-line block
(`ui/main_window.py:1460-1466`, right where `active_device.exposure_locked`
was already being read for the UI label): merges
`{"exposure_locked": active_device.exposure_locked}` into
`self._profile_context`, which already flows into every saved
calibration/benchmark bundle via `_diagnostic_context()`. Previously this
was only ever shown live and could never be checked against a recorded
session afterward -- directly closes the gap noted repeatedly today
(`check_pose_gate_too_strict.py`'s methodology section, and earlier
Stage 1.1 verification attempts).

### Verification

Full suite (361 tests) and `ruff check` pass on both changed files;
`ruff format --check` flagged two pre-existing style deviations elsewhere
in `main_window.py` (an unrelated version-label line and one line adjacent
to, but not part of, this change) that predate this session's edits --
confirmed via `git diff` that neither line is part of the actual diff.
Left untouched to avoid unrelated reformatting churn.

### Next

1. Live: run a fresh calibration + benchmark to confirm the widened
   holdouts change model-selection/acceptance decisions as intended, and
   that `exposure_locked` now appears in the saved bundle's context.
2. Everything else from today's earlier entries stands unchanged.

## 2026-08-21 (continued 2) — root-caused the lateral-translation error: the appearance model over-responds to head translation by ~14% in its own normalized frame, doubled to ~28% by the normalization geometry

### Trigger

User reported accuracy is poor even with a still head, with a rightward
skew, and asked for accurate fully-automatic 3D geometry (camera position
and tilt) instead of manual mount entry. The newest session
(`calibration-20260821-134657-238418.npz`) reported
`translation_right_error_px = 320` against `translation_left_error_px =
101` -- a 3x left/right asymmetry under pure lateral head TRANSLATION,
which is governed almost entirely by 3D geometry rather than by the
appearance model, so it looked like a geometry defect.

### First hypothesis: the automatic camera tilt is confounded with head position -- TESTED AND DISPROVEN

`_screen_facing_head_rotation` (`camera_extrinsics.py:185`) infers the
camera->monitor rotation by inverting the solvePnP head rotation captured
while the user is asked to face the panel squarely. The newest session's
estimated camera pitch (16.4 deg) matched the geometric angle from the
camera to the user's eye (16.5 deg) to within 0.1 deg, which looked like
a textbook confound: "camera tilt" being a restatement of where the user
sat.

Checked properly across 37 sessions. **The hypothesis is wrong.** In
CAMERA coordinates the head sits only ~2.4 deg off the optical axis, not
16 deg. If the camera were untilted with the user 226mm below it at
763mm, the face would project ~494px below image centre -- entirely out
of a 720-tall frame. The face is in frame and near centre, so the camera
genuinely IS tilted down ~15-16 deg, and the estimate is real. Recording
this explicitly because the coincidence was convincing and would have led
to "fixing" a correct component.

One real issue did surface: for a physically fixed camera the estimate
ranges **11.3-18.1 deg across sessions** (~1.5 deg std in the recent
stable block). At ~776mm, 1 deg of camera pitch error moves the screen
intersection by roughly 58px, so this instability alone is worth tens of
pixels session to session.

### The actual defect: systematic lateral-parallax over-compensation, 14/14 sessions

With correct geometry, translating the head sideways while fixating a
fixed target must leave the computed gaze point stationary: the eye's
lateral motion and the gaze ray's compensating rotation cancel. Measured
the residual slope (px of drift per mm of head X) on the RAW ray only, so
no learned screen model can mask it:

```
RAW parallax slope: median -1.19 px/mm, 14/14 sessions NEGATIVE
```

Negative means the predicted point moves OPPOSITE to the head --
over-compensation. At ~40mm of real head motion that is ~48px, and the
worst session reaches -3.06 px/mm.

**Ruled out the obvious confound:** people rarely translate purely, and the
RAW yaw leakage is large (~16-19 px/deg), so a coupled yaw component could
have masqueraded as a translation error. Multiple regression of RAW
error_x on head X *and* head yaw leaves the head-X coefficient unchanged
(median -1.19 -> -1.47, still 12/14 negative). It is a genuine,
independent effect.

**Ruled out geometry as the cause:** swept each geometry parameter to find
what zeroes the slope. `camera_origin_scale` and `camera_offset_y` cannot
reach zero anywhere in a physically sensible range; `camera_offset_z`
only zeroes it at a median of **-120mm**, i.e. the camera behind the
screen plane, which is not physical; `camera_pitch` crossed zero in only
1 of 14 sessions. No plausible geometry change explains it, and fitting
geometry to absorb it would be exactly the error-masking this project's
rules prohibit.

### Root cause, isolated and quantified

Separated "geometry places the eye wrong" from "the model reports the
wrong direction" by comparing, per frame, the geometry-REQUIRED gaze yaw
(from the geometry-placed eye origin to the known fixed target) against
the model's ACTUAL reported yaw, both in monitor coordinates, each
regressed against head X:

```
d(required)/d(headX)  median -0.0793 deg/mm
d(actual)/d(headX)    median -0.1017 deg/mm
ratio actual/required        +1.26   (14/14 sessions > 1.00)
```

**The neural gaze direction over-rotates by ~26-28% relative to what the
geometry requires.** This is an appearance-model property, not a geometry
error.

Decomposed further. ETH-XGaze normalization builds its frame with
z-axis pointing at the face centre (`compute_normalizing_rotation`,
`gaze/geometry.py:55`), so that frame itself rotates as the head
translates -- at `deg(1/750mm) = 0.0764 deg/mm`, pure geometry, no model
involved. Since camera-frame yaw = normalized-frame yaw + normalizing-frame
yaw, the model's own error is:

```
normalized-frame yaw change required: -0.1557 deg/mm
normalized-frame yaw change actual  : -0.1781 deg/mm
over-response in the NORMALIZED frame: 14.4%
amplification through normalization : 1.96x
over-response in the CAMERA frame   : 28.2%
```

So a modest **~14% over-sensitivity in the model's own output frame is
almost exactly doubled** by the normalization geometry, because the
normalizing frame and the gaze rotate in opposite senses and their effects
add. That amplification is why a small model imperfection produces a
large, clearly visible screen error.

### Why the existing correction does not fix it, and a correction to today's earlier conclusion

`HeadPoseCompensatedCalibrationModel` already carries
`face_center_x/y_normalized` as state features, and
`PoseConsistentRayCorrector` uses them too, so the machinery to correct a
translation-dependent error exists. Tested whether it actually works, by
fitting on the pose-benchmark's training pass and measuring the parallax
slope on the independent held-out pass (the same split the production gate
uses):

```
baseline |slope|: median 0.63 px/mm
refit    |slope|: median 0.71 px/mm
improved 5   worsened 8   unchanged 1
```

It does not reliably transfer. **This also corrects an error in an earlier
entry today**: I previously refit rejected pose-compensation candidates and
evaluated them on the session's own VALIDATION set, concluding the gate's
conservatism was justified. That test was measuring the wrong thing -- the
validation set is captured at a neutral head pose and cannot see
translation robustness at all. Re-tested here on the correct metric, the
conclusion happens to survive (the gate is still not the problem), but the
earlier evidence for it was not valid.

The deeper reason a single corrector struggles: `PersonalGazeRayCorrector`
fits a linear map on (pitch, yaw) and, per Finding 7, correctly needs gain
**>1** there to undo the appearance model's angular compression. The
translation response needs gain **<1**. One scalar map on gaze angle alone
cannot do both -- they are different degrees of freedom, and only a
corrector that conditions on the normalizing-frame rotation (equivalently,
face position) can separate them.

### Direct consequence for the requested automatic 3D geometry

This is the load-bearing finding for the user's actual request. The
automatic free-XYZ camera-position candidate is fitted from gaze
parallax, and gaze parallax is exactly the signal now shown to carry a
systematic ~28% over-response. That is a plausible, quantified explanation
for why the free-XYZ candidate disagreed with the measured mount by 20.1mm
in this session (and 32.1mm in the previous one) and keeps being rejected.

**Switching to fully automatic camera geometry today would very likely make
accuracy worse, not better**, because the fit would silently absorb the
model's translation error into a wrong camera position. The user's own
suggested ingredients -- known monitor size, known iris diameter, reliable
distance -- are the right ones precisely because they are pure image
measurements, independent of the gaze model's output; but the current
automatic XYZ path does not rest on those alone.

Correct order of work: fix (or explicitly model) the translation
over-response first, then automatic geometry becomes trustworthy.

### Verification

All read-only analysis over real recorded sessions (37 for the orientation
check, 14 with usable lateral-translation data). No production code
changed in this entry. Every negative result above is reported as such.

### Next

1. Design a corrector that conditions on the normalizing-frame rotation
   (or face position) so the gaze-angle gain and the head-translation gain
   are separate parameters rather than one conflated linear map. The
   ~14% normalized-frame over-response is consistent across 14/14
   sessions, which makes a population-level prior defensible here (it is a
   property of one fixed model, like lens distortion, not of the user) --
   unlike the per-user quantities that failed this test earlier.
2. Camera-orientation stability: 11.3-18.1 deg across sessions for a fixed
   mount. Since the camera does not move between sessions, persisting and
   averaging the estimate is legitimate, but needs a change-detection guard
   so a genuinely moved camera is not averaged into a stale value.
3. Only after (1): revisit fully-automatic camera XYZ, anchored on iris
   scale and monitor geometry rather than on gaze parallax.

## 2026-08-21 (continued 3) — shipped a fix for the translation defect, after the intended mechanism turned out to be wrong twice

### Correcting the previous entry's mechanism

The previous entry attributed the lateral-translation error to the CNN
over-responding by ~14% in its own normalized frame, "amplified 1.96x" by
the normalizing frame rotating the opposite way, and proposed a
population-level gain on the normalized-frame response. **Both the
mechanism and the proposed fix were wrong**, and the data said so:

1. Fitting a normalized-frame gain (`scripts/fit_normalized_gain.py`)
   produced per-session gains ranging 1.04-4.67 with large residuals, and
   wildly different values per step type (translation 1.005, rotation
   3.749). A single gain does not describe the defect. The rotation-step
   value is just the already-known yaw leakage restated. That regression
   also suffers attenuation bias from a noisy regressor, which the earlier
   `d/d(headX)` measurement avoided -- so the earlier *magnitude* stands,
   but the *gain framing* does not.

2. Writing a synthetic test of the proposed mechanism exposed a sign error
   in the underlying algebra: the claim rested on `gamma = alpha - beta`,
   i.e. that the normalized-frame yaw should swing hard under translation.
   Direct computation shows it barely moves. The correct relation is
   `d(gamma)/d(x) = 1/D_camera - 1/D_target` -- a *difference* of two
   nearly-equal reciprocals, not a sum -- which is near zero, not the
   -0.16 deg/mm the earlier entry assumed.

### The real mechanism, measured directly

Measured normalized-frame yaw response to head X on real recorded sessions
(14 sessions, lateral-translation steps only):

```
required by geometry: -0.00008 deg/mm   (i.e. invariant, as normalization intends)
actually produced   : -0.01892 deg/mm
beta (frame) rate   : +0.07932 deg/mm   (pure geometry, deg(1/distance))
```

**Normalization very nearly achieves what it is for**: geometry requires
the network's normalized-frame gaze to be *invariant* to pure head
translation. The checkpoint instead swings -0.019 deg/mm. That is not an
over-scaled real signal -- there is no real signal to scale -- it is
sensitivity the network should not have. Expressing a "gain" against a
near-zero denominator is meaningless, which is exactly why the gain fit
above misbehaved.

That residual passes into camera-space yaw, where it accounts for the
previously measured ~26% over-response and the -1.19 px/mm screen drift.
As a fraction of the required camera-frame response (-0.0793 deg/mm), it
is -0.019/-0.0793 = 24% -- consistent with the independently measured 1.26
ratio.

### The fix

`beta`, the camera->face-centre angle, advances at exactly `deg(1/distance)`
per mm of lateral travel (measured +0.079 deg/mm) and is computed from head
pose alone, never from the network. A spurious response linear in head
displacement is therefore equivalently linear in beta, so subtracting a
multiple of beta from camera-frame gaze yaw cancels it exactly.

Added `GazeConfig.face_angle_correction_gain` (default -0.30) and
`ETHXGazeEstimator._correct_face_angle_response`. Swept the constant on
real data (`scripts/test_face_angle_correction.py`):

```
gain      median |parallax slope|    sessions improved
 0.00 (off)        1.189 px/mm              --
-0.30              0.385 px/mm            11/14      <- shipped
```

**-68% residual drift.** The empirically optimal 0.30 sits close to the
0.24 predicted from the measured response ratio, which is a useful
independent check that the two measurements agree.

Why a shared constant rather than a per-session fit: this is a property of
one fixed checkpoint, not of a user -- the same argument that justified
treating lens distortion as persistent, and the opposite of the
per-user quantities (face shape, yaw slope) that failed cross-session
transfer earlier this week.

### Safety: the risk this creates, checked rather than assumed

The correction acts whenever beta moves, so if beta wandered while the head
was still it would inject noise into the tracker's normal operating
condition. Measured (`scripts/check_face_angle_static_safety.py`):

```
beta spread, head static: 0.12 deg (median)
beta spread, pose motion: 1.48 deg (median)   -> 12.7x
```

With a static head the correction reduces to a near-constant angular
offset, which the personal screen calibration absorbs entirely; the
residual it can inject is ~2.0 px (1 sigma), against the ~48 px of drift it
removes at 40mm of ordinary head motion.

### `raw_ray` preserved deliberately

The estimator now sets `raw_ray`/`raw_vector_3d` to the *uncorrected*
network output. Without that, the first downstream corrector's
`raw_ray=gaze.raw_ray or gaze.ray` would have captured the corrected ray
and silently redefined "RAW" in every saved bundle -- the same trap the
2026-08-19 pre-smoothing entry refused to walk into. Recordings and every
diagnostic in `scripts/` therefore keep measuring the untouched model.

### Verification

368 tests pass (7 new), `ruff check`/`format` clean. The new tests cover
the identity case at beta=0, the off switch, the exact `gain * beta`
relation, pitch/norm preservation, non-physical face depths, the geometric
invariance premise the whole design rests on, and an end-to-end physics
test that injects the real defect and requires the correction to remove
>90% of the resulting screen drift. That last test also pins the shipped
sign: cancellation requires the gain to equal the spurious coefficient.

**Not yet live-validated.** Every number above comes from replaying
recorded rays offline; the correction changes what the network's output
feeds into, so its effect on a full fitted pipeline needs a fresh
calibration + benchmark to confirm. Rollback is a single config value.

### Next

1. Live: fresh calibration + 25-point benchmark. Expect improved
   translation robustness (`translation_left/right_error_px`) with static
   accuracy unchanged; if static accuracy degrades, set
   `face_angle_correction_gain = 0.0`.
2. The pitch axis was left uncorrected -- the same measurement found it
   neither consistent in sign nor comparable in size across sessions.
3. Automatic camera geometry remains blocked on this: the free-XYZ fit
   consumes gaze parallax, and only once this correction is confirmed live
   does that signal become clean enough to trust for geometry.

## 2026-08-21 (continued 4) — offline follow-up: full-pipeline validation of the translation fix, a smaller Y-axis analog, a new Z-axis (depth) defect, and camera-orientation instability characterized

User could not run a fresh live calibration; continued checking everything
possible on already-recorded data.

### Full-pipeline retest of the face-angle correction: positive, modest

Everything shipped in the previous entry tested the RAW ray directly. This
retest fits an actual calibration model on top: a standalone 2nd-order
polynomial (raw ray/monitor intersection -> target), fit once on
uncorrected training rays and once on training rays with the shipped
correction (`gain=-0.30`) applied, evaluated on each session's own
held-out validation set and, where available, the same-sitting independent
benchmark. (Not the production `CalibrationModel` classes -- those consume
a 540-feature vector, and correctly threading one corrected feature slot
through that pipeline without introducing an unrelated bug was judged
higher-risk than a standalone fit that tests the same physical claim.)

```
validation (18 sessions, mostly near-neutral pose): 45.2 -> 45.6px (+0.8%), 12/18 improved
same-sitting benchmark (5 sessions, real pose variety): 75.7 -> 74.1px (-2.0%), 4/5 improved
```

Matches the safety argument from the previous entry: static/near-neutral
accuracy is unaffected, independent data with real head motion improves
modestly. The benchmark improvement is smaller than the 68% raw-slope
reduction would suggest, plausibly because (a) this simplified polynomial
model doesn't include the pose-compensation layer that the real pipeline
has, which can absorb/compete with some of the same signal, and (b) only 5
sessions have a matched benchmark to test on. Directionally consistent,
not yet a large, independently proven win -- live verification remains the
real test.

### Origin-based beta is a validated proxy for face-center beta

Benchmark bundles don't store raw head-pose rotation/translation vectors,
only the gaze ray's own origin (which is eye_center, per
`ethxgaze.py`'s `ray=GazeRay(origin=eye_center, ...)`). Checked whether
`atan2(origin_x, origin_z)` can substitute for the exact
face-center-based beta used in the shipped fix, using the pose-benchmark
data where both are available: slope ratio (proxy/true) 0.984-0.999
across 14 sessions, absolute offset -0.03+/-0.03 deg. Close enough to use
uniformly across training/validation/benchmark data for any future offline
work that needs beta but only has the ray's origin.

### Y axis (vertical translation): a real but much smaller analog

Same shift-up/shift-down protocol, same methodology as the X-axis
finding:

```
RAW screen-y slope: median +0.361 px/mm, 12/14 positive
```

Real and consistent, but ~3.3x smaller than the X-axis slope was before
its fix (1.19 px/mm) and opposite in sign convention (point moves *with*
the head, not against it). This matches the pattern established at the
very start of this investigation (the user's own first observation this
week: "движениях головы по x y и поворотам головы верх вниз точка вообще
почти не двигается... а вот повороты влево вправо еще есть небольшое
отклонение") and the whole week's recurring finding that pitch/vertical
effects are consistently weaker and noisier than yaw/horizontal ones. Not
pursued further today -- smaller magnitude, and rushing a same-day second
axis correction without the same verification rigor (a synthetic physics
test already caught two of my own mechanism errors on the X axis) is a
worse trade than doing it properly next.

### Z axis (depth, near/far): a new, well-evidenced, previously-unexplained defect

```
RAW |screen error| slope vs depth: median 1.236 px/mm, 14/14 sessions same magnitude order (0.34-1.93)
```

This is a real, consistent, substantial finding -- **and it directly
explains the "near/far translation drift (+29/+36px)" item that has sat
open and uninvestigated since a much earlier entry.** At the ~25-30mm
typical near/far excursion in a real capture, 1.236 px/mm predicts
~31-37px of drift, matching that old measurement closely.

Mechanism not yet isolated. Depth translation is geometrically different
from lateral translation: it changes distance, not primarily angle, so
the X-axis "beta invariance" argument does not directly transfer. Tried
one candidate mechanism -- a mismatch between `GazeConfig.
normalized_distance_mm` (600mm, the distance the perspective-normalization
warp assumes) and the real working distance (~700-800mm in every recorded
session) -- by comparing pooled RAW error at "near" vs "far" vs "center"
steps. The pooled comparison was too confounded by each session's own
baseline bias to be conclusive (this is exactly the reason the X-axis
finding used a per-session slope regression rather than pooled absolute
error, and that discipline should apply here too rather than
over-reading a quick pooled check). Flagging the distance-mismatch
hypothesis as a specific, testable next step rather than concluding
anything about it yet.

### Camera-orientation instability: characterized, no drift, averaging is a legitimate mitigation

Follow-up on the entry-before-last's flag (11.3-18.1 deg across sessions
for a physically fixed camera). Restricted to the 18 sessions using the
same real extrinsics source (`measured-mount+automatic-screen-facing-
orientation[-approximate-optics]`, confidence 0.52-0.72, 607-703
observations each) to avoid mixing in sessions where a different/fallback
method ran:

```
pitch: median 15.44 deg, std 1.38 deg, range [11.31, 18.07]
```

Checked whether the deviation correlates with confidence, residual, or
observation count -- weak on all three (|r| < 0.35), so this doesn't look
like a data-quality-gated effect. Checked for a monotonic trend across
session dates -- none visible; the values scatter around a stable centre
with one outlier (11.31 deg on 2026-08-20 09:19, not distinguished by any
of the checked covariates). This pattern (bounded, non-drifting scatter
around a stable value) is consistent with genuine per-session measurement
noise in `_screen_facing_head_rotation` around a real, stable physical
tilt -- not a symptom of the camera actually moving.

Because the camera does not move between sessions, persisting a robust
average of this estimate (rather than trusting each fresh session's own
noisy value) is legitimate here, unlike the per-user quantities (face
shape, yaw-leakage slope) that failed this same argument earlier in the
week. At ~58px per degree of pitch error at typical working distance, the
1.38 deg session-to-session std is a real, sizeable contributor to overall
run-to-run instability (Finding 1, 2026-08-19) on its own. Not implemented
today -- this is a genuine architectural addition (persistent cross-session
state, plus a change-detection guard so a camera that really did move
is not blended into a stale average) rather than a parameter tweak, and
deserves its own design pass rather than a same-session addition.

### Verification

All read-only analysis; no production code changed in this entry (the
face-angle-correction fix itself was already shipped in the previous
entry). New diagnostic scripts added: `check_beta_proxy_accuracy.py`,
`check_full_pipeline_retest.py`, `check_yz_axis_defect.py`.

### Next, re-ranked

1. **Live verification of the shipped X-axis fix** remains the highest-value
   next step once a calibration is possible -- everything above is
   offline evidence, consistently positive but not a substitute for it.
2. **Z-axis (depth) defect**: isolate the mechanism properly (test the
   normalized_distance_mm mismatch hypothesis with a per-session slope
   regression, matching the X-axis discipline, not a pooled comparison)
   before proposing a fix. Comparable in measured magnitude to what the
   X-axis fix just addressed.
3. Y-axis analog: smaller, lower priority, same-family fix once the
   Z-axis work establishes a repeatable process for this class of defect.
4. Camera-orientation cross-session averaging: a real, quantified,
   1.38-degree-std opportunity, but needs its own design (persistence
   location, change-detection guard) rather than a quick patch.

## 2026-08-21 (continued 5) — retracting the "new Z-axis defect" claim: it is not separable from the Y-axis defect with the current capture protocol

### What the previous entry got wrong

The previous entry reported a "new, well-evidenced" Z-axis (depth) defect
(14/14 sessions, median 1.236 px/mm) from a pooled |screen error| vs depth
regression on the near/far pose-benchmark steps, and explicitly flagged
the pooled-comparison confound as a reason not to trust a quick check --
but did not follow through and apply the same per-session-regression
discipline that made the X-axis finding trustworthy. Doing that now
overturns the claim.

### Per-session regression, done properly

Regressed RAW error_x and error_y separately against eye distance
(norm of the ray origin) within each session, on the near/far/centre
steps only:

```
error_x vs distance: median -0.164 px/mm  (2 positive / 12 negative -- small, near coin flip)
error_y vs distance: median +1.122 px/mm  (13 positive / 1 negative -- looked like a strong, real effect)
```

The Y-dominance immediately looked suspicious given the camera's ~15 deg
pitch: leaning toward/away from the screen with a tilted camera plausibly
moves the head vertically in camera coordinates too, not purely in depth.

### The confound, confirmed directly

```
corr(distance, head_y) during near/far: median ~0.9, range [0.55, 0.99] across 14 sessions
```

Very strong. Multiple regression of error_y on distance AND head_y
together:

```
distance coefficient, head_y NOT controlled: median +1.122 px/mm (13/14 positive)
distance coefficient, head_y controlled    : median +0.364 px/mm (8/14 positive -- collapses to a coin flip)
```

Controlling for head_y drops the coefficient 68% and destroys the sign
consistency the whole "this is real" argument rested on. This is the
classic multicollinearity signature (compare to the X-axis check, where
controlling for yaw left the head-X coefficient's sign and magnitude
essentially unchanged -- the two cases look identical in setup but landed
on opposite conclusions, which is exactly why the per-session discipline
matters more than the setup superficially looking the same).

### Tried to use the Y-axis defect as a clean reference instead -- also confounded

Hoped to residualize using the independently-measured Y-axis slope
(+0.36 px/mm, from the dedicated shift-up/shift-down steps) as a trusted
anchor. Checked whether THAT protocol is itself clean:

```
corr(head_y, distance) during shift-up/shift-down: median ~-0.7, range [-0.19, -0.89]
```

Also substantially confounded, in the opposite direction. Leaning the
head up/down evidently also changes distance to the camera in this
capture, plausibly because the pivot point of a real head tilt is not
the camera's optical centre. Neither guided-motion step in the current
protocol isolates its named axis cleanly enough to separate a Y-specific
effect from a Z-specific one.

### Honest conclusion

**There is a real, consistent, sizeable systematic error during both the
near/far and shift-up/shift-down pose-benchmark steps** (~1-1.9 px per mm
of the dominant coupled motion, same sign in the large majority of
sessions for each protocol) **but it cannot be cleanly attributed to depth
specifically, vertical position specifically, or some combination, using
data already recorded.** The "new Z-axis defect" and, to a lesser extent,
the "Y-axis analog" from two entries ago should both be read as "a real
combined vertical/depth effect exists, decomposition unresolved" rather
than as two separately confirmed, independent findings.

This does **not** affect the shipped X-axis (lateral translation) fix: that
finding's own yaw-confound check used a much weaker correlation
(median |corr(head_x, yaw)| well under the 0.55-0.99 seen here) and left
the coefficient's sign and magnitude essentially unchanged, and the fix
was separately validated through an actual full-pipeline refit-and-test on
independent benchmark data (previous entry: -2.0% median benchmark error).
Both are real, independent pieces of evidence the Y/Z case does not have.

### Why this happened, and what it says about the capture protocol

Both entries this session skipped straight to a plausible-looking
per-session slope and treated cross-session sign consistency as
sufficient proof, the same bar that worked for X. It is necessary but not
sufficient: X also needed (and got) a confound check against the one
other large, established effect (yaw leakage) before being trusted, and
that check happened to come back clean. It should have been standard
practice for every new per-session-slope finding, not applied
inconsistently. A related, distinct issue: `PoseRobustnessSession`'s
guided-motion steps are labelled as if they isolate single axes
(`shift-up`, `near`, ...), but in practice human motion coupled with a
tilted camera mount does not decompose along those labels the way the
names imply -- this is a real property of the current protocol, not just
an analysis oversight, and would need deliberately decorrelated capture
positions (not just "near" and "far" as if pure depth) to resolve with
live data.

### Verification

Read-only analysis; no production code changed. New scripts:
`check_depth_defect_mechanism.py`, `check_depth_vs_heady_confound.py`.

### Next

1. The combined Y/Z effect remains real and worth fixing eventually, but
   needs either (a) a redesigned capture protocol with deliberately
   decorrelated distance/vertical-position combinations, or (b) enough
   pooled sessions with varying head_y/distance correlation signs that a
   population-level regression could separate the two despite per-session
   confounding -- neither attempted here.
2. Live verification of the shipped X-axis fix remains the top item once
   a calibration is possible; unaffected by this retraction.
3. Camera-orientation cross-session averaging idea from two entries ago
   stands unchanged.

## 2026-08-21 (continued 6) — the Y/Z retraction resolved: same defect, same mechanism, on the pitch axis; fix shipped

### Where the previous entry's retraction left off

The immediately preceding entry retracted the "new Z-axis defect" claim
after finding that neither guided-motion protocol (near/far, shift-up/
shift-down) isolates its named axis cleanly -- both show strong
distance<->head_y coupling (|corr| mostly 0.5-0.99). It left the combined
vertical/depth effect as "real, unresolved decomposition" and suggested
either a redesigned capture protocol or a population-level regression as
possible next steps.

### The direct pitch analog of beta_yaw resolves it

The shipped yaw fix used `beta_yaw = atan2(face_x, face_z)` -- the exact
geometric angle of the eye position relative to the camera axis, which
combines lateral position and depth the way normalization geometry
actually does. The natural pitch analog is
`beta_pitch = atan2(-face_y, face_z)`, which combines vertical position
and depth the same way. Tested it directly instead of continuing to treat
head_y and distance as separate linear terms:

```
per-session beta_pitch slope: 14/14 sessions same sign (median -13.59 px/deg)
pooled (per-session-intercept) regression: R^2 = 0.910
leave-one-session-out stability: range [-13.78, -12.51], std 0.30 (2.3% of the coefficient)
```

This is a materially cleaner result than the two-predictor (distance,
head_y) model managed within any single session, and it is the correct
generalization to test: the earlier attempts were fitting an approximation
(a linear combination of two confounded terms) when the exact geometric
combination was available and was, in retrospect, the obvious next thing
to try given the yaw fix's own structure. **The Y-axis and Z-axis findings
from two entries ago are the same single defect, on the pitch axis,
observed through two different (confounded) guided-motion protocols.**

### Fix, validated the same way as yaw

Swept the pitch-correction gain on real data (`test_pitch_angle_correction.py`,
same methodology as the yaw sweep -- judged on both the targeted slope and
RAW screen error):

```
gain=0.00 (off): median |slope| 13.590 px/deg
gain=+0.27     : median |slope|  2.610 px/deg  (-81%), 13/14 sessions improved, RAW error unaffected
```

An 81% reduction, larger than yaw's 68%.

**Safety margin is smaller than yaw's.** beta_pitch's motion/static ratio
is 4.4x (0.30 deg static spread vs 1.31 deg under deliberate motion),
against beta_yaw's 12.7x. Static-head injected noise: median 4.5px (1
sigma), versus yaw's 2.0px. Still a clearly favourable trade (removes
~11 px/deg against real head motion for ~4.5px of static risk), but this
is flagged explicitly rather than assumed comparable to yaw's much larger
margin -- worth watching static accuracy specifically once live.

### Implementation

Added `GazeConfig.face_pitch_correction_gain` (default 0.27) and extended
`ETHXGazeEstimator._correct_face_angle_response` to apply the pitch
rotation (about the camera X axis) after the existing yaw rotation (about
Y), both driven by the same `face_center` already computed for
normalization -- no new inputs needed. Verified the composition does not
interact badly on real data (`check_joint_correction_effect.py`): applying
both together reproduces each axis's own isolated result almost exactly
(X: 1.19 -> 0.39 px/mm, 11/14 improved; Y: 13.59 -> 2.62 px/deg, 13/14
improved -- both match the single-axis sweeps to within rounding).

Six new tests in `tests/test_face_angle_correction.py` mirror the yaw
tests: identity at beta_pitch=0, exact `gain * beta_pitch` rotation
(sign confirmed against the actual rotation matrix rather than derived
by hand, after that exact hand-derivation was wrong on the first attempt
-- caught by running the test, not by re-deriving more carefully), yaw/norm
preservation, a composition test that both gains active together do not
interfere, and a full physics test that injects the real defect (this time
as a combination of vertical and depth offsets, matching what real
captures actually show) and requires >90% of the resulting drift removed.
373 tests pass total (6 new), `ruff check`/`format` clean.

### Verification

All read-only analysis plus the two config/estimator edits already
described. Not yet live-validated -- same caveat as the yaw fix.
Rollback is `face_pitch_correction_gain = 0.0`.

### Next

1. Live verification of both corrections together is now the single
   highest-value next step -- unchanged in priority, now covering two
   axes instead of one.
2. Given the smaller safety margin, if static accuracy regresses live,
   try a reduced pitch gain before disabling it outright (the sweep curve
   was smooth, not a cliff -- e.g. gain=0.19 already achieves most of the
   benefit at a lower magnitude, see the swept table).
3. Camera-orientation cross-session averaging idea stands unchanged from
   two entries ago.

## 2026-08-21 (continued 7) — the real lever was model-selection reliability, not another angular correction: found, tested, and fixed

### Reframing after live feedback

User reported live results are stagnant or worsening despite a full day of
angular-correction work, and asked for a genuinely large improvement,
found autonomously. Stepped back from further px/degree tuning and looked
at the largest, most consistent unexplained number in every session
analyzed today: the in-session-validation-to-independent-benchmark
ratio, routinely 1.2x-2.4x and occasionally much worse (one live session
this evening: candidate check regressed from 53px to 140-306px and was
correctly rolled back). That gap is an order of magnitude larger than
anything the yaw/pitch corrections address.

### Ruled out two plausible mechanisms first, on real data

1. **Appearance-embedding models (`ray-appearance-*`) drift with
   session-specific lighting/expression more than purely geometric models
   (`ray-local`/`ray-affine`) -- hypothesis, tested, REFUTED.**
   `check_appearance_vs_geometric_transfer.py`, 11 sessions with a
   same-sitting benchmark: DenseAppearanceCalibrationModel median transfer
   ratio 1.43x vs PhysicalRayCalibrationModel 1.68-1.74x. If anything
   appearance-based models transfer *better*, not worse.

2. **The small validation holdout (7-9 points) is not powerful enough,
   so k-fold cross-validation on the ~1000-frame training set would
   pick the true-best family more reliably -- hypothesis, tested,
   REFUTED.** `check_kfold_selection_fix.py`: CV-based selection matched
   the true best-on-benchmark family only 2/12 times (worse than the
   holdout's own 3/12), mean regret 10.7% (worse than holdout's 9.6%).
   More in-session data does not help, because the problem is not
   insufficient sample size within one sitting -- it is that no amount of
   same-session data predicts a different sitting's outcome for these
   flexible model families.

### The actual finding: model-family selection is close to random

`check_model_selection_reliability.py`: refit all six candidate families
(`ray-affine`, `ray-local`, `ray-local-flex`, `ray-local-dense`,
`ray-appearance-12`, `ray-appearance-20`) from real training data across
12 sessions with a same-sitting benchmark, and compared the family the
live selection process would pick (using the small holdout) against
whichever family actually scored best on the true independent benchmark.

```
holdout's pick matched the true best-on-benchmark family:  3 / 12  (25%)
regret from trusting the holdout's pick: median +1.3%, mean +9.6%
worst cases: +35.4%, +26.9%, +18.5%, +17.8%, +14.4%
```

The selection process the live app runs today is barely better than a
coin flip at choosing the family that will actually generalize, and in
roughly half of sessions the cost of that miss is material (>10%).

### Why: no in-session split predicts out-of-session performance for these families

This is the more important, structural insight, not just "the holdout is
small". k-fold CV on ~1000 in-session frames does not fix it either --
whatever makes one family generalize better than another to a fresh
sitting (lighting shift, posture drift, timing) is by definition invisible
to any split of that same sitting's own data. No amount of in-session
validation, however sophisticated, can substitute for genuine
cross-session evidence.

### The fix: shrink the selection toward a population-level default, don't hardcode it

`check_fixed_family_policy.py`: leave-one-session-out (never using a
session's own outcome to pick its family), the single most common
true-best family, `ray-appearance-20`, was the actual best answer in 6/12
sessions (50%) and close in the rest. Always picking it fixed would drop
mean regret from 9.6% to 2.4% -- but hardcoding one family for every
user/camera would repeat exactly the single-user overfitting this
project's rules exist to prevent; all 12 sessions are one person, one
camera.

`check_selection_prior_penalty.py` tested the middle ground instead: add a
fixed score penalty to every family EXCEPT the favoured default before
comparing holdout scores, so a family can still win if it is genuinely,
clearly better, but a marginal (likely noise) apparent edge no longer
causes a switch:

```
penalty     mean regret   median regret   matched true best
0px (today)     9.6%           1.3%             5/12
15-20px         1.9%           0.0%             7/12
```

Shrinkage beats BOTH the unregularized holdout (9.6% -> 1.9%, a ~5x
reduction) AND the hardcoded-always-appearance-20 policy (2.4% -> 1.9%,
better because it still lets a real difference win) -- exactly the
theoretically expected result of a bias/variance trade done right.

### Implementation

`select_model_on_independent_holdout` (`holdout_selection.py`) gained two
parameters, `shrinkage_favored_family` (default `"ray-appearance-20"`) and
`shrinkage_px` (default `15.0`), applied only at the final comparison --
`HoldoutSelection.score` itself stays an unshrunk, honest quality
measurement; only the pick is regularized. Both call sites in
`calibration_dialog.py` (initial selection and the post-adaptive
reselection) automatically inherit the new default since neither passes
these arguments explicitly. `shrinkage_favored_family=None` or
`shrinkage_px=0.0` recovers the exact previous behaviour.

Extensively documented in the module that this default is measured on ONE
user/camera and is a starting point to re-measure, not a permanent
architectural decision -- both are parameters specifically so updating
them later is a one-line change.

### Verification

376 tests pass (3 new: shrinkage keeps the favoured family inside the
margin, a clearly-better challenger still wins outside it, and
`shrinkage_favored_family=None` recovers the exact old choice). One
unrelated timing test (`test_model_selection_completes_under_one_second...`)
failed once under the heavy CPU load from today's analysis scripts and
passed cleanly in isolation immediately after -- confirmed flaky, not
caused by this change. `ruff check`/`format` clean.

**Not yet live-validated** -- same caveat as every other fix landed today.
This one is lower-risk than the angular corrections in one respect (it
can only ever choose among families that already exist and are already
individually validated; the worst case is picking a slightly-suboptimal
existing family, not introducing a new failure mode) but the
single-user evidence base means the *magnitude* (15px, the favoured name)
specifically needs revisiting as more sessions/users accumulate.

### Next

1. Live verification: does reported model-selection now feel less erratic
   session to session? The `model_selection_note` text already surfaces
   which family was picked -- worth checking it stabilizes.
2. As more users/cameras are tested, re-run
   `check_model_selection_reliability.py` and `check_fixed_family_policy.py`
   against the growing dataset and adjust `shrinkage_favored_family`/
   `shrinkage_px` from measurement, not assumption.
3. The deeper open question this surfaces -- WHY no in-session metric
   predicts cross-session performance for these families -- is not
   resolved, only worked around. If a future session affords it, worth
   its own investigation (candidate: the 250-300ms temporal noise
   correlation already documented, Finding 9, could mean any single
   sitting's "holdout" and "training" data are both drawn from the same
   short-timescale correlated noise process, so they agree with each
   other far more than either agrees with a fresh sitting).

## 2026-08-22 — two silent switch-offs found: the entire head-motion correction stack was being discarded every session

### Context

User reported, from live use: the head pitch readout shows -14.8 deg with
the head level, benchmarks look acceptable on a still head, but in ordinary
use the gaze point sits "significantly above or below" where they are
looking. Starting point was the calibration report of session
`calibration-20260822-160411-907696`: static holdout 32 px median, but
`pose_left_error_px` 398, `pose_down_error_px` 209, `pose_max_drift_px` 376,
and the note "Head-movement refinement skipped because the up/down or
left/right motion direction could not be confirmed."

### Finding 1 — the pitch readout was right, and in the wrong frame

`camera_rotation_deg` for this setup is (+0.4, +14.9, -2.4) with the lens
measured 168 mm below screen centre: the camera is aimed up at the face, so
solvePnP reports an upright user as -14.9 deg of pitch relative to the
*lens*. Composing the measured camera rotation with the measured head
rotation gives (yaw +0.3, pitch +1.0, roll +0.3) deg, i.e. exactly the
"about zero" the user expected. Every internal consumer -- ETH-XGaze
normalization, the feature vector, both pose corrections -- needs the
camera-frame value, so only the readout was converted
(`head_rotation_camera_to_monitor`, display only).

### Finding 2 — the motion-direction confirmation cannot succeed on a correct session

The pose stage locks the numeric sign of "left"/"up" from whatever the user
actually did, then asks "right"/"down" to confirm by moving the opposite
way. Confirmation counted *consecutive wrong-signed frames* and declared a
conflict at 5 of them (0.17 s at 30 Hz). But the instruction spanning both
legs is presented once and reads "Slowly turn left, right, left, then right
once more" -- so during the "right" leg the user genuinely dwells at the
left extreme, and the leg additionally begins with the head still parked
there (the intra-manoeuvre settle window is 0.20 s). A user following the
instruction produces exactly the evidence the check treats as proof of
confusion.

This was diagnosed once before (2026-08-20) and treated by raising the run
length from 3 to 5. That could not have worked: the failure is structural,
not a threshold. The flag's only consequence is `_decide_pose_refinement`
skipping the entire head-motion correction.

Confirmation now turns on whether the leg ever reaches the opposite
excursion at all. Reaching it once settles the axis permanently; a conflict
needs sustained evidence of sitting at the locked leg's extreme having never
reached the opposite one. The flag is derived from those two counters rather
than latched, so a late genuine excursion clears it.

**Measured effect.** `scripts/check_pose_gate_after_conflict_fix.py` replays
the live decision (per-gain cross-pass safety, then the stricter final
both-passes re-check) over 17 recorded sessions. The correction is applied
in 16 of them. Worst head-direction error, median over sessions: 342 -> 142
px. On the user's own latest session: 398 -> 89 px, with the static holdout
essentially unchanged (32.4 -> 34.1 px).

### Finding 3 — where the leak actually lives, measured in the network's own output space

ETH-XGaze normalization aims the virtual camera at the face centre, so
rotating the head about the neck barely moves that direction: for a held
centre target, the gaze direction the geometry requires *in the normalized
frame* is constant to within +-0.1 deg across the whole manoeuvre. Any
change in the network's normalized output is therefore its own error, with
no calibration model or screen projection in between.
`scripts/check_normalized_output_vs_head_pitch.py`, pooled over 17 sessions:

```
head angle bin      [-30,-9) [-9,-5) [-5,-2) [-2,+2) [+2,+5) [+5,+9) [+9,+30)
pitch err vs pitch     +4.04   +3.56   +1.70   +0.01   +0.65   +2.70   +2.82
yaw   err vs yaw       +6.02   +1.88   +0.44   +0.00   -0.45   -1.78   -4.25
geometry requires      +0.08   -0.02   +0.00   -0.00   +0.00   +0.02   +0.14
```

Two distinct defects. Yaw is odd and close to linear (roughly -0.33 deg of
gaze per degree of head yaw): a gain mismatch. **Pitch is even**: tilting up
and tilting down both push the reported gaze up, by up to 4 deg. That is
worth ~200 px on this display and is not removable by any purely linear
correction -- fortunately both pose correctors already use a two-sided
piecewise-linear basis.

Per-leg medians separate rotation from motion: the translation legs move the
head just as far and shift the network output by under 1.2 deg, against
+3.2/+2.6 deg for the tilt legs and -3.2/+3.8 deg for the turn legs. So this
is head *rotation*, not motion blur or the head simply being off-centre.

The even pitch response also explains the user's actual complaint better
than anything else measured: sitting down at a slightly different head pitch
than during calibration produces a persistent vertical offset in exactly the
"significantly above or below" form reported, while a still head at the
calibrated pose benchmarks fine.

### Finding 4 — the appearance mapper leaks 2.6x more head pose, and selection never looks at that axis

`scripts/check_family_head_motion_leak.py`, medians over 17 sessions:

```
family                   static  head-motion  after pose fix
ray-affine                 43.7          133             118
ray-local                  43.5          133             116
ray-local-flex             43.7          133             114
ray-local-dense            43.4          133             114
ray-appearance-12          45.8          365             110
ray-appearance-20          44.2          342              99
```

The appearance families re-learn a pose-dependent mapping through the
512-value ResNet representation, which encodes head pose as well as gaze.
Model selection scores only static holdout accuracy (plus, since
2026-08-21, a shrinkage prior toward `ray-appearance-20`), so this axis is
invisible to it -- and the shrinkage default was landing the app on the
family with 2.6x the leak while the correction for that leak was switched
off. The combination shipped for the last few sessions was the worst
available one.

Two follow-ups were tested and did **not** support changing the default:

* `scripts/check_family_transfer_vs_head_pose.py` -- on the genuinely
  independent 25-point benchmark (off-centre gaze, separate sitting)
  `ray-appearance-20` is the *best* family, 71.1 px median against 82-84 px
  for the geometric ones, despite a worse transfer ratio. The head-pose
  shift between the two sittings is small (median 0.8 deg), so its extra
  leakage does not get exercised there.
* After the head-motion correction is applied, `ray-appearance-20` is also
  the best on the head-motion axis (99 px against 114-118 px), because the
  correction removes a leak that is large but highly reproducible.

So the default stands, and Finding 2's fix is what makes it safe. Worth
re-measuring if the shrinkage default is ever revisited.

### Finding 5 — ray-level stabilization: relaxation tried, measured, reverted

`PoseConsistentRayCorrector` corrects camera-space gaze angles as a function
of head pose, which is where Finding 3 says the defect lives, and it should
generalize across the screen in a way a screen-pixel offset fitted at the
centre cannot. It is refused on every recent session.
`scripts/check_ray_stabilization_gate.py` attributes that precisely: the two
release ceilings (`_POSE_P95_LIMIT_PX` 180, `_POSE_STAGE_LIMIT_PX` 140) are
applied to the candidate absolutely, so on the latest session a
cross-validated reduction of the worst-stage leak from 321 px to 139 px was
refused for exceeding 140 px -- which keeps the 321 px.

Making the ceilings `max(limit, uncorrected)` admits the stage on the 7
sessions with large leaks and cuts this stage's own centre-ray metric by
50-70%. End-to-end replay (`scripts/check_full_stabilization_replay.py`)
does not support it: over 17 sessions, median final head-direction error 137
px with the stage against 142 px without, median static holdout 33.8 against
34.1 px. Better on three sessions, worse on three, including one leaving 342
px against 142 px without, because the screen-level refinement that runs
afterwards then fails its own bidirectional gate. Reverted.

**Caveat, recorded deliberately**: the pose stage only ever holds a centre
target, so this comparison is measured exactly where the screen-space
correction is fitted and therefore favours it. The ray-level correction is
the one that should generalize to off-centre gaze, and no recorded data can
measure that. This is "not demonstrated", not "disproved". Deciding it
properly needs a capture protocol with deliberate head motion at *several*
screen targets, which does not exist yet.

Kept from that work: the gate clause is extracted as
`pose_consistency.stabilization_is_safe` with four tests pinning both the
absolute behaviour and the exact input the relative form would admit; and
the stage gained a spatial safety check it never had -- it re-expresses
every spatial sample through the corrected ray and refits the screen mapper,
so it can move static accuracy freely, and only held-centre motion metrics
were being consulted. `_stabilized_holdout_metrics` now replays that refit
against the not-yet-consumed holdout under the same bounded tolerance the
head-movement refinement already uses.

### Verification

383 tests pass (7 new: 3 for the confirmation semantics, 4 for the
stabilization gate, 1 for the five-state pose-model serialization that a
real session now actually produces). `ruff check`/`format` clean. All
analysis is offline replay of recorded numeric runs; no live camera session
has yet run against these changes.

### Next

1. Live verification of Finding 2 is the single highest-value next step: the
   calibration report should now say head-movement refinement was applied,
   with `pose_*_error_px` in the 50-150 px range instead of 200-400.
2. A capture protocol with deliberate head motion at several screen targets
   would settle Finding 5 and would also test whether the even pitch defect
   of Finding 3 is gaze-independent (a fixed function of head pose) or
   shrinkage-like (proportional to the distance from the training-set mean
   gaze). Those two have different right answers for where the correction
   belongs.
3. Finding 3's yaw term is odd and nearly linear with a consistent
   coefficient across all 17 sessions, which makes it a candidate for a
   checkpoint-level constant like `face_angle_correction_gain` rather than a
   per-session fit. Not attempted here: it cannot be separated from a
   behavioural explanation (imperfect fixation during a head turn) with
   held-centre data alone.

## 2026-08-22 (continued) — the benchmark pair was measuring two different things, and only one of them resembles ordinary use

### Finding 6 — the second run of every pair is a head-motion test in disguise

Looking for what still explained the user's "the point sits significantly
above or below in ordinary use" after Finding 2's fix, the head pose
recorded during each benchmark run turned out to be the discriminating
variable, and it is not remotely comparable between the two runs of a pair:

```
run (same sitting, minutes apart)   head-yaw 5-95 spread   corr(head yaw, target x)
first  (standard grid)                       0.4-0.9 deg              -0.05 .. -0.86
second (shifted confirmation)               12  -27  deg              -0.81 .. -0.98
```

During the first run the user holds still. During the second they turn
their head to follow the targets, almost perfectly linearly in target x.
That is not misbehaviour, it is ordinary eye-head coordination: a 27-inch
display at 700 mm spans +-23 deg horizontally, past where people stop
moving only their eyes.

Two consequences.

First, the long-running puzzle of "the shifted confirmation always
regresses" (2026-08-14 onward, repeatedly attributed to overfitting of the
dense refinement) has a much simpler explanation. With a measured 25 px/deg
yaw leak in the RAW ray, 8 deg of head turn is 200 px, which is the entire
gap. The confirmation grid is not harder; it is measured under head motion.

Second, and more useful: this is the missing off-centre head-motion test
the previous entry's Finding 5 said did not exist. The pose stage only ever
holds a centre target, so nothing could distinguish a screen-space
correction fitted at centre from a ray-space one that should generalize.
The confirmation runs can.

### The answer that test gives

`scripts/check_head_following_benchmark.py`, medians over the seven
recorded pairs, models fitted only from the calibration session:

```
                   still head        head-following
uncorrected          41 /  80 px       110 / 252 px
screen-space         42 /  78 px        68 / 180 px
ray-space            41 /  79 px        90 / 233 px
```

The screen-space correction wins at off-centre targets too, which is the
opposite of what the geometry argued for and settles Finding 5's caveat
against the ray-space stage. The ceiling relaxation stays reverted.

It also directly answers the user's complaint: ordinary use is the
head-following column, and it was 110 px (2.1 deg) with the correction
switched off.

### Finding 7 — two changes the new test justified

**Refit the accepted correction on both passes.** Which gain, and whether
to correct at all, are still decided entirely cross-pass. Only the final
coefficients are refit -- the same "lock the choice on the holdout, then
refit on every labelled point" step `_reselect_screen_model_after_ray_
update` already performs for the screen model. Worth 81 -> 68 px with head
motion and 53 -> 48 px on a still head. The single-pass model stays the
fallback when the refit does not reproduce the cross-pass result.

**Require a minimum measured leak of 35 mm before fitting anything.** Below
that the correction has no signal worth fitting and only contributes its
own variance: the single recorded session under the bar (118 px of drift,
about 27 mm) was also the only one where the fitted correction made things
worse -- 41 -> 72 px on a still head and 52 -> 65 px on a moving one --
while every session above the bar improved. Two alternative, more
self-calibrating formulations were tried first and both failed to separate
that session from the healthy ones: cross-pass agreement of the measured
leak (it was the *highest* of all 17 at 0.98) and a signal-to-noise ratio
built from the two passes' disagreement (3.06, squarely mid-pack). The
discriminating quantity really is the absolute size of the leak. Thin
evidence for the exact value; documented as a parameter to re-measure.

With both in place, and with every live gate applied:

```
head-following   110 -> 68 px median, 252 -> 180 px P95
still head        41 -> 42 px median,  80 ->  78 px P95
```

### Finding 8 — the shrinkage default survives the new test

The previous entry noted that `ray-appearance-20` carries 2.6x the
head-pose leak of the geometric families while model selection never looks
at that axis. Re-run against the head-following benchmark with the live
correction applied, it is nonetheless the best family on both axes:

```
family              head-following      still head
ray-affine             98 / 189 px       45 / 111 px
ray-local-dense        98 / 189 px       47 / 110 px
ray-appearance-12      83 / 174 px       54 /  99 px
ray-appearance-20      68 / 180 px       42 /  78 px
```

Its leak is larger but far more reproducible, so the correction removes
much more of it (110 -> 68 px, against ray-affine's 103 -> 98 px). The
2026-08-21 shrinkage default stands, and Finding 2's fix is what makes it
safe: the combination shipping before today was the worst available one --
the leakiest family with its correction switched off.

### Finding 9 — head pose and target position are confounded during calibration; decorrelating hurts

Across 22 recorded sessions, during the 25-point spatial pass the user's
head pitch correlates with target y at r = -0.51 .. -0.94 (median -0.82)
over a range of only 2.2-3.8 deg, i.e. a fitted slope of 270-750 px per
degree. Head yaw against target x is weaker but present (r up to -0.93).
Any mapper that can see head pose -- which `ray-appearance-*` can, through
the ResNet representation -- can use it as a shortcut for target position,
and extrapolating a 500 px/deg slope outside a 3 deg training range is
exactly the failure mode that produces "the point is significantly above or
below".

Tested: residualize the 512-value embedding against head yaw/pitch before
PCA, using coefficients fitted on the calibration anchors and applied
identically at prediction time. **Refuted** -- it makes both conditions
worse (still head 41 -> 47 px, head-following 111 -> 128 px). Head pose
genuinely predicts gaze in natural viewing, so removing that channel
removes signal, not just confound.

The principled antidote already exists in the design and is the reason the
pose stage holds one *fixed* target while the head moves: that leg breaks
the collinearity, and the correction is fitted on the residual. It was the
thing Finding 2 found switched off.

### Finding 10 — the fx/fy split is not fitted noise

The automatic pinhole solver lets fx and fy float and returns fx 1567.5 /
fy 1493.1 on the reference camera, a 5.0% split. The same argument that
constrains the principal point (a face occupies only the central image
region) suggested this too was fitted noise, and fy sets the vertical
angular scale for both solvePnP and the ETH-XGaze normalization warp, so a
5% error would stretch the normalized crop relative to the checkpoint's
training distribution.

**Refuted.** `scripts/check_intrinsics_square_pixels.py`, 22 sessions: the
ratio is 1.038-1.057 throughout, far too stable to be noise, and forcing
`CALIB_FIX_ASPECT_RATIO` costs 10% RMS while throwing focal length from a
plausible ~1570 px (44 deg horizontal field, and within 2.3% of the
independent iris-anchored 1605 px reference) to an implausible ~2580 px
(28 deg). The most likely reading is that the free ratio absorbs a
consistent height/width mismatch between this user's face and the canonical
model, and that removing that freedom destabilizes an already
weakly-conditioned solve. Left alone.

### Reporting

`BenchmarkMetrics` now carries the head yaw/pitch range each run was
measured over and the result dialog states it plainly ("head held still" /
"head followed the targets"). The user's opening complaint was that they do
not believe the benchmark numbers; the numbers were in fact measuring two
different things under one name.

### Verification

387 tests pass (2 new for the head-motion reporting, 2 for the minimum-leak
bar, on top of the previous entry's). `ruff check`/`format` clean.
Everything above is offline replay of recorded numeric runs; no live camera
session has run against these changes yet.

### Next

1. Live verification, now with a concrete expectation: the calibration
   report should say head-movement refinement was applied, and the second
   benchmark run -- the one that reflects ordinary use -- should land near
   90 px rather than 140-175 px, while the first stays where it was.
2. The remaining head-following gap is P95, not median: 180 px against the
   still-head 78 px. After correction the residual yaw slope is +4.1 px/deg
   (from ~25), so head pose explains only part of it. Worth its own pass.
3. The pose stage still holds only a centre target. Capturing it at several
   screen positions would let the correction model a gaze-by-head-pose
   interaction, which is the one term neither correction can currently
   represent, and would give Finding 5 a proper answer instead of an
   indirect one.

## 2026-08-23 — the first live session with the head-motion stack on, and what it exposed

### Context

User ran a fresh calibration against yesterday's changes and asked two
things: drive the head-motion accuracy to within 10% of the still-head
accuracy, and answer whether every axis is actually being checked.

The session confirms yesterday's main fix landed. The report reads
"head-movement refinement passed bidirectional two-pass validation and was
applied, correction strength 100%", and the head-turn errors collapsed:
left 398 -> 64 px, right 229 -> 56, down 209 -> 44, against the previous
calibration. The head-following benchmark run went 174 -> 72.9 px.

Two things did not improve. `pose_up_error_px` rose 76 -> 117, and lateral
translation got much worse: `translation_right_error_px` 64 -> 212.

### Finding 11 — the axis audit: five of six

`scripts/check_axis_coverage.py`. Yaw, pitch, and the three translation
axes each have their own leg, their own state in the correction, and their
own reported error that the safety gates consume. Roll had none of the
three: no leg, no state in `HeadPoseCompensatedCalibrationModel`, no
`pose_*_error_px` entry.

It was not missing from the *capture* -- every session shows 4-11 degrees
of roll -- but it arrives entirely as a by-product of turning the head, and
is 0.71-0.95 correlated with yaw across all recorded sessions. So it cannot
be separated from yaw by anything downstream. Measuring it anyway, by
partialling yaw, pitch and target position out of the benchmark runs, gives
slopes scattered from -36 to +18 px/deg with a median of -1.6
(`scripts/check_roll_axis.py`): the median says small, the scatter says the
question is unanswerable with this capture.

Added a `tilt-left`/`tilt-right` leg pair whose acceptance refuses a tilt
taken while the head also turns, its own mirrored-camera sign convention,
roll as a sixth model state (appended last so older profiles still
deserialize), and the two new error entries. Nothing here is validated yet
-- there is no roll capture in existence.

### Finding 12 — the ray stage was reverted on the wrong evidence

Yesterday's entry reverted the relative release ceilings for
`PoseConsistentRayCorrector` with the caveat that the deciding metric was
measured at screen centre, where the screen-space correction is fitted, and
so favoured it. With the new session in the set, the head-following
benchmark answers properly. Over eight recorded pairs:

```
                  head-following        still head
uncorrected         115 / 244 px         41 / 89 px
screen only          79 / 175             45 / 87
ray only             93 / 227             43 / 85
both                 67 / 170             45 / 84
```

Both stages together beat the screen stage alone, at no static cost. On the
new session alone the pair is worth 130 -> 58 px with head motion and
79 -> 61 px with a still head. Ceilings restored to `max(limit, baseline)`.

### Finding 13 — a 5% tolerance on a statistic that moves 45% is not a test

The spatial guard added with that revert then refused the stage on exactly
the session where it helped most. Bootstrapping the 7-9 point holdout
explains why:

```
10-90% sampling band, P95 of nine points        x1.45
10-90% sampling band, unpaired median ratio      0.22
10-90% sampling band, paired per-target delta    0.09
```

The guard compared two independently summarized scores and rejected on a
5% P95 change. That statistic moves 45% under resampling alone, so the
guard was a coin flip. Both models score the *same* targets, so the right
comparison is paired: `paired_holdout_error_changes` returns the per-target
difference, which cancels the target-to-target difficulty that dominates
both summaries and is 2.4x more sensitive on identical data. The guard now
bounds the median per-target cost at 20% or 8 px, outside the measured
noise band and still refusing by a wide margin the regressions actually
observed (a recorded 28 -> 48 px case).

The same 5% P95 clause exists in `should_accept_pose_refinement`, so the
obvious follow-up was to convert it too. **Tested and rejected**
(`check_head_following_benchmark.py --paired-pose-gate`): there the paired
form makes the gate *stricter*, not looser, because it detects small real
static costs the noisy unpaired test let through -- and those corrections
were net-good for head motion. Head-following goes 67 -> 79 px to buy
45 -> 42 px of static. The two gates guard different trades and the same
change is right in one and wrong in the other; the pose gate keeps its
unpaired form.

### Finding 14 — the correction had run out of evidence, not out of model

In sample the correction removes nearly the whole leak; on the opposite
pass it removes about half. Two candidate explanations, both tested and
refuted:

* **ridge strength.** Swept 0.08 to 4.0 against the held-out per-leg error
  (`scripts/check_pose_generalization.py`): 0.08 and 0.25 are equal best,
  higher is monotonically worse. Not the lever.
* **too many free parameters.** A physically paired basis, keeping only
  terms with a mechanism (yaw and horizontal head position drive x, pitch
  and vertical drive y, depth drives both) and dropping the cross-axis
  terms, is *worse*: worst leg 139 px against 92 px unrestricted
  (`scripts/check_pose_axis_pairing.py`). The camera is tilted and
  off-axis, so the cross terms are real.

The actual answer is that the target does not repeat.
`scripts/check_leak_stability.py`: the same leg, measured twice per session
minutes apart with no correction at all, lands a median 51 px apart --
against a held-out residual of 66 px, the same order. And splitting one leg
into its first and second half puts those 70 px apart, *more* than the
pass-to-pass gap, which is what averaging noise looks like when each half
carries half the frames. Sweeping the block length:

```
frames per block   2     3     4     5     6     8    10
median gap px     109    96    85    83    70    63    58
gap x sqrt(k)     154   165   169   185   171   179   182
```

Flat to within 15%: the leg median's scatter is 175/sqrt(k) px noise. At
the previous 8-sample floor a leg carried about 12 frames, so its median
moved by ~50 px -- comparable to the entire still-head error.

Capping the frames used for fitting shows what that costs the correction
itself, scored always on the full held-out pass:

```
frames per leg used   4     6     8    12   all (~12-15)
held-out worst leg   294   257   199   151   143  px
```

Same law, about 570/sqrt(k), and still falling steeply at the old floor.
`collect_seconds` 0.80 -> 1.80 and `min_samples` 8 -> 24 triple the
evidence per leg, predicting ~95 px in place of ~143, for roughly 45
seconds of extra pose stage. A relief valve (12 s, the old eight-sample
floor, full motion extent) keeps a user whose frames are being rejected
from getting stuck, since nothing else ends a leg.

**This is the honest ceiling statement for the 10% target.** With 12 frames
per leg the *measurement* of head-motion accuracy carried ~50 px of scatter
while the still-head error was ~42 px, so a 10% difference was not merely
unachieved, it was unmeasurable. More evidence per leg is the only thing
that moves that, and it moves as 1/sqrt(time).

### Reporting

Head yaw/pitch spread now appears in the benchmark history table as well as
the result dialog. Two adjacent rows reading 79.5 px and 72.9 px look like
one measurement repeated until the 0.6 deg and 14.2 deg beside them make it
obvious they are not.

### Verification

392 tests pass (5 new: the roll leg's acceptance and sign convention, the
six-state model and its serialization, the leg relief valve, and the paired
holdout comparison). `ruff check`/`format` clean, UI smoke-tested offscreen.
The roll work and the longer collection window are the two changes with no
recorded data to validate against; everything else is replay.

### Next

1. A calibration on this build measures roll for the first time. The
   `pose_tilt_*_error_px` pair and the per-axis audit will say whether
   Finding 11's small median or its wide scatter was the truth.
2. `translation_right_error_px` went 64 -> 212 on the new session while the
   rotation legs improved. The per-axis audit shows lateral translation is
   the worst held-out axis (92 px against 54-69 for the rest), and it is
   also the axis most confounded with yaw inside the manoeuvre. Worth its
   own pass once the longer legs have made the measurement stable enough to
   attribute.

## 2026-08-23 (continued) — roll turns out to matter, and the confirmation gate was comparing two different measurements

### Context

Second live session on the same day, this time with the roll leg, the
tripled per-leg evidence, and both correction stages enabled. The user also
attempted a developer dataset capture, which failed.

### Finding 15 — the dataset capture cannot write to a Cyrillic path

The capture produced an empty session and

```
OSError: could not write dataset image
C:\Users\readel\OneDrive\???????\data\session_.../frames/000000.jpg
```

`cv2.imwrite` hands the path to OpenCV's C++ layer, which on Windows
converts it to the active ANSI codepage and returns False when that
conversion loses characters -- the mojibake in the message is that
conversion failing in front of us. Reproduced directly: `imwrite` returns
False on a Cyrillic path while `imencode` plus `Path.write_bytes` succeeds.

Every Russian-locale Windows install hits this by default, since
"Документы" is the standard Documents folder name, and the same call sat
behind PNG heatmap export. Both now go through `compat.write_image`.

### Finding 16 — the tripled evidence and the roll leg both paid off

The pose stage collected 1167 frames against 301, and every axis improved
against the previous session (which already had the day's earlier fixes):

```
                  08-22    08-23 07:46   08-23 08:57
pose max drift     376         215            91  px
left               398          64            76
right              229          56            27
up                  76         117            35
down               209          44            20
translation left    65         119            26
translation right   64         212            24
tilt left            -           -            33
tilt right           -           -            93
```

Roll answers its own question from Finding 11: uncorrected, `tilt-right`
carried 180 px of leak -- the third-largest axis after the two yaw legs --
so the wide scatter was hiding a real effect, not a null one. It corrects
to 62 px held-out. The dedicated leg also does what it was for: yaw/roll
correlation inside the motion frames fell from -0.92 to **-0.33**, so the
two are separable now instead of riding on each other.

The ray stabilization was accepted for the first time (452 -> 71 px on its
own metric) and the screen model was re-selected to `ray-affine` after it.
Checked directly: on this session `ray-affine` beats every other family on
both benchmarks, so that pick was right, and the family question from
Finding 8 does not reopen.

### Finding 17 — the shifted run measures a model nobody keeps

The report showed 44.1 px still and 53.8 px moving, an apparent 1.22 ratio.
That 53.8 belongs to `ray-local-dense + pose`, the temporary dense
refinement, which was **rejected**. The retained `ray-affine + pose`,
scored on those same frames, is 82.9 px -- a real ratio of 1.88.

So the only run in which the head moves was measuring a discarded
candidate, and the shipped model had no head-motion number at all. The
frames are stored, so the retained model is now re-scored on them for free
and reported next to the candidate, plus a history row ("kept model, same
frames") so the ratio is trackable.

### Finding 18 — and the gate that discarded it was comparing still to moving

`should_accept_refinement_confirmation` took the *standard* run's metrics
as its baseline. Those are the still-head run. Across the nine recorded
pairs the standard grid holds the head under 1 degree of yaw while the
shifted confirmation covers 12-27 degrees, and that alone lifts P95 from
70-133 px to 140-378 px. Its tail clause was therefore firing on the head
moving, not on the candidate.

Replayed with the retained model scored on the confirmation frames as the
baseline instead -- same frames, same conditions, only the model differs:

```
pair            retained (same frames)   candidate      still-head   same-frames
08-19 11:36           52.1 / 142.2      35.3 /  77.0      REJECT       accept
08-20 09:22           76.2 / 201.7      64.7 / 174.2      REJECT       accept
08-20 11:23          105.1 / 203.3     186.6 / 350.8      REJECT       REJECT
08-21 10:14           94.8 / 191.2      66.7 / 141.2      accept       accept
08-21 13:49           69.0 / 182.9      93.9 / 347.7      REJECT       REJECT
08-21 16:48           91.5 / 184.5     139.5 / 306.7      REJECT       REJECT
08-22 16:06          138.8 / 327.2     174.0 / 377.7      REJECT       REJECT
08-23 07:49           77.2 / 168.9      72.9 / 140.0      REJECT       accept
08-23 08:59           82.9 / 169.9      53.8 / 143.3      REJECT       accept
```

Four candidates flip to accepted, every one of them a genuine improvement
on independent frames; the four that were really worse stay rejected. The
fix is discriminating, not merely permissive.

Effect on what ships, median over the nine pairs:

```
moving-head accuracy   82.9 -> 69.0 px
moving / still ratio   1.56 -> 1.29
latest session         82.9 -> 53.8 px, ratio 1.88 -> 1.22
```

The candidate's *still-head* accuracy stays unmeasured by construction --
it is fitted from the standard grid, which is precisely why the shifted
grid exists -- so only the moving-head number is claimed here.

### Finding 19 — per-axis gating: tested, no effect

The whole correction is gated on the largest measured leak, so an axis with
nothing to correct still gets a fitted coefficient, and the audit shows that
costing real accuracy on the small axes (`shift-down` 12 px uncorrected to
51 px held-out, `near` 17 to 36). Silencing a state whose own leg pair is
below a threshold (`scripts/check_per_axis_gating.py`) cleans those up but
does not move the worst leg at all -- 143 px at every threshold from 0 to
20 mm, and worse at 30 mm. The worst leg is always an axis with a large
leak, which is never silenced. Not landed: it fixes nothing that is
currently binding.

### Verification

395 tests pass (3 new: the Cyrillic-path write, the retained-model
re-scoring, and the confirmation gate's baseline). `ruff check`/`format`
clean on shipped code and on the harnesses added this session; UI
smoke-tested offscreen.

### Next

1. Static accuracy is now the binding term, not head motion: 44 px median
   (0.82 deg) against the project's 20 px bar, and the moving-head number
   is only 1.2-1.3x of it. Every head-motion lever found so far is either
   landed or measured and rejected.
2. The focal length the automatic intrinsics return moved 1374 -> 1783 px
   across three sessions of the same camera on the same day, and the
   reported eye distance tracks it almost exactly (639 -> 837 mm). A
   physical constant should not do that. It scales the whole metric
   geometry, and cross-session averaging per camera is the obvious
   candidate. Not attempted yet.
3. The dataset capture now works, so the first real image dataset can be
   collected -- which is the only route to questions the numeric runs
   cannot answer, such as whether the even pitch defect of Finding 3 is
   gaze-dependent.

## 2026-08-23 (continued 2) — the focal length was being re-measured, not measured

### Finding 20 — a fixed lens returned a 26% spread of focal lengths

The automatic face-pinhole solver runs fresh every calibration. Across 24
recorded sessions of one camera that never moved it returned focal lengths
spanning 1375-1790 px, and the reported eye distance tracked that almost
exactly -- 639, 732 and 837 mm on three sessions two days apart, which read
as the user shuffling their chair by 200 mm and was nothing of the kind.
Focal length scales the solvePnP translation, the 3D ray origin and the
ETH-XGaze normalization warp together, so this is not a cosmetic number.

Either the estimate is noisy, or something real varies. The test that
separates them: refit each session's own observations, then reproject those
same observations with the median focal length from the *other* sessions.

```
held-out pose reprojection, median over 24 sessions
  session's own fit    2.73 px
  pooled from others   2.80 px   (+2.1%)
```

A value fitted from data a session never saw explains that session's data
essentially as well as its own bespoke fit. The 26% spread is estimation
noise, and pooling removes it for free.
(`scripts/check_focal_stability.py`.)

`CameraCalibrationStore` now keeps the last nine accepted estimates per
camera and resolution and returns their median. Nine and not more: a
genuinely changed lens has to be able to migrate the median within a few
calibrations rather than being outvoted forever, which a test pins by
feeding nine estimates at one focal length and five at another. Pooling
waits for three estimates so a first-time user is unaffected, and only the
overall scale is pooled -- the fx/fy ratio is stable at 1.038-1.062 across
sessions (Finding 10) and carries a per-user face-shape effect that belongs
to the sitting.

`scripts/seed_focal_history.py` fills the history from runs already on
disk, so the benefit does not wait three calibrations. On the reference
machine that is 30 past estimates and a nine-entry tail with a 1613 px
median, against the last three sittings' 1568, 1375 and 1783 px.

### Where this leaves the head-motion work

Every lever found for head motion is now either landed or measured and
rejected. The remaining ratio on the latest session is 1.22x with the
confirmation-gate fix applied (1.88x as shipped that day), and the
still-head number it is a ratio *of* -- 44 px, 0.82 deg -- is now the
larger problem: it is more than twice the project's 20 px bar, and the
moving-head number is only 1.2-1.3x of it.

So the next round is about static accuracy, not robustness. The error grows
with screen eccentricity (44 px centre, 53 px middle, 69 px outer, pooled
over recorded benchmarks), which points at the geometric chain rather than
at the personal mapper -- and the focal-length fix above is the first change
to that chain in this whole investigation.

### Verification

398 tests pass (3 new for pooling: the median, the three-estimate floor and
per-camera separation, and the short-history migration). `ruff
check`/`format` clean; UI smoke-tested offscreen.

### Next

1. Live verification of the whole day's work in one calibration. The
   report should now show pooled focal length, roll error entries, and --
   if the dense refinement is accepted where it previously was not -- a
   "kept model, same frames" row that finally makes the still-versus-moving
   ratio a number the user can read directly.
2. Static accuracy, with the eccentricity pattern as the starting thread.
3. The dataset capture works again (Finding 15), so image-level questions
   are reachable for the first time -- including whether the even pitch
   defect of Finding 3 is gaze-dependent, which no numeric run can answer.

## 2026-08-23 (continued 3) — static accuracy arrives, and roll becomes the residual

### Context

Third live session of the day, the first with everything from the previous
two rounds active at once: pooled focal length, both correction stages, the
roll leg, tripled per-leg evidence, and the same-frames confirmation gate.
The user also re-ran the developer dataset capture.

### What landed

The dataset capture completed: 143 samples, 19 MB of frames, faces, eyes
and features, `complete: true`, zero drops. Finding 15's fix holds.

The focal length was pooled for the first time -- "9 accepted estimates",
fx/fy 1613.4/1539.1 against the previous sitting's own-fit 1783 px -- and
static accuracy moved with it:

```
                        08-23 07:46   08-23 08:57   08-23 10:05
calibration median         38.5 px       34.3 px       20.5 px
calibration angular         0.82 deg      0.57 deg      0.41 deg
still-head benchmark       79.5 px       44.1 px       27.6 px
still-head angular          1.48 deg      —             0.52 deg
```

20.5 px is the project's own GOOD bar (median <= 20 px, P95 <= 45 px)
reached on the calibration holdout for the first time, with P95 38.3 px.

The roll leg did what the previous entry hoped: yaw/roll correlation inside
the motion frames is now **-0.06**, against -0.92 before the leg existed
and -0.33 on the first session that had it. The two axes are fully
separable, and the yaw legs went to 30/28 px reported, 59/37 px held out,
from 362/256 uncorrected.

The retained-model row also did its job. The confirmation candidate scored
92.3/243.6 px; the retained model on those same frames scored 73.4/131.9 px,
so the candidate was correctly rejected -- and unlike every session before
this one, the number for the model the user keeps is printed rather than
inferred.

### Finding 21 — with yaw solved, roll is what is left

Regressing the shipped model's per-frame residual on the head state during
the head-following run, target position held:

```
axis         range covered   dx per unit   dy per unit   worth in x / y
head_roll        10.9 deg       +12.85        +16.30       140 / 177 px
head_pitch        7.8 deg       +13.94         +3.66       109 /  28 px
head_z           17.0 mm         +2.78         -5.00        47 /  85 px
head_yaw         21.1 deg        +1.77         -1.29        37 /  27 px
```

Head state explains 65% of the x residual and 42% of the y. Yaw, which
dominated everything three days ago, is now the *smallest* term per degree.
Roll is the largest.

There is a structural reason roll survives its own correction. The tilt
legs deliberately refuse a tilt taken while the head also turns -- that
refusal is what makes the roll coefficient identifiable at all -- and it is
also what leaves the combined turn-and-tilt case, the one natural
head-following actually produces, outside anything an additive basis can
express.

`basis_order=3` adds the three rotation-by-rotation products on top of the
piecewise-linear basis. What makes them estimable is the incidental
coupling the captures do contain: the yaw legs sit at roll -6 and +5
degrees, one tilt leg at yaw +5. Measured on the two sessions with a roll
leg:

```
basis             held-out worst leg    still-head    head-following
additive               113 / 110         44.9 / 27.9    84.1 / 75.6
rotation pairs          99 / 110         45.2 / 28.0    59.5 / 68.4
all pairs (order 2)    101 / 121         46.5 / 28.3    67.4 / 77.9
```

Landed as a second candidate rather than a replacement, so the existing
bidirectional cross-pass gate chooses between the two, and a session
captured before the tilt legs existed simply has one candidate. Order 2
stays out, consistent with the 2026-08-14 replay that found its quadratic
terms overshooting 90 px four degrees from neutral.

### Finding 22 — per-axis gating, refuted a second time on the metric that counts

The audit keeps showing the correction adding error where there was little
to correct: on this session, held out, `shift-down` 26 px uncorrected to
87 px corrected, `shift-up` 13 to 36, `up` 67 to 84. The first attempt at
silencing those states scored against the worst held-out leg and found
nothing, which was the wrong judge -- the worst leg is always an axis with a
real leak, never silenced.

Re-scored on the benchmarks themselves
(`scripts/check_axis_gating_on_benchmark.py`), it still does not pay: on the
10:05 session nothing changes up to a 16 mm bar and 24 mm makes the
head-following run worse (73.4 -> 90.3 px); on the 08:57 session an 8 mm bar
costs both axes. Dropped for good.

### Where the ratio stands

```
still head       27.6 px   0.52 deg
head-following   73.4 px   1.22 deg   (retained model, same frames)
ratio            2.66
```

The ratio got *worse* than the previous session's 1.88 while both absolute
numbers improved -- still-head fell 44.1 -> 27.6 px, head-following
82.9 -> 73.4 px. That is worth stating plainly: the target is a ratio, and
the denominator is now very small, so the same absolute head-motion error
reads as a larger ratio. The rotation-interaction basis is expected to take
the numerator to roughly 68 px on this session's own data, which is 2.5x.

### Verification

400 tests pass (2 new: the rotation-interaction basis against a combined
turn-and-tilt frame no leg measured, and its refusal when no roll axis was
captured). `ruff check`/`format` clean; UI smoke-tested offscreen.

### Next

1. The head-following residual is now roll- and pitch-driven, and the
   interaction basis addresses the roll half. Pitch at +13.9 px/deg in x is
   the next term, and it is the axis whose legs are worst held out
   (`up` 84, `down` 113 px).
2. `head_z` carries 85 px of vertical residual over 17 mm of depth change,
   and pitch/depth are 0.48 correlated inside the manoeuvre -- the user
   leans in as they tilt. Worth separating.
3. The dataset is now collectable, so the image-level questions open up.

## 2026-08-23 (continued 4) — the benchmark cannot resolve the differences I was chasing

### Context

Fourth live session of the day, first with the rotation-interaction basis
active ("rotation interaction terms were included" in the report). The user
called the results bad. They are not obviously worse than the previous
session, and that turns out to be the point.

```
                    08:57    10:05    11:25
calibration median   34.3     20.5     41.8  px
still benchmark      44.1     27.6     35.5  px
head-following       82.9     73.4     65.9  px   (retained model, same frames)
ratio                1.88     2.66     1.86
```

### Finding 23 — a 25-point median has a +-40% repeat-run band

Resampling each run's own targets, the 10-90% band of its median:

```
run                          reported   band
08-23 08:59  still              44.1    41.5 -  57.8
08-23 09:00  head-following     53.8    45.0 -  66.7
08-23 10:07  still              27.6    22.5 -  35.2
08-23 10:08  head-following     92.3    77.1 - 130.9
08-23 11:26  still              35.5    33.0 -  44.9
08-23 11:28  head-following     69.4    40.3 - 117.4
```

And splitting a single run's frames into halves, scoring each independently:
the 11:28 run gives 49.6 px and 79.1 px. One run, two answers, 30 px apart.

The day's swings -- still 44.1/27.6/35.5, head-following 82.9/73.4/65.9 --
sit inside these bands. So most of what looked like session-to-session
progress and regression is the measurement, and every comparison in this
round that turned on 5-15 px was below the noise floor, including several I
drew conclusions from. `calculate_benchmark_metrics` now carries the band
and the report prints it.

### Finding 24 — five candidate improvements, all refuted on held-out targets

The head-following residual is strongly explained by products of head pose
and target position -- 62-87% of variance against 47-83% for pose alone.
But on that run head yaw and target x are 0.96 correlated, so a regression
cannot separate a genuine interaction from a smooth field in either
variable. Splitting the run's targets into interleaved halves, fitting on
one and scoring on the other, can. Median residual on targets the fit never
saw:

```
run                   shipped   pose   +position   +product   +eye-in-head
08-23 09:00 following    53.8   48.2        51.5       68.5           51.7
08-23 10:08 following    92.3   61.8        61.3       63.4           73.2
08-23 11:28 following    69.4   60.1        71.7       70.3           69.8
08-23 10:07 still        27.6   29.8        35.2       35.7           34.5
```

Only plain head pose generalizes. Target position, its products with pose,
and the eye-in-head angle all score worse on unseen targets. That closes
off the protocol change this was heading toward -- running the pose stage at
several screen targets -- before it was built.

Also tested and refuted this round:

* **Head-frame correction.** `PersonalGazeRayCorrector` works in camera
  coordinates while what it corrects, the optical-to-visual axis offset, is
  fixed in the head's frame. Recomputing every benchmark frame's angular
  error in the head frame instead gives 0.74 deg against 0.74 deg, 1.04
  against 1.06 -- indistinguishable. At the 1 deg error and 10-20 deg
  rotations involved, the frame simply does not matter
  (`scripts/check_head_frame_correction.py`).
* **The correction's deadzone.** It subtracts a fixed 2.0-2.5 degrees from
  every state, sized against a pose stage that swings +-13 degrees, while
  the head-following runs cover only 4.5-8.8 degrees of pitch -- so most of
  their frames should receive no pitch correction at all. That is a real
  mechanism and it matches the one consistently under-applied term (pitch
  into horizontal error: wanted -13.4/-13.8/-8.9 px/deg, supplied
  -1.0/-3.0/+0.2). But sweeping the deadzone to half, a quarter and zero
  makes the head-following median worse on two of three sessions and the
  held-out worst leg worse on one; x1.00 is the best setting measured
  (`scripts/check_pose_deadzone.py`). Given Finding 23, the sweep may
  simply lack the resolution to see anything.
* **Per-axis gating**, a second time, now scored on the benchmarks rather
  than on the worst held-out leg (`check_axis_gating_on_benchmark.py`). No
  change up to a 16 mm bar; worse above it.

### Finding 25 — where the eccentricity actually comes from

The calibration holdout reads centre 8 px, edges 31 px, corners 50 px,
which looked like a mapper that falls apart off-axis. Split by
eccentricity band on the benchmarks themselves it is milder than that and
appears almost entirely under head motion:

```
run                        centre   middle   outer
08-23 11:26 still              22       30      43  px
08-23 11:28 head-following      4       55     119  px
```

The RAW neural ray, intersected with the monitor before any personal
correction, is flat across the bands on still runs (379/336/341,
412/379/397) and grows only on the moving ones (273/346/408). So there is
no static off-axis defect in the ray to fix; the corner growth is the
head-rotation error again, wearing target position as a disguise because
the two are collinear in that run.

Note also that the holdout's "corner" label is not corners:
`calculate_validation_metrics` files any region whose name contains "left"
or "right" under corner, which includes the mid-edge targets.

### Verification

402 tests pass (2 new for the repeat-run band). `ruff check`/`format`
clean; UI smoke-tested offscreen.

### Next

1. The benchmark needs to resolve better before any further correction work
   is worth doing. More targets is the direct lever -- the band is dominated
   by resampling 25 unequal targets -- and a repeated run would let the
   band be measured rather than estimated.
2. Everything cheap on the head-motion side has now been tried. What
   remains untested is the image-level question the numeric runs cannot
   reach, and the dataset capture that would answer it now works.

## 2026-08-23 (continued 5) — the pose correction is finished; the error is upstream

### Context

Entry 4 ended by saying the benchmark could not resolve the 5-15 px effects
being chased. This round stopped chasing them and asked a different
question: how much is there to find at all.

### Finding 26 — the held-out test has full power, and it hits a floor

Every conclusion since Finding 24 rests on one procedure: fit a pose
correction on half the head-following run's targets, score it on the other
half. That procedure had said no to everything, which is also what a test
with no power looks like. So it was calibrated by injecting a synthetic
pose-linear error of known size and asking it to repair the damage
(`scripts/check_holdout_power.py`):

```
injected px/deg   damaged   repaired
            0.0     105.1       66.0
            5.0     128.4       66.0
           10.0     156.6       66.0
           20.0     228.4       66.0
           40.0     384.1       66.0
```

The procedure is not underpowered -- it removes pose-linear structure of any
magnitude, returning the same number every time. That number is the point:
66 px is a floor, what remains once everything pose-linear has been taken
out. On the real un-injected data the same fit improves the held-out median
from 105 px to that identical 66 px.

The shipped correction already scores 61 px on those targets. **Production
is at the floor of its model class.** The refutations of the last two
entries -- deadzone, weighting, saturation, following-condition fitting --
were all attempts to do better inside a class with nothing left to give.

### Finding 27 — the shipped basis class is the right one, for its data

Two basis comparisons disagree, and the disagreement is informative. Fitted
on the *benchmark's* own frames with target holdout
(`check_correction_floor.py`), the simplest class wins:

```
                 none   linear   piecewise   interact   quadratic
still            39.3     31.7        37.5       47.3        45.2
head-following  105.1     51.2        66.0       66.5        68.3
```

Fitted on the *pose stage's* frames, which is what production actually does,
the ranking reverses (`check_production_basis_class.py`):

```
class        held-out   still   moving   ratio
linear            174    36.0     71.9    2.00
piecewise         123    35.5     82.9    2.33
interact          114    35.5     65.9    1.86
```

`interact` is basis_order=3, shipped earlier today. Its gain was originally
measured as 84 -> 60 px on a single session, well inside Finding 23's +-40%
band, so it was landed on evidence that did not support it. This comparison
is controlled -- same IRLS, same weights, same neutral and scale, only the
basis varies -- and it holds in all three sessions. The choice was right;
the reasoning behind it was not. Left as is, now for a stated reason.

The two tables also say something about the pose stage: the extremes it
visits induce couplings that the interaction terms are needed to absorb,
while a fit on the use distribution needs no such terms.

### Finding 28 — four more mechanisms refuted, and what that leaves

* **Small-angle weighting.** Leaning the fit toward the angles ordinary use
  covers leaves the benchmark unmoved (65.4 -> 64.9) and degrades the
  held-out worst leg 110 -> 235 px (`check_pose_weighting.py`). It could not
  have worked: the stage accepts a frame only past its deadband, so there is
  no small-angle data to upweight, only the centre leg at exactly zero.
* **The calibration's own head drift** as a small-angle source. The user
  holds still: 0.6/0.9/1.2 degrees of yaw and 1.9/2.3/2.9 of pitch across
  900 held-out calibration frames. Slopes fitted from that are noise -- yaw
  into x reads -38.8/-5.2/-6.2 px/deg across sessions
  (`check_calibration_drift_evidence.py`).
* **A saturating response.** Split by excursion on the head-following runs,
  the outer band is generally *steeper* than the inner (yaw into x
  -12.7 -> -24.1, roll into x 23.3 -> 36.2). The response is linear to
  slightly expansive, so the extremes the stage visits are not
  mis-measuring the range use covers (`check_response_saturation.py`). This
  closes the whole "wrong angle distribution" family, including the capture
  change it was heading toward.
* **Settling lag.** The head is effectively stationary while frames are
  collected even on following runs -- 0.5-0.8 degrees of yaw travel within
  the window against 0.07-0.09 on still runs -- and the second half of each
  window is no better than the first (`check_collection_settling.py`). The
  error is a genuine static error at a rotated pose, not dynamics.

Also measured: the stage and the use condition disagree sharply about the
slopes (`check_stage_vs_use_slopes.py`), pitch into horizontal error reading
-0.4/-0.5/+2.0 px/deg at the stage against -15.4/-13.2/-7.6 in use. That
looked like the stage measuring the wrong thing, but fitting the correction
on the use condition instead does not transfer -- 63.5 px against the
shipped 61.2 on held-out moving targets, and 40.9 against 35.5 on the still
run, with one session degrading to 62.4 (`check_following_stage_fit.py`).
Those large "wanted" slopes are a target-position field in disguise, exactly
as the 0.96 yaw/target-x collinearity warned.

### Verification

402 tests pass. `ruff check`/`format` clean on the six new scripts.

### Next

The head-motion error is static, real, and not a function of head pose as
measured -- so it lives upstream of the screen mapping, in the gaze estimate
or in the normalization that feeds it. Finding 25 already showed the raw
neural ray degrades only on moving runs. The numeric run store cannot reach
that; the recorded image datasets can, and now write correctly on this
machine. That is the only open lead left.

### Finding 29 — the correction space does not matter either

Finding 26 left one loophole. A head-pose error enters the pipeline as a
*rotation* of the gaze ray, because the pose is what de-normalizes the
network's output, and a rotation reaches the screen through a plane
intersection whose effect depends on where the eye and target are. That is
not a linear function of head pose in pixels, so a pixel-space correction
would floor out exactly as observed while the real cause stayed simple. The
magnitudes fit too: one degree is 52 px here, so the 65 px head-following
error is about 1.2 degrees, the size of a generic-face-model pose error at
20 degrees of yaw.

Tested by correcting the raw neural ray directly, all forms carrying the
same head-pose information, fitted on half the targets and scored on the
other half (`scripts/check_angular_correction_space.py`):

```
                 none   pixels   pixels-rich   rotation   angular
median          365.4     65.3          58.6      111.4      58.8
```

`angular` is a rotation vector linear in pose (12 parameters) and does beat
the production-shaped `pixels` form (8). But `pixels-rich`, the same pixel
form given the three rotation products to match capacity (14), lands on
58.6 against angular's 58.8. The advantage was parameter count, not
geometry.

Two different model families, in two different spaces, stop at the same
number. Together with the 66 px floor of Finding 26 that is as clear as this
kind of evidence gets: **whatever head pose knows about this error has been
extracted.** No further work on the pose correction is worth doing.

Note this does not clear head pose itself. The angular test corrects the
network's *output*. A wrong pose also corrupts its *input*, because the
normalization warp is built from the pose -- the crop is rotated and scaled
by it. That error is nonlinear in a way no output-space correction can
undo, and the numeric run store cannot reach it. The recorded image dataset
can.

### Dataset check

`datasets/session_20260823_101118` is usable: 143 samples over 25 targets,
36 degrees of yaw, 16 of roll, 10 of pitch, with full frames, face and eye
crops, 478 landmarks in pixels and the solvePnP rotation and translation
vectors stored per frame. `data/session_20260823_090219` is empty -- it was
recorded before the non-ASCII path fix -- so there is one image dataset, and
it is the head-following condition, which is the one that matters.

Also worth recording: the raw neural ray is 365 px from target and the
personally corrected ray is 67 px, against 75 px displayed. The personal
correction is doing almost all of the work, and the benchmark's reported
number tracks the corrected ray closely.

## 2026-08-23 (continued 6) — the face model is not this user's face

### Finding 30 — personalizing the solvePnP anchors halves reprojection error

Head pose comes from solvePnP against six rigid anchors of MediaPipe's
canonical mesh: nose tip, forehead, two temples, two cheeks. That mesh is
not this user's skull, and a mismatched model does not fail loudly --
solvePnP absorbs the difference into the pose.

Personalizing the anchors by alternating pose solves with Gauss-Newton
updates, Procrustes-aligning back onto the canonical mesh after each round
to pin the seven-parameter gauge (`scripts/check_personal_face_model.py`),
on the recorded image dataset:

```
                mean reprojection   correlation with |yaw|
canonical              1.75 px               +0.59
personalized           0.92 px               +0.25
```

It reproduces on the numeric run store, which persists the same rigid
landmark correspondences per frame without keeping imagery, over roughly
1150 pose-stage frames per session
(`scripts/check_face_model_across_sessions.py`):

```
session    reprojection       yaw shift: constant / spread
08:57      1.62 -> 0.81 px         +0.86 / 1.98 deg
10:05      1.41 -> 0.91 px         +1.70 / 0.81 deg
11:25      1.24 -> 0.74 px         +1.13 / 1.01 deg
```

The anchors agree across independent sessions -- the four temple and cheek
points sit 1.5-2.1 mm from canonical with a between-session scatter of only
0.8-1.0 mm, and the forehead 0.8 mm with 0.36 mm of scatter. That is a
measurement of a face, not a fit to noise. The nose tip is the exception at
3.4 mm with 2.1 mm of scatter, which is consistent with landmark 1 being the
least stable of the six.

The size is what makes this interesting. The constant part of the pose shift
is harmless -- personal calibration is fitted after the pose and absorbs any
fixed angular bias. The *spread* is 0.8 to 2.0 degrees of yaw, and at 52 px
per degree on this monitor that is 40-100 px, bracketing the 65 px
head-motion error.

It also explains why every correction has failed. A pose error that varies
with the landmark configuration -- expression, lighting, detector noise --
is not a function of the pose value, so no correction fitted on measured
head pose can remove it, in any space or capacity. That is exactly the wall
Findings 26 and 29 hit. The pose has to be made right, not compensated.

### Finding 31 — the gaze payoff is suggestive but not yet established

The pose builds the ETH-XGaze normalization warp, so a changed pose changes
the crop the network sees, and geometry cannot predict the network's
response to it. Re-normalizing and re-inferring all 143 dataset frames under
both poses, through the shipped estimator, scoring each condition with its
own correction fitted on half the targets (`check_renormalized_gaze.py`):

```
pose             raw     const   pixels-rich
canonical      410.6     172.1         231.8
personalized   436.8     155.3         241.4
```

`const` is a single fitted rotation, which is what personal calibration
does, and there the personalized pose wins by 10%. But 143 samples over 25
targets is 5-6 frames per target: `pixels-rich` overfits badly enough to
score worse than `const` in both conditions, which is the signature of a
sample size too small to carry 14 parameters.

Twenty-five per-target medians is the wrong statistic here, and it throws
away the fact that both conditions saw the *same* frames. Angular error is
per frame, so the comparison can be paired -- the angle between the
predicted ray and the ideal eye-to-target ray, under each pose, on held-out
targets. Frame difficulty then cancels:

```
canonical      3.710 deg
personalized   3.453 deg
personalizing helps on 64% of 143 held-out frames,
median paired change +0.417 deg
```

64% against a coin's 50% is about 3.3 standard errors at this sample size,
and 0.42 degrees is roughly 22 px. This is the first positive result in the
whole head-motion investigation.

Two honest caveats. The absolute level here is 3.5 degrees, far above
production's operating point, because only a constant rotation is fitted --
so it is not certain the gain survives at 1 degree. And it is one dataset
from one user.

### Next

This is the first live lead in three entries, and it is blocked on data
rather than on analysis. What is needed is a larger image recording under
head motion -- the same head-following condition, several hundred samples
rather than 143 -- after which the re-inference test above becomes decisive.
If it holds, personalization can be fitted in production from the pose
stage's own landmarks, which are already captured and already swing every
axis to its extreme.

### Finding 32 — why this is not the personalized face shape already rejected

This log already contains "Stage 2 (personalized rigid-subset face shape)
implemented and rejected". That attempt fitted two parameters, a width and a
depth scale, over a whole session's frames, and was rejected on the right
metric: absolute reprojection error split by yaw band.

```
                   |yaw|<5 deg   |yaw|>20 deg
canonical              1.40 px        1.08 px
width-scale fit        0.52 px        1.56 px
```

It optimized for the near-frontal majority -- 1646 of 1658 frames were
inside 20 degrees -- and paid for it exactly where head-motion accuracy is
decided. That entry also warned that correlation with |yaw| cannot detect
this, being scale-invariant, which is worth repeating because correlation is
the first metric this round reported too.

So the same band test was run on the anchor fit
(`check_face_model_across_sessions.py`), and it behaves differently:

```
band          08:57 canon/personal   10:05 canon/personal   11:25 canon/personal
|yaw| 0-5          1.66 -> 0.72           1.34 -> 0.76           1.23 -> 0.65
|yaw| 5-12         1.73 -> 1.60           1.58 -> 1.61           1.44 -> 1.45
|yaw| 12-20        1.47 -> 1.02           1.54 -> 1.19           0.95 -> 0.56
|yaw| >20          1.27 -> 1.30           1.97 -> 1.30                     --
```

No band degrades materially. The extreme band is 1.27 -> 1.30 in one
session and 1.97 -> 1.30 in the other, against the earlier attempt's clear
1.08 -> 1.56. Two things differ: this fits free 3D anchor positions rather
than two global scales, so it can represent an actual shape difference; and
it fits *only pose-stage frames*, the one part of the protocol that
deliberately visits the extremes.

One honest caveat. The gain is concentrated near-frontal (1.66 -> 0.72)
and is essentially absent at 5-12 degrees (1.73 -> 1.60), which is where
ordinary head motion lives. Reprojection is not the quantity that matters
either -- the pose shift is -- but this is not the clean win the mean
suggested.

### What shipped

`eyetracker/vision/face_personalization.py` fits the anchors and refuses to
when they are not identifiable: under 120 frames, under 12 degrees of yaw
spread or 8 of pitch, any anchor moving more than 12 mm, or no reprojection
improvement at all. `FaceModelStore` persists the measurement separately
from the calibration profile, because a calibration is tied to a monitor and
a camera while a face is not.

The measurement is taken at the end of the pose stage and **applied from the
next calibration**, never mid-session. Changing anchors changes every head
pose, so it changes every normalization crop and every calibration feature
derived from one; publishing it into a session whose model was fitted under
the old anchors would leave that model scoring features it never saw, and
the benchmark would report the mismatch as a regression. The calibration
report now names the measurement and says when it takes effect.

That sequencing also makes this self-testing: the next session captures
everything under the new anchors from the first frame, and its own two
benchmark runs score the result against the numbers in this log.

## 2026-08-23 (continued 7) — the face model was applied live, and it was wrong

### Finding 33 — personalized anchors inflate the yaw gain, and gaze pays 4x

Two back-to-back calibrations settled it. The first ran on canonical
anchors, measured the face, and stored it; the second loaded that
measurement and ran entirely under it. Same protocol, same room, minutes
apart.

```
pose stage, worst error by head direction      session 1      session 2
                                              (canonical)   (personalized)
centre                                             33 px         51 px
left                                               42 px        210 px
right                                              97 px        488 px
up                                                 61 px        140 px
down                                               42 px        115 px
worst overall                                      77 px        485 px
head-movement refinement                         applied       rejected
```

The moving benchmark came in at 175 px, the still one at 62 px. The
refinement went from passing bidirectional two-pass validation to failing it.

Re-solving each stored pose from its own landmarks confirms which anchors
were live: session 1's poses sit 0.000 deg from a canonical re-solve,
session 2's 0.449 deg away. The change really was applied.

The mechanism is visible per leg. Comparing session 2's stored poses against
a canonical re-solve of the same frames:

```
leg        applied yaw shift    that leg's error
centre           +0.37 deg              51 px
left             -1.32 deg             210 px
right            +2.17 deg             488 px
up      (pitch)  +1.50 deg             140 px
down    (pitch)  -1.17 deg             115 px
```

The shift takes opposite signs on the left and right legs, so it is not a
bias -- it is a **gain**. The personalized anchors make solvePnP report
roughly 10-17% more yaw than it should, and the error per leg tracks the
size of that inflation exactly.

That gain then hits the pipeline twice, because the head pose both builds
the ETH-XGaze normalization warp and de-normalizes its output. 2.17 deg of
pose error produced about 9.4 deg of gaze error -- a 4x amplification, not
the 1x an output-only rotation would give. Which is also the missing half of
Finding 29: correcting the network's output could never reach this, because
half the damage is done to its input.

### Why reprojection said the opposite

Reprojection improved exactly as predicted, 1.49 -> 0.90 px, while gaze got
six times worse. The two are not the same quantity and this is the clearest
demonstration of it in the whole log.

The reason is the failure this log already named when the width/depth-scale
attempt was rejected: the temple and cheek landmarks are **silhouette**
points. On a rounded skull the visible edge slides across the surface as the
head turns, so it appears to move *less* than a truly rigid point would. A
rigid fit forced to explain that reduced apparent motion has only one lever
-- move the anchors -- and the solution it finds is the one that makes
solvePnP read more rotation from less image motion. It buys reprojection by
distorting the rotation gain, and the residual never notices, because the
residual is what it optimized.

This is not a parameterization problem, so it does not motivate another
attempt with a different one. Free 3D anchors failed the same way two global
scales did. **Any** rigid fit to sliding silhouette landmarks will trade
rotation gain for reprojection. Fixing it needs landmarks that are not
silhouettes, or a model that knows the silhouette moves.

The band test run beforehand did not catch this, and it is worth being
precise about why: it showed only that reprojection did not get worse at
extreme yaw. Reprojection cannot see a rotation-gain error at all -- the
whole point is that the gain error is what *minimizes* reprojection. There
was no way to know without applying it, which is the argument for having
shipped it disabled-by-default behind a live comparison rather than enabled.

### What changed

`APPLY_MEASURED_FACE_MODEL = False`. The fit still runs each calibration and
is still reported, because the underlying mismatch is real and the
measurement is sound; it is simply never published to head-pose solving. Any
stored `face_model.json` is inert.

Findings 30 and 31 stand as measurements and fall as a fix. The 64%
paired-frame improvement in Finding 31 was real on 143 frames of one
recording and did not survive contact with a live session -- a useful
calibration of how much that kind of evidence is worth.

### Finding 34 — the offline re-inference proxy does not predict live behaviour

Finding 33's failure suggested an obvious, much better-posed follow-up. The
damage was a *gain* on yaw, one scalar, and the previous attempt had searched
eleven parameters against reprojection -- the very quantity a gain error
minimizes. So sweep the gain alone, against gaze rather than reprojection:
scale the rotation about neutral, re-normalize, re-infer through the shipped
estimator, score on held-out targets (`scripts/check_pose_gain.py`).

```
  gain      all   |yaw|<8   |yaw|>8   vs 1.00   helps
  1.00    3.710     2.053     5.095     0.000      0%
  0.85    3.938     2.335     5.387     0.154     38%
  0.90    3.857     2.273     5.194     0.102     37%
  0.95    3.869     2.172     5.133     0.067     35%
  1.05    3.635     2.075     5.164    -0.007     51%
  1.10    3.542     2.034     5.073    -0.041     59%
```

Read naively this says more gain is mildly better. But the live session had
already run this experiment: the anchor fit applied roughly gain 1.13 --
+2.17 deg at a +13 deg right leg, -1.32 at the left, which is a gain of
about 1.13 plus a 0.4 deg bias -- and it cost 77 -> 485 px end to end. The
offline sweep and the live session disagree about the sign of the *same
manipulation*.

The outer band settles it as noise rather than a real optimum: |yaw|>8 goes
5.095 -> 5.164 -> 5.073 across 1.00, 1.05, 1.10, which is not monotone. A
genuine gain error is invisible near frontal and grows with rotation, so an
effect that does not order itself in that band is not a gain effect.

**This 143-frame dataset has now made two predictions and live testing
contradicted both.** It said personalizing the anchors would help on 64% of
frames; live it was six times worse. It says raising the gain helps; live
that is what broke. The proxy is not trustworthy and no further conclusion
should be drawn from it.

The reason is structural, not statistical. Offline the only thing fitted
downstream of the pose is a single constant rotation, so the score sits at
3.5 deg. Live, the personal ray corrector, the screen model and the pose
correction are all fitted *around* whatever the pose is, and the calibration
features themselves are derived from it. A change to the pose reshapes
everything downstream in a way a constant-rotation proxy cannot represent,
and the proxy will happily report a small win while the real pipeline
collapses.

### Where this leaves things

The honest position: there is no validated fix for the head-motion error,
and the cheap way of looking for one is now known to be unreliable. What is
established is a large body of negatives (Findings 23-29, 32, 33) and one
new and genuinely useful fact -- the pipeline amplifies head-pose yaw error
about fourfold, because the pose builds the network's input and
de-normalizes its output.

The measurement problem is now the whole problem. A live calibration is the
only judge that has ever been right, it costs the user several minutes, and
Finding 23 put a +-40% repeat-run band on it. Any further work has to start
by making a trustworthy comparison cheap -- an A/B within one session,
against one calibration, rather than one setting per sitting.

## 2026-08-24 — a replay that reproduces the live session

### Finding 35 — the phased dataset closes the measurement problem

Finding 34 ended with the whole investigation blocked on measurement: the
only judge that had ever been right was a live calibration, at several
minutes and a +-40% repeat-run band, and the cheap offline proxy had
endorsed two changes that live sessions then contradicted.

The rebuilt capture writes three labelled passes -- `calibration` to fit on,
`still` and `motion` on a different, shifted grid to score on. The first
recording came back clean: 2054 samples, zero dropped, 691/677/686 across
the passes, 27 frames per target with a min of 24 and a max of 34, and 280
MB. Head-pose spread confirms the passes did what they asked for: 0.9 and
0.8 degrees of yaw on the two still passes against 27.2 on the moving one.
Median confidence was 0.15 -- below the old 0.2 recording gate, which is
direct confirmation that the gate had been discarding most of every capture.

Replayed offline against the live session that followed it
(`scripts/replay_dataset.py`):

```
pass           frames    yaw     bare    +pose     live
calibration       691    0.9     15.0        -        -
still             677    0.8     28.9     32.2     31.9
motion            686   27.2    191.7     83.2     87.7
```

`bare` is the screen model alone, `+pose` adds the head-pose correction the
live pipeline also applies. The held-out passes land within 1% and 5% of
what the live session measured. **This is the first offline test in the
project that reproduces live behaviour**, and every upstream hypothesis can
now be tried against it instead of against the user's afternoon.

Two details turned out to matter. The pose correction has to use
basis_order=3, the shipped form -- with only the linear terms the replay
gives 100 px against the live 88, and with the rotation products 83. And the
`motion` pass has to be scored with its targets interleaved into halves,
because the correction is fitted on this pass rather than on the dedicated
centre-held stage the live pipeline uses.

That last point is the replay's one remaining gap: it fits the pose
correction from head-following frames rather than from a centre-held stage,
so pose and target position are correlated there in a way they are not
live. It lands close anyway, but a future capture should add a fourth
centre-held pass to remove the difference entirely.

### Finding 36 — the still-head error is not bias, and the appearance features cost accuracy

With a trustworthy replay, the still-head number finally decomposes.

**It is not a sampling problem.** Fitting the screen model on a growing,
screen-spanning subset of the calibration pass and scoring on the shifted
grid (`check_calibration_density.py`) flattens at about 20 targets: 37.2,
34.5, 33.8, 28.3, 26.6, 27.5 px for 6/9/12/16/20/25 targets. The moving pass
is flat at ~133 px throughout, completely insensitive to how many
calibration targets it was given. More calibration points would cost the
user time for nothing.

**It is not drift between passes.** A whole-pass constant offset fitted on
half the still targets and applied to the other half makes it slightly worse
(29.7 -> 32.0), and a full affine barely moves it (30.5)
(`check_between_pass_drift.py`). On the moving pass the same offset does help
(140 -> 114), which is the yaw-driven error, not drift.

**It is not bias at all.** Split each target's 1.2 s window in half and the
two cloud centres sit 29.0 px apart -- as large as the 27.5 px "bias" itself,
and averaging the whole window (27.5) is barely better than half of it (32.4
/ 28.3). The estimate wanders; it does not sit still and miss.

Attributing the wander within a target, head still:

```
screen point        35.9 px
neural gaze angle   0.630 deg   (32.8 px at 52 px/deg)
head pose angle     0.085 deg   (4.4 px equivalent)
iris centre         0.0017 normalized units
```

Essentially all of it is the network. The pose is seven times steadier, so
no amount of geometry work touches this.

Finding 9's exposure-hunting explanation does not survive either: within a
target the crop's own brightness spans only 2.4 of 255, and standardizing
each crop by its own mean and standard deviation changes the wander not at
all (0.648 against 0.650 deg). CLAHE is 17% worse; greyscale 7% better,
which is inside the noise (`check_photometric_stability.py`). Feeding the
stored crops back through the shipped model reproduces 0.650 deg against the
0.630 measured from stored features, which also re-validates the replay at
the inference level.

### Finding 37 — appearance features overfit, and cost 18% under head motion

Every shipped family, fitted on the calibration pass and scored on the two
held-out passes (`sweep_replay_families.py`):

```
family              train   still  still+p   motion  motion+p
ray-affine           33.1    27.5     31.8    133.2      68.0
ray-appearance-12    19.1    33.0     35.4    179.5      77.2
ray-appearance-20    15.0    28.9     32.2    191.7      83.2
ray-local            29.0    25.8     33.0    133.2      69.0
ray-local-dense      20.0    28.1     31.1    133.2      69.8
ray-local-flex       25.7    26.7     30.3    133.2      69.5
```

`ray-appearance-20` is what production selected. It has the best in-sample
score by a wide margin (15.0) and the worst held-out moving score (83.2).
That is textbook overfitting, and the mechanism is plausible: the appearance
embedding encodes head pose implicitly, so a model leaning on it latches
onto pose-specific appearance and breaks when the pose changes.

The effect is robust within this dataset -- across all six calibration
subset sizes the geometric families sit at 130-135 px on the moving pass
while the appearance families sit at 165-195.

The live session agrees and was overruled by its own machinery: its report
reads "Independent holdout selected ray-affine ... Adaptive holdout selected
ray-appearance-20", and the adaptive one is what shipped.

### On the 10 px goal

10 px is 0.19 deg at this geometry. The network's own output wanders 0.63 deg
with the head still and the crop's brightness steady, and a per-target median
over 27 frames of correlated noise cannot average that down to 0.19. The
number is below the fixational stability of the measurement itself, and
commercial trackers quote 0.5-1 deg for exactly this reason. Reducing the
network's wander is the only thing that moves it, and that is a different
problem from every one this log has worked on so far.

### Finding 38 — correction: the appearance family does not lose across sessions

Finding 37 claimed `ray-appearance-20` costs 18% under head motion and that
production's shrinkage default is therefore wrong. **That does not
replicate.** It was one session, and the rule this project already learned
from Finding 33 is that one session is not enough to move a default.

Re-running the same comparison over the whole run store -- every session
fitted on its own training data and scored per target on the benchmark runs
that followed it, split by *measured* head yaw rather than by run label
(`sweep_families_across_sessions.py`):

```
family              still n   still   moving n   moving
ray-affine               31    53.1         23     93.3
ray-appearance-12        31    57.1         23    116.7
ray-appearance-20        31    47.2         23     92.4
ray-local                31    53.1         23     94.0
ray-local-dense          31    55.6         23     93.6
ray-local-flex           31    53.1         23     94.0
```

Over 25 sessions `ray-appearance-20` is the best still family by 6 px and
ties for best moving. The shipped default is correct and nothing changes.
The single-session table in Finding 37 stands only as a description of that
session.

Worth being precise about what went wrong, because the replay is otherwise
trustworthy: it reproduces *that session* to within 5%, which is a different
claim from reproducing the population. A faithful replay of one recording
still only measures one recording.

### Finding 39 — the network is violently sensitive to crop alignment, but that is not the wander

Perturbing a stored normalized crop and re-inferring:

```
1 px translation    0.545 deg   (28 px on screen)
2 px translation    1.130 deg
1 degree rotation   0.370 deg
2% scale            0.364 deg
```

Half a degree for one pixel. The observed wander is 0.65 deg, the head-pose
jitter is 0.085 deg, and at the normalized focal length of 960 that jitter
works out to about 1.4 px of crop displacement -- so the arithmetic lines up
almost exactly, and the obvious conclusion is that pose jitter is amplified
sevenfold into gaze error by the warp it controls.

It is wrong. Smoothing the pose that builds the warp, causally, before
re-normalizing and re-inferring (`check_pose_smoothing.py`):

```
phase    window   wander deg   vs none
still         1        0.661         0%
still         3        0.688         4%
still         5        0.688         4%
still         9        0.664         1%
motion        1        1.051         0%
motion        3        1.271        21%
motion        5        1.442        37%
motion        9        2.055        96%
```

The still case does not improve at any window, and the moving case doubles.
So the crop is not actually moving enough for its sensitivity to matter --
matching magnitudes were a coincidence, and a plausible mechanism with the
right arithmetic still has to be tested before it is believed.

Averaging five deliberately jittered crops of the same frame also does
almost nothing (6%), which says the same thing from the other side: there is
no crop-alignment noise to average away.

What is left, having excluded brightness, pose jitter and crop alignment, is
the eye itself and the sensor. Fixational drift and microsaccades are
0.2-0.5 deg over a second, which is the right size for what remains. If that
is what this is, it is not tracker error at all -- it is the gaze genuinely
moving, and it is measured the same way by any tracker.

The crop-sensitivity number is worth keeping anyway. It says any future
change that shifts the normalization crop by even a pixel -- a different
face model, different anchors, a changed face-centre definition -- pays half
a degree for it, which is a useful constraint on the whole design space.

## 2026-08-24 (continued) — where the wander is born, decomposed

### Finding 40 — 95% of it comes from the image, and it starts in the encoder

Rather than excluding causes one at a time, hold one input fixed and vary
the other. All four cases run the shipped warp and the shipped network and
are measured in the *normalized* frame, so changing the pose does not also
move the measurement through de-normalization
(`scripts/check_noise_sources.py`):

```
case  image     pose      wander deg    px    embedding
A     frozen    frozen         0.000   0.0       0.0000
C     frozen    real           0.113   5.9       0.0015
D     real      frozen         0.608  31.6       0.0083
F     real      real           0.643  33.4       0.0082
```

Inference is exactly deterministic, so the measurement itself is sound. The
geometric pipeline contributes 0.113 deg. The image contributes 0.608. And
hypot(0.113, 0.608) = 0.618 against a measured 0.643, so the decomposition
is essentially complete.

The backbone embedding wanders in the same proportion as the gaze -- 0.0083
in case D against 0.0015 in case C. The instability is born in the visual
encoder, not in the regression head, which rules out the cheapest possible
fix and points any future work at the features rather than the last layer.

### Finding 41 — part of the wander is the eye, and part is not

Two things change in that image: sensor texture and the eye.

Sensor texture is not it. Filtering the crop before inference, frozen pose
(`check_image_noise_filters.py`), a non-local-means denoiser looked
promising at -35% on six targets, but over fourteen it is -15%, and it
shifts the estimate by 0.415 deg of constant bias -- which calibration would
absorb -- *plus* 0.408 deg that varies target to target, which it would not.
It adds more error than it removes, and costs 138 ms per frame against a 33
ms budget. Gaussian blur at sigma 0.3 does nothing; at 1.0 it gains 14% and
shifts by 0.99 deg.

The eye is partly it. Measuring each iris against its own eye corners, so
scale and head motion drop out (`check_eye_motion_vs_gaze.py`):

```
left iris vs right iris, horizontal   r = +0.93
left iris vs network yaw              r = -0.37
right iris vs network yaw             r = -0.37

implied eye travel from landmarks     0.19 deg
network yaw travel                    0.35 deg
```

The two irises move together at 0.93. Landmark noise is independent per eye
and cannot fake that, so the eye genuinely moves -- about 0.19 deg, which is
ordinary fixational drift. But the network reports 0.35 deg and agrees with
the irises at only 0.37. So roughly a third of the wander is real gaze the
tracker is right to see, and the rest the network adds.

### Finding 42 — the alignment response is a slope, not rough ground, so TTA cannot help

The 0.545 deg per pixel from Finding 39 is steep, but steep and rough demand
opposite responses: a smooth slope is a bias that calibration absorbs and
that symmetric averaging returns to its centre, while roughness is
instability that averaging genuinely removes. Sampling a fine grid and
splitting the response into a fitted plane and its residual
(`check_alignment_sensitivity_map.py`):

```
axis                    slope   roughness
translation, per px     0.468       0.184
scale, per 0.5%         0.155       0.064
rotation, per 0.5 deg   0.283       0.113
```

It is mostly slope. Removing the 0.184 deg of roughness entirely would take
the wander from 0.63 to hypot(0.63, -0.184) = 0.60 deg, about 5% -- which is
exactly the 6% that a five-crop jitter ensemble measured. Test-time
augmentation over crop alignment is closed, with the arithmetic to say why
rather than just a disappointing number.

### Where the 0.63 deg actually sits

Adding in quadrature, and splitting the image half by how much of it the
iris motion actually explains (r = 0.37, so r-squared = 0.14 of the
variance):

```
total wander                   0.643 deg
  geometry, pose and warp      0.113 deg    measured directly, case C
  image                        0.608 deg    measured directly, case D
    explained by iris motion   0.225 deg    real gaze, correctly reported
    not explained              0.565 deg    the encoder responding to
                                            changes gaze does not depend on
```

The unexplained part is not a footnote, it is the bulk of it. Removing it
entirely would take the wander from 0.643 to about 0.25 deg -- 33 px down to
13 px on this monitor -- which is the difference between the current
still-head number and something close to the goal.

Nothing applied *after* the network reaches it: not temporal filtering, not
averaging, not alignment, all now measured and closed. What targets it
directly is a consistency objective during fine-tuning -- penalise the
network for changing its answer when the input changes in ways gaze does not
depend on. That is a change to the model rather than to the pipeline, and it
is the only remaining lead with a measured mechanism and a quantified prize.

## 2026-08-24 (continued) — fine-tuning, set up before it is run

### The gates, fixed in advance

A consistency objective can always buy steadiness by sacrificing accuracy, so
the scoring table exists before any training does
(`scripts/evaluate_gaze_model.py`). A candidate is rejected unless it clears
all four:

* jitter improves by at least 15%
* still-head accuracy worsens by no more than 5%
* the moving pass worsens by no more than 5%
* no new systematic bias appears

Baseline, stock model, on `session_20260824_165825`:

```
jitter F        0.607 deg
jitter D        0.618 deg
sensitivity     0.364 deg/px
train          13.6 px
still          34.1 px
motion        265.5 px
bias           17.1 px
```

Two honest notes about the harness. Only the network-dependent slots of each
feature vector are recomputed -- gaze angles, gaze vector, screen point and
appearance embedding -- while the geometric features come from what the live
pipeline stored, which isolates the model's contribution. And the angles are
derived from the *corrected* gaze vector, because the stored features came
from the live pipeline after its personal ray corrector, a 5.4 deg rotation
on this user; copying raw network angles left the rebuild disagreeing with
everything the screen model was fitted on.

The `motion` figure is inflated against the replay's 83 px because the
stand-in personal corrector here is a single fixed rotation while production's
is pose-dependent, and that difference only bites when the head turns. It is
kept as a *relative* guard rail -- candidate against baseline, computed
identically -- not as an absolute number.

Splits are by phase, never at random: `calibration` trains, `still` selects,
`motion` is never fitted on. Neighbouring frames of one fixation are far too
correlated for a random split to measure anything.

### The objective

Three terms (`scripts/finetune_consistency.py`). Consistency in two forms --
`cons` compares a shifted crop against the unshifted one, `jac` compares
symmetric shifts and divides by the step so the term *is* the derivative.
Anchor holds the new model to the stock model's answers, without which the
cheapest way to be consistent is to ignore the input entirely. Supervised is
implemented but off: the only ground truth available is the screen target,
and converting it to a gaze angle folds in the 5.4 deg optical-to-visual
offset that the downstream personal calibration already owns.

Only translation is perturbed, because translation is the axis whose cost was
measured. Scale and rotation come later and separately, so that whatever
improves can be attributed to something.

The first probe run made the balance concrete: at equal weights the model
drifted about 0.9 deg from stock in a single epoch, which is larger than the
entire error being fixed. The loss is now reported in degrees -- sensitivity
in deg/px, drift in deg -- because weighing a sensitivity against a drift is
unreadable in squared radians, and the anchor weight starts at 20.

### Finding 43 — the sensitivity was fixed, and the wander did not follow

The first candidate: Jacobian form, translation only, +-0.5 px, anchor weight
20, layer4, four epochs. Training behaved exactly as intended once BatchNorm
was frozen -- sensitivity 0.492 -> 0.387 deg/px across epochs with 0.05 deg of
drift from stock.

Scored against the gates fixed beforehand
(`scripts/compare_gaze_models.py`):

```
metric              old       new    change   gate
jitter_F, deg     0.607     0.589       -3%   FAIL   improve at least 15%
still, px        34.096    32.238       -5%   pass
motion, px      265.534   258.086       -3%   pass
bias, px         17.082    22.136      +30%   FAIL

jitter_D, deg     0.618     0.618        0%   reported
sensitivity       0.364     0.273      -25%   reported
train, px        13.608    13.653        0%   reported
```

Verdict REJECT, and the reason is the interesting part. **The objective
worked and the hypothesis did not.** Crop-alignment sensitivity fell 25%,
measured by the evaluator's own code on its own frames with a perturbation
the training never saw -- so this is not the training loss admiring itself.
And the wander it was supposed to explain moved 3%.

That is an intervention falsifying a causal claim that correlation had made
look strong. The magnitudes had lined up almost exactly: 0.545 deg per pixel
against 0.085 deg of pose jitter working out to 1.4 px of crop displacement,
predicting the observed 0.65 deg. Finding 39 already showed smoothing the
pose did not help and Finding 42 showed the response was a smooth slope
rather than rough ground; this closes it from the other side, by removing
the sensitivity itself and watching nothing happen.

It is also arithmetically consistent with what was already measured. Case C
-- alignment varying, image frozen -- was 0.113 deg. Alignment could never
have accounted for more than that, so removing a quarter of the sensitivity
to it could only ever buy a few percent. The 3% is what the decomposition
predicted; the earlier framing simply gave the matching magnitudes more
weight than the decomposition.

Bias grew 17.1 -> 22.1 px, about 5 px, consistent with the 0.05 deg of
sanctioned drift. Small in absolute terms but a real regression, and the gate
was set in advance, so REJECT stands rather than being renegotiated now that
the number is known.

### What this changes

The remaining 0.565 deg is the encoder responding to the image, and the
image's frame-to-frame variation is *not* crop alignment -- the crop barely
moves. It is the eye region itself changing: the eye drifting, the lid, the
pupil, reflections, sensor grain.

So the perturbation to be invariant to should be the one that actually
occurs, not a synthetic shift. Within a single target the user is fixating
one dot, so the ground-truth gaze is constant across that target's 27 frames
by construction, and any difference the network reports between two of them
is error by definition. That makes temporal consistency *within a fixation*
the correctly-targeted objective, using real image variation rather than an
invented one, and it needs no new data.

The caveat to carry into it: about 0.19 deg of within-fixation motion is real
drift the network is right to see. Suppressing it is arguably what a cursor
wants, but it is signal being discarded, and the accuracy gates exist to
catch it going too far.

### Finding 44 — the right objective, and two ideas that died fast

Three candidates, one useful.

**Temporal consistency within a fixation.** Random pairs of frames from the
same target, whose ground-truth gaze is identical by construction, trained on
all layers for six epochs:

```
metric              old       new    change   gate
jitter_F, deg     0.607     0.544      -10%   FAIL   improve at least 15%
still, px        34.096    31.909       -6%   pass
motion, px      265.534   272.038       +2%   pass
bias, px         17.082    13.646      -20%   pass
sensitivity       0.364     0.443      +22%   reported
train, px        13.608    10.937      -20%   reported
```

Still REJECT, but compare it against the translation candidate, which bought
a 25% sensitivity reduction and 3% of jitter. Here jitter falls 10% while
accuracy *improves* 6% and bias improves 20%. Everything moves the right way
at once; only the bar is unmet. Translation sensitivity rises 22%, which is
consistent -- that axis was never trained and was never the one that
mattered.

Worth noting the training metric barely moved (2.21 -> 2.01 deg of
random-pair disagreement) while the evaluated jitter fell 10%. The training
statistic is a poor proxy for the thing being bought; the evaluator is the
judge.

**Iris geometry as a second sensor.** The landmark-derived eye-in-head signal
wanders 0.19 deg within a fixation against the network's 0.35, which looked
like a steadier sensor waiting to be fused. Fitted as a full screen
predictor, geometry alone gives 350 px of held-out error against the
network's 44, with 29 px of jitter against 37 -- steady but blind, the
classic case for a complementary filter taking slow from one and fast from
the other.

It fails. At every window, adding geometry's high-pass makes both numbers
worse than plain smoothing of the network alone (window 9: 30.5 px / 26.1 px
at gain 0, against 39.2 / 37.8 at gain 1.0).

The reason is a mistake worth recording. The geometry model needed a ridge
strength of 10 to generalize at all, which shrinks it hard toward its mean --
and a predictor that barely responds to its inputs has low jitter for free. I
read unresponsiveness as steadiness. Low variance is only evidence of
stability in an estimator that is otherwise tracking.

**Projecting out the nuisance subspace.** Within a fixation the ground truth
is constant, so every direction the embedding moves in during those frames is
nuisance by definition. Pooling that within-fixation scatter across targets
and projecting its principal directions out of the 512-dimensional embedding
needs no retraining at all.

It fails immediately -- removing even one direction costs both numbers (28.9
px / 38.2 px to 34.1 / 43.8), and it degrades monotonically from there. The
within-fixation directions are not separable from gaze; they are the same
directions. Jitter rising as well as error is the tell: the projection is
removing information the mapping was using, not noise it was suffering.

A useful by-product of the fusion table: plain causal smoothing of the
network trades well on this data -- a five-frame window cuts jitter 38.2 ->
28.0 px for one pixel of accuracy, and fifteen frames reaches 22.7 px for
three. Production already runs a temporal filter, so this is not free money,
but it does say the wander is not immune to averaging the way Finding 9's
12.5% ceiling suggested; that ceiling was measured on a different statistic.

### The jitter the user actually sees

Worth checking before spending more on the objective: production already runs
a temporal filter over the screen point, so the raw within-fixation spread
this work has been minimising is not what reaches the cursor. Comparing the
stored `temporal_unfiltered_points` against `temporal_displayed_points` on
four recent live runs:

```
run                        unfiltered   displayed   ratio
2026-08-23 16:02                 64.0        44.8    0.70
2026-08-23 16:03                 83.7        73.5    0.88
2026-08-24 16:55                 49.7        29.7    0.60
2026-08-24 16:56                 77.1        63.8    0.83
```

The filter takes between 12% and 40% off, and 30 to 74 px still reach the
screen. So the target is real -- the user is watching a point move by that
much -- and the fine-tuning work is not chasing something a filter has
already handled. It also sets the scale of what is worth winning: cutting the
raw wander in half would leave roughly 15-37 px displayed.

### Finding 45 — a stale calibration plus six numbers equals a fresh one

Continuous self-calibration from natural use only makes sense if what decays
between sessions is small enough to relearn without a target grid. Measured
over 300 ordered session pairs -- fit on the earlier session's training data,
score on the later session's benchmark runs, every repair fitted on half that
run's targets and scored on the other half
(`scripts/check_cross_session_transfer.py`):

```
condition     n     none   offset   affine   native
still       339    103.8     67.5     40.1     41.6
moving      293    128.0    113.2     70.5    106.5
```

Yesterday's mapping used today costs 104 px against 42 for a fresh one, so
the decay is real and large. A constant XY offset recovers only about half of
it, 67.5 px -- two numbers are not enough, which is the cheap answer and it is
wrong. A full 2x3 affine recovers all of it: 40.1 px against the native
model's 41.6.

**Six parameters restore a stale calibration to fresh-calibration quality.**
That is the number continuous self-calibration would have to estimate
online, and a few tens of weakly-supervised samples can carry six parameters
robustly.

The moving row shows affine at 70.5 px beating the native model's 106.5,
which is not the win it looks like: the affine is fitted on half the scoring
run's own targets, and on a head-following run those targets carry the
head-motion error, so it absorbs some of that too. The native model never
had that advantage. The still row is the clean comparison, both sides
equally blind to the scoring half.

What this does *not* touch is the within-fixation wander. That is noise
rather than displacement, identical in every session, and no amount of
observing natural use averages it away -- Finding 9 measured it correlated
over 250-300 ms. Self-calibration addresses the between-session gap; the
0.6 deg jitter stays exactly where it is.

The untested risk is the supervision itself. Clicks are the obvious weak
label -- people usually look at what they click -- but nothing here measures
whether that proxy is *unbiased*. A systematic offset between where a user
looks and where they click would be learned faithfully and would compound,
and the loop would then be judging its own health with the estimate it had
already corrupted. This project has produced exactly that failure twice in
two days, once where reprojection improved while gaze degraded and once
where I mistook an unresponsive model for a stable one.

Any such loop therefore needs a health signal it cannot influence.
Within-fixation disagreement is one: when the eye holds still and the
estimate moves, that is error by construction, and no adjustment of a
displacement can flatter it.

### Finding 46 — correction: most of the wander is real micro-movement, not invented

Finding 41 put only about 14% of the within-fixation wander down to real eye
motion, from a single correlation between one iris and the network's yaw.
That was too thin a basis for a number the whole fine-tuning case rests on.

Regressing the network's own reported angles, inside each fixation where the
ground truth is constant, on everything measurable
(`scripts/check_wander_explained.py`, adjusted R-squared because 27 frames
and seven predictors would otherwise score 0.26 on noise alone):

```
explained by     inputs   adj R2   residual deg      (still, wander 0.660)
iris                  4     0.51          0.464
head                  3     0.49          0.469
iris + head           7     0.61          0.414
iris common           2     0.39          0.516
iris difference       2     0.29          0.556
```

**61% of the wander is accounted for by measurable iris and head
micro-movement**, not 14%. The unexplained remainder is 0.414 deg, not the
0.565 deg Finding 40 claimed, and the fine-tuning prize shrinks with it.

The split between the two eyes is the interesting part. Both eyes rotate
together when gaze moves -- they correlate at 0.93 -- so their half-sum
carries real motion while their difference carries detector error, vergence
being effectively fixed at one screen distance. The common component explains
0.39 and the difference 0.29. So roughly half of the explained wander is the
eye genuinely moving, which the network is right to report, and half tracks a
disagreement between the eyes that cannot be gaze.

### Finding 47 — and the measurable half still cannot be subtracted

That 0.29 looked directly actionable: a measured nuisance signal, removable
without touching the model. Fitted on within-fixation centred data so it
cannot absorb any between-target structure -- the flaw that sank the
embedding projection -- and subtracted from the ray's screen intersection
(`scripts/check_vergence_nuisance.py`):

```
gain   still err   still jitter   motion err   motion jitter
 0.0        28.9           38.2        191.7            49.5
 0.5        33.6           40.4        183.1            49.7
 1.0        41.4           44.4        182.2            58.7
 1.5        51.9           46.2        182.3            60.0
```

Jitter rises. Subtracting a regressor that is itself noisy injects its noise:
at an adjusted R-squared of 0.29 the shared variance is not enough to pay for
what comes with it. Explaining variance and being able to remove it are
different things, and only the second one helps.

Two false starts on the way are worth keeping, because both were silent. The
correction first went to `gaze_yaw`/`gaze_pitch` and changed the output by
nothing at all; then to the direction vector, and again nothing. The ray
families read neither -- the gaze that reaches the mapping is
`raw_screen_*`, the physical ray's intersection with the screen. Five
features out of five hundred and forty carry no weight on their own, and a
result of exactly zero change is a bug report, not a finding.

### What the jitter actually is

```
0.660 deg   total within-fixation wander, still head
  0.39      conjugate eye motion -- real, correctly reported
  0.29      inter-eye disagreement -- not gaze, but not subtractable either
  0.414     unexplained residual, the encoder's own
```

Half of it is the user's eye genuinely drifting during fixation. Suppressing
that is a legitimate product choice for a cursor, but it should be named for
what it is: deliberately blinding the tracker to real movement, not removing
error. It also explains why the temporal-consistency fine-tuning improved
the per-target median while costing head-motion accuracy -- it is training
the network to ignore small real changes, and head motion is made of those.

### Finding 48 — the trade curve, and a candidate that fails on one point

Four fine-tuning candidates, all scored through the gates fixed in advance:

```
objective            drift   jitter    still   motion     bias
translation jac      0.05     -3%      -5%      -3%      +30%
temporal, weight 1   0.21    -10%      -6%      +2%      -20%
temporal, weight 2   0.28    -16%     -27%      +6%      -12%
temporal, weight 4   0.58    -20%     -10%     +14%      +10%
```

Weight 2 is the best of them and fails by one percentage point. Jitter clears
the 15% bar, still-head accuracy improves by 27% -- the largest accuracy gain
anything has produced in this investigation -- bias improves 12%, and the
moving pass regresses 6% against a 5% allowance.

The curve is not monotone, which is the useful part. Weight 4 buys more
jitter than weight 2 but gives back most of the accuracy (-10% against -27%)
and doubles the motion cost. There is a genuine optimum near weight 2 rather
than a straight trade, so the objective is not simply blurring the model
toward stillness.

The gate stands as written. But the motion metric it turns on is one this log
already flagged as inflated: 282 px against the validated replay's 83,
because the evaluator stands in a single fixed rotation for production's
pose-dependent personal ray corrector, and that substitution only bites when
the head turns. A guard rail with a known three-fold inflation is not fit to
decide a one-point question.

So the instrument is being repaired rather than the bar moved: the evaluator
now applies the same head-pose correction the replay does, basis_order=3
fitted on half the pass's targets and scored on the other half, and *both*
the baseline and the candidate are re-measured through it. Whichever way that
lands, it is measured on the same footing as before.

### Finding 49 — a candidate passes, and the failure was the instrument

With the moving pass scored through production's own head-pose correction
instead of a fixed-rotation stand-in, both models re-measured on the same
footing:

```
metric              old       new    change   gate
jitter_F, deg     0.607     0.507      -16%   pass
still, px        34.096    24.929      -27%   pass
motion, px       75.069    74.096       -1%   pass
bias, px         17.082    14.974      -12%   pass

jitter_D, deg     0.618     0.568       -8%   reported
sensitivity       0.364     0.456      +25%   reported
train, px        13.608    13.575       -0%   reported
```

**ACCEPT.** Temporal consistency within a fixation, weight 2, anchor 40, all
layers, nine epochs, 0.284 deg of drift from stock.

The repaired guard rail is the whole story of the last hour. The baseline
reads 75.1 px on it against 282 on the broken one, so the inflation was
threefold as suspected. And the candidate goes from +6% to -1%: the moving
regression that failed the gate never existed. It was the fixed-rotation
stand-in failing to cover a pose-dependent correction, and it hurt the
candidate more than the baseline because their pose responses differ
slightly.

Worth stating plainly, because the temptation ran the other way: the number
that changed was the measurement, not the requirement. The bar has read
"jitter -15%, accuracy within 5%" since before any training existed, and it
still does.

Sensitivity to crop translation rises 25%, which is expected and harmless --
that axis was never trained, was shown in Finding 43 to have almost no
bearing on the wander, and nothing downstream depends on it.

### What this does not yet justify

This is one checkpoint, fine-tuned on one session's calibration pass, scored
on two held-out passes from the same sitting, same camera, same lighting,
same day. Every offline result of that shape in this log has been checked
against a live session twice, and twice it did not survive -- the face model
predicted a 64% improvement and cost sixfold, and the family comparison
reversed across 25 sessions.

So the sequence is live confirmation first, shipping second. And when it does
ship it changes an architectural fact: the gaze model becomes per-user and
per-camera rather than a shared asset, which needs the same treatment the
face model got -- stored beside the profile, applied only when present, and
disabled by a single flag.

---

## 2026-09-07 — the 6-DoF budget, measured against a target the tracker cannot argue with

### Context

The goal this work is aimed at is one sentence: the accuracy of dedicated
hardware, held across the full range of head movement. Everything in this log
so far has attacked one half or the other without a number that separates
them, and "head motion costs accuracy" has been an observation rather than a
budget.

There is a measurement sitting unused in every calibration run. The head-pose
stage holds the user's fixation on the screen centre -- a physically known
point -- while driving the head through thirteen labelled legs that cover all
six degrees of freedom separately. The gaze target never moves. So the true
gaze direction is computable per frame, from that frame's own estimated eye
position to that known point, and every degree the estimate departs from it is
error with a label saying which degree of freedom caused it.

Eighty-three stored runs carry that stage. Forty-nine survive the checks below,
about 17 000 frames.

Two things had to be right for the number to mean anything. Turning the head
carries the eye several centimetres sideways, which genuinely rotates the true
gaze direction by several degrees; comparing against a fixed direction would
charge that real rotation to the tracker, so the truth is recomputed per frame
from that frame's origin. And a constant angular offset is not a 6-DoF defect
-- personal calibration removes exactly that -- so everything is reported
relative to the same session's still-head median.

One confound in the recorded stage cost an afternoon before it was caught. The
feature vector's `raw_screen_*` is not the same quantity in every run: where a
personal ray correction was already active it holds the corrected ray, and
elsewhere the neural one. A table built from it splits cleanly into two
populations that are not two regimes of anything physical, only two schemas.
Both rays are reconstructed here from the stored origins and directions
instead, which are unambiguous.

### Finding 50 — the estimator loses half a degree per degree of head yaw

Uncorrected neural ray, median over sessions, against the known target
(`scripts/check_sixdof_leak.py`, `scripts/check_pose_invariance.py`):

```
axis    response       sessions   shipped correction removes
yaw     0.55 deg/deg        49                          74%
pitch   0.37 deg/deg        48                          32%
roll    0.12 deg/deg        12                         -81%
x       0.59 deg/cm         42                          50%
y       0.45 deg/cm         35                          38%
z       0.28 deg/cm         29                          21%
```

Turning the head twelve degrees -- an ordinary glance across a monitor -- moves
the uncorrected estimate about six degrees while the eye holds still. In screen
units that is 24 px per degree of yaw on this panel, and the two computations
agree with each other through an independent conversion.

The roll row is the one to act on: the personal ray correction does not reduce
the roll response, it increases it by four fifths. Roll rests on twelve
sessions and is the weakest row here, but a correction making an axis worse is
a different kind of finding from a correction being small, and the sign is
consistent.

Alongside, this reproduces the still-head wander at 0.57 deg from a completely
different direction than Findings 36-46 measured it -- those worked from
within-fixation spread in the network's own angles, this from the ray's
angular error against a known point. Landing on 0.57 against their 0.63 is the
strongest evidence so far that both instruments are measuring the real thing.

### Finding 51 — the yaw defect is a law: the estimate under-rotates by 23%

Regressing the signed error on all six head axes, per session, then comparing
the sessions (`scripts/check_pose_gain_law.py`):

```
term        median    p25     p75   sign agrees
yaw.h       -0.228 -0.343  -0.147          96%
roll.h       0.100  0.035   0.170          80%
yaw.v        0.114  0.043   0.292          80%
pitch.v      0.094  0.020   0.150          80%
x.h          0.031  0.017   0.046          85%
y.h          0.001 -0.006   0.007          50%
```

**The horizontal error moves -0.228 degrees for every degree of head yaw, and
that sign holds in 44 of 46 sessions.** The estimate does not stay on the
target when the head turns; it follows the head, by 23% of the turn. That is a
structural property of the estimator, not session noise, and it is the single
largest identified term in the whole 6-DoF budget.

Consistency of sign is not the same as consistency of size: the quartiles span
a factor of 2.3, so the number itself is personal or session-dependent even
though its direction is not. Fitting the law on every session but one and
applying it to the held-out session takes 11% off that session's median
head-motion error and 43% off its tail. Refitting the same shape on the
held-out session itself -- an in-sample ceiling, not a claim -- reaches 30% and
59%, and still leaves 1.01 deg.

So a shipped constant is worth having for the tail and cannot solve the
problem, and neither can a per-session version of the same shape.

### Finding 52 — head position explains half the motion error, but only locally

The shape had to be ruled out before blaming the estimator. Each session is cut
into held-out temporal blocks, three folds, and four shapes are fitted on some
blocks and scored on the others (`scripts/check_pose_model_ceiling.py`).
Blocks rather than random frames, because the estimate's noise is correlated
over 250-300 ms and random splitting would let a flexible model score against
its own copy of that noise.

Neural ray, one-second blocks, 23 sessions:

```
shape         median    P95   median gain   P95 gain   sessions improved
none            1.50   6.70            0%         0%              0/23
linear          1.26   4.04           16%        40%             21/23
quadratic       1.17   5.67           22%        15%             22/23
neighbours      0.80   2.87           47%        57%             23/23
```

**Local interpolation over the observed head positions halves the median
head-motion error and improves every session tested.** The linear shape that
ships captures a third of what is there.

The obvious objection is noise leakage, so the block length was swept: 0.4 s,
1 s and 3 s give 46%, 47% and 34%. The advantage survives blocks three times
longer than the noise correlation, which it would not if it were memorising
neighbouring frames.

Run again on top of the shipped corrected ray rather than the neural one, the
same model reaches 0.82 deg from a starting point of 1.00. **Two different
starting points, 1.50 and 1.00, land on 0.80 and 0.82.** A floor that two
independent paths hit is a property of the data, not of the model: it is the
part of head-motion error that head position does not explain at all.

### The budget

```
0.57 deg   still head -- the network's own wander, unchanged by any of this
0.80 deg   the floor of every possible correction that is a function of head pose
1.00 deg   what the shipped chain achieves today under head motion
1.50 deg   the uncorrected estimator under head motion
```

That is the whole 6-DoF problem in four numbers, and it says where the next
work belongs. Closing 1.00 to 0.80 is a correction-shape problem and is worth
roughly a fifth of the motion error. Closing 0.80 to 0.57 cannot be done with
any function of head pose and needs the estimator itself. And 0.57 is the wall
that the goal's first half runs into, which Finding 49's fine-tuned checkpoint
is the only thing that has ever moved -- to 0.507 deg, offline, still awaiting
its live confirmation.

Worth recording that the parallel working copy arrived at local interpolation
in the same six-dimensional pose space independently and on the same day, from
live sessions rather than from this archive, and measured 17.6% on its own
independent cross-pass metric. The ceiling measured here says the shape is
right and there is more in it than that.

### What this does not establish

The user's own fixation accuracy during a head turn is not measured anywhere
here. If gaze systematically lags a head turn, part of what is charged to the
tracker is oculomotor behaviour. The size argues against it mattering much --
at 20 degrees of yaw the user would have to be looking 11 degrees off the dot
-- and the live benchmark's still-versus-moving ratio corroborates the effect
independently, but the confound is real and unbounded by this data.

The neighbour result is within-session throughout. Whether a local pose model
fitted in one session transfers to the next is a separate question, and
Finding 45 gives reason for caution: the screen mapping itself decays enough
between sessions to need six parameters relearned.

Roll rests on twelve sessions. Every other axis has thirty or more.

### Verification

`python -m ruff check scripts` and `ruff format --check` pass on the four new
scripts. No application code was touched; these read the stored runs and write
nothing outside their own report.

## 2026-09-07 (continued) — the pose correction cannot be inherited, and the floor is not motion

### Finding 53 — the local correction transfers to no other session, not even the next one

Finding 52's ceiling is only reachable if the local response belongs to the
person and the rig. A product fits during calibration and then has to be right
afterwards; it cannot interleave its training blocks with the frames it is
about to be scored on. So the same model was fitted with whole sessions held
out (`scripts/check_pose_model_transfer.py`):

```
shape       median    P95   median gain   P95 gain   sessions improved
none          1.49   7.23            0%         0%             0/41
linear        1.32   4.12           12%        43%            29/41
transfer      1.28   4.17           15%        42%            31/41
sameday       1.28   4.18           15%        42%            27/41
nearest       1.22   4.11           18%        43%            30/41
own           0.80   2.46           46%        66%            40/41
```

`transfer` pools every other session, `sameday` restricts to the same calendar
day, `nearest` uses the single session recorded closest in time, and `own` is
Finding 52's within-session ceiling.

**Carrying the local model into another session recovers 18% against the 46%
available inside it, and barely beats the shared linear law.** Whatever it
learns is almost entirely specific to the recording it was fitted on.

The natural reading is decay, and that turns out to be wrong. Binned by how
long before the held-out session the training session was recorded:

```
gap to nearest session     sessions   share of the in-session gain recovered
5-30 minutes                     16                                     30%
30 minutes - 3 hours             17                                     37%
3-24 hours                        6                                      9%
over a day                        2                                     20%
```

Flat, and low everywhere. Two sessions eleven minutes apart share no more of
this than two sessions a week apart. Something that fails equally at eleven
minutes and at a week is not fading with time; it is being replaced by each
calibration run.

### Finding 54 — and it is not the re-estimated geometry either

Between two runs eleven minutes apart the person, the room and the lens are
identical. What differs is everything the run measures for itself: focal
lengths, principal point, camera position and orientation. Finding 20 recorded
a 26% focal spread from a fixed lens, and all of it enters the ray. That made a
clean hypothesis -- sessions whose geometry came out alike should transfer to
each other.

Over all 600 ordered pairs of the 25 sessions with enough frames, scoring each
pair's transfer gain against how differently the two runs measured the rig
(`scripts/check_pose_transfer_mechanism.py`):

```
geometry distance   pairs   median gain
      0.6 -  5.9      120            2%
      5.9 -  8.9      120            7%
      8.9 - 12.2      120            2%
     12.2 - 17.5      120           -1%
     17.5 - 43.6      120            1%
```

Rank correlation -0.09. **The hypothesis is refuted:** pairs that agreed on the
optics to within a percent transfer no better than pairs that disagreed
wildly. Pose coverage does a little better at +0.13 -- the best-covered fifth
of pairs reaches 10% -- and that is the whole of it. Median transfer gain over
every pair is 2%.

### Finding 55 — the within-session model is reading the head, not the clock

A model that works inside a recording and nowhere outside it is the signature
of a confound, and this stage has a candidate. Its legs run in a fixed order
over some minutes, so head position and elapsed time move together; a slow
drift in the estimate would be reachable through that correlation and would
carry nothing to the next recording.

The same held-out protocol with the predictors swapped
(`scripts/check_pose_or_clock.py`). The stage's wall-clock stamps are finite on
only 5% of frames, but those few are monotone in storage order, which confirms
capture order, so the frame index serves as the clock:

```
predictors   median    P95   median gain   sessions improved
none           1.50   6.70            0%              0/23
clock          1.42   6.20            6%             15/23
pose           0.80   2.87           47%             23/23
both           0.94   3.59           37%             23/23
```

**Pose beats the clock in 23 sessions out of 23**, and the clock alone is worth
6% against pose's 47%. Finding 52 stands: the response is genuinely indexed by
where the head is. It simply gets redrawn between calibrations.

Adding the clock to pose makes things worse, which is the neighbour metric
being diluted by an uninformative axis rather than anything about drift.

### Finding 56 — the remaining floor is not velocity, and this stage cannot say more

Removing the position model leaves 0.79 deg. Latency is the standard
explanation for what position cannot reach: capture, landmarks, normalisation
and the network all cost time, so the estimate describes a head that has moved
on, and that error scales with velocity rather than position.

Fitting the six axis velocities on the leftover, same held-out blocks
(`scripts/check_motion_floor.py`):

```
predictors               median    P95   vs pose   improved over pose
pose                       0.79   2.60        0%                 0/23
pose+velocity              0.96   2.87      -21%                 0/23
pose+velocity+speed        0.98   2.97      -24%                 0/23
```

Worse, in every session. But the null is on data that cannot test the question,
and that is the more useful result. Per-frame head motion in this stage,
pooled over recent sessions:

```
axis     median      p90       p99
yaw      0.066    0.674     1.987   deg per frame
pitch    0.113    0.594     1.620
x        0.205    3.120     7.384   mm per frame
```

A median of 0.066 deg per frame is 2 deg/s. Only 6% of frames exceed 30 deg/s.
**The stage is a sequence of held poses, so it has no velocity to speak of**,
and this result neither supports nor contradicts the parallel copy's velocity
work, which was measured on continuously moving recordings.

What it does establish is sharper than the velocity question. The 0.80 deg
floor is measured on an essentially stationary head at a variety of held
positions. It is therefore not a dynamic effect at all: it is the error the
estimator makes at a given, settled head position that head position does not
predict. The same pose, twice, gives different errors.

### Where this leaves the 6-DoF goal

```
0.57 deg   still head at the neutral pose -- the network's own wander
0.80 deg   held poses, after the best possible model of head position
1.00 deg   what the shipped chain achieves under head motion
1.50 deg   the uncorrected estimator under head motion
```

Three things follow for the product, and they are all decisions rather than
directions.

The head-motion correction has to be local and it has to be re-measured every
calibration. A shipped population prior is worth 12%, and inheriting the
previous session's model is worth 18%, against 46% for measuring it now. There
is no version of this that ships as a constant.

A stale pose model should be discarded rather than reused. On several sessions
`nearest` scored worse than no correction at all, so inheriting one is not a
free head start; it is a coin flip.

And the 0.80 deg floor belongs to the estimator. It is not time, not geometry,
not velocity, and not position -- it is what the image does at a fixed
position, which is the same quantity Findings 40-49 were measuring as
within-fixation wander, now showing up as pose-indexed irreproducibility.
Making the network less sensitive to the image is the only lever left on it,
and Finding 49's fine-tuned checkpoint is the only thing that has ever moved
that number.

### Verification

`ruff check` and `ruff format --check` pass on all eight scripts added today.
The pre-existing lint failures elsewhere in `scripts/` are untouched. No
application code was modified; every script reads the stored runs and writes
only its own report.

## 2026-09-07 (continued 2) — the correction that transfers is the one that does not use the measured head pose

### Finding 57 — the floor is not noise: the network's own embedding predicts it

Finding 56 left the 0.80 deg floor as an error the estimator makes at a settled
head position that head position does not predict. The only other thing that
differs between two visits to the same position is the image, and the network's
512-value appearance embedding is stored for every frame of the stage, so that
is directly testable (`scripts/check_floor_is_appearance.py`).

Five hundred predictors against a few hundred frames will fit anything, so the
embedding is reduced to a fixed number of components computed on the training
blocks only, and the whole pipeline is run a second time with the embedding
rows permuted -- same dimensions, same capacity, no correspondence.

Held-out blocks of one second, 23 sessions, sweeping the budget:

```
components   pose   pose+appearance   pose+shuffled   real beats shuffled
         4   0.80              0.89            0.88                 4/23
        12   0.80              0.89            0.88                10/23
        30   0.80              0.81            0.92                20/23
        60   0.80              0.67            1.01                23/23
       100   0.80              0.65            1.07                23/23
       160   0.80              0.66            1.23                23/23
       240   0.80              0.67            1.52                23/23
```

**At a hundred components the embedding takes the floor from 0.80 to 0.65 deg**,
and the shuffled control degrades monotonically past it -- exactly what pure
capacity does. Real signal flat while its control collapses is as clean a
separation as this data affords.

My first run of this used twelve components and I recorded it as a negative
result. It was underfitting: the information is spread across many directions,
not concentrated in the leading few.

### Finding 58 — the embedding generalises to head positions the fit never saw

The pose model is local, so it cannot extrapolate by construction. Repeating
the same test with whole legs held out -- the fold being scored contains head
positions no training frame visited:

```
predictors            median    P95   vs pose   improved
none                    1.50   6.70      -10%       6/23
pose                    1.36   6.43        0%       0/23
pose+appearance         1.05   3.38       23%      20/23
pose+shuffled           2.38   7.44      -74%       0/23
```

The local pose model collapses from 47% to 10% when asked about an unvisited
position, which is expected. The embedding correction keeps working, improving
20 of 23 sessions and beating its shuffled control in 23 of 23.

This reconciles Finding 37, which measured appearance families overfitting and
costing 18% under head motion. There the appearance mapping was fitted on a
still-head calibration pass and asked about a moving one -- extrapolation from
data with no head motion in it. Here it is fitted on frames that span head
motion and asked about more of it. **Appearance features do not overfit head
motion; they fail when fitted without any.**

### Finding 59 — a correction fitted on other sessions entirely, and what it really uses

Generalising across pose is not generalising across sessions, and only the
second one ships. Holding out whole sessions, fitting on the rest, scoring on
the held-out one (`scripts/check_appearance_transfer.py`), 29 sessions:

```
shape                median    P95   median gain   improved
none                   1.46   6.47            0%      0/29
pose, linear           1.37   4.49            6%     17/29
pose, local            1.23   3.65           16%     24/29
appearance, linear     0.92   1.81           37%     24/29
appearance, local      1.15   2.91           21%     24/29
appearance minus pose  1.26   5.36           13%     15/29
shuffled control       1.49   6.34           -2%     15/29
```

**A linear model in the embedding, fitted on other sessions and applied
unchanged, removes 37% of the median and 72% of the tail** -- P95 from 6.47 to
1.81 deg. The shuffled control sits at -2% at every budget tested (20, 60 and
120 components give 30%, 29% and 37% real against -1%, -6% and -2% shuffled),
so this is not capacity.

The fourth row is the one that says what is happening. Strip from the embedding
everything a linear function of the six measured head axes can predict, and the
gain falls from 37% to 13%. **Most of what the embedding contributes is head
pose.** The finding is therefore not that appearance beats pose; it is that the
embedding is a better coordinate for pose than the measured pose is.

That explains Finding 53's transfer failure, and it explains why Finding 54
found nothing. I looked for the instability in the recorded optics -- focal
length, camera position and orientation -- and found no correlation. But the
correction's input is not the optics; it is solvePnP's pose output, computed
through a generic face model whose gain error Finding 51 already showed varies
by a factor of 2.3 between sessions. A correction indexed by an unstable
coordinate cannot transfer even when the response it encodes is stable. The
embedding is computed from the normalised image and never touches that
coordinate, so the same correction expressed in it survives the trip.

Note that linear beats local in the embedding, 0.92 against 1.15, the reverse
of the ordering in pose space. A local model in 120 dimensions is short of data;
the embedding is already a rich nonlinear encoding, so a linear read of it has
the capacity that a linear read of six pose numbers does not.

### The budget, revised

All on the neural ray at held head positions, still-head anchor removed:

```
1.46 deg   uncorrected
1.37 deg   linear in measured head pose, fitted on other sessions
1.23 deg   local in measured head pose, fitted on other sessions
1.00 deg   the shipped per-session chain
0.92 deg   linear in the embedding, fitted on other sessions
0.80 deg   local in measured head pose, fitted inside the session
0.65 deg   pose and embedding together, fitted inside the session
0.57 deg   still head at the neutral pose
```

The interesting line is 0.92. It is fitted on recordings the session never saw,
needs no calibration stage of its own, and lands close to what the current
per-session chain achieves. That is worth a live test on its own.

### What this does not establish

Every session here is the same person and the same camera, so this is transfer
across sittings, not across users. A population model is a different claim and
this data cannot make it.

The stage's target is always the screen centre, so all of it is measured at
central gaze. Finding 25 found eccentricity has structure of its own, and
nothing here says the correction holds when the user looks at a corner.

The correction predicts the neural ray's error, upstream of the personal screen
mapping. What it does to the final screen point after that mapping re-fits
around it is not measured, and the mapping has absorbed upstream changes before.

And it is fitted against one checkpoint's embedding. If the personal fine-tuned
checkpoint from Finding 49 ever ships, these coefficients describe a model that
no longer exists and have to be refitted.

### Verification

`ruff check` and `ruff format --check` pass on all ten scripts added today. The
pre-existing lint failures elsewhere in `scripts/` are untouched. No application
code was modified; every script reads the stored runs and writes only its own
report.

## 2026-09-07 (continued 3) — the embedding correction learned where the user was looking, not what the estimator does

### Finding 60 — scoping Finding 59: it works at the centre and nowhere else

Finding 59's correction was fitted on the centre-fixation stages of other
sessions and removed 37% of the median head-motion error and 72% of the tail on
a session it had never seen, with a shuffled control at -2%. The finding
recorded two limits and left them open: everything was measured at central
gaze, and everything was measured on the ray rather than on the point the user
sees.

The 25-point benchmark runs settle the first one. Same features, same neural
ray, different stage, different day, and targets across the whole panel. The
correction is fitted only on calibration centre-fixation stages, exactly as
before, and then applied to benchmark frames where the user is looking
anywhere (`scripts/check_benchmark_appearance_correction.py`). Both sides are
anchored on each run's own median error, so a constant offset is credited to
neither.

```
group           runs        none    corrected     shuffled   improved
all               50   1.78/4.02  9.89/15.75    1.92/4.25       0/50
moving head       22   2.61/6.75  9.23/14.63    2.83/7.33       0/22
still head        28   1.37/2.96  10.12/16.15   1.49/3.14       0/28
```

**It fails on every one of fifty runs**, taking the median angular error from
1.78 to 9.89 degrees. The shuffled control, meanwhile, sits at 1.92 -- barely
worse than doing nothing. So this is not a capacity artefact; the model is
confidently applying a large, wrong correction.

The regional breakdown says exactly what it learned. On the 5x5 grid, by
region, median across runs:

```
region                none   corrected
standard-2-2          0.65        0.20     the centre of the screen
confirmation-2-2      0.68        0.53
standard-2-0          1.12       13.93
standard-1-0          1.13       14.71
standard-0-4          1.12       16.09
```

**The correction improves the centre by 69% and destroys everything else**,
roughly in proportion to how far the target is from the middle. It learned the
centre-gaze manifold, not a property of the estimator, and the further the eye
goes from where it was trained the more confidently wrong it becomes.

### Why this was predictable, and what it says about the shipped design

The appearance embedding's job is to encode gaze direction; that is what the
network computes it for. A model fitted on frames where the gaze never moves
has no way to tell the part of the embedding that varies with head pose from
the part that varies with gaze, so it attributes all of it to pose. Applied
where the gaze has moved, it reads a different gaze as a different head
position and corrects for a head that is not there.

Finding 59's cross-session result was therefore real but confined: every frame
on both sides of it was centre gaze, so the model was interpolating inside its
training manifold the whole time. The 37% is a true measurement of a useless
correction.

This also retroactively justifies a design choice that had looked like a
limitation. The shipped correction is indexed by measured head pose despite
Finding 51 showing that coordinate's gain varies 2.3-fold between sessions, and
Finding 59 showed the embedding is a more stable coordinate for the same
physical quantity. But measured head pose has one property the embedding does
not: **it is independent of where the user is looking.** A correction indexed by
it can be fitted at one gaze direction and applied at another. That is worth
more than stability, and it is why the centre-fixation stage can teach a pose
correction at all.

### What would be needed to use the embedding

The embedding cannot be taught from a stage where gaze is constant. It needs
training frames in which gaze and head pose vary independently, so that the fit
can separate them -- which is precisely the protocol the parallel working copy
adopted today after finding its own motion refinement confounded: the eyes
track the target while the head moves independently on its own path. Its
recorded 0.97 and 0.98 correlations between head and target position are the
same confound seen from the other side.

Until such a recording exists, the honest position is that the 6-DoF budget
stands as Findings 50-56 left it, and the embedding is not a way to improve on
it.

### The budget, with Finding 59 withdrawn

```
1.46 deg   uncorrected, at held head positions
1.23 deg   local in measured head pose, fitted on other sessions
1.00 deg   the shipped per-session chain
0.80 deg   local in measured head pose, fitted inside the session
0.57 deg   still head at the neutral pose
```

The 0.92 line is gone. The 0.65 line -- pose and embedding together, fitted
inside the session -- is not withdrawn, because it was measured on held-out
blocks of a stage where gaze is constant on both sides of the split, but it
inherits the same warning and should not be assumed to survive at eccentric
gaze until it is tested there.

### Verification

`ruff check` and `ruff format --check` pass on all eleven scripts added today.
No application code was modified.

## 2026-09-07 (continued 4) — the missing data cannot be substituted, and under head motion the model family stops mattering

### Finding 61 — adding the centre-fixation frames to the training set does not buy head-motion robustness

Finding 58 offered a cheap reading of Finding 37: the appearance family fails
under head motion because it is fitted on the 25-point pass, where the head is
deliberately still, so it never sees its inputs move with anything but the eye.
If that were the whole story the fix would cost nothing, since every
calibration already records a centre-fixation stage full of head motion.

Tested directly (`scripts/check_motion_frames_in_training.py`): fit the
production families on the 25-point pass alone, then on the same pass plus the
centre-fixation frames labelled with the centre target they were looking at,
and score both on that session's own benchmark runs recorded minutes later.
The added frames all carry one target, so their total weight is set as a
multiple of one grid target's and swept rather than chosen.

51 benchmark runs across 29 sessions, `ray-appearance-20`, pixels of per-target
error:

```
weight of the added frames    still head      moving head
grid only                     53.1 / 98.1   106.7 / 267.9
x0.5                          49.0 / 97.6   113.5 / 268.3
x1                            47.8 / 95.7   116.5 / 270.1
x2                            48.7 / 94.0   113.2 / 272.4
x4                            49.6 / 92.3   111.1 / 272.4
```

**It improves the still head by 8-10% and does nothing for the moving head**,
if anything costing a few percent, at every weight tried. `ray-local-dense`
behaves the same way (103.8 to 109.0 moving) and `ray-affine`, which barely
uses appearance, does not move at all.

So Finding 58's reconciliation is only half right. Head motion in the training
set is not sufficient; it has to be head motion *at more than one gaze
direction*. Frames where the eye is pinned to the centre teach the model about
the centre, which is why the still-head numbers improve -- the centre target
gets more data -- and why nothing else does. This is Finding 60's mechanism
arriving from the other side, and it closes the door on substituting existing
recordings for the missing one.

### Finding 62 — with the head moving, the choice of screen model is worth nothing

The same 51 runs, each family fitted on its session's own 25-point pass, no
pose stage in the chain so the absolute numbers sit above production:

```
family               still head      moving head
ray-affine         68.0 / 115.4   103.8 / 223.1
ray-local          65.6 / 116.8   103.8 / 223.1
ray-local-flex     66.1 / 115.4   103.8 / 223.1
ray-local-dense    65.0 / 117.0   103.8 / 223.1
ray-appearance-12  60.7 / 110.9   127.8 / 312.6
ray-appearance-20  53.1 /  98.1   106.7 / 267.9
```

**Family choice is worth 22% with a still head and nothing at all once the head
moves.** The appearance family is the clear winner still -- 53.1 against 68.0 --
and under motion every family lands between 104 and 128 with the geometric ones
indistinguishable from each other.

This is Finding 37 confirmed on a much larger sample, and it sharpens what that
finding meant. The appearance family does not merely lose its advantage under
head motion; the entire model-selection machinery, which this project has spent
weeks refining, is choosing between options that are equivalent in the
condition that matters. The four geometric families coincide exactly on several
runs because the local variants fall back to their affine base when a session's
target coverage is thin, which is worth knowing separately.

The corollary is that head-motion accuracy is not a screen-mapping problem at
all. Whatever is limiting it sits upstream of the mapping, which is where
Findings 50-56 put it.

### Verification

`ruff check` and `ruff format --check` pass on the twelve scripts added today.
No application code was modified.

## 2026-09-07 (continued 5) — the temporal filter is set well above its own frontier

### Finding 63 — one parameter cuts the wander the user sees by 57% for one millisecond of lag

The still-head half of the goal is limited by wander rather than bias, and a
temporal filter is the only tool that acts on wander without touching the
estimator. Production runs one-euro at min_cutoff 1.2, beta 0.012. Those
numbers have never been measured against alternatives on real recordings.

Every benchmark run stores the unfiltered point per frame, the point actually
displayed, the target, real timestamps, and a phase label separating the
settling after a target jump from the collection that follows. So candidates
can be run causally over the same streams and scored on the two things that
trade against each other (`scripts/check_filter_frontier.py`).

The script's shipped-parameter candidate reproduces the stored displayed points
to **0.03 px**, so the instrument is the production filter and not an
approximation of it.

45 benchmark runs, pixels, lag measured as the time to cover 90% of a target
jump over and above what the unfiltered stream takes:

```
filter                    accuracy    P95   jitter   added lag   accurate   steadier
mean 15                       54.4  120.8     14.5      +399ms      27/45      21/45
median 15                     55.1  125.3     13.7      +234ms      25/45      14/45
one-euro 0.1/0.012            55.6  135.8      7.8       +67ms      17/45      45/45
one-euro 0.05/0.012           56.1  134.2      7.6       +67ms      17/45      45/45
one-euro 0.1/0.004            56.3  130.3      5.1       +67ms      16/45      45/45
one-euro 1.2/0.012 (shipped)  57.7  133.4     11.9       +66ms          -           -
mean 9                        59.2  123.6     15.0      +225ms      23/45       1/45
none                          64.7  124.2     25.2          0ms      21/45       0/45
```

**Dropping min_cutoff from 1.2 to 0.1 and beta from 0.012 to 0.004 takes the
within-fixation wander from 11.9 px to 5.1 px, steadier in 45 runs out of 45,
for one millisecond of extra lag on a target jump.**

That it costs nothing in lag is not luck; it is how one-euro works. The filter
widens its own cutoff in proportion to the signal's speed, so during a jump the
beta term dominates and min_cutoff barely participates. min_cutoff governs
behaviour while the eye is still, which is exactly where the wander lives and
exactly where a low value belongs. The shipped 1.2 leaves most of that on the
table.

### The accuracy column is a coin flip, and that is the more interesting half

No candidate reliably improves per-target accuracy. The best of them wins 27
runs out of 45, and **not filtering at all wins 21 of 45** against the shipped
filter. The pooled medians suggest otherwise -- 64.7 unfiltered against 57.7
filtered -- but that gap is carried by a minority of runs, and the paired count
is the honest test.

The reason is structural. The benchmark scores each target by the median of the
estimate over roughly 27 collected frames, which is itself an average over the
same noise the filter removes. **The benchmark cannot see what the filter does.**
It measures a statistic the user never experiences, and it is blind to the one
the user stares at.

That is worth stating plainly because the project's own GOOD bar -- median
<= 20 px, P95 <= 45 px -- is built on that per-target median. A change that
halves what the user sees moving would not move that number at all, and a
change that improved it might do nothing for the cursor. Both halves of the
goal need the jitter reported next to the accuracy, not folded into it.

Heavy averaging is the exception: mean-15 does improve accuracy fairly
reliably, 54.4 px and 27/45, but at +399 ms it produces a cursor that arrives
after the user has looked away, and its jitter is worse than one-euro at a
tenth of the lag.

### What this does not establish

These recordings contain no target jump between 60 and 200 px -- a 25-point
grid on this panel puts its nearest neighbours some 300 px apart -- so every
lag number here describes a large saccade. A low min_cutoff attenuates slow
movement by construction, and reading or moving between nearby controls is
made of exactly the movements this data cannot test. The parameter change is
free on the evidence available and its cost, if any, sits precisely where the
evidence stops.

Finding 46 also matters here: about half the within-fixation wander is the eye
genuinely drifting. Suppressing it is a legitimate choice for a cursor, but it
is deliberately blinding the tracker to real movement, and an application that
wants fixation dynamics rather than a pointer should not run this filter at
all.

### Verification

`ruff check` and `ruff format --check` pass on the thirteen scripts added
today. No application code was modified; the shipped filter parameters are
unchanged, and this records what changing them would buy.

## 2026-09-07 (continued 6) — the filter parameters become switchable, and the suite stops depending on this machine

### The filter change, behind an environment switch rather than a new default

Finding 63 measured that min_cutoff 0.1 with beta 0.004 takes the
within-fixation wander from 11.9 px to 5.1 px, steadier in 45 recordings out of
45, for one millisecond of extra lag on a target jump. That is a large win on
the number the user actually watches.

It is not the new default, for a reason the same finding records: no recording
in this project contains a target jump smaller than 300 px, so nothing here can
measure what a low steady-state cutoff does to reading or to moving between
nearby controls, which is where a sluggish cursor would be felt. Shipping a
comfort setting on evidence that stops exactly short of the comfort question
would be the same mistake as every offline result in this log that a live
session then contradicted.

So `OPENGAZE_FILTER_MIN_CUTOFF` and `OPENGAZE_FILTER_BETA` override the
defaults, per parameter rather than as one preset, so the whole measured trade
curve can be walked live instead of choosing its answer in advance. A value
that will not parse falls back to the shipped one rather than preventing
startup. Every calibration and benchmark run already records the active filter
parameters in its metadata, so a run made this way says so afterwards.

A test encodes the mechanism, not just the plumbing: at a lower cutoff a held
fixation must come out steadier while a saccade must not arrive later. If a
future change ever makes the steadier setting also the slower one, that trade
is gone and this catches it.

### The regression suite was reading the developer's registry

Running the full suite surfaced one failure,
`test_saved_validated_measured_geometry_restores_derived_scale_and_bias`,
expecting a camera anchor of (0, 178, 12.5) and getting (0, 178, 0). It
reproduced with the day's work stashed, so it was not mine.

`MainWindow` initialises its geometry controls from `QSettings("OpenGaze",
"OpenGaze Desktop")` -- the Windows registry -- and fifteen values enter that
way: screen size, camera gap, the three camera offsets, monitor and camera
rotations. The test never set any of them, so its expected numbers were
whatever the author's last live session had left behind. The 178 is a 33.6 cm
screen with a 10 mm gap; the 12.5 is a lens depth offset saved on that machine
and not on this one.

**A test suite that reads the registry cannot verify anything.** Its result is a
statement about the machine. With the settings redirected to a throwaway ini
file the same test produces (0, 159.5, 0) -- the defaults declared in
`eyetracker.config` -- which is the number the code actually computes.

`tests/conftest.py` now performs that redirection for the whole session, and
the test states its own preconditions instead of inheriting them. Setting
`QSettings.setDefaultFormat` alone is not enough: the two-argument constructor
still resolved to the native backend here, so the class the window imports is
replaced with one that opens a file.

424 tests pass, Ruff check and format pass across application and tests.
`docs/ACCEPTANCE.md` carried "270 tests pass" as evidence for the Regression
suite row; that row now records the count, the defect and the fact that earlier
passing claims were not reproducible on a clean install.

Worth noting what this does not say. No test was found to be asserting the
wrong behaviour; one was found asserting the right behaviour with numbers only
one machine could produce. But the same coupling applied to every main-window
test, and it is the kind of thing that hides a real regression rather than
inventing a false one.
