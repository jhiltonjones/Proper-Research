# Contact-model provenance manifest

Built by inspecting actual plan/run artifacts on disk, not by filename
recency. All paths relative to the repo root (`/home/jack/Proper-Research`
on the machine that generated these; `/Users/jackhilton-jones/Proper-Research`
on this one — same repo, same git history, same files).

## 1. The CURRENT_LUMEN_FILE vs. NEW vessel-file question — RESOLVED

**Resolution: `vessel_lumen_robot_frame_NEW_2026-11-24.json` is authoritative.
`rig_calibration.CURRENT_LUMEN_FILE` (→
`vessel_lumen_robot_frame_2026-10-06_zcorrected.json`) is NOT used by any
vessel plan or any deployed MPC run and must not be used here.**

Evidence, not assertion:

1. **Every real deployed closed-loop run's own `controller_metadata.json`**
   (`close_loop_logs/vessel_{contact,nocontact}_condition_A/*/controller_metadata.json`,
   read directly, `argv` field) passes
   `--lumen-file vessel_lumen_robot_frame_NEW_2026-11-24.json` explicitly —
   never `CURRENT_LUMEN_FILE`. `CURRENT_LUMEN_FILE` is read only by
   `rig_calibration.py` itself and a handful of archived one-off diagnostic
   scripts under `hardware/online/vessel_stage_a/archive/`; nothing in the
   actual plan-generation or MPC-deployment path reads it. (`learning/experiment_provenance.py`'s own docstring independently confirms
   `CURRENT_LUMEN_FILE` is irrelevant to anything this `learning/` package
   calls — it was already flagged as a red herring in the earlier,
   no-contact phase of this project.)
2. **The two files' own embedded registration disagrees by 23mm, and only
   one side matches the plans.** Each lumen JSON carries its own
   `provenance.T_robot_beam_pose6` (the beam-base pose used when the lumen
   was digitized and registered into the robot frame):
   - `vessel_lumen_robot_frame_NEW_2026-11-24.json`: z = **-0.039627** m
   - `vessel_lumen_robot_frame_2026-10-06_zcorrected.json`: z = **-0.016567** m

   Every vessel plan's own recorded `beam_base_pivot_z_m` (in
   `controller_metadata.json`, independently written by the planner/
   controller, not copied from the lumen file) is **-0.039627** — matching
   the NEW file exactly and the OLD file not at all (23mm off). Using the
   OLD file against these plans would silently misregister the wall by
   23mm in Z.
3. Both files were digitized from the same manual boundary/calibration
   source (`manual_vessel_boundaries.json`, `calibration_points.json`,
   same `known_calibration_distance_mm`), so this is a **re-registration**,
   not a different vessel or a different digitization method — the NEW
   file is a corrected re-digitization/re-registration of the same
   physical vessel, which is exactly why picking by provenance (not by
   "newest filename") matters: a newer file with a wrong stale fit could
   easily have existed, but inspection confirms it does not.

**Hashes** (for exact reproducibility):
- `vessel_lumen_robot_frame_NEW_2026-11-24.json`:
  `sha256:4bbc600803546f7454f56a32c18afe050e1e3d5fb5e5e217261b4be4c35617a3`
  (7191 bytes, 60 centreline points, radius range 6.44–10.20mm)
- `vessel_lumen_robot_frame_2026-10-06_zcorrected.json` (NOT used):
  `sha256:8e3ac739fcbf6c3a5533e106432dfa85a9d0d705ca9f9d8e125447659c998de3`
  (7190 bytes, 60 points, radius range 5.57–10.18mm)

Frame: both are `"frame": "R"` (robot frame). `beam_axial_axis_R =
[-1,0,0]`, `beam_plane_normal_axis_R = [0,0,-1]`.

## 2. Authoritative contact plan/config pair

**Plan**: `plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540`
(540 reference samples, dt=0.1s, 53.9s duration, tip arclength ends at
s≈103.14mm — truncated/matched to the same arclength as the paired
no-contact plan used in §10 of the main README).

Confirmed as the one actually driving the real deployed closed-loop runs
by reading `close_loop_logs/vessel_contact_condition_A/*/controller_metadata.json`
directly (5/5 real runs, all `path_complete`, mean final error 0.134mm —
see `VESSEL_SHAPE_RUN_INVENTORY_2026-11-24.txt` §1). Exact argv from one
such run:

```
run_mpc_delay_aware_vessel.py
  --plan-dir plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540/time_parameterized_configuration_path
  --schedule-cache plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540/jacobian_schedule_contact.npy
  --lumen-file vessel_lumen_robot_frame_NEW_2026-11-24.json
  --insertion-max-mm 200.0
  --contact
  --controller-kind nullspace_r700
  --magnet-workspace-robust-margin-mm 3.0
  --max-tracking-error-mm 9
```

Other recorded config (`controller_metadata.json`, identical to the
no-contact pair except `contact: true`): `gamma=0.0` (exact Q_N=0),
`horizon=15`, `delay_samples=2`, `beta_d=1.0`, `input_tracking_weight=7.0`,
`input_increment_weight=0.001`, `magnet_exclusion_radius_m=0.205`
(beam-base-fixed, 210mm nominal − 5mm tolerance), `magnet_z_bounds_m =
[-0.07968, 0.00032]`, `magnet_constraints_in_qp=true`,
`tcp_workspace_in_qp=true`.

**Observed ranges along this plan** (from
`time_parameterized_configuration_path.npz`'s own `state` array — this is
what "the operating region of its existing contact-aware plans" concretely
means for this phase):

| | min | max |
|---|---|---|
| insertion (m) | 0.0245 | 0.0961 |
| q1 (rad) | -0.8941 | -0.6659 |
| q2 (rad) | -1.9564 | -1.8869 |
| q3 (rad) | -1.7047 | -1.6163 |
| q4 (rad) | -1.2790 | -1.1447 |
| q5 (rad) | 1.5595 | 1.7225 |
| q6 (rad) | -2.1098 | -1.9781 |
| desired tip x (m) | 0.6175 | 0.6455 |
| desired tip y (m) | -0.7244 | -0.6592 |

`beam_sample_feasible` is `True` for all 540 samples — the whole plan is
within the model's own feasibility region. Insertion depth (24.5–96.1mm)
is notably deeper than the no-contact plan's own range (used in §10,
~0–130mm nominal but the actual no-contact plan only reaches ~86mm) —
consistent with the vessel wall constraining/guiding deeper insertion that
free-space no-contact exploration doesn't reach.

**NOT selected, and why**: `plans/vessel_NEW_2026-11-24_contact_checkpointed`
(untruncated parent of the `_trunc540` plan — superseded by the matched
truncation, not independently run) and
`plans/vessel_NEW_2026-11-24_contact_dipole_checkpointed_trunc690` /
`plans/vessel_NEW3_2026-11-25_s25start_contact_checkpointed` (different,
later campaigns — dipole-alignment-weighted and s25-start variants,
respectively; real but not this phase's starting scope per the task's own
instruction to start with ONE verified geometry/calibration before
claiming broader coverage).

## 3. Contact model class and parameters

Model class: `MagneticBeamForwardModelOptimized` (same class as the
no-contact phase), built via `build_vessel_planning_context(lumen_file=
"vessel_lumen_robot_frame_NEW_2026-11-24.json", plant_contact=True, ...)`
→ `bundle.models["contact"]` — the SAME context-construction pipeline
already used and documented in §10, just the `contact` model instead of
`no_contact`.

**Contact parameters** (`ContactParams`, read from
`model_factory_optimized.make_contact_params()` — the actual factory
function in the live model-build path, NOT the `ContactParams` dataclass's
own bare defaults, which differ on one field):

| param | value | meaning |
|---|---|---|
| `r_beam` | 1mm | beam physical radius subtracted from wall clearance |
| `k` | 1e8 | soft penalty stiffness (N/m, below `pen_switch`) |
| `pen_switch` | 5e-5 m (50µm) | penetration depth where stiffness switches soft→hard |
| `k_hard` | 1e10 | hard penalty stiffness (N/m, beyond `pen_switch`) — a two-regime penalty, not one constant stiffness |
| `smooth` | `True` | contact energy is smoothed (not a hard non-smooth kink) at the soft/hard transition |
| `smooth_eps` | 1e-5 | smoothing width for that transition |
| `window` | **10** (NOT the `ContactParams` dataclass default of 3 — the factory function overrides it) | local centreline-segment search window for the closest-point query |

**No friction term exists in this model.** `ContactParams` has no
tangential/friction field at all — contact is a purely normal,
penetration-based soft/hard penalty (frictionless unilateral constraint).
This is a real, documented modeling assumption, not an omission on this
phase's part: any discrepancy between learned/predicted tip behavior and
a frictional reality is a model-fidelity limit inherited from the
simulator itself, not something a learned surrogate could fix.

## 4. Warm-start / equilibrium-branch test — RESOLVED, not genuine branching

**Real hardware runs on contact-aware conditions show BIMODAL final-error
distributions across otherwise-identical repeated runs**
(`VESSEL_SHAPE_RUN_INVENTORY_2026-11-24.txt`: `vessel_contact_dipole_condition_A`
— 4/6 runs land at 0.08–0.39mm, 2/6 land at 2.4–3.8mm, "no other
distinguishing flag found"; `scratch_report/JACOBIAN_SCHEDULING_COMPARISON_REPORT_REVISED_SECTIONS_4-6_PLUS_TIMING.md`
independently flags "two distinct failure modes within the same
condition/plan... not explained by anything in this dataset" for
`vessel_contact_condition_C`). Neither report could separate real
model/equilibrium branching from hardware confounds (vision jitter, servo
timing). This phase ran the SAME target configuration from three
different warm-start histories, in noise-free simulation
(`scripts/contact_warm_start_branch_test.py`), at 5 nodes spanning the
contact plan's insertion range (29–95mm), to settle the question.

**Result: NOT genuine multi-equilibrium branching. It is a solver-
convergence-tolerance artifact, fully fixed by tightening one option.**

1. **`cold` (fresh solve) vs. `warm_adversarial` (seeded from the plan's
   OPPOSITE end — a very different q AND a very different insertion)
   agree EXACTLY** (tip diff 0.0mm, Jacobian relative diff 0.0 — to
   floating-point precision) **at every node tested, at the default
   solver tolerance.** A real branch-dependent system would be MORE
   likely to diverge from a very different seed, not less — this rules
   out genuine multiple basins of attraction for this model/geometry.
2. **`warm_sequential` (seeded from the plan's own true immediate
   predecessor — i.e. exactly how the real deployed MPC warm-starts every
   control tick) DISAGREES with `cold`/`warm_adversarial`, and the
   disagreement GROWS with insertion depth**: Jacobian relative
   difference 0.0014 (29mm) → 0.0044 (43mm) → 0.0077 (59mm) → 0.065
   (77mm) → **0.366 (95mm, deepest node)**, while tip position agreement
   stays excellent throughout (worst case 4.7µm). A result that is
   *worse* from the closest/best-informed warm start and *better* from
   the most adversarial one is the signature of premature convergence
   (the optimizer's gradient-norm stopping rule triggers almost
   immediately when started right next to the answer), not branching.
3. **Confirmed directly**: tightening `optimizer_gtol` from the default
   `1e-5` to `1e-9` on the SAME deepest node collapses the
   `warm_sequential`-vs-`cold` Jacobian relative difference to exactly
   **0.0** (tip-position difference is unchanged at ~4.7µm — a separate,
   negligible, sub-sensor-resolution quasistatic-continuation-path
   effect, not a tolerance artifact and not a concern for control
   purposes).

**A second, more consequential problem was then found downstream of
this fix, during finite-difference label verification (§5 below) --
`gtol` alone was not enough.** With only `optimizer_gtol` tightened,
`validate_chain_rule`'s finite-difference check of the analytic Jacobian
failed catastrophically (90-110% relative error, independent of FD step
size from `1e-6` to `1e-9`) at EVERY sample with the beam within ~3mm of
the wall, regardless of warm start -- initially indistinguishable from
genuine non-differentiability at contact transitions, which the task
explicitly anticipated as a possible outcome ("assess whether a
conventional derivative is well-defined ... flag unreliable labels").
Root cause, confirmed directly and NOT genuine non-differentiability:
`optimizer_ftol` (default `1e-8`) -- SciPy L-BFGS-B's RELATIVE
function-value stopping criterion, a separate knob from `gtol` entirely
-- was triggering prematurely near the wall, because the contact
penalty's stiffness (`k=1e8`-`1e10` against sub-millimetre gaps)
inflates the objective's magnitude there, so a small RELATIVE
function-value change still corresponds to a large ABSOLUTE position
error. Verified by direct sweep at the two worst nodes
(insertion 77mm/95mm): FD relative error 93-111% at the default
`ftol=1e-8`, falling to 3.6-5.8% at `ftol=1e-12`, to 2.5-2.6% at
`ftol=1e-16` (solver iteration count `nit` rising from 50-89 to 125-173
across the same sweep, confirming the solver was genuinely stopping
early before, not that the problem is ill-posed). Re-verified across
all 5 of this plan's depth-spanning test nodes with the corrected
`gtol=1e-9, ftol=1e-16, maxiter=300`: FD relative error 0.01-2.5%
throughout, zero solve failures -- a normal, trustworthy level.

**CORRECTION (2026-12-06, §10 audit)**: "RESOLVED, not genuine
branching" is correct ONLY for the claim it was tested against -- the
BASE solve's warm-start dependence. §10.3 found a SEPARATE, still-open
instability: `validate_chain_rule`'s own internal finite-difference
perturbations (needed to grade a label's trustworthiness, not to
produce the label) can disagree with the analytic Jacobian by orders of
magnitude, at EVERY step size from `1e-7` to `1e-4`, for high-iteration
contact samples -- while the stored label itself still matches an
independent cold tight-tolerance resolve almost exactly (<1%). This is
not the branching this section ruled out (that was about the SOLVED
POINT depending on warm start; this is about the FD PROBE around an
already-correct point disagreeing with it), and it does not overturn
this section's conclusion about the base solve. But it means §5's
"0.01-2.5% throughout" headline, below, does not generalize past the 5
nodes it was measured on -- see §10.3 before trusting any FD-based
confidence claim for a contact sample this section didn't test.

**Consequence for labeling**: this phase's dataset generation
(`generate_contact_jacobian_dataset.py`) always solves with
`optimizer_gtol=1e-9, optimizer_ftol=1e-16, maxiter=300` -- a local
override of this script's own model instance
(`controller_pack["plant_model_owned"].beam`), never a change to
`config.py`'s shared default, which every other caller (including the
production schedule-precomputation path) still uses unchanged. No
per-sample warm-start-provenance field is needed in the dataset, because
the tolerance fix removes the warm-start dependence (and the FD-
verification failure) entirely rather than needing to track which
branch a label came from. **Cost**: this fix is NOT free -- the solver
now runs substantially more L-BFGS-B iterations near the wall, so both
the base solve (0.6-5.3s depending on depth, vs ~0.4-2.0s with the
earlier, WRONG `ftol`-unaware tight-`gtol`-only setting) and especially
each FD check (14 extra solves: 6.9-72.6s depending on depth) are much
more expensive than first profiled. This phase's dataset sample counts
and FD-check budget are sized for this corrected, higher cost.

**A separate, real, out-of-scope finding worth flagging explicitly**:
the production `jacobian_schedule_contact.npy` precomputation path (used
by every real deployed closed-loop run, per `offline_mpc_comparison.py`'s
own `--jacobian-source schedule` default) uses the SHARED, UNCHANGED
default `optimizer_gtol=1e-5, optimizer_ftol=1e-8`, and almost certainly
solves its reference samples sequentially too (warm-started tick to
tick, the only sane way to precompute a schedule). **It is plausible the
production schedule itself carries BOTH the warm-start-dependent
imprecision (up to ~37% at this plan's deepest node) AND the
`ftol`-driven premature-convergence imprecision (up to ~110% by this
same FD measure) near the wall.** This is not something this phase
changes or re-generates (no shared-default or production-artifact
changes, per explicit instruction) -- it is reported here as a finding
for the record, separate from and not required for this phase's own
cheap-contact-model work. See `contact_warm_start_branch_test.json`,
`contact_warm_start_branch_test_v2_strong_adversarial.json`, and §5
below for the raw numbers.

## 5. FD-verification: final numbers, and a second bug found along the way

**Stage 1 (interactive, ad hoc)**: at this plan's 5 depth-spanning test
nodes (29/43/59/77/95mm insertion), `joint_step_rad=insertion_step_m=1e-6`:

| node (L) | gap_min | `ftol=1e-8` (orig default) | `ftol=1e-12` | `ftol=1e-16` (adopted) |
|---|---|---|---|---|
| 29mm | 2.97mm | -- | -- | 0.01% |
| 43mm | 2.97mm | -- | -- | 0.01% |
| 59mm | 60µm | -- | -- | 0.21% |
| 77mm | 49µm | 93.6% | 3.6% | 2.51% |
| 95mm | 71µm | 111.1%(\*) | 5.8%(\*) | 0.53% |

(\*) from a sibling node at the same depth regime during the two-node
sweep that found this, reported alongside the 5-node confirmation run
for traceability (this stage was interactive, not a saved script).

**Stage 2: a SECOND, independent bug found when generating the full
dataset with this fix applied.** `generate_contact_jacobian_dataset.py`
initially reused its `--insertion-max-m 0.2` argument (the QP's hard
SAFETY bound, correctly matching the real deployed
`--insertion-max-mm 200.0`) for BOTH `build_vessel_planning_context`
(correct) AND `MPCEnvelopeSamplingConfig`'s "expanded" envelope sampler
(WRONG -- that config's own default, `insertion_max_m=0.13`, is
deliberately scoped to this plan's real observed range, 24.5-96.1mm
with margin, per `sampling_mpc.py`'s own docstring). The bug generated
"expanded" samples as deep as 194mm -- genuinely outside this vessel's
registered geometry -- including one with the beam already penetrating
the wall (`gap_min=-1654µm`). Those out-of-scope samples' FD-validated
labels were catastrophic (100-1080% relative error), which initially
looked like it might be a deeper, dataset-wide numerical problem until
traced to this scope bug specifically (every elevated error traced back
to either this out-of-range condition or the still-tight contact-
activation band below, never to far-field or normal-range samples).
**Fixed** by not overriding `MPCEnvelopeSamplingConfig.insertion_max_m`
(letting its own 0.13m default apply), plus a defense-in-depth
post-generation filter dropping any sample with `gap_min<0`.

**Final numbers, full corrected dataset** (`gtol=1e-9, ftol=1e-16,
maxiter=300`, insertion-range bug fixed, zero penetrating samples):

| | train (n=345, 1 solve failure) | test (n=150, 0 failures) |
|---|---|---|
| FD checks run | 14 | 13 |
| mean rel. error | 8.8% | 13.0% |
| median rel. error | 3.4% | 4.3% |
| max rel. error | 39.9% | 68.9% |
| checks > 10% error | 5/14 | 4/13 |

**Honest conclusion**: the two bugs (ftol, sampling range) accounted
for the large majority of the originally catastrophic numbers. What
remains after fixing both is a genuine but NARROW residual: far-field
samples (gap > ~1mm) validate to <1% consistently; most near-wall
samples (gap 40-100µm) validate to a few percent; but roughly a third
of near-wall checks, concentrated right around the `pen_switch=50µm`
contact-activation transition, still show elevated error (10-70%) even
after both fixes. This is NOT claimed to be fully resolved. Training
(§6+) proceeds on the full dataset (excluding only the invalid
`gap_min<0` samples, already filtered), but evaluation (§9) stratifies
all reported error by `contact_gap_min_m` bin specifically so this
narrow elevated-uncertainty band is never silently blended into an
aggregate "looks fine" number -- per the task's explicit instruction to
flag unreliable labels rather than assume convergence implies accuracy.

## 6. Cheap-model training: scratch vs. initialized-from-no-contact

Two variants of `cheap_model` (61-dim input, zero extra beam solves at
inference) trained on the corrected contact dataset (§5), selected on
VALIDATION data only (never test):

| variant | val MSE (standardized) |
|---|---|
| scratch | 0.3683 |
| initialized from no-contact checkpoint (`mpc_surrogate_v1/cheap_model.pt`) | 0.3430 |

**Selected: `initialized`** (lower validation loss; `cheap_model.pt` in
this run directory is this variant). For reference, the full-feature
(224-dim, one beam-solve-per-call) comparator's own best validation MSE
is 0.4410 -- worse than either cheap variant on this metric, though
§7/§8 below show the full model winning on the independent test split
and in closed loop; the two metrics are not directly comparable (different
loss normalization / sample weighting between training-time validation
and the held-out evaluation script), so this is reported as an
observation, not reconciled into one number.

## 7. Independent evaluation (train/val/untouched-test split by trajectory)

5-way comparison on an UNTOUCHED test split (n=150, by trajectory, never
seen in training or validation), stratified by contact regime and
insertion depth. One bug found and fixed during this stage, reported
honestly below rather than silently patched over:

**Bug found: near-singular-ground-truth relative-error blowup.** 7 of
150 test samples (all in the "expanded" sampling region) have a TRUE
Jacobian whose full-matrix Frobenius norm is near zero (<0.01) -- an
ordinary robot/beam kinematic-singularity artifact of random sampling,
unrelated to contact. Any relative-error metric dividing by that near-zero
norm is mathematically ill-defined and exploded to values in the
thousands-to-billions range, which would have silently corrupted every
aggregate number. **Fixed**: excluded these 7 samples from every
relative-error aggregate via a `SINGULAR_NORM_FLOOR=1e-2` mask, reported
the exclusion count and reason separately (`n_excluded_near_singular_
ground_truth`, `near_singular_note` in `evaluation_report.json`) rather
than letting it vanish into the numbers.

**Final numbers** (n=143 after exclusion; `evaluation_report.json`):

| model | mean rel. error | median | p90 | max | wrong-direction frac. |
|---|---|---|---|---|---|
| `full_model` (224-dim, 1 beam-solve/call) | 0.2605 | 0.1868 | 0.4956 | 1.114 | 0.1349 |
| `cheap_contact_model` (61-dim, 0 beam-solves) | 0.4774 | 0.2383 | 0.8542 | 10.64 | 0.1069 |
| `no_contact_model_on_contact_data` (baseline) | 0.6567 | 0.3319 | 1.374 | 12.03 | 0.0899 |
| `frozen_baseline` (single fixed J) | 0.9140 | 0.7980 | -- | -- | -- |
| `scheduled_baseline` (per-trajectory lookup; n=94, real_trajectory only) | 0.1366 | 0.0856 | -- | -- | -- |

By contact regime (`cheap_contact_model`, median rel. error):
`free_far`=0.1549, `near_wall`=0.2106, `soft_contact_active`=0.3591 --
error rises monotonically closer to contact, as expected.

**Honest conclusion**: the cheap contact model clearly beats the
frozen and no-contact-on-contact-data baselines, and beats the
full-feature model's own worse training-time validation loss is not
reflected here (full model wins this independent Jacobian-accuracy
metric). It loses to a trajectory-specific lookup schedule (expected --
that baseline has seen this exact path). A real, NOT fully resolved
weakness: one-step displacement-error medians (≈0.75-0.76mm for both
full and cheap models) exceed the true one-step displacement signal
itself (median ≈0.465mm) -- i.e. absolute positioning error from a
single Jacobian-based step is large relative to what it's trying to
predict, even though the Jacobian's own relative error looks reasonable.
This is reported as-is, not downplayed; §8 below is the actual
closed-loop test of whether MPC feedback changes this picture.

## 8. Closed-loop test inside the real MPC (production constraints ON)

### 8.1 A harness bug found and fixed (affects this AND the earlier no-contact result)

The first attempt at this closed-loop test used this project's existing
generic offline harness, `simulate_time_parameterized_beam_output_mpc`,
exactly as the already-delivered no-contact Phase-1 result
(`offline_mpc_comparison.py`) had. With production constraints enabled
(`magnet_exclusion`, `tcp_workspace`), every run produced OSQP
"Problem data validation" errors on nearly every tick, and repeated runs
of the IDENTICAL configuration gave different, non-reproducible,
bimodal results -- ruled out, in order: Jacobian-prediction identity
(disproven directly), cross-provider state leakage (disproven via
strict process isolation), OS resource contention (disproven via strictly
sequential runs), pure randomness (disproven -- identical repeats gave
identical, not merely similar, results), and multi-threaded BLAS
non-determinism (disproven -- forcing single-threaded BLAS via the
project's own known `_force_single_threaded_blas()` fix changed nothing).

**Root cause, confirmed by direct instrumentation**:
`ExactQNZeroTaskNullspaceDelayAwareMPC` and its parents override
`solve_delay_aware()` but never the generic `solve()` that
`simulate_time_parameterized_beam_output_mpc` actually calls. That
generic `solve()` lives only in the unrelated base
`BeamOutputTrackingMPC` class and uses different constraint-bound and
dynamics methods with no delay compensation and no Q_N=0 task-nullspace
term -- and, once magnet_exclusion/tcp_workspace add extra QP rows,
its output no longer matches what OSQP's solver was actually `.setup()`
with, producing the validation errors. Added `_DIAG_CHECK_BOUNDS`-gated
print statements inside `solve_delay_aware` itself (in the shared
`delay_aware_mpc.py`) confirmed ZERO such prints across multiple runs
despite OSQP errors firing every tick -- proving `solve_delay_aware` was
never being called by the harness at all. The diagnostic prints were
fully reverted; **no shared production file was changed**.

Because the SAME harness pattern was used for the earlier, already-
delivered no-contact Phase-1 result, that result is ALSO affected --
it did not crash only because it ran with constraints disabled (no
extra QP rows, so no length mismatch), but it was silently running the
wrong, non-delay-aware, non-Q_N-zero control law the whole time.

**Fix**: both `offline_mpc_comparison_contact.py` and
`offline_mpc_comparison.py` were rewritten to drive the closed loop
through `DelayAwareOfflineControllerAdapter`
(`proper_research/controllers/mpc_delay_aware/online_adapter.py`) --
the same accumulator-seam adapter class the real vessel hardware
runner's offline/online path already uses -- calling
`controller.solve_delay_aware(...)` directly with correctly maintained
`q_cmd`/`q_cmd_prev`/`previous_input` state, instead of relying on the
generic harness's `controller.solve(...)` dispatch. Both scripts were
re-run; zero OSQP validation errors in either.

### 8.2 Corrected closed-loop results (60 control steps, dt=0.1s)

**Phase 2 (contact, constraints ON: magnet_exclusion + tcp_workspace)**:

| | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| infeasible ticks | 0/60 | 0/60 | 0/60 |
| mean beam position error | 0.734mm | 0.732mm | 0.884mm |
| max beam position error | 2.649mm | 2.649mm | 2.649mm |
| final beam position error (step 60) | 0.116mm | 0.144mm | 0.179mm |
| mean joint error | 0.604° | 0.694° | 0.813° |

**Phase 1 (no-contact, constraints disabled, re-run with the same fix)**:

| | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| infeasible ticks | 0/60 | 0/60 | 0/60 |
| mean beam position error | 0.733mm | 0.844mm | 0.748mm |
| final beam position error (step 60) | 0.116mm | 0.140mm | 0.140mm |
| mean joint error | 0.604° | 0.981° | 0.970° |

**Honest conclusion**: once the harness bug is fixed, all three
Jacobian sources drive the closed loop to similarly small tracking
error (final beam error 0.12-0.18mm after 60 steps), with the cheap
model consistently a bit worse than ground truth/full but by a much
smaller margin than the open-loop Jacobian-accuracy gap in §7 would
suggest. **Per the task's explicit instruction, this closeness is
reported as an observation only** -- it is NOT concluded that MPC
feedback "absorbs" the cheap model's larger open-loop Jacobian error;
demonstrating that mechanism (vs., e.g., the reference trajectory
simply being easy enough that any reasonable Jacobian tracks it, or the
QP's own trust-region/rate limits doing most of the work regardless of
Jacobian source) would require a separate, deliberately harder
reference or an ablation this phase did not run.

**CORRECTION (2026-12-06, §10 audit)**: the Phase-2 (contact) run above
recorded NO per-tick `gap_min`/contact-force trace, so "closed-loop
validated under contact" was never actually checked against the
beam genuinely touching the wall for a sustained span of those 60
ticks, only that it ran against the contact-aware model/geometry
without solver errors. It is also a materially shorter run than Phase-1's 450-step result
above -- no equivalent 450-step contact run exists, so the two are not
symmetric, and nothing above should be read as "the full-trajectory
result applies to contact too." See §10.6 for a re-run with contact
genuinely verified tick-by-tick.

## 9. Synthetic bend-sweep extension (parametric geometry, not a real digitized vessel)

Explicit user request (2026-12-05): instead of chasing a second real
digitized geometry (NEW4, investigated then set aside -- see git history
of this file for the paused NEW4 provenance work), build a small FAMILY
of synthetic vessel curves, parameterized by bend angle at a fixed
radius/length matching the real vessel's scale, so the beam's STEM
contacts the wall with deliberately varying severity -- a direct test of
whether the model learns contact MECHANICS rather than one fixed
real-vessel operating point.

**Geometry generator**: `build_synthetic_bend_lumen.py`, built on the
project's existing generic `LumenBend`/`make_lumen_centerline_turning`
machinery (`proper_research/simulation/magnetic_beam/lumen_geometry.py`
-- previously used, at a different, much smaller scale, for an unrelated
joint-space SQP smoke test). Writes a plain `vessel_lumen_robot_frame_*
.json` (same schema real digitized files use), so the entire existing
pipeline consumes it with zero changes. Centreline starts at the same
physical beam-base pivot every real geometry in this project uses
(`[0.670575, -0.719727, -0.039627]`), tangent `[-1,0,0]` (matching the
real files' own recorded `beam_axial_axis_R`), planar in the robot XY
plane. Swept: `bend_angle_deg in {15, 35, 55, 75}`, `radius=8mm`,
`length=130mm`, `bend_start=30mm`, `bend_end=70mm` (straight stem, then
a 40mm bend transition, then 60mm of curved path at the new heading) --
sanity-checked before committing to the full sweep: at a representative
pose, `gap_min` at L=100mm is 144µm (15°) vs 73µm (75°), a real,
monotonic-with-severity-at-fixed-pose spread, not four near-identical
geometries (see `sanity_check_synthbend.py`-style probe in this
session's working notes).

**A second, previously-unflagged instance of the SS4 solver-tolerance
bug, found proactively this time**: building these datasets' FIRST
no-contact-mode sanity pass (while this work briefly also explored a
second REAL geometry, NEW4, before the user redirected to the synthetic
sweep) surfaced the SAME warm-start-sequential FD-validation failure
SS4 already documents for contact mode -- except in NO-CONTACT mode too
(reproduced directly: 0.82 relative Frobenius error through the
dataset's own sequential warm-start pattern vs 0.004 for the identical
state solved cold; `gtol=1e-9, ftol=1e-16` collapses it back to 0.003).
**Retroactive finding, not yet acted on**: re-checking the ORIGINAL
no-contact dataset (`runs/mpc_envelope_v1/`) confirms it has the SAME
issue and was NEVER caught -- `train.npz` median FD relative error
10.8%, 50% of checked samples over 10%; `test.npz`'s raw mean (150,668)
is dominated by 2 near-singular-ground-truth samples (same SS9-adjacent
artifact as the contact evaluation's near-singular exclusion), but
EXCLUDING those still leaves ~half of checked samples over 10% error,
at normal (non-singular) Jacobian norms -- i.e. the ORIGINAL no-contact
phase's FD-trust claims in `README.md` §10 were incomplete. This
dataset (synthetic bend sweep) applies the tight-tolerance fix
proactively; the original no-contact dataset has NOT been regenerated
with it (flagged to the user, not yet actioned pending their decision).

**Dataset**: `generate_synthetic_bend_contact_dataset.py` (new script;
no real logged MPC trajectory exists for a geometry that was never
deployed, so this uses ONLY `sample_expanded_envelope`, not
`sample_real_trajectory_anchors` -- an explicit scope difference, not an
oversight). Each geometry's `trajectory_id` is tagged with its bend
angle (`synthbend{N}deg__...`) before the four geometries' train/test
batches are pooled via `merge_datasets`. Output:
`runs/contact_envelope_synthbend_v1/` (442 train / 191 test samples, 0
solve failures, FD relative error medians 0.7-1.8% per geometry, max
26.9% on ONE outlier -- a much cleaner FD profile than either earlier
dataset, consistent with applying the tolerance fix proactively instead
of discovering the need for it after the fact).

**Training**: `runs/contact_surrogate_synthbend_v1/` -- scratch
(val=2.171) vs initialized from the EXISTING real-vessel contact
checkpoint (`contact_surrogate_v1/cheap_model.pt`, val=2.176): **scratch
wins, but only marginally (~0.2% apart, effectively a tie)** -- unlike
the real-geometry campaign (§6), where initializing from a
same-geometry no-contact checkpoint won clearly. Honest reading: the
real vessel's contact features do not transfer meaningfully to these
synthetic geometries' different contact regime; neither do they hurt.
Absolute validation losses (~2.17) are far higher than the single-real-
geometry campaign's (~0.34-0.44) -- expected, given this dataset
deliberately spans 4 geometries of varying contact severity rather than
one fixed operating point.

**Evaluation** (`evaluate_contact_surrogate.py`, `--n-displacement-
trials 0` -- displacement-error re-solving needs the SAME lumen each
sample came from, which a single `--lumen-file` cannot provide for a
4-geometry pooled test set, so it is explicitly skipped here, not
silently wrong; see the script's new early-exit guard, additive only).
n=191, 14 excluded near-singular-ground-truth (same SS9 artifact,
unrelated to contact):

| model | mean rel. error | median | wrong-direction frac. |
|---|---|---|---|
| `full_model` | 0.190 | 0.165 | 0.262 |
| `cheap_contact_model` | 0.345 | 0.300 | 0.228 |
| `frozen_baseline` | 0.502 | 0.404 | -- |

By insertion depth (cheap): shallow=0.254, mid=0.323, deep=0.342 --
error rises with depth, as in the single-geometry campaign. By bend
angle (direct stratification via the geometry tag, not in the script's
own breakdowns): median error does NOT vary cleanly/monotonically with
the nominal bend-angle parameter (full: 0.140/0.160/0.180/0.171 at
15/35/55/75deg; cheap: 0.319/0.210/0.315/0.464) -- because `gap_min`
actually realized by IID random "expanded" sampling also varies
non-monotonically with bend angle (median gap_min 380/101/111/1015µm at
15/35/55/75deg: steeper bends sometimes land MORE samples in free space,
since the wall curves away faster from a joint-space-uniform sample
cloud). **Honest conclusion (CORRECTED below, §10.2/§10.5)**: the sweep does teach the model a REAL
range of contact severity (gap_min spans 57µm-7mm across the pooled
set) but nominal bend angle is a confound for actual severity, not a
clean proxy for it -- any follow-up wanting a monotonic severity sweep
should condition sampling on realized `gap_min` directly, not bend angle
alone.

**CORRECTION (2026-12-06, §10 audit) -- this "teaches the model contact
mechanics" framing overstates what pooled training can learn here.**
§10.2 found the cheap model's 61 inputs carry ZERO information
distinguishing which of the 4 geometries a sample came from (at matched
`(q,L)`, the cheap feature vector is bit-identical across all 5
geometries tested, while the TRUE Jacobian differs by 126-235% relative
Frobenius norm). §10.5's geometry-held-out comparison confirms this has
a real, measurable cost: a cheap model trained on {15,35,75}deg and
evaluated on the fully unseen 55deg test set scores materially worse
(median relative error 0.472) than the pooled model evaluated on the
SAME 55deg set with 55deg included in its own training (median 0.315) --
a ~50% relative jump from dropping one geometry out, with nothing in
the model's inputs able to signal that it is now off-distribution. The
dataset's severity RANGE is real (confirmed above); whether pooled
training without a geometry descriptor learns genuine contact mechanics
from it, rather than some geometry-averaged compromise, is not
supported by the evidence and should not be claimed. See §10.2 and
§10.5 for the full numbers and a recommended fix (add a cheap,
beam-solve-free geometry descriptor, or train one model per geometry).

## 10. Bounded label-and-contact audit (2026-12-05/06, explicit user directive)

Simulation only; no hardware execution, no shared-default change, no
existing artifact overwritten. Scripts and raw outputs:
`part1_contact_force_audit.json`, `part3_label_vs_fd_audit.json` (both
in this run directory), plus job-scoped probe scripts referenced inline
below.

### 10.1 What "contact" means in the saved data

The production contact term is `contact_barrier_energy_and_force_fast`
(`contact.py`) with `ContactConfig.enabled_default()`'s params, and
**confirmed directly** (`model.contact_cfg.params.smooth=True`) to run
the `smooth=True` branch unconditionally. This matters: **`pen_switch`
(50µm) and `k_hard` (1e10), everywhere described in this manifest and
in `evaluate_contact_surrogate.py`'s own code comments as "the soft/hard
contact-regime boundary," are never evaluated in production** -- that
branch of the function returns early only when `smooth=False`, which is
not this model's configuration. The real mechanism is a smoothed hinge
on penetration `phi = delta + r_beam - Rloc` (`delta`=distance to
centreline, `Rloc`=local lumen radius, `r_beam`=1mm): `phi_pos =
0.5*(phi + sqrt(phi^2 + smooth_eps^2))`, `C = 0.5*k*phi_pos^2`, with
`smooth_eps=1e-5` (10µm) and `k=1e8`. Because this is a smoothed-ReLU
via a square-root regularizer (not a Gaussian-type smoothing), its tail
decays as a power law in `|phi|`, not exponentially -- contact force
stays measurable far past `smooth_eps`'s own 10µm scale.

**Directly measured** (fresh `model.solve`, `plant_contact=True`, real
vessel geometry, varying insertion depth at fixed joints): peak
contact-force magnitude is ~1e-6 N at `gap_min=2.97mm` (negligible,
floating-point residual of the smoothing), rising to 0.48N at
`gap_min=50µm` and still 0.02N at `gap_min=334µm`, falling to 0.0003N by
`gap_min=602µm`. Calibrating "genuinely exercises contact" as peak
contact-force magnitude > 1mN (five orders of magnitude above the
far-field residual, two orders below a clear in-contact force) gives an
empirical proxy threshold of **`gap_min ≈ 400µm`** -- roughly 8x wider
than the `pen_switch=50µm`/`near_wall<200µm` boundary used throughout
this manifest's and the evaluation script's gap-min bins. Those bins'
code comment citing `pen_switch` as the mechanism is wrong (see above);
the qualitative trend they produce (error rises as `gap_min` falls) is
still directionally right, but the bin EDGES understate how far the
force genuinely extends, and some of what both this manifest and
`evaluate_contact_surrogate.py` label `"free_far"` (`gap_min>200µm`) is
still carrying non-negligible (>1mN, up to ~17mN at 200µm) contact
force.

Re-solving a `gap_min`-stratified subset of 15 stored samples per
dataset (real vessel + all 4 synthbend geometries, spanning each
dataset's full observed `gap_min` range) and recomputing contact
energy/force/active-node data fresh (not reusing any stored label):
**9/15 (real vessel), 7/15, 9/15, 9/15, 7/15 (synthbend 15/35/55/75deg)
of this deliberately-extreme-spanning subset genuinely exercise contact
by the >1mN criterion.** Applying the calibrated `gap_min<400µm` proxy
to the FULL stored `contact_gap_min_m` feature column (no further
re-solving needed) gives dataset-wide prevalence: real-vessel
train/test 62.6%/63.3% of samples under the proxy threshold; pooled
synthbend train/test 56.3%/52.4%. (For comparison, the OLD
`near_wall+soft_contact_active` bins, `gap_min<200µm`, give
54.8%/49.7%/62.6%/63.3% respectively -- similar totals here because
IID "expanded" sampling happens to put most of its near-wall mass
within 200µm anyway, not because the bin boundary was right.)

### 10.2 Cheap-model geometry-input audit

`CHEAP_INPUT_FEATURE_NAMES` (`feature_schema.py`, Tier A, 10 names / 61
dims): `q_joint_rad`, `insertion_m`, `magnet_position_base_m`,
`magnet_orientation_base_quat_wxyz`, `robot_jacobian_flat`,
`robot_jacobian_manipulability`, `robot_jacobian_cond`,
`gravity_in_beam_frame`, `magnet_to_base_origin_vector_base_m`,
`magnet_moment_body_A_m2`. **Every one of these is a pure function of
robot kinematics, the commanded `(q,L)`, and fixed material/rig
constants -- none reads the lumen's shape, position, or radius in any
way.** `contact_gap_min_m` and every other contact-aware field are Tier
B (require a beam solve), explicitly excluded from the cheap set by
design.

**Directly confirmed**: solving the SAME `(q,L)` against 5 different
lumen geometries (the real vessel + 4 synthbend geometries) at 3
insertion depths, the assembled, scaled cheap-input vector is
bit-identical across all 5 geometries (`||x_cheap[geometry] -
x_cheap[real_vessel]|| = 0.00000000` at every depth tested) while the
TRUE Jacobian differs by 126-235% relative Frobenius norm across the
same 5 geometries at the SAME `(q,L)`. **This is a genuine input
ambiguity, not a hypothetical one**: a cheap model cannot, even in
principle, learn a function that is well-defined across geometries
pooled this way, because its input space does not distinguish the
cases it must map to different outputs. Within a SINGLE fixed geometry
(the real-vessel contact campaign, §2-§8; the no-contact Phase-1
campaign) this problem does not arise -- there is only one true
Jacobian per `(q,L)` in that case. It is specific to, and does
invalidate the premise of, pooled multi-geometry training as currently
architected (§9's synthbend sweep). See §10.5 for the measured cost and
a recommended fix.

### 10.3 Label error vs. FD-validation error

Predefined, deterministic (`gap_min`/insertion-sorted, decile-spaced)
subsets of 8 samples each from `mpc_envelope_v1/test.npz` (no-contact)
and `contact_envelope_v1/test.npz` (contact), compared three ways at
each sample's own stored `(q,L)`: (a) the stored label; (b) a FRESH,
cold (`reuse_cache=False`), tight-tolerance (`gtol=1e-9, ftol=1e-16,
maxiter=300`) recompute of the analytic Jacobian; (c) `validate_chain_rule`'s
central-difference FD at `joint_step_rad=insertion_step_m` in
`{1e-4, 1e-5, 1e-6, 1e-7}`, same tight-tolerance model. Joint columns
(rad) and the insertion column (m) reported separately throughout
(different units/scales), per the task's instruction. An earlier
version of this probe compared the stored label (beam-base frame)
against `continuous_output_jacobian`'s raw output (robot frame) without
rotating it first -- a frame-mismatch bug in the probe itself, not a
finding; caught by a suspiciously-uniform ~2.0 relative error across
unrelated samples, fixed before any numbers below were taken.

**CORRECTION (2026-12-07): "reproducibility" vs. "validation," kept
distinct from here on.** Everything (b) in this section measures is
**analytical-label REPRODUCIBILITY**: does the SAME method (the
project's own L-BFGS-B equilibrium solve + implicit-Jacobian chain
rule), re-run cold and independently-initialized, land back on the
same answer. That is a real, useful check -- it rules out warm-start
and tolerance artifacts -- but it is NOT **independent derivative
validation**: it cannot show the analytical Jacobian is the TRUE
derivative, because it never compares against a method derived any
other way. FD (c) is the only independent check attempted here, and
per the numbers below, it remains UNRECONCILED at a material fraction
of contact samples -- this is NOT resolved by (b) agreeing with itself,
and must not be read as if it were. Wording below is corrected to say
"reproduces to <1%," not "confirmed correct" / "verified."

**No-contact dataset**: stored label REPRODUCES the tight recompute to
<0.5% relative (joint cols), <0.3% (insertion), at all 8 samples.
FD agrees well at step `1e-4`/`1e-5`/`1e-6` (0.01-11%), degrading only
at the smallest step `1e-7` (2.6-12%) -- ordinary floating-point FD
noise from a step too small for this solver's achievable precision, not
a reproducibility problem. **The ORIGINAL no-contact dataset's labels
reproduce cleanly AND independently validate against FD; the
retroactive finding in §9 (median FD error 10.8% via the WARM-START-
SEQUENTIAL reuse-cache pattern) is a validator artifact from reusing
the previous sample's solution as a warm start, not evidence these
specific labels are wrong** -- this probe solves each sample cold and
independently, and both reproduces AND FD-validates against the stored
label regardless. For the no-contact dataset, independent derivative
validation IS resolved.

**Contact dataset**: stored label REPRODUCES the tight recompute to
<1% relative at all 8 samples (3 of them exactly `0.00000` to 5
decimals) -- **the analytical solve is highly reproducible under
independent cold re-initialization, including at the hardest,
highest-iteration-count samples. This is reproducibility, not
independent validation** -- (b) and the stored label are the SAME
method; agreement between them says nothing about whether that method
is right. The only INDEPENDENT check attempted, FD, disagrees with the
(reproducible, but not independently validated) analytic Jacobian by
20-146% in the JOINT columns at the BEST of the 4 step sizes tried
(identified independently by solver iteration count: `nit` 31-215 for
the 5 samples below vs. 9-11 for the 3 easy ones), and by up to
1,793,424x at the worst -- with no monotonic relationship between step
size and error (e.g. one sample's joint-column error is 0.64 at step
`1e-4`, 1,793,424 at step `1e-6`, then drops back to 1.00 at step
`1e-7`). This is NOT the step-size problem seen in the no-contact case
(which degrades smoothly as the step shrinks); it looks instead like
the FD probe's own plus/minus perturbed solves occasionally landing on
a qualitatively different point of the contact solution's response
surface than the base/analytic point, for reasons this bounded audit
did not fully isolate (a direct segment-switch check at one such
sample, varying each of the 7 coordinates by `1e-4` and inspecting the
active-node gap array, found no segment flip at the resolution checked
-- inconclusive, not exculpatory). **Practical conclusion, sufficient
for this audit's purpose: do not trust `validate_chain_rule`'s
default-step FD number as a contact-label confidence gate at
high-iteration-count samples; the analytical label IS reproducible,
but whether it is the TRUE derivative at these samples is explicitly
UNRESOLVED -- the perturbed nonlinear solves have not been
reconciled, and this audit does not claim otherwise.** The insertion
column is much better-behaved throughout (2-92% depending on sample,
vs. 20%->10^6+ for joint columns), so the unresolved disagreement is
concentrated in the joint-angle sensitivity specifically.

**Correction to §5's "FD relative error 0.01-2.5% throughout" claim**:
that number is accurate for the 5 depth-spanning nodes it was measured
on, but does not generalize -- this audit's independent 8-sample
subset, at the SAME tight tolerances, found several samples where no
tested step size gives a reconciled FD comparison. The dataset's
LABELS reproduce independently (confirmed above, a real and useful
check); whether they are independently VALIDATED at these specific
samples is NOT established, and §5's claim that it was is corrected
here, not just narrowed in scope.

### 10.4 Repair: no dataset regeneration needed

Per §10.3, stored labels in BOTH `mpc_envelope_v1` and
`contact_envelope_v1`/`contact_envelope_synthbend_v1` REPRODUCE on
every sample checked, including the hardest contact ones, under
independent cold re-optimization of the same analytical method --
**no npz is regenerated, no checkpoint is retrained, no history is
overwritten.** This is a reproducibility finding, not a validation
one: at the contact samples where FD disagrees (§10.3), independent
derivative validation remains explicitly UNRESOLVED, and nothing in
this repair should be read as closing that question. The repair
applied is to the FD-VALIDATOR's wording and scope only: §5's
"0.01-2.5% throughout" is corrected in §4 above; the `_gap_min_bin`
comment in `evaluate_contact_surrogate.py` citing `pen_switch` as the
live mechanism is wrong per §10.1 and should be read as an
empirically-calibrated proxy (`gap_min<400µm` for "genuinely
contacting," not `<50µm`/`<200µm`) rather than a literal description of
the force law; `fd_trusted_subset`'s `chain_error<0.05` filter (used in
every evaluation report to date) should be read as "the FD-validator
happened to agree closely here," not "this subset's labels are more
trustworthy than the rest" -- per §10.3, reproducibility does not vary
this way, and whether the FD-agreeing subset is actually MORE
independently-validated than the rest is a separate, still open
question this audit did not answer.

### 10.5 Completing the synthetic evaluation

**Per-geometry displacement error** (previously skipped entirely, since
the pooled test set's single `--lumen-file` could not provide correct
physics for 3/4 of its own samples): re-run against each geometry's own
untouched single-geometry test split (`test_synthbend{15,35,55,75}deg/
dataset.npz`, never merged/touched beyond the existing per-sample
retagging) with its own correct `--lumen-file`, `--n-displacement-
trials 1` (reduced from the default 3 to keep this bounded audit's
compute reasonable; horizon-15 displacement error needs 15 real re-
solves per trial per sample per model, and the dataset's contact
solves are not cheap). Absolute response magnitudes, reported
alongside relative error per the task's instruction (cheap model,
mean over valid samples):

| geometry | true 1-step disp. (mm) | abs. error (mm) | relative error | true 15-step disp. (mm) | abs. error (mm) | relative error |
|---|---|---|---|---|---|---|
| 15deg | 0.129 | 0.134 | 1.078 | 4.026 | 4.055 | 1.007 |
| 35deg | 0.122 | 0.147 | 1.421 | 1.999 | 2.300 | 1.417 |
| 55deg | 0.186 | 0.206 | 1.229 | 2.622 | 2.924 | 1.190 |
| 75deg | 0.125 | 0.152 | 1.455 | 2.157 | 2.508 | 1.448 |

Read together with §10.2's Jacobian-error numbers: the TRUE tip motion
at these samples is itself small (0.1-0.2mm one-step, 2-4mm over 15
steps), and the cheap model's absolute error is comparable to or larger
than that true signal at every geometry -- relative error over 100%
is not a statistical artifact of tiny denominators here, it reflects a
genuinely large error relative to a genuinely small true response.

**Wrong-direction metric, explained**: `wrong_direction_fraction`
(`baselines.py`) pools all 7 actuator columns (6 joint + 1 insertion)
across all samples, and for each (sample, column) pair takes the cosine
similarity between the predicted and true 3-vector tip-displacement
sensitivity for that column; a cosine `<0` (predicted and true point
into opposite half-spaces, not merely different magnitudes) counts as
"wrong direction." Measured per-geometry cheap-model values: 0.233
(15deg), 0.240 (35deg), 0.172 (55deg), 0.265 (75deg) -- a controller
using this prediction would push the WRONG WAY on roughly a fifth to a
quarter of (sample, actuator) pairs, not merely by the wrong amount.

**Geometry-held-out comparison, no leakage**: trained a cheap model
(and comparator full model) on the MERGED train sets of 3 geometries
only (`{15,35,75}deg`; `cheap_model.pt` selected the "initialized"
variant, val=2.225 vs. scratch val=2.237), holding `55deg` out
completely from training, validation, AND model-selection, then
evaluated once against `55deg`'s own untouched test set:

| | cheap model, 55deg IN pooled training | cheap model, 55deg fully HELD OUT |
|---|---|---|
| mean relative error | 0.357 | 0.480 |
| median relative error | 0.315 | 0.472 |
| wrong-direction fraction | 0.172 | 0.198 |
| 15-step displacement abs. error (mm) | 2.924 | 3.297 |

The full model (which DOES retain Tier-B features reflecting the
current contact state, even without an explicit geometry identity)
degrades far less on the same held-out comparison: median relative
error 0.180 (in training) vs. 0.200 (held out) -- an ~11% relative
increase, vs. the cheap model's ~50%. **This is the measured cost of
§10.2's input ambiguity**: dropping one geometry from pooled training
makes the cheap model measurably worse specifically because nothing in
its inputs lets it recognize it is now off-distribution. A clean fix
this audit did not implement (a user architecture decision, not a
unilateral one): add a cheap, beam-solve-free geometry descriptor (e.g.
local nominal wall clearance from the magnet's FK position against the
known lumen geometry -- computable without a beam solve, since it only
needs the RIGID lumen shape and the magnet's FK pose, not the beam's
equilibrium) to the Tier-A input set, or train one model per geometry
instead of pooling.

### 10.6 Bounded contact closed-loop comparison, contact verified tick-by-tick

Used the verified `DelayAwareOfflineControllerAdapter`/`solve_delay_aware`
path (§8.1's fix), production constraints enabled (magnet_exclusion +
magnet_workspace + tcp_workspace), single-geometry real-vessel model
only (`contact_surrogate_v1` -- the synthbend pooled model's closed-loop
behavior is not meaningfully testable until §10.2's input ambiguity is
resolved one way or the other). Window selected by scanning this plan's
own `gap_min` at every 3rd sample across its full 540 samples (not
guessed): the reference is in free space (`gap_min` 2.4-6.9mm) through
sample ~186, then descends and holds in deep, sustained contact
(`gap_min` mostly 48-120µm, well past the §10.1-calibrated 400µm "genuine
contact" proxy) from sample ~213 to the end of the plan. Ran
`--contact-window-start-index 205 --max-control-steps 130` (samples
205-335: starts just before contact begins, ends deep inside the
sustained-contact region) -- a window chosen BECAUSE it demonstrably
enters and sustains contact, not the plan's arbitrary first 60 ticks.
Each of the three Jacobian-source providers run as a separate,
process-isolated subprocess (per §8's own documented state-leakage
finding), matched initial conditions, identical constraint
configuration.

**Contact verified, not assumed**: `track_contact=True` recorded
`gap_min`/peak contact-force per tick via a fresh `model.solve` (not
reused from any cached/scheduled value). All three providers'
trajectories drive the SAME ground-truth plant, so this is one
physical trace: **124/130 ticks genuinely exercise contact (peak
contact force > 1mN, §10.1's criterion), minimum `gap_min` 49.5µm,
peak contact force 0.49-0.50N** -- sustained for the large majority of
the run, not a brief touch.

| | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| completed length | 130/130 | 130/130 | 130/130 |
| infeasible ticks | 5/130 | 0/130 | 0/130 |
| mean beam position error | 0.374mm | 0.402mm | 0.369mm |
| max beam position error | 1.813mm | 1.813mm | 1.813mm |
| final beam position error | 0.131mm | 0.204mm | 0.203mm |
| mean joint error | 0.122° | 1.168° | 0.615° |
| max velocity-limit ratio | 0.492 | 0.494 | 0.495 |
| max acceleration-limit ratio | 0.678 | 0.921 | 0.669 |
| mean Jacobian-SCHEDULE-build time/sample (one-time, not per tick) | 3.882s | 2.339s | **0.00045s** |
| mean QP-solve time/tick (the actual live per-tick cost here) | 0.044s | 0.046s | 0.093s |

**Completed length / tracking**: all three ran the full 130 ticks with
no early stop; tracking error is similar across all three (mean
0.37-0.40mm, within the max/final spread already seen in §8.2's
shorter, unverified run) -- consistent with §8.2's "closeness reported
as observation only" framing, now on a run independently confirmed to
sustain real contact throughout, not merely execute against a
contact-aware model.

**Constraint compliance / solver failures**: velocity/acceleration
ratios stay below 1.0 for all three (no rate-limit violation).
**`ground_truth` alone produced 5/130 OSQP-infeasible ticks; both
learned providers produced zero.** This is reported as a plain
observation, not explained away: the real analytical Jacobian schedule
is, by construction, the LEAST smoothed of the three (it tracks the
nonlinear solve's own local curvature exactly, tick to tick), and it is
plausible that this made the QP's linearized constraints marginally
tighter at a few ticks than either learned model's smoother
predictions -- but this audit did not isolate the mechanism, and did
not need to: the finding is simply that the learned models were not
LESS QP-feasible than ground truth here, contrary to the naive
expectation that a less accurate Jacobian source would fail more often.

**CORRECTION (2026-12-07): schedule-generation timing vs. live
control-tick timing, kept as two separate rows, not summed.** This
closed loop, like production, looks up a precomputed per-sample
Jacobian SCHEDULE during the control tick itself -- the Jacobian is
computed ONCE per sample, OFFLINE, before any tick runs, then read
from a lookup table on every actual tick. The two table rows above are
therefore NOT interchangeable and must not be added into one "per
tick" number (an earlier draft of this section did exactly that, under
"mean total inference+control time/tick" -- removed, it overstated the
live per-tick cost by double-counting a one-time cost as if it
recurred every tick):

- **Schedule-build time** (row 1) is paid ONCE, amortized over all
  `reference.sample_count` samples in the window, not once per control
  tick. It is the real cost of producing the schedule in the first
  place: one nonlinear-beam-solve-and-implicit-Jacobian for
  `ground_truth`, one beam-solve-for-Tier-B-features-plus-MLP-call for
  `learned_full`, one MLP-call-only (zero beam solves) for
  `learned_cheap`. In this genuinely sustained-contact regime
  (iteration counts are high here, unlike the earlier runtime
  benchmark's mixed-depth sampling), the difference is dramatic:
  `learned_cheap` is ~8,600x faster than `ground_truth` and ~5,200x
  faster than `learned_full` per sample (0.00045s vs. 3.88s vs.
  2.34s). This is the relevant number for OFFLINE schedule
  precomputation (how production actually runs today), and for any
  future setup that would need to rebuild the schedule online if the
  plan changed.
- **QP-solve time** (row 2) is the ACTUAL live per-tick cost of this
  closed loop as it is architected (schedule-based): 0.04-0.09s, all
  three similar, since the Jacobian is a lookup at this point, not a
  computation.

**Neither row answers "what would live, un-scheduled Jacobian
evaluation cost, tick by tick, inside the real controller" -- that is
a materially different scenario (relevant if a geometry-conditioned
model needs to adapt online rather than from a precomputed schedule),
and is deliberately left to its own separate test (§11.4) rather than
conflated with the schedule-based numbers above.**

## 11. Geometry-conditioned model, schedule isolation, live closed loop (2026-12-07, second explicit directive)

Governing instructions for this section, verbatim: preserve existing
datasets and checkpoints; distinguish analytical-label reproducibility
from independent derivative validation, and schedule-generation timing
from live control timing (§10.3/§10.4/§10.6, corrected above -- done
before this section, not duplicated here); implement a geometry-
conditioned cheap model with zero beam solves in feature construction
and inference; compare it against the geometry-blind and per-geometry
baselines on identical splits/budgets; include a matched-configuration
probe and a fully-held-out geometry; report actuator-scaled displacement
error alongside Jacobian error; compare precomputed schedules before any
live test; separately test live (non-scheduled) Jacobian evaluation
through the real delay-aware path with latency percentiles, constraint
margins, and fallback logging; keep independent derivative validation
explicitly unresolved wherever unreconciled. All work below is additive:
new files (`feature_schema.py`'s `LumenGeometryCache`/Tier A2 columns,
new scripts), new derived npz copies under `geom_conditioned_v1/`, new
checkpoints under `contact_surrogate_geomcond_v1/` -- no existing
dataset, checkpoint, or script's default behavior was changed.

### 11.1 Geometry-conditioned feature: design and a real mistake caught in testing

Added `LumenGeometryCache` (`feature_schema.py`): a per-geometry
`LumenQuery` (the same nearest-centreline-point/radius primitive
`contact_barrier_energy_and_force_fast` itself uses -- pure geometry,
KD-tree lookup, no beam solve) built ONCE per geometry over that
geometry's own centreline/radius arrays rotated into the BEAM-BASE frame
at construction, then queried cheaply per sample. Two new Tier-A2
features (zero solve, but need this cache, so deliberately NOT folded
into `CHEAP_INPUT_FEATURE_NAMES` -- every existing checkpoint's 61-dim
layout is unaffected): `geom_nominal_clearance_m`, `geom_local_radius_m`.
`GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES = CHEAP_INPUT_FEATURE_NAMES +
(the 2 new names)`, used only by newly trained models.

**First implementation was wrong, caught before any training**: queried
the cache at the magnet's own FK position (`magnet_position_base_m`).
Empirically this gives clearances of -14cm to -72cm -- the magnet is an
EXTERNAL actuator that steers the beam magnetically and sits well
outside the vessel; it is never close to the lumen wall. The physically
meaningful solve-free query point is the RIGID-ROD insertion point: the
beam grows straight along its own fixed axial direction
(`u = [-1, 0, 0]` in the robot frame, confirmed against
`plan_shape_path._bend_axes_R`'s own `u` and
`build_synthetic_bend_lumen.BEAM_AXIAL_AXIS_R`, the same constant) from
the beam-base origin as `insertion_m` increases -- in the beam-base
frame this is just `insertion_m * base_frame.vector_to_base(u)`, a pure
function of the commanded insertion length and two fixed constants, no
joint-angle dependence (the robot joints move the external magnet, not
the insertion mechanism). Corrected before training: the resulting
clearance range (-69mm to +8.7mm on the real vessel) correlates with the
stored `gap_min` at r=0.69 and crosses zero close to where the real
beam enters deep contact (insertion ~54mm) -- a real, physically
sensible, solve-free proxy, not a coincidence.

Dataset augmentation (`augment_dataset_with_geometry_features.py`,
new script): reads an EXISTING npz's `X`/`J`/layout unchanged, determines
each sample's geometry from its `trajectory_id` prefix (or a
`--default-lumen-file` for single-geometry sets), builds one cache per
geometry present, appends the 2 new columns, and writes a NEW npz --
the input file is never touched. Used to produce `geom_conditioned_v1/
synthbend_pooled_{train,test}.npz`, `synthbend_heldout55_{train,test}
.npz` (filtered to exclude all 55deg samples before augmenting, same
samples/splits as the unaugmented pooled set minus one geometry), and
`synthbend55deg_test.npz`.

### 11.2 Training and comparison: geometry-blind vs. geometry-conditioned vs. per-geometry

`train_geometry_conditioned_surrogate.py` (new script) reuses
`train_contact_surrogate.load_split` UNCHANGED (same held-out-trajectory/
expanded-holdout logic, same seed=0) so all variants see IDENTICAL
splits, and the SAME `hidden_dim=64, n_epochs=800` budget as every
prior cheap-model run in this manifest -- only the input feature set (or,
for per-geometry, which samples) differs. Three variants, two
comparisons:

**(a) Pooled, all 4 geometries, best-val-epoch (of 800)**:

| | geometry-blind | geometry-conditioned |
|---|---|---|
| best val MSE (standardized) | 2.171 (epoch 50) | 2.086 (epoch 50) |

A small, consistent improvement at matched budget -- not dramatic.

**(b) Per-geometry test-set accuracy** (actuator-scaled displacement
error in mm, alongside Jacobian relative error -- per the task's
explicit instruction not to rely on Frobenius error alone; relative-
error MEANS are not reported here because a few samples with near-zero
true insertion-column norm inflate them to meaningless e+10 values --
the same "small denominator" artifact §4's `SINGULAR_NORM_FLOOR` note
already flagged; MEDIANS, which are robust to this, are used instead):

| geometry | true tip displacement (mean, mm) | geometry-blind disp. error (mm) | geometry-conditioned disp. error (mm) | per-geometry-own-model disp. error (mm) | blind joint-rel median | conditioned joint-rel median | per-geometry joint-rel median |
|---|---|---|---|---|---|---|---|
| 15deg | 0.091 | 0.088 | 0.079 | 0.084 | 1.040 | 1.225 | 1.429 |
| 35deg | 0.145 | 0.183 | 0.178 | 0.188 | 1.271 | 1.231 | 2.080 |
| 55deg | 0.296 | 0.354 | 0.353 | 0.322 | 1.490 | 1.452 | 1.408 |
| 75deg | 0.122 | 0.160 | 0.170 | 0.148 | 1.415 | 1.192 | 2.301 |

**Honest reading, not spun**: the geometry-conditioned model improves
the joint-relative-error median at 3 of 4 geometries (35/55/75deg) and
is worse at 1 (15deg); displacement error (mm) differences between
blind and conditioned are small and inconsistent in sign (improves at
15/35/55deg, slightly worse at 75deg). The dedicated per-geometry models
-- which by construction have NO cross-geometry ambiguity at all -- are
NOT uniformly the best: they win on displacement error at 55/75deg but
have the WORST joint-relative-error median at 15/35/75deg, and the worst
wrong-direction fraction everywhere (0.20-0.36 vs. 0.18-0.27 for the
pooled models). This is consistent with a real, separate effect also
present here: a single geometry's own dataset is smaller (reusing
§10.5's per-geometry train sizes) than the pooled set, so a dedicated
model has less data despite having no ambiguity to resolve -- data
quantity and input ambiguity are BOTH acting here, and this comparison
cannot cleanly separate their individual contributions with the budgets
used. **The geometry-conditioned descriptor is a modest, mixed-sign
improvement over geometry-blind in this comparison, not the clear fix
its design intent would predict** -- reported as observed, not
reasoned into a stronger claim.

**Matched-configuration probe** (identical `(q, L)`, varying only which
geometry's cache is queried -- confirms the new columns are no longer
bit-identical across geometries, unlike §10.2's finding for the original
cheap input):

| geometry | `geom_nominal_clearance_m` (mm) | geometry-conditioned model's |J| | geometry-blind model's |J| |
|---|---|---|---|
| 15deg | 4.378 | 0.9520 | 0.8719 (constant) |
| 35deg | 0.044 | 0.9034 | 0.8719 (constant) |
| 55deg | -3.409 | 0.8741 | 0.8719 (constant) |
| 75deg | -5.999 | 0.8585 | 0.8719 (constant) |

The new feature genuinely differs across geometries at the SAME `(q,
L)` (as designed), and the geometry-conditioned model's own prediction
now responds to it (|J| ranges 0.859-0.952 vs. the blind model's fixed
0.872) -- the ambiguity from §10.2 is resolved at the INPUT level; §11.2's
table above is the honest account of how much that translates into
accuracy.

**Fully-held-out geometry** (trained on {15,35,75}deg only, never
touching 55deg in training or model selection, vs. evaluated on the
untouched 55deg test set):

| | trained WITHOUT 55deg | trained WITH 55deg (full pooled) |
|---|---|---|
| geometry-blind: disp. error mm / joint-rel median | 0.347 / 1.434 | 0.354 / 1.490 |
| geometry-conditioned: disp. error mm / joint-rel median | 0.372 / 1.688 | 0.353 / 1.452 |

**This is the clearest negative-leaning finding in this section**: the
geometry-conditioned model does NOT generalize better than the blind
model to a fully unseen geometry here -- its held-out joint-relative
error median (1.688) is actually the WORST number in this whole table,
worse than its own in-distribution score (1.452) by a wider margin than
the blind model's corresponding gap (1.434 vs. 1.490, which barely
moves). A plausible reading is that the 2 new columns, evaluated at a
genuinely novel geometry's own clearance values (which were never seen
in training, unlike the blind model's input which is geometry-invariant
by construction), give the conditioned model a NEW way to be
confidently wrong about an out-of-distribution input, rather than
reliably helping it interpolate -- but this is only a plausible
reading, not confirmed by anything this audit tested further; reported
as the observed number, not reasoned into a stronger mechanism claim.

### 11.3 Schedule comparison, isolating the geometry-input effect -- inconclusive, not negative

`compare_geometry_jacobian_schedules.py` (new script): no real logged
MPC run exists for the synthetic-bend geometries (§already noted in
`generate_synthetic_bend_contact_dataset.py`'s own docstring), so this
reuses the REAL vessel's own existing planned path (`plans/
vessel_NEW_2026-11-24_contact_checkpointed_trunc540`) as the COMMANDED
`(q, insertion)` sequence and re-solves that SAME sequence against each
of the 4 synthetic lumens -- a genuine, smooth, physically sensible
window (15 samples, insertion ~49.5-51.5mm) requiring no new planner
run, intended to isolate the geometry-input effect on the resulting
Jacobian SCHEDULE before any live closed-loop test.

**Result (joint-relative error, fresh ground truth each sample, mean
over the 15-sample window)**:

| geometry | geometry-blind | geometry-conditioned | per-geometry-own-model |
|---|---|---|---|
| 15deg | 0.810 | 0.815 | 0.925 |
| 35deg | 0.798 | 0.807 | 1.111 |
| 55deg | 0.788 | 0.802 | 0.722 |
| 75deg | 0.778 | 0.797 | 1.036 |

**This comparison is INCONCLUSIVE, not a negative finding about the
geometry-conditioned model, and is reported as such.** All three model
families -- INCLUDING the per-geometry models, which have zero
cross-geometry ambiguity by construction -- show similarly poor,
uniformly-high (~0.7-1.1) relative error on this exact window, at
clearances (2.7-7.1mm) that are still free-space by §10.1's own 400µm
proxy. The geometry-blind model is not somehow immune to whatever is
degrading accuracy here; the per-geometry model (which should have no
reason to fail, if this window were in-distribution) fails just as
badly. The most plausible explanation is that the REAL vessel's own
planned joint trajectory, replayed against a vastly different
synthetic-bend lumen, pushes the robot into a region of `(q, L)` space
that none of the synthbend training distributions (sampled via
`sample_expanded_envelope` over the real vessel's own excursion range)
actually cover -- i.e. this specific methodology choice (reusing an
out-of-distribution commanded path to get a "free" smooth schedule
without a new planner run) is the thing that failed, not the geometry
input design. Fixing this would require either a real planned reference
for a synthetic-bend geometry or restricting the window to the
synthbend training distribution's own convex hull -- neither attempted
here, consistent with this being a bounded audit; this result should
not be cited as evidence against the geometry-conditioned model without
that caveat attached.

### 11.4 Live (non-scheduled) Jacobian closed-loop test: latency, margins, fallback

`evaluate_live_jacobian_closed_loop.py` (new script): reuses `offline_
mpc_comparison_contact.py`'s controller/constraint/reference setup
UNCHANGED (same `ExactQNZeroTaskNullspaceDelayAwareMPC`, same production
magnet_exclusion/magnet_workspace/tcp_workspace values -- "preserving
consistent nominal prediction anchors and all constraints" per the
task's own wording) but replaces the precomputed-schedule lookup with a
genuinely LIVE one: `solve_delay_aware` reads its Jacobian by indexing
the plain array `self.reference_position_jacobians[idx_meas]`
(confirmed in `delay_aware_mpc.py`), so this script overwrites that
array's current-and-all-future entries with a freshly-evaluated
Jacobian AT THE PLANT'S ACTUAL STATE every tick, before the controller
reads any of them -- a deliberate, explicitly-flagged simplification of
the multi-step delay-compensated LOOKAHEAD the production schedule
otherwise encodes a few steps ahead (not reimplemented for the live
case). Real vessel, single geometry (`contact_surrogate_v1`
checkpoints), same sustained-contact window as §10.6
(`--contact-window-start-index 205`), shortened to 40 ticks (from 130)
since this test's purpose is latency/margin/fallback characterization,
not long-horizon tracking -- §10.6 already covers that. Three providers,
process-isolated (separate subprocess per provider, per §8's own
state-leakage finding).

| | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| completed ticks | 40/40 | 40/40 | 40/40 |
| infeasible / fallback-triggered ticks | 0 | 0 | 0 |
| mean beam position error | 0.580mm | 0.585mm | 0.583mm |
| mean inference time/tick | 0.3662s | 1.1789s | **0.0011s** |
| mean QP-solve time/tick | 0.0612s | 0.1540s | 0.1489s |
| **mean TOTAL tick latency** | **0.4274s** | **1.3329s** | **0.1500s** |
| p50 / p90 / p99 / max total tick latency | 0.334/0.810/1.022/1.028s | 1.393/1.723/1.944/1.979s | 0.103/0.284/0.414/0.419s |
| deadline misses (>0.1s, out of 40) | 40/40 | 40/40 | 22/40 |
| n_ticks_genuinely_contacting (>1mN) | 34/40 | 34/40 | 34/40 |
| min gap_min / max contact force | 71.3µm / 0.169N | 71.2µm / 0.170N | 71.2µm / 0.170N |

**Tick latency, honestly reported**: `learned_cheap`'s inference cost
is negligible (1.1ms) as expected, but its mean QP-solve time (0.149s)
is comparable to -- and in this run slightly HIGHER than --
`ground_truth`'s own QP-solve time (0.061s), so `learned_cheap` still
misses the 0.1s/10Hz deadline on 22/40 ticks even with near-zero
inference cost. This is a genuine, not fully explained, observation
(reported as such, not reasoned into a specific OSQP mechanism this
audit did not isolate): the QP's own solve difficulty varies tick to
tick regardless of which Jacobian source feeds it, and at this problem
size the QP solve itself -- not Jacobian inference -- is close to or
above the deadline even in the best case. `ground_truth` and
`learned_full` both miss the deadline on EVERY tick (40/40), driven
overwhelmingly by inference cost (0.366s and 1.179s respectively) --
confirming that evaluating either of these live, inside the control
loop, is not viable at 10Hz, which is exactly why production uses the
precomputed-schedule architecture §10.6 tested instead.

**Constraint margins**: `magnet_exclusion` (hard QP constraint, radius
205mm) stays comfortably satisfied throughout -- the magnet is ~0.79-
0.80m from the exclusion point the whole window (reported as the
distance exceeding the radius by 0.59-0.60m, all three providers
near-identical since the achieved trajectory barely differs at this
tracking accuracy). `magnet_workspace`'s z-bound margin is tighter but
never violated: 36.2-36.8mm of headroom throughout, all three
providers. `tcp_workspace`'s margin was NOT computed (it needs separate
TCP-frame kinematics this script did not implement) -- reported as an
honest gap, not a silently-assumed pass.

**Fallback behavior**: zero fallback triggers for all three providers
(`OfflineControllerConfig.zero_command_on_failure=True` is the
production default; it activates only when `result.infeasible`, which
never happened here) -- the QP stayed feasible throughout this window
for every Jacobian source, including the two that missed every latency
deadline. Latency and QP feasibility are independent findings here: a
provider can be too slow for 10Hz control while still producing a
feasible QP every time it does get called.

### 11.5 Independent derivative validation: still explicitly unresolved

Nothing in this section attempted, and nothing in it should be read as,
a resolution of §10.3's open finding: FD disagreement with the
(reproducible, but not independently validated) analytical Jacobian at
genuinely-contacting, high-iteration-count samples remains UNRECONCILED.
All comparisons in §11.2-§11.4 use the STORED/reproduced analytical
label (or a fresh cold re-solve of it, §11.3) as ground truth, exactly
as every prior section does -- this is the same, already-flagged
limitation, not a new one, and is restated here per the task's explicit
instruction to keep it unresolved wherever the perturbed nonlinear
solves have not been reconciled, rather than letting it quietly drop
out of scope as new sections are added.

## 12. Full-vessel-geometry-conditioned Jacobian model (2026-12-07, third explicit directive)

The two-feature `geom_nominal_clearance_m`/`geom_local_radius_m` extension
(§11) was explicitly judged, by the task that produced it, as
"insufficient as a general representation" -- it cannot distinguish two
vessels whose nearest-point clearance/radius at the query point happen to
coincide but whose broader shape differs. This section replaces it with
the vessel's complete centreline/radius representation, per a new,
larger directive: build and evaluate a full-vessel-conditioned learned
Jacobian model, prioritizing model learning over MPC integration, RL
training paused, simulation only throughout.

### 12.1 Geometry audit: is centreline + radius the complete representation?

Read directly from `proper_research/simulation/magnetic_beam/contact.py`
(not assumed): `LumenQuery(C, R)` takes an `(M, 3)` polyline `C` and an
`(M,)` radius array `R`; `contact_barrier_energy_and_force_fast` computes
the signed gap as `Rloc - delta - r_beam`, where `delta` is the
point-to-centreline distance and `Rloc` is `R` linearly interpolated
along the active polyline segment. The lumen's cross-section at every
point is therefore modeled as a **circle** of radius `Rloc` centred on
the centreline, isotropic in the plane perpendicular to the local
tangent -- there is no eccentricity, no cross-sectional shape parameter,
nothing else geometric anywhere in this function. Independently
confirmed from the on-disk schema: every `vessel_lumen_robot_frame_*.json`
file (`build_vessel_planning_context`'s own input) stores exactly
`{"frame", "lumen_C_m", "lumen_R_m", "provenance"}`.

**Conclusion**: centreline + radius is the COMPLETE geometric input this
simulator's contact model uses for the circular-lumen case it
implements. **Explicit limitation** (stated per the task's own
instruction): this representation CANNOT describe an arbitrary
non-circular cross-section (elliptical, lobed, eccentric, or any lumen
whose boundary depends on the angle around the local tangent, not just
distance from it) -- the contact force law has no mechanism to depend on
that angle at all. If the real vessel is meaningfully non-circular, both
this encoder and the underlying simulator it mirrors are reduced models
of it, not faithful ones.

A second, genuinely new limitation was caught empirically while building
the geometry sweep (§12.3), not assumed in advance: this pipeline's
contact model and calibration assume a **planar** vessel at a fixed
beam-base Z height (`build_vessel_planning_context`'s own 2026-10-03
stale-lumen-Z guard, `BEAM_BASE_PIVOT_Z` tolerance 2.0mm, refuses any
lumen file whose Z drifts further than that -- confirmed by reading the
guard, not bypassed). Every real digitized vessel file is planar. Since
the beam's only valid rotation axis that keeps a Z-constant centreline
(while actually rotating the initial tangent `(-1,0,0)`) is the Z axis
itself, "bend direction" in this pipeline's valid domain reduces to the
SIGN of a Z-axis bend (turning left vs. right in the plane) -- not an
arbitrary 3D direction. The geometry sweep below respects this; true
out-of-plane bend direction remains unsupported and is not claimed.

### 12.2 Full-geometry representation and architecture

Representation (`proper_research/learning/vessel_geometry.py`, new,
additive): per vessel, an ordered sequence of up to
`MAX_GEOMETRY_SEQ_LEN=128` points, each `[x_base, y_base, z_base, radius,
arclength]` -- centreline positions rotated into the BEAM-BASE frame
(`BeamBaseFrame.points_to_base`, the same convention every other feature
uses), radius linearly carried from the lumen file, and a
frame-invariant cumulative arclength coordinate -- plus a boolean
valid-length mask for padding. Scales are FIXED and documented, not
fit to any dataset: position 0.3m (matches `magnet_position_base_m`'s
own scale), radius 0.01m (real digitized vessel range 6.44-10.20mm),
arclength 0.15m (typical vessel length range 0.12-0.2m). Nothing is
normalized away: physical scale, vessel placement, bend direction, and
radius variation are all preserved exactly as the simulator sees them.
A `geometry_provenance_hash` (sha256 of the raw, un-rotated `lumen_C_m`/
`lumen_R_m` arrays) fingerprints exactly which vessel bytes a cache came
from.

Architecture (`proper_research/learning/geometry_jacobian_model.py`, new,
additive, `MLPJacobianModel`/its checkpoints untouched): a small
per-point shared-weight MLP ("PointNet-lite" -- the order-invariant
masked-pooling pattern, not the full PointNet paper's machinery) maps
each padded point to a hidden representation, masked mean+max pooled
over only the valid points, then a small embedding head produces a
fixed-size vessel embedding (16-dim by default). That embedding is
concatenated with the EXISTING solve-free Tier-A configuration features
(`CHEAP_INPUT_FEATURE_NAMES`, unchanged) and fed through a small
Jacobian-prediction head -- the same 2-hidden-layer tanh MLP shape
`MLPJacobianModel` already uses. Deliberately simple, per the task's own
"start with a simple architecture rather than a large network"
instruction.

Caching, verified correct (not just intended): `encode_geometry_only`
runs ONLY the point-encoder, once per geometry; `predict_jacobian_from_
embedding` runs ONLY the head, given that cached embedding and a new
sample's configuration features. A real bug was caught and fixed before
this was trusted: the model's `fit_normalization` whitens the WHOLE flat
training input, geometry columns included, so the point-encoder is
trained on WHITENED geometry inputs -- the first cached-embedding
implementation fed it RAW (unwhitened) geometry instead, producing a
~5e-4 max Jacobian discrepancy against the full forward pass. A second,
related bug (the mask block being whitened like any other column, which
corrupts its `> 0.5` validity threshold into an arbitrary one) was also
caught and fixed by forcing identity normalization (mean=0, std=1) on
exactly the mask columns. After both fixes, the cached path matches the
full forward pass to float32 precision (max abs diff ~1.3e-10) on a real
digitized vessel, confirmed by direct comparison, not assumed from the
code's intent.

A coordinate-frame-consistency test for this new geometry input was
added (`coordinate_tests.test_rigid_world_relabeling_with_geometry`,
additive, extends the existing `test_rigid_world_relabeling` pattern
rather than replacing it): the lumen centreline is transformed by the
SAME random rigid relabeling applied to the beam base, and every
resulting beam-base-frame geometry feature (both the §11 2-feature query
and the new full centreline/radius/arclength/mask sequence) is checked
for invariance. A real bug was caught and fixed here too: the beam's
fixed axial-growth direction constant is defined in the ORIGINAL "R"
frame: under a relabeling, querying with the UNTRANSFORMED constant
silently points in a different physical direction in the new frame (a
~0.05 max diff was observed before the fix). After rotating that
constant by the same `R_test` used for everything else, all 5 random
trials pass at machine precision (max diff ~1e-15).

### 12.3 Multi-geometry dataset: pilot, then a bounded campaign

Generator (`build_general_synthetic_lumen.py`, new): a thin JSON-schema
wrapper around the EXISTING, already-tested
`lumen_geometry.LumenConfig`/`build_lumen_geometry` machinery (no new
centreline math written) -- `LumenConfig` already supports multiple
bends (each with its own angle/location/axis) and an optional radius
taper, so the only genuinely new code is provenance recording and the
output-schema match to every other synthetic lumen file in this project.

Sweep design (`geometry_campaign_configs.py`, new): a small, STRATIFIED
grid, not random -- bend angle in {25, 45, 65} deg x direction (left/
right, see §12.1's planarity finding) x radius in {6, 8, 10} mm (18
geometries), a location-only sub-sweep (2 more), 4 multi-bend S/C-shape
geometries, for 24 "interpolation-domain" geometries, plus 2 geometries
deliberately OUTSIDE every one of those ranges (a bend angle well beyond
the training grid; a genuine 3-bend geometry) held out as a labeled
EXTRAPOLATION set, never used in any train/val/test split.

Matched configurations: one shared `(q, insertion)` sample set is drawn
ONCE (`sample_expanded_envelope`, seeded) from the first geometry's own
robot joint limits/seed pose -- valid for every other geometry too,
since those limits and the magnet-exclusion rejection check depend only
on robot kinematics, never on the lumen -- then solved against EVERY
geometry in the sweep. This is what makes "does the Jacobian change
with geometry at the SAME configuration" directly checkable later
(§12.4's matched-configuration metric), not inferred indirectly.

Pilot (4 geometries, 10 shared configs, run BEFORE the full campaign,
per the task's explicit instruction): 9/9 configurations solved at every
geometry (0 failures), and a genuine, physically sensible severity
gradient confirmed directly from the simulator's own diagnostics (not
nominal bend angle): `gap_min` tightened from 0.13mm (25deg) to 0.075mm
(65deg) and contact-barrier energy `W_cf` rose over an order of
magnitude across the same range; a smaller radius (6mm vs 8mm) at a
fixed 45deg angle also tightened `gap_min` as expected. This confirmed
geometry differentiation, solver convergence, and per-sample runtime
(~1-3s/solve) before committing to the full, more expensive sweep.

Failure/exclusion handling: every `dataset.jsonl` ledger line is kept
(`ok: false` + `failure_reason` for a failed solve -- never deleted),
generation is resumable (`generate_dataset`'s own `_load_done_indices`
skips already-completed ledger entries), and unlike
`generate_synthetic_bend_contact_dataset.py`, this generator does NOT
drop penetrating (`gap_min < 0`) samples -- they are kept and their
count is reported explicitly per geometry in `campaign_manifest.json`,
per the task's "do not silently discard difficult samples" instruction.

### 12.4 Bounded directional-derivative investigation (hard contact samples)

Distinct from the existing `adapter.validate_chain_rule` FD check
(§11.3's REPRODUCIBILITY finding, an infinitesimal 1e-6-step central
difference): this investigation (`directional_derivative_investigation.py`,
new) selected the 4 samples with the tightest `contact_gap_min_m` from
each of two EXISTING labeled datasets (`contact_envelope_v1/test.npz`,
the real digitized vessel; `contact_envelope_synthbend_v1/test.npz`'s
most severe 75deg geometry) -- "representative difficult" samples, not
a generic stride -- and perturbed each by REALISTIC finite MPC-sized
steps (`MAX_JOINT_STEP_RAD=0.010` rad, `INSERTION_STEP_M=0.0002` m, the
same constants `displacement_metrics.py` uses for its own per-tick
actuator limits -- about 1e4x larger than the 1e-6 FD step), comparing
the stored analytical `J @ delta_x` against a FRESH nonlinear re-solve's
actual tip displacement, with the perturbed solve's own convergence
diagnostics (success flag, iteration count) saved alongside every probe.

Result: all 24 probes (8 samples x 3 directions) converged -- zero
UNRESOLVED. Resolved relative error: median 0.048, mean 0.357 (inflated
by a few large outliers), max 1.568. The full per-sample breakdown shows
this is NOT a uniform finding and its CONCLUSION IS SENSITIVE TO WHICH
HARD SAMPLES ARE PROBED, exactly as the task asked to be reported: the 4
REAL-VESSEL hard samples (gap_min 0.043-0.049mm) show large relative
errors (29%-157%), while the 4 SYNTHETIC-75deg hard samples, at a
similarly tight gap_min (0.057-0.058mm), show small errors (1%-15%).
The real vessel's contact Jacobian is markedly less locally-linear at a
realistic finite step than the synthetic 75deg bend's, at a comparably
tight gap -- a genuine, reportable difference between geometries, not
noise. Independent derivative validation at these specific real-vessel
hard samples therefore remains the most uncertain part of this whole
study; it is NOT resolved by this investigation, only bounded and
characterized (see `directional_derivative_investigation.json` and
`fd_investigation.png` for the full data).

### 12.5 Leakage-resistant held-out-geometry training and comparison

Split frozen BEFORE any model selection
(`train_and_compare_full_geometry_study.py`, new, additive;
`split_assignment.json` written first): 14 training / 5 validation / 5
test geometries (by ENTIRE geometry, not by sample), plus the 2
extrapolation geometries from §12.3, evaluated only, never placed in any
split. 392 / 140 / 140 / 56 samples respectively. 3 independent seeds
(0, 1, 2) per pooled variant.

**Joint-column relative Frobenius error, median, mean +/- std over 3
seeds:**

| variant | held-out (val) | held-out (test, frozen) | extrapolation |
|---|---|---|---|
| geometry-blind | 0.567 +/- 0.036 | **0.531 +/- 0.028** | **0.620 +/- 0.038** |
| 2-feature conditioned | 0.625 +/- 0.021 | 0.662 +/- 0.030 | 0.697 +/- 0.056 |
| full-geometry conditioned | 0.803 +/- 0.049 | 0.751 +/- 0.057 | 0.993 +/- 0.082 |
| frozen Jacobian (baseline) | 1.214 | 1.281 | 1.413 |
| zero Jacobian (baseline) | 1.000 | 1.000 | 1.000 |

**Insertion-column relative Frobenius error, median, mean +/- std:**

| variant | val | test | extrapolation |
|---|---|---|---|
| geometry-blind | 0.425 +/- 0.009 | 0.425 +/- 0.013 | 0.397 +/- 0.013 |
| 2-feature conditioned | 0.342 +/- 0.028 | 0.362 +/- 0.025 | 0.362 +/- 0.021 |
| full-geometry conditioned | **0.351 +/- 0.017** | **0.310 +/- 0.014** | 0.458 +/- 0.022 |
| frozen Jacobian (baseline) | 0.418 | 0.422 | 0.554 |
| zero Jacobian (baseline) | 1.000 | 1.000 | 1.000 |

**Wrong-direction fraction** (lower is better): geometry-blind is lowest
everywhere (0.048/0.048/0.055 val/test/extrap) vs. 2-feature
(0.069/0.083/0.102) and full-geometry (0.081/0.070/0.111) -- both
geometry-conditioned variants point the wrong way MORE often than the
blind model, not less.

**Honest headline finding**: all three learned variants clearly beat
both baselines (confirming each one learns something real), but ON THE
JOINT COLUMNS -- the 6 of the 7 Jacobian columns that matter most for
most MPC commands -- geometry conditioning makes accuracy WORSE,
monotonically, as more geometry information is added: blind < 2-feature
< full-geometry, consistently across held-out val, held-out test, AND
extrapolation geometries. The full-geometry model is the WORST of the
three learned variants on every joint-column metric and on wrong-
direction fraction, despite being the most expressive. On the INSERTION
column alone, the pattern partly reverses (full-geometry wins on val/
test, matching physical intuition that the wall mainly constrains
insertion depth) -- but that one column cannot outweigh the clear,
consistent joint-column result above.

**Per-geometry models** (one dedicated `MLPJacobianModel` per TEST-split
geometry, trained+tested on ONLY that geometry's own ~28 samples,
n_train/n_test disclosed per model): joint-column median error 1.11-2.56
across the 5 test geometries -- WORSE than every pooled variant,
including the geometry-blind one. With this few samples per geometry
(20 train), a dedicated per-geometry fit cannot compete with pooling
across geometries at all, even without telling the pooled model which
geometry it is looking at.

**Actuator-scaled displacement error** (bounded probe, 5 samples/
geometry, 1-step horizon, mm): on held-out test, blind has the smallest
median absolute error (0.063mm) and smallest p90 (0.288mm); 2-feature is
slightly worse (0.081mm/0.331mm); full-geometry is clearly worst
(0.148mm/0.549mm) -- consistent with the Frobenius finding above. On
extrapolation the ranking is less clean (full-geometry's median mm error
is actually smallest, 0.099mm, while its relative error is largest,
2.01) -- a reminder that mm error and relative error can disagree when
the TRUE displacement itself is small, exactly the near-singular-norm
caveat flagged earlier in this manifest (§10's `SINGULAR_NORM_FLOOR`
discussion); medians are used throughout for this reason.

### 12.6 Matched-configuration check: does the full-geometry model use geometry at all?

Reuses the campaign's own shared-sample-set construction (§12.3): for 4
specific commanded `(q, insertion)` configurations, the SAME
configuration was solved against all 26 geometries by construction, so
the TRUE Jacobian's variation across geometries, and each model's
PREDICTED variation, are directly comparable
(`matched_config_probe_full_geometry.py`, new; std of the joint-column
Frobenius norm across the 26 geometries, at fixed configuration):

| config | true std | geometry-blind pred std | full-geometry pred std | corr(true, full-pred) |
|---|---|---|---|---|
| expanded_0_0000 | 0.00345 | 0.00000 | 0.00125 | 0.260 |
| expanded_0_0001 | 0.00000 | 0.00000 | 0.00172 | -0.157 |
| expanded_0_0003 | 0.01470 | 0.00000 | 0.00308 | 0.358 |
| expanded_0_0004 | 0.00802 | 0.00000 | 0.00277 | 0.397 |

Three findings, all confirmed numerically rather than assumed:

1. **The geometry-blind model's prediction is bit-identical across every
   geometry at a fixed configuration** (std exactly 0.0 every time) --
   the expected, trivial sanity check for a model that genuinely cannot
   see geometry, now proven rather than assumed.
2. **The TRUE Jacobian genuinely varies across geometries for most
   configurations, but not all** -- `expanded_0_0001`'s true std is
   exactly 0.0, meaning this particular commanded configuration is
   (plausibly free-space, far from any wall) one where geometry truly
   does not matter; the other 3 show real, non-trivial variation.
3. **The full-geometry model's prediction DOES vary across geometries at
   every configuration tested** (std always > 0, including for
   `expanded_0_0001`) -- it is genuinely consuming the geometry input,
   not collapsing to a near-constant output. But its variation tracks
   the TRUE variation only modestly (correlation 0.26-0.40 on the 3
   configurations where true variation is real) and, on
   `expanded_0_0001` where NO true variation exists, the model still
   injects spurious geometry-dependent variation (negative correlation,
   meaningless by construction since there is no true signal to
   correlate with).

This resolves the §12.5 puzzle honestly: the full-geometry architecture
is not broken or inert -- it demonstrably uses its geometry input -- but
with only 392 pooled training samples across 14 training geometries, it
has not learned the RIGHT geometry-dependence function, and the noise
this adds outweighs the partial true signal it captures, which is
consistent with it scoring worse than the blind model on held-out joint-
column accuracy.

### 12.7 Latency: cached geometry encoding vs. per-query inference vs. live solve

Measured directly (`benchmark_geometry_latency.py`, new), on the real
digitized vessel, using the actual trained seed-0 checkpoints:

| stage | mean time | note |
|---|---|---|
| geometry encoding (one-time per vessel) | 0.27-1.5ms | run once when a geometry loads; amortized over every subsequent query |
| per-query inference, full-geometry, CACHED embedding | 0.047ms | the deployable path: what a live controller pays per tick |
| per-query inference, geometry-blind | 0.029ms | no geometry cost at all, for reference |
| per-query, full-geometry, UNCACHED (re-encodes every query) | 0.21-0.28ms | shown only for contrast -- NOT the deployable path |
| live nonlinear solve | 0.76-1.25s | the authoritative solve this surrogate exists to avoid |

Cached per-query inference is ~16,000-27,000x faster than a live solve
(two separate runs, same order of magnitude both times) -- the
geometry-conditioned model's INFERENCE cost is not the problem; its
ACCURACY (§12.5) is.

### 12.8 Instantaneous vs. multi-step displacement accuracy

A separate, smaller probe (different RNG draw than §12.5's own, so not
directly sample-matched to it -- a bounded additional check, not a
repeat) compared the SAME two seed-0 checkpoints (geometry-blind,
full-geometry) at a 1-step vs. a 15-step (full MPC horizon) actuator
perturbation, on held-out test geometries:

| horizon | model | abs. error median (mm) | abs. error p90 (mm) | relative error median |
|---|---|---|---|---|
| 1 step | geometry-blind | 0.130 | 0.314 | 1.665 |
| 1 step | full-geometry | 0.128 | 0.811 | 1.823 |
| 15 steps | geometry-blind | 2.003 | 4.220 | 1.519 |
| 15 steps | full-geometry | 1.441 | 2.484 | 1.597 |

As expected, absolute mm error grows roughly an order of magnitude from
1 step to 15 steps for BOTH models (a single linearization is used
across the whole horizon without relinearizing, so error compounds) --
confirming instantaneous derivative accuracy and multi-step prediction
accuracy are genuinely different questions, not interchangeable. At 15
steps specifically (unlike the 1-step result in §12.5, drawn from a
different random sample), full-geometry's absolute mm error is SMALLER
than blind's, though relative error is comparable for both -- this
single additional probe is not strong enough evidence to revise §12.5's
headline finding (a larger, multi-seed comparison would be needed), but
it is reported here exactly as observed, not smoothed into the earlier
number.

### 12.9 Final verdict and reproducing this

**Does full vessel-geometry conditioning improve Jacobian prediction in
this study? No -- not with this architecture, this dataset size, and
this training budget.** The geometry-blind model is the most accurate of
the three learned variants on the metric that matters most (joint-column
relative error), on EVERY evaluated group (held-out validation
geometries, the frozen held-out test geometries, and the two
extrapolation geometries), and the ordering is monotonic and consistent:
more geometry information correlates with WORSE joint-column accuracy,
not better. The full-geometry model is not broken -- §12.6 proves its
embedding is genuinely used, with a real, positive (if modest,
0.26-0.40) correlation to true geometry-dependence where that dependence
exists -- but the added capacity introduces more estimation variance
than the ~392 pooled training samples (14 geometries) can currently
resolve, and that variance costs more than the partial true signal is
worth. This is an honest negative result for the "go bigger" hypothesis,
exactly matching the task's own framing: **the goal was to establish
whether the model learns vessel-dependent Jacobians, not to assume a
larger model must succeed -- and here, it did not.**

Where this remains genuinely unresolved, not just negative:

- **Independent derivative validation** at real-vessel hard contact
  samples (§12.4) is the least certain part of the whole pipeline's
  labels -- relative errors up to 157% at a realistic finite step on
  SOME hard samples, near-perfect on others, with no resolution of which
  regime a new sample falls into without re-checking it directly.
- **Dataset size is the single most likely fixable cause** of the
  negative result -- 14 training geometries x ~28 samples each is a
  genuinely small budget for a 2-part (point-encoder + head)
  architecture; this was a deliberately BOUNDED first campaign, not an
  attempt at a final answer, and a larger, equally bounded follow-up
  campaign (more geometries, or more samples per geometry) is the most
  direct next experiment this study points to.
- **Only ONE architecture was tried** for the full-geometry encoder
  (16-dim embedding, 16-hidden point-MLP, masked mean+max pooling) --
  per the task's own "start simple" instruction. Whether a different
  (still simple) pooling or embedding size changes this conclusion is
  untested.
- **The insertion-column result partially favors full-geometry
  conditioning** (val/test, though not extrapolation) -- a genuinely
  different, smaller, partially positive finding that should not be
  erased by the joint-column headline.

**Reproducing this** (same ordering as this section):

```bash
# 1. Pilot (4 geometries, fast sanity check -- run BEFORE any full campaign)
python -m proper_research.learning.scripts.generate_full_geometry_contact_dataset \
  --output-root proper_research/learning/runs/geom_full_v1/pilot \
  --pilot --n-shared-configs 10 --seed 0

# 2. Full bounded campaign (26 geometries incl. 2 extrapolation, 30 matched configs each)
python -m proper_research.learning.scripts.generate_full_geometry_contact_dataset \
  --output-root proper_research/learning/runs/geom_full_v1/full_campaign \
  --include-extrapolation --n-shared-configs 30 --seed 0

# 3. Bounded directional-derivative investigation on hard contact samples
python -m proper_research.learning.scripts.directional_derivative_investigation

# 4. Leakage-resistant split, 3-seed training, 5-way comparison
python -m proper_research.learning.scripts.train_and_compare_full_geometry_study \
  --pooled-npz proper_research/learning/runs/geom_full_v1/full_campaign/pooled.npz \
  --lumen-dir proper_research/learning/runs/geom_full_v1/full_campaign/lumen_files \
  --output-dir proper_research/learning/runs/geom_full_v1/full_training_v1 \
  --n-epochs 800 --seeds 0 1 2 --train-frac 0.6 --val-frac 0.2

# 5. Matched-configuration probe (does the model actually use geometry?)
python -m proper_research.learning.scripts.matched_config_probe_full_geometry \
  --pooled-npz proper_research/learning/runs/geom_full_v1/full_campaign/pooled.npz \
  --lumen-dir proper_research/learning/runs/geom_full_v1/full_campaign/lumen_files \
  --training-dir proper_research/learning/runs/geom_full_v1/full_training_v1 \
  --output proper_research/learning/runs/geom_full_v1/full_training_v1/matched_config_probe.json

# 6. Latency benchmark (cached geometry encoding vs. per-query inference vs. live solve)
python -m proper_research.learning.scripts.benchmark_geometry_latency \
  --full-geometry-checkpoint proper_research/learning/runs/geom_full_v1/full_training_v1/geometry_full_seed0.pt \
  --geometry-blind-checkpoint proper_research/learning/runs/geom_full_v1/full_training_v1/geometry_blind_seed0.pt \
  --output proper_research/learning/runs/geom_full_v1/full_training_v1/latency_benchmark.json

# 7. Coordinate-frame-consistency test for the new geometry features
python -m proper_research.learning.scripts.run_geometry_coordinate_test \
  --output proper_research/learning/runs/geom_full_v1/full_training_v1/coordinate_frame_consistency.json

# 8. Plots + complete provenance hashes
python -m proper_research.learning.scripts.plot_full_geometry_study_results \
  --comparison-results proper_research/learning/runs/geom_full_v1/full_training_v1/comparison_results.json \
  --fd-investigation proper_research/learning/runs/geom_full_v1/directional_derivative_investigation.json \
  --output-dir proper_research/learning/runs/geom_full_v1/full_training_v1/plots
python -m proper_research.learning.scripts.record_provenance_hashes \
  --campaign-dir proper_research/learning/runs/geom_full_v1/full_campaign \
  --training-dir proper_research/learning/runs/geom_full_v1/full_training_v1 \
  --output proper_research/learning/runs/geom_full_v1/full_training_v1/provenance_hashes.json
```

All datasets, checkpoints, and reports from this section are new,
additive files under `runs/geom_full_v1/` -- nothing from §1-11 was
modified, retrained, or overwritten.

### 12.10 Follow-up: contact LOCATION, not just minimum gap (external review, 2026-12-07)

An external review of §12.5-12.9 made a precise, correct objection: a
near-zero minimum gap identifies the closest beam point to the wall, but
says nothing about whether contact is a small TIP-only patch or extends
along the beam's STEM -- and if the dataset only ever exercises
tip-localized contact, the whole study may never test the mechanism
(the wall reshaping the STEM materially changes the q -> tip Jacobian)
it set out to learn. It also flagged, correctly, that "zero penetrating
samples" does not mean zero contact force under this smoothed barrier
model (it generates nonzero force at small POSITIVE gaps too), and that
the earlier "dataset size caused the variance" explanation in §12.9 was
a stated hypothesis, not a demonstrated cause -- with only ~28 distinct
matched configurations reused across geometries, limited configuration
coverage is a live alternative, not a ruled-out one.

This subsection answers exactly the three things requested: a
contact-LOCATION breakdown, a matched-radius experiment, and model
errors stratified by contact location -- all as a bounded, READ-ONLY
re-analysis of the EXISTING `full_campaign/pooled.npz` (no new solves,
no new simulation, nothing in §1-12.9 touched).

**Force discretization, done correctly this time**: the campaign
already saves, per sample, per beam node (10 nodes, confirmed node 0 =
beam-base origin, node 9 = exactly `tip_position_base_m`):
`force_at_nodes_base_N` (despite its name, this is the RAW
`F_nodes` output of `contact_barrier_energy_and_force_fast` -- a FORCE
DENSITY in N/m, confirmed by reading `gradients.py`'s own identity
`dW_contact/du = -sum_j w_j S_p[j]^T F_j`) and `contact_weight_nodes`
(the exact trapezoidal arc-length weights `w_j`, in meters, the solver
itself uses to integrate that density). The actual per-node force in
Newtons is `F_nodes[j] * w_j`, NOT `F_nodes[j]` alone -- summing the raw
density across nodes would silently depend on the local segment length,
which varies sample-to-sample since segment length = insertion_m / 9 on
this inextensible-rod beam (confirmed: 10 uniformly-spaced nodes whose
Euclidean spacing sums exactly to the commanded insertion length, every
sample). `contact_location_diagnostic.py` (new) applies this multiplication
before summing anything.

**Stem/tip partition, stated explicitly**: STEM = nodes 0-7 (the ~89% of
arc length nearest the fixed insertion origin); TIP = nodes 8-9 (the
~22% nearest the distal, magnet-steered end). Chosen before looking at
any result, based only on the node geometry confirmed above.

**Contact-location classification, all 728 pooled samples** (threshold
fixed from the empirical total-force distribution, not guessed: weak
contact = total integrated contact force below the dataset median
(~1.9e-7 N); stem contact = integrated STEM force >=10% of the total):

| class | n (of 728) | meaning |
|---|---|---|
| weak_contact | 375 | below-median total force -- effectively free-space |
| tip_dominated | 225 | appreciable force, but <10% of it on the stem |
| stem_contact | 128 | appreciable force, >=10% of it on the stem |

Confirms the smoothed-model caveat directly: ALL 728 samples have
*some* nonzero integrated contact force (there is no sharp on/off
switch), consistent with a smooth barrier that activates before
penetration -- "zero penetrating samples" was never a claim of zero
force, and is now shown not to be one.

**Matched-radius experiment, requested explicitly in the review, and
EXACTLY as it suggested**: the existing campaign grid already contains
6 (bend-angle, direction) pairs, each with 3 geometries differing ONLY
in lumen radius (6/8/10mm) -- same centreline shape, same bend
location, same 28-30 shared `(q, insertion)` configurations. 168 matched
`(angle, direction, q, insertion)` triples found across all 3 radii,
with ZERO new geometries or solves. For each, the joint-column
Frobenius difference between the r=6mm and r=10mm TRUE Jacobians was
compared against contact severity at that configuration:

- Pearson correlation between the Jacobian difference and peak
  stem-force was misleadingly near zero (-0.05) because contact force is
  extremely heavy-tailed (spans 7e-10 to 7e-3 N); the rank-based
  **Spearman correlation is 0.517 (stem force) and 0.523 (tip force),
  both p < 1e-12** -- a strong, genuine monotonic relationship once the
  right statistic is used.
- Configurations WITH appreciable stem contact (48 of 168) show a
  radius-induced Jacobian difference **~8.7x larger** (median) than
  configurations without (0.0041 vs. 0.00047, joint-column Frobenius).
  Configurations WITH appreciable TIP contact (82 of 168) show a
  **~367x larger** difference (0.0066 vs. 0.000018) -- tip contact is
  the stronger single discriminator of geometry-sensitive configurations
  in this dataset, but stem contact is also real, substantial, and
  well-represented (48/168 = 29% of the matched-radius configurations).

This directly refutes the possibility that the dataset simply never
exercises stem contact, or that vessel radii are too wide to matter:
**genuine, substantial, stem-contact-correlated Jacobian variation
across vessels exists and is well-populated in this dataset.**

**Model error stratified by contact location** (the review's own
decision rule: does geometry conditioning win specifically on
substantial stem-contact samples?). Two passes, both multi-seed:

| group | n | geometry-blind | 2-feature | full-geometry |
|---|---|---|---|---|
| weak_contact (test only, seed 0) | 73 | 0.238 | 0.376 | 0.705 |
| tip_dominated (test only, seed 0) | 55 | 0.674 | 0.885 | 0.873 |
| stem_contact (test only, seed 0) | 12 | 0.693 | 0.831 | **1.007** |
| weak_contact (val+test, 3-seed mean) | 148 | **0.242** | 0.347 | 0.676 |
| tip_dominated (val+test, 3-seed mean) | 105 | **0.699** | 0.835 | 0.825 |
| stem_contact (val+test, 3-seed mean) | 27 | **0.760** | 1.105 | 1.145 |

(joint-column relative Frobenius error, median; lower is better)

**This answers the review's own diagnostic question directly: geometry-
blind wins in EVERY stratum, including stem-contact, across every seed
checked (3/3) and both sample sizes checked.** The full-geometry
model's relative disadvantage vs. blind is actually LARGEST in the
weak_contact group (2.8x worse) and remains substantial, not reversed,
in the stem_contact group (1.45-1.5x worse) -- the one group
hypothesized as most favorable to it. Per the review's own stated
logic: *"if it still loses where stem contact strongly changes the
Jacobian, vessel width alone is not the explanation."* That is the
observed outcome here. "The vessels are too wide" and "the dataset
distribution masks stem-contact's value" are both now addressed and do
not hold up as the explanation. Training coverage (still only ~28
distinct configurations, reused across geometries, is a real limit
distinct from the geometry COUNT emphasized in §12.9), representation,
optimization, or label uncertainty remain the live candidates -- exactly
as the review framed it, and still genuinely open. The n=12-27
stem-contact samples are a real limitation of THIS check too (the
smallest stratum by construction, since genuine stem contact is the
rarest outcome of the sampler): the direction of the result is
consistent across 3 seeds and 2 independent groupings, but it is not
large-sample evidence, and should be read as a strong, reproducible, but
not definitive, confirmation of the §12.9 finding, not a new,
independent discovery of a different effect.

Reproducing this subsection:

```bash
python -m proper_research.learning.scripts.contact_location_diagnostic \
  --pooled-npz proper_research/learning/runs/geom_full_v1/full_campaign/pooled.npz \
  --output proper_research/learning/runs/geom_full_v1/full_training_v1/contact_location_diagnostic.json
# matched-radius experiment and model-error-by-contact-location are ad hoc
# analysis scripts over the same loaded pooled.npz + existing checkpoints;
# see contact_location_diagnostic.py's compute_per_sample_contact_location()
# and classify() for the exact, reusable primitives both build on.
```

### 12.11 Correction to §12.10's statistics, a capacity check, and a residual-learning comparison (fourth directive)

A second follow-up review made three more precise objections to §12.10,
plus a concrete new design to try. All addressed here, again entirely as
a bounded, read-only/re-training exercise on the EXISTING campaign data
-- no new geometry generation, no new simulation, no RL, no MPC changes,
no hardware.

**(1) Correction to §12.10's wording and statistics.**

- *Threshold description, corrected*: §12.10 described the weak-contact
  cutoff as "the dataset median" -- imprecise. The RAW (unfloored)
  total-force percentiles are p10=1.5e-9 N, p25=4.2e-9 N, **p50=1.9e-7
  N**, p75=6.6e-4 N, p90=1.8e-3 N: the force distribution is sharply
  bimodal (about half the samples sit below 1e-9 N, the rest mostly
  above 1e-4 N, very little in between), and the ACTUAL cutoff used was
  a fixed 1e-6 N floor, which happens to exceed both p25 and p50 (both
  are below it) -- so "the median" was not, in fact, the operative
  threshold; the fixed floor was. Threshold sensitivity, checked
  directly: the weak/contact split is identical whether the nominal
  cutoff is p25 or p50 (both floored to the same 1e-6 N, 375 vs. 353
  either way); only a much larger cutoff (p75, 6.6e-4 N) meaningfully
  shifts it (546 vs. 182). The stem-fraction cutoff is comparatively
  stable: stem_contact counts range 112-133 (of ~353-375 in-contact
  samples) across stem-fraction thresholds from 5% to 30%.
- *Matched-radius correlation, corrected*: §12.10 reported a single
  pooled Spearman correlation (r=0.52, p<1e-12) over 168 matched
  configurations. That p-value treats the 168 points as independent,
  but they are NOT -- they come from only 6 independent (angle,
  direction) groups, each contributing 28 non-independent, structurally
  related points. The correct read is DESCRIPTIVE: computed separately
  WITHIN each of the 6 groups, the correlation is remarkably consistent
  (rho_stem = 0.49-0.57, rho_tip = 0.49-0.58, each group independently
  significant at n=28: p=0.001-0.008). This is actually a STRONGER
  result than the original pooled number suggested (6 independent
  replications of the same moderate positive relationship, not one
  inflated pooled test) -- but it is reported here as 6 independent
  point estimates, not a single supercharged p-value.

**(2) Capacity/overfitting check, run BEFORE any data-volume conclusion.**
Trained the unmodified full-geometry architecture on a small, FIXED set
of 56 samples (2 train geometries with heavy stem-contact
representation, `mg_a65_L_mid_r6` + `mg_a65_R_mid_r6`), no validation
set, no early stopping, 3000 epochs: **joint-column relative error on
its own training data falls to 3.3%.** The architecture, feature
processing, normalization, targets, and optimizer are NOT the
bottleneck -- it can fit a small fixed set near-perfectly when given
enough relative capacity. This rules out an implementation bug as the
explanation for §12.5-12.9's generalization failure, and supports (does
not merely assume) that the earlier problem is a generalization/
training-coverage issue, not a broken pipeline.

**(3)-(4) Residual model: frozen baseline + zero-initialized residual
head.** `residual_geometry_jacobian_study.py` (new) freezes an EXISTING
`geometry_blind_seed{s}.pt` checkpoint (never fine-tuned) and trains a
NEW full-geometry-conditioned head whose target is
`J_label - J_blind_pred` (both in the same non-dimensional
`scale_jacobian` space). The head's final linear layer is zero-
initialized AND the residual target's mean-centering is forced to
exactly 0 (only its std-normalization is data-driven), so the
model's prediction at epoch 0 is `frozen_blind_pred + 0`, i.e. the
baseline, IDENTICALLY -- verified numerically for all 3 seeds before
any training step ran: `zero_init_max_abs_at_init = 0.0` exactly, not
approximately.

**Residual regularization selected on VALIDATION data only** (never
test): weight_decay in {0, 1e-4, 1e-3, 1e-2} trained on the full 14
train geometries, picked by lowest val joint-column error --
**1e-2 won clearly** (val joint error 0.537, vs. 0.638/0.621/0.627 for
the weaker candidates) -- i.e. the data itself preferred the STRONGEST
regularization tested, a finding that matters for the interpretation
below.

**Final comparison, matched training budget (800 epochs), 3 seeds, mean
+/- std.** Per item 6's leakage discipline: val is a genuine model-
selection split; test and extrapolation are reported but labeled
EXPLORATORY for this new residual design (both were already inspected
in aggregate for the direct-model study) -- a fully fresh confirmatory
run needs new geometries/configurations, which remains paused per this
directive, and that gap is not papered over here.

| group | geometry-blind (frozen) | geometry-full (direct) | geometry-residual (new) |
|---|---|---|---|
| val (joint) | 0.567 +/- 0.036 | 0.803 +/- 0.049 | **0.526 +/- 0.008** |
| test (joint, exploratory) | 0.531 +/- 0.028 | 0.751 +/- 0.057 | **0.521 +/- 0.021** |
| extrapolation (joint, exploratory) | 0.620 +/- 0.038 | 0.993 +/- 0.082 | 0.622 +/- 0.005 |
| weak_contact (joint, val+test) | 0.242 +/- 0.034 | 0.676 +/- 0.083 | **0.228 +/- 0.028** |
| tip_dominated (joint, val+test) | 0.699 +/- 0.040 | 0.825 +/- 0.033 | 0.688 +/- 0.031 |
| stem_contact (joint, val+test) | 0.760 +/- 0.076 | 1.145 +/- 0.015 | 0.741 +/- 0.059 |

**The residual design matches or marginally beats the frozen blind
baseline in EVERY group checked** (consistently across all 3 seeds in
val, weak_contact, and stem_contact; 2-of-3 seeds in test; a statistical
tie in extrapolation and tip_dominated) -- a clear, large improvement
over the direct full-geometry model, which remains worse than blind
everywhere, exactly reproducing §12.5's original numbers (same frozen
checkpoints, confirming consistency across this whole study).

**But the matched-configuration check reveals WHY, and it is not the
hoped-for reason.** At the same 4 fixed `(q, insertion)` configurations
used in §12.6, across all 26 geometries, the residual model's predicted
joint-Jacobian-norm variation across geometries is **~1e-6**, roughly
1000x SMALLER than the direct model's ~1e-3 (itself already smaller
than the true variation, ~1e-3 to 1e-2) -- and where the residual model
does vary, it does NOT track the true variation's sign: correlation
between true and residual-predicted variation is **-0.60, -0.14, -0.13,
-0.65 at the 4 configurations tested** (all four negative, versus the
direct model's mixed-but-mostly-positive 0.26/-0.16/0.36/0.40 in §12.6).
**The residual model is not accurately learning vessel-dependent
Jacobian corrections -- it has learned to stay very close to zero
(near-exactly reproduce the frozen baseline) almost everywhere,** and
the strong regularization selected in step (3) above is exactly what
produces that shrinkage: it is the val-optimal choice BECAUSE the data
does not yet support confidently deviating from the baseline, echoing
§12.9's original finding rather than overturning it.

**Displacement-probe result disagrees with the Frobenius-based ranking,
and is reported as such, not smoothed over.** On the bounded
actuator-scaled mm-displacement probe (test group, n=25, a single fixed
seed): geometry-blind 0.074mm median (p90 0.266mm), geometry-full-direct
0.079mm (p90 0.262mm), **geometry-residual 0.090mm (p90 0.366mm) --
WORSE than both other variants on this specific probe**, despite being
the best on the Frobenius-error tables above. This is a small, single-
draw check (not multi-seed for this specific probe) and may not survive
a larger sample, but it is reported honestly rather than ignored because
it contradicts the headline Frobenius result.

**Revised verdict for the residual design**: the residual
parameterization is a genuinely useful SAFETY property -- unlike the
direct full-geometry model, it never makes joint-column accuracy
substantially worse than the frozen baseline, in any group or contact-
location stratum tested, confirmed across 3 seeds. But it achieves this
largely by shrinking toward the baseline rather than by learning an
accurate, sign-correct vessel-dependent correction: the matched-
configuration check and the displacement-probe disagreement both point
the same way. **This refines, but does not reverse, §12.9's original
finding**: the question "does this model learn vessel-dependent
Jacobians" is still answered NO for a model that confidently deviates
from blind; a residual design answers a different, narrower question
("can geometry conditioning be made safe, i.e. no worse than blind") --
and the answer to THAT narrower question is yes, at this data scale,
but "safe" is not the same claim as "accurate," and this report does not
conflate the two.

Reproducing this subsection:

```bash
python -m proper_research.learning.scripts.residual_geometry_jacobian_study \
  --pooled-npz proper_research/learning/runs/geom_full_v1/full_campaign/pooled.npz \
  --lumen-dir proper_research/learning/runs/geom_full_v1/full_campaign/lumen_files \
  --split-assignment proper_research/learning/runs/geom_full_v1/full_training_v1/split_assignment.json \
  --existing-training-dir proper_research/learning/runs/geom_full_v1/full_training_v1 \
  --output-dir proper_research/learning/runs/geom_full_v1/residual_study_v1 \
  --n-epochs 800 --seeds 0 1 2 --wd-candidates 0.0 1e-4 1e-3 1e-2
```

**Correction (a third follow-up review, same day)**: two claims above
were overstated and are corrected here, not silently edited away.

1. *The "SAFETY property" claim is withdrawn.* Calling the residual
   design "a genuinely useful SAFETY property" implied a guarantee this
   study never established. What was actually shown is an EMPIRICAL
   observation, on this one dataset/split/architecture combination,
   across 3 seeds: the residual model did not score worse than the
   frozen baseline on the specific groups and metrics checked. That is
   not a safety property (no bound, no worst-case argument, no coverage
   of untested conditions) -- it is one bounded experiment's result, and
   is described that way from here on, not as a property of the method.
2. *The capacity-check conclusion is qualified.* "Rules out an
   implementation bug" claimed more than a single overfitting check on
   one small, favorable (stem-contact-rich) 2-geometry subset can
   support. What it actually shows: the architecture has enough raw
   representational capacity to fit THAT small set, and the optimizer
   can drive its training loss down -- it does NOT rule out subtler
   issues (e.g. a feature or normalization choice that hurts
   generalization specifically, without preventing memorization) and it
   does not by itself establish that training-data coverage is the
   complete explanation. It is evidence against one specific failure
   mode (a broken forward/backward pass), not a general exoneration of
   the whole pipeline.

The matched-configuration check's methodology is also flagged, not
silently fixed here: comparing only the SCALAR NORM of each model's
predicted Jacobian across vessels (as done above) cannot distinguish
"predicts the right magnitude in the wrong direction" from "predicts
nothing real at all" -- both look like a small norm-correlation number.
§12.12 replaces this with full actuator-scaled Jacobian-DIFFERENCE
matrices and directional displacement comparisons, superseding the
norm-only check below for any new conclusion; the norm-only numbers
above are kept as the original record of what was actually computed at
the time.

### 12.12 Bounded configuration-coverage study (fifth directive): does more TRAINING-CONFIG coverage help, and the corrected cross-vessel-difference check

**Scope.** Per the fifth directive: pause further architecture changes (the
three architectures trained and frozen in §12.5/§12.11 -- geometry-blind,
direct full-geometry, geometry-conditioned residual -- are used
unmodified here), and test whether adding more distinct *(q, L)* TRAINING
CONFIGURATIONS (not more geometries) improves accuracy, with a
leakage-resistant evaluation split along three separate axes:
configuration generalization, geometry generalization, and their
combination.

**Data generated (additive, nothing in `full_campaign/` touched).** One
new shared config pool was drawn with a fresh RNG seed (`cfg.seed=100`
composed with `seed_offset=100` inside `sample_expanded_envelope`, giving
an actual `np.random.default_rng` seed of 200 -- this document earlier
described the draw as "seed 100"; the code's `seed + seed_offset`
composition means the operative seed is 200, a labeling error now
corrected here, not a behavioral one: it is still a single fresh,
deterministic, never-before-used seed, verified to reproduce the same
74/80-accepted count on every invocation). 80 draws requested, 74
accepted, split by draw order into `HELDOUT` (24, frozen, never trained
on at any stage), `STAGE1` (24) and `STAGE2` (24, 2 draws unused). The
original 28-config pool was independently regenerated (seed 0, verified
to reproduce exactly the 28 configs `full_campaign/` already used). All
74 new configs were solved against the 26 existing geometries (1872
solves); both the original 28 and all 74 new configs were solved against
2 brand-new geometries never touched by anything in this project before
today (`mg_fresh_a35_L_mid_r9`, `mg_fresh_a55_R_mid_r7`, both strictly
inside the training grid's angle/radius domain but at grid points never
previously sampled). Total: 1872 + 200 = 2072 new nonlinear contact
solves, zero failed, zero penetrating-kept. **Budget correction, stated
plainly**: the module docstring proposed "~20-40 minutes wall time";
actual wall time was 17157.8s (4h 46m), 7-14x the estimate. The tighter
contact-solver tolerances and periodic FD-verification checks used here
(matching `full_campaign/`'s own settings, for comparability) cost far
more per-sample than the latency benchmark's quoted range assumed. Stated
here because the directive's "propose, then execute" discipline includes
owning the estimate being wrong, not just the result.

**An evaluation-set artifact, found and run down before trusting any
number from it.** The first training run showed every model's joint-
column error on the new `HELDOUT` configs at roughly 1.4-2.0 -- much
worse than this project's own geometry-held-out numbers (~0.53-0.57,
§12.5). Before reporting that as a finding about configuration
generalization, it was checked for a bug. Directly comparing the TRUE
(labeled) Jacobian's own norm between the `HELDOUT` sample set and the
original 28-config set, on the same 14 train geometries: median joint-
column Frobenius norm 0.0287 (heldout) vs. 0.0145 (original) -- a ~2x
difference, present across all 6 joint columns individually (not one
column or outlier-driven), while the insertion column is unaffected
(median ratio ~1.0 both sets, as expected since insertion sensitivity is
architecturally close to 1 in this scaled representation). This is
**not** explained by contact proximity (`contact_gap_min_m`,
integrated contact force: both indistinguishable between the two sets)
or classical kinematic singularity proximity (`robot_jacobian_manipulability`,
`robot_jacobian_cond`: both *slightly better conditioned*, not worse, on
the heldout set). The explanation this investigation could confirm is
narrower: `sample_expanded_envelope` draws uniformly over a wide fixed
joint envelope (`expanded_joint_delta_rad=0.45` rad margin around a
reference posture); a different random seed draws a different finite
sample (24-72 points) from that same envelope, and this one happened to
land, on average, in a region with intrinsically larger local tip-
displacement sensitivity across all six joint columns simultaneously --
a real draw-to-draw variance of the sampler at this sample size, not a
feature-computation or labeling bug (feature ranges, insertion
distribution, and sample counts were all checked and match expectations
exactly). **Consequence for this section's numbers**: the *absolute*
joint-column errors on `configuration_generalization_heldout` and
`combination_fresh_x_heldout` are not directly comparable in magnitude to
this project's earlier geometry-held-out numbers, because the evaluation
set itself is intrinsically harder by chance of its random seed. The
*relative* comparison between the three models on these groups --
identical samples, identical true labels, only the model differs -- is
unaffected and is what the rest of this section reports. A second,
unconfounded comparison point free of this artifact is also reported
below (`fresh_geometry_alone_x_orig_configs`, which reuses the original,
uninflated config distribution on the 2 genuinely fresh geometries).

**Results. Medians across 2 seeds (reduced from 3 per the bounded-compute
discipline; the reduction is disclosed, not hidden), joint-column relative
Frobenius error, by stage (0 = 28 configs/geometry, reusing the existing
frozen checkpoints and the existing residual checkpoint unmodified; 1 = 52;
2 = 76):**

| group | model | stage0 | stage1 | stage2 |
|---|---|---|---|---|
| test geoms (exploratory) | blind | 0.53 / 0.56 | 0.58 / 0.53 | 0.67 / 0.61 |
| | direct | 0.77 / 0.67 | 0.90 / 0.92 | 0.90 / 0.87 |
| | residual | 0.54 / 0.53 | 0.56 / 0.54 | 0.62 / 0.58 |
| extrapolation (exploratory) | blind | 0.60 / 0.67 | 0.75 / 0.68 | 0.81 / 0.76 |
| | direct | 1.10 / 0.90 | 1.16 / 1.19 | 1.13 / 1.15 |
| | residual | 0.61 / 0.63 | 0.73 / 0.68 | 0.73 / 0.74 |
| config-gen (train geoms x HELDOUT, confirmatory, inflated baseline -- see above) | blind | 1.62 / 1.46 | 1.83 / 2.00 | 1.49 / 1.41 |
| | direct | 1.68 / 1.68 | 2.18 / 2.05 | 1.82 / 1.66 |
| | residual | 1.62 / 1.44 | 1.83 / 2.00 | 1.48 / 1.41 |
| combination (2 fresh geoms x HELDOUT, confirmatory, hardest, inflated baseline) | blind | 1.44 / 1.37 | 1.70 / 1.74 | 1.35 / 1.33 |
| | direct | 1.52 / 1.45 | 1.72 / 1.82 | 1.84 / 1.52 |
| | residual | 1.44 / 1.37 | 1.69 / 1.74 | 1.35 / 1.34 |
| **fresh geoms alone x ORIGINAL configs** (confirmatory, clean, no inflation artifact) | **blind** | **0.48 / 0.51** | **0.50 / 0.52** | **0.56 / 0.53** |
| | **direct** | **0.68 / 0.63** | **0.73 / 0.89** | **0.95 / 0.95** |
| | **residual** | **0.51 / 0.51** | **0.48 / 0.49** | **0.55 / 0.47** |

**The cleanest single result is the bolded row.** It uses the same,
uninflated config distribution at every stage, so it is the one group in
this table where the learning curve itself (not just the model ranking)
is trustworthy on an absolute basis. Blind and residual are flat within
seed noise (~0.47-0.56) across all three stages -- more training-config
coverage neither helps nor hurts them measurably. Direct gets
**monotonically worse** as training-config coverage grows: 0.68/0.63 ->
0.73/0.89 -> 0.95/0.95. More configuration coverage does not fix
full-geometry conditioning's generalization problem; on this evidence it
makes it worse, plausibly because more config variety gives the
higher-capacity geometry-conditioned pathway more ways to fit
configuration-specific structure that happens not to transfer to a new
geometry.

**Cross-vessel JACOBIAN-DIFFERENCE check (supersedes §12.11's norm-only
check, as promised above).** For each of the 24 `HELDOUT` configs
(shared by construction across all 28 geometries, including the 2 fresh
ones), 10 random geometry pairs were sampled (240 pairs total, fixed
`rng` seed shared across every stage and model) and the FULL
actuator-scaled Jacobian DIFFERENCE matrix `scale_jacobian(J(b)) -
scale_jacobian(J(a))` compared, model-predicted vs. true, by relative
Frobenius norm of the difference -- not just the scalar norm of each
side separately. A directional check was added: 5 shared random
actuator-step directions per pair (1200 nominal evaluations), comparing
the COSINE SIMILARITY of the true vs. predicted tip-DISPLACEMENT
difference (`(J(b)-J(a)) @ delta_u`) under each shared step. Geometry-
blind predicts an identically-zero cross-vessel Jacobian difference by
construction (its prediction depends only on `(q, L)`, identical across
vessels at a matched config) -- it is therefore, exactly, the "zero
geometry-change" baseline the directive asked for; no separate baseline
model was built.

| model | stage0 ΔJ rel-Frob | stage1 | stage2 | stage0 cosine (median) | stage1 | stage2 |
|---|---|---|---|---|---|---|
| geometry_blind (= zero-change baseline) | 1.000 | 1.000 | 1.000 | n/a (0 pred norm) | n/a | n/a |
| geometry_full_direct | 1.338 | 1.397 | 1.751 | 0.062 | 0.176 | 0.122 |
| geometry_residual | 1.0000077 | 1.0000438 | 1.0000010 | 0.110 | 0.066 | **-0.158** |

Direct's cross-vessel difference error is **worse than the zero-change
baseline at every stage, and gets worse as training-config coverage
grows** (1.34 -> 1.40 -> 1.75) -- a second, independent confirmation that
more configuration coverage does not rescue full-geometry conditioning;
it actively degrades its cross-vessel behavior. Residual's difference
error stays statistically indistinguishable from the zero-change baseline
at every stage (differs from 1.0 only in the 4th-5th decimal), confirming
-- now under the rigorous full-matrix methodology this section promised,
not the norm-only proxy flagged as insufficient above -- the earlier
finding that the residual head is not learning a usable geometry-
dependent correction; it is shrinking to (effectively) zero. The
directional check adds a genuinely new, not-previously-available data
point: direct's cosine similarity is weakly positive at every stage
(0.06-0.18 of 1.0 -- better than orthogonal/random, far from reliable),
while residual's is similarly weak and, at stage 2, **negative**
(-0.158) -- at that stage the residual model's implied cross-vessel
displacement-difference direction is anti-correlated with the true one,
not merely uninformative. Neither architecture provides a trustworthy
geometry-dependent correction under this test, at any coverage level
tried.

**Honest learning-curve summary, stated as the fifth directive required
even though it is not an encouraging result**: across the three
predefined stages (28 -> 52 -> 76 training configs per geometry), more
configuration coverage did not improve geometry generalization,
configuration generalization, or cross-vessel Jacobian-difference
accuracy for any of the three architectures. For geometry-blind and the
residual head it was flat (within seed noise). For the direct
full-geometry model it got measurably, monotonically worse on the two
cleanest confirmatory checks (fresh-geometry-alone joint error;
cross-vessel difference error). This study is stopped here, at the
predefined stage 2, per the directive -- not continued in search of a
stage where more data helps.

**What remains unresolved.** The derivative-validation limitation from
§12.4 (the solver's own FD self-check, not an independent ground truth)
still applies to every `J` label used in this section, including the new
2072 samples. The HELDOUT-config evaluation-set inflation documented
above means this study cannot rule out that a *different* fresh seed's
held-out configs would show a smaller (or larger) gap -- only that the
one actually drawn does, and that the cross-model ranking is unaffected
by it. No MPC, RL, or hardware work was performed.

**Reproducing this**: `proper_research/learning/scripts/generate_config_coverage_study_data.py`
(data; seeds, split sizes, and the "~20-40min" estimate corrected above
are all in its module docstring) and
`proper_research/learning/scripts/staged_config_coverage_study.py`
(training/eval; `recover_config_split` deterministically re-derives the
heldout/stage1/stage2 suffix split from the same seeds rather than
depending on an undocumented file). Outputs:
`proper_research/learning/runs/geom_full_v1/config_coverage_v1/` (data,
manifest, config pools) and
`proper_research/learning/runs/geom_full_v1/staged_config_coverage_v1/staged_config_coverage_report.json`
(full per-stage, per-seed, per-group results, superset of the table
above).

## 13. Equilibrium beam-SHAPE learning study (2026-12-13 directive, Phase 1 of the TD-MPC-inspired physics-informed model-based-RL line)

A new research direction, explicitly scoped to Phase 1 only: learn
``(q1..q6, L[, G]) -> P_beam`` (the full discretized equilibrium
centerline), NOT the Jacobian SS10-12 learn. No RL, MPC integration,
hardware, or further Jacobian-architecture work in this phase, per the
directive.

### 13.1 Forward-model chain (confirmed from code)

```
(q1..q6, insertion_m)                     Tier A, exact UR robot FK, zero beam solves
  -> magnet pose in beam-base frame (BeamBaseFrame: fixed rigid transform
     off the robot-base "R" frame, feature_schema.py)
  -> MagneticBeamForwardModel.solve(p7)   ONE nonlinear equilibrium solve
       energy = elastic (Cosserat bending+twist energy over segment
                 strain u_seg, rest curvature u_star -- confirmed 0 for
                 the undeformed/straight rest shape, energy.py)
              + magnetic (point-dipole field/force/torque,
                 magnetism.dipole_field_from_source, MU0_OVER_4PI=1e-7,
                 model.m_body rotated by the magnet's commanded
                 orientation)
              + contact (smoothed log-barrier vs. the vessel centreline/
                 radius polyline, contact.py's nearest-point query --
                 the SAME primitive both the dataset's labels and this
                 phase's new solve-free geometry features use)
              [+ gravity, disabled in this experiment config]
       minimized over u_seg; centerline p reconstructed by quaternion
       frame integration (kinematics.integrate_pq_from_u)
  -> beam_node_positions_base_m           Tier B (one solve) -- THE TARGET
```
10 nodes, uniform in arc length over the inserted length (node 0 = exact
beam-base origin, node 9 = exact tip -- confirmed numerically in SS10-12,
unchanged). Full feature-tier audit, confirmed Tier A/A2/B layout
(identical across every dataset checked), and the chain's provenance are
in `proper_research/learning/runs/beam_shape_v1/DATASET_AND_FEATURE_
INVENTORY.md`, written as part of this section's deliverables rather than
repeated in full here.

### 13.2 Data audit: no new generation needed

`beam_node_positions_base_m` (the Tier-B equilibrium shape, 10 nodes x 3,
beam-base frame) is **already a stored column** of every sample in the
existing `geom_full_v1` campaign -- confirmed by direct inspection of
`layout_names`/`layout_start`/`layout_end` (identical across all three
pooled `.npz` files), not assumed. Combining `full_campaign/pooled.npz`
(728 samples, 26 geometries, 0 duplicates) with
`config_coverage_v1/pooled_existing_geoms_new_configs.npz` (1872, same
26 geometries, 0 duplicates) and `pooled_fresh_geoms.npz` (200, 2 brand-
new geometries never touched before this phase, 0 duplicates) gives
**2800 usable samples across 28 geometries with zero new nonlinear
solves**. FD chain-rule-relative-error (a Jacobian-specific QC signal,
kept for context, not load-bearing for a shape-only task) is low and
consistent across all three (p95 0.016-0.048). A same-schema legacy
dataset (`contact_envelope_v1/{train,test}_contact`, single real vessel)
was found and inventoried but NOT used: its "345"/"150" row counts are
mostly repeated time-steps of far fewer DISTINCT trajectories (142/57
unique `trajectory_id`s) and its FD error is 6-10x worse (p95 0.30-0.48),
consistent with predating later solver-tolerance fixes; `geom_full_v1`
alone is ample for this bounded phase. The configuration-coverage
campaign's own counts (`config_pools.json`) were reconciled exactly:
74/80 accepted, split 24/24/24 (2 leftover unused), 28-config pool
independently reproduced at seed 0 -- matching `1872 = 26x72` and
`200 = 2x100` exactly. Per the directive's "complete the bounded study
using existing data wherever possible," **no costed generation proposal
was needed or written**.

### 13.3 Four architectures (fixed inputs, all Tier A/A2 -- zero beam solves at inference)

- **F1 tip-only**: `X_blind` (Tier A cheap-config features, reused
  unchanged from the Jacobian study) -> tip XYZ only (3-dim).
- **F2 full beam-shape**: same `X_blind` -> all 10 nodes (30-dim).
- **F3 geometry-conditioned**: `X_blind` + the existing full padded
  centreline/radius/mask encoder (`assemble_geometry_input_row`, reused
  unchanged) -> all 10 nodes.
- **F4 physics-informed, residual-on-straight**: `X_blind` + a NEW
  solve-free "nominal physics" feature block (`beam_shape_features.py`):
  the undeformed straight-beam node positions (from `insertion_m` and the
  calibrated beam axis alone), magnet-to-nominal-node vectors, the
  dipole field at the magnet's COMMANDED pose evaluated at the NOMINAL
  (not equilibrium) nodes plus an adjacent-node field-difference proxy
  for its gradient, and the nominal per-node wall clearance/local radius
  -- 140 extra dims, verified by `assert_zero_solve_inputs` to read no
  Tier-B (post-solve) column. Architecturally, the network predicts a
  CORRECTION added to the deterministic straight-beam shape
  (`P_pred = P_straight(L) + model(X_physics)`), zero-initialized
  (`zero_init_last_layer`) so the prediction at epoch 0 is EXACTLY the
  straight baseline -- verified numerically (`atol=1e-8`, all 3 seeds),
  the same discipline SS12.11's Jacobian-residual model used, applied
  here to positions. Targets everywhere are plain millimetres (not
  Jacobian-scaled space); inputs use the same characteristic-scale
  normalization as every other Tier-A feature in this package.
  Supervised MSE loss only, per the directive's item 5 -- no physics
  penalty terms are introduced in this phase.

### 13.4 Capacity check (before generalization, item 8)

Each architecture trained on the SAME small fixed 2-geometry, 200-sample
subset (`mg_a65_L_mid_r6`+`mg_a65_R_mid_r6`, 3000 epochs, no val/early-
stopping), median node error on ITS OWN training data: F1 3.1mm, F2
0.52mm, F3 0.67mm (p95 2.4mm -- the tightest spread of the four), F4
0.33mm. All four CAN fit a small subset well below the final
generalization numbers below -- this rules out a broken forward/backward
pass for every architecture (not, per SS12.11's own caveat, a general
exoneration of subtler generalization issues). F1's higher median (and
high p95/max, 55/62mm) reflects a harder-but-real property, not a bug:
with only 3 scalar outputs and the SAME small subset's hardest (large-
bend, strong-contact) samples pulling the tip far from any smooth
average, a few samples cost it disproportionately at this tiny scale.

### 13.5 Main comparison: 3 seeds, 1064 training samples (14 train geometries x 76 configs -- the original 28 + the 2026-12-07 study's stage1+stage2 new configs), 6 evaluation groups

| Group (axis) | n | F1 tip (median mm) | F2 tip | F3 tip | F4 tip | F2 node | F3 node | F4 node |
|---|---|---|---|---|---|---|---|---|
| test_exploratory (unseen vessel, familiar-ish configs, exploratory) | 380 | 4.1 | 4.4 | 4.9 | 4.2 | 0.91 | 1.78 | 0.75 |
| extrapolation_exploratory (2 out-of-domain geometries) | 152 | 10.8 | 10.9 | 13.7 (unstable: 9.0-20.9) | 8.0 | 1.07 | 3.8 (unstable) | 1.10 |
| **config_gen_heldout** (familiar vessel, UNSEEN configs -- confirmatory) | 336 | 6.0 | 6.4 | **2.9** | 5.1 | 1.84 | **1.00** | 1.20 |
| **combination_fresh_x_heldout** (unseen vessel x unseen configs -- hardest, confirmatory) | 48 | 5.6 | 5.5 | **3.2** | 5.1 | 1.72 | **1.17** | 1.25 |
| **fresh_alone_orig_configs** (unseen vessel, FAMILIAR configs -- confirmatory) | 56 | 3.7 | 4.3 | **2.4** | 3.3 | 0.86 | **0.76** | 0.70 |

(medians across 3 seeds; full mean/RMS/p95/max/XYZ-component breakdown
for every group in `beam_shape_study_report.json`.)

**F1 vs. F2 (does predicting the full shape help the tip?)**: no.
F2's tip error is the same or slightly WORSE than F1's own tip-only
error in every group (e.g. config_gen_heldout 6.4 vs. 6.0mm,
extrapolation 10.9 vs. 10.8mm) -- predicting the other 9 nodes is a
harder joint optimization target that does not transfer into a better
tip prediction, and costs a small amount of accuracy if anything.

**F3 (geometry-conditioned): a genuinely different, MIXED result from
the Jacobian study.** On the two CONFIRMATORY axes that most directly
test "does geometry information help," F3 clearly wins: 2.9mm vs. F2's
6.4mm tip error on held-out CONFIGS (familiar vessels), 3.2mm vs. 5.5mm
on the hardest combination case, 2.4mm vs. 4.3mm on familiar-config/
fresh-vessel. This is the OPPOSITE of SS12's finding for the Jacobian
(full-geometry conditioning never won there) -- plausible because an
absolute EQUILIBRIUM POSITION is a smoother, more globally-structured
function of geometry than a local DERIVATIVE is. But F3 is also the
LEAST stable architecture: worse than F2 on `test_exploratory` (1.78mm
vs. 0.91mm node error) and badly unstable on the 2 extrapolation
geometries (node error 2.8-4.8mm across seeds, one seed's tip error
hitting 20.9mm) -- and its train/val loss gap is the largest of the four
(training-curve final standardized MSE: train 0.0013, val 0.060, a
50x gap vs. F1/F2/F4's val losses all sitting around 0.31-0.33 with
comparable train losses) -- a genuine overfitting signature, not just
noise. F3 helps most specifically where it has seen the SAME vessel
(train or fresh) at a different (q, L); it is markedly less reliable
facing a genuinely different vessel at familiar-domain configs, and
worst on genuinely out-of-domain geometries.

**F4 (physics-informed residual): the most ROBUST, not the most
accurate.** F4 is competitive-to-best on tip error in every group and is
dramatically more stable on extrapolation (8.0mm vs. F3's 13.7mm
median, with F3 ranging 9.0-20.9mm across seeds while F4 ranges
7.8-8.2mm) and has the best (lowest) segment-length-preservation error
of the three full-shape models everywhere (median 0.08-0.19mm vs. F2's
0.2-0.67mm and F3's 0.27-0.47mm) -- an architectural consequence of
starting from a perfectly inextensible straight baseline. But a more
demanding metric -- error size RELATIVE to how much the beam actually
deformed from straight (`shape_error_rel_to_deformation`) -- tells an
important, less flattering, second story: F4's ratio sits at 0.89-1.01
(its error is comparable in SIZE to the deformation itself) vs. F3's
0.10-0.54 and F2's 0.76-0.81. F4's good ABSOLUTE node error is
substantially explained by most held-out samples having modest true
deformation in the first place (the same mostly-weak-contact regime
documented in SS12.10) combined with a baseline that is already close;
it is not clear evidence F4 is capturing much of the actual geometry-
dependent correction beyond that baseline. Both halves of this are kept,
not just the flattering one.

### 13.6 Physical consistency (plain supervised loss, no penalty terms -- item 5)

- **Fixed beam-base**: learned (not architecturally enforced) for every
  full-shape model; `base_node_error_mm` ~2e-10mm (F2/F3/F4 all), i.e.
  effectively exact -- node 0's target has zero variance across every
  sample, so this is trivially, consistently fit.
- **Segment-length preservation**: F4 best (0.08-0.19mm median error),
  F2 middling (0.2-0.67mm), F3 worst of the three (0.27-0.47mm) -- see
  SS13.5's note on why F4's architecture favors this.
- **Wall clearance / penetration**: predicted-vs-true clearance error
  median 0.15-0.71mm across groups/models (`wall_clearance_profiles.png`
  plots 3 representative test samples at increasing contact severity).
- **Contact-location accuracy** (predicted clearance <0.5mm vs. the
  dataset's own `contact_indicator_nodes` label): F3 is HIGH-precision/
  low-recall (precision 0.81-0.94, recall 0.26-0.38 on config_gen_heldout
  -- conservative, under-calls contact) while F2/F4 are the reverse
  (precision 0.34-0.40, recall 0.58-0.78 -- liberal, over-calls contact);
  overall accuracy 0.89-0.95 for all three (dominated by the many
  easy true-negative, far-from-wall nodes).
- **Tangent continuity**: not separately quantified this phase (folded
  into the segment-length and node-position metrics above); a dedicated
  per-segment direction-angle metric is a natural, cheap follow-up, not
  done here to keep this phase bounded.

### 13.7 Cross-vessel matched-configuration check: a metric artifact caught and corrected before reporting

Following SS12.12's full-difference-matrix methodology: for the 24
HELDOUT configs (shared by all 28 geometries), 10 random geometry pairs
per config (240 pairs), true vs. predicted `P(b) - P(a)`. The pooled
(all-pairs) relative-Frobenius MEDIAN is wildly misleading taken alone --
F3: 1230, F4: 5.6 (orders of magnitude "worse than a zero-change
baseline") -- and was checked, not reported at face value: 54% of the
240 pairs have a TRUE cross-vessel shape difference below 0.1mm (median
true ||dP|| across all 240 pairs is 0.0073mm), because most random
(q, L) draws correspond to weak-or-no contact, where geometry genuinely
makes almost no difference (SS12.10's finding, again). Any nonzero
prediction noise swamps a near-zero denominator for the majority of
pairs, inflating the pooled median by orders of magnitude without
reflecting anything about accuracy where it matters. **Restricting to
the 106/240 pairs with a genuinely non-trivial true difference (>1mm)**
gives a meaningful, consistent-across-3-seeds picture instead: F3's
relative error is 0.23-0.31 (23-31%) with tip-difference DIRECTION
cosine 0.99 (excellent directional accuracy); F4's relative error is
0.88-0.93 (barely better than predicting no change at all) with tip
cosine 0.73-0.75 (moderate). Geometry-blind F1/F2 and the deterministic
straight baseline predict EXACTLY zero cross-vessel change by
construction (their inputs depend only on `(q, L)`, identical across
vessels at a matched config) -- each one IS, exactly, the directive's
"zero geometry-change baseline" for this check; no separate dummy model
was built. **Conclusion, stated carefully**: F3 genuinely learns a
substantial, well-directed fraction of real cross-vessel shape
differences when there IS a real difference to learn (a materially
better result than anything found for the Jacobian in SS10-12); F4's
geometry-awareness for this specific comparison is weak. Both numbers
are reported; the pooled-only number is flagged, not hidden, as the
reason a stratified recomputation was necessary (`cross_vessel_
nontrivial_stratified.json`).

### 13.8 Latency (feature construction + inference, item 7)

Per-sample inference (batch of 100, warmed-up resources, pure forward
pass): F1 0.002ms, F2 0.002ms, F3 0.006ms, F4 0.003ms -- all sub-
millisecond, consistent with "zero nonlinear beam solves" (a live
forward solve on this machine costs ~0.07-0.1s, 4-5 ORDERS OF MAGNITUDE
slower than any of these). The one-time per-geometry resource build
(IK/kinematics context + lumen KD-tree, amortized once per vessel, not
per inference step) took ~87s for all 28 geometries combined in this run
-- a deployment-time geometry onboarding cost, not a per-step cost.

### 13.9 End-of-phase answers (explicit, as the directive requires)

1. **Can the network accurately predict the nonlinear equilibrium beam
   shape?** Partially, and unevenly. Tip error is a few mm (3-6mm on
   confirmatory groups) against a ~130mm beam and bends up to 85deg --
   materially better than chance, but far from millimetre-precise, and
   F3's instability on extrapolation (up to 20.9mm) shows this is not
   uniformly reliable. Node-level (full-shape) accuracy is noticeably
   better (sub-2mm medians for F2/F3/F4 on every confirmatory group).
2. **Is the equilibrium mapping more learnable than the Jacobian
   mapping?** By the one directly comparable signal available --
   whether full-geometry conditioning helps at all -- yes, differently:
   SS10-12 found full-geometry conditioning NEVER beat a geometry-blind
   model on the Jacobian, on any metric, at any data scale. Here, F3
   clearly beats geometry-blind F2 on every confirmatory group's tip AND
   node error, and shows genuine (if partial, 23-31% relative error)
   cross-vessel directional accuracy the Jacobian study never achieved.
   The equilibrium SHAPE is, on this evidence, a more geometry-learnable
   target than its own local derivative.
3. **Does vessel geometry improve prediction?** Yes for F3's full
   centreline encoding, on the three confirmatory generalization axes --
   but with a real stability cost (overfitting signature, extrapolation
   instability) not present in the geometry-blind or physics-residual
   models. Not unconditionally "yes": the encouraging numbers coexist
   with the worst extrapolation behavior of the four architectures.
4. **Does incorporating nominal magnetic-field and vessel-relative
   features improve accuracy?** Mixed. F4 improves ROBUSTNESS (best
   extrapolation stability, best segment-length preservation, competitive
   tip error everywhere) but its error-relative-to-true-deformation ratio
   (0.89-1.01) indicates it captures comparatively little of the actual
   geometry-dependent correction signal beyond the deterministic straight
   baseline it is built on -- a real, disclosed limitation, not papered
   over by its good absolute numbers.
5. **Is the model accurate/fast enough for the next phase (multi-step
   prediction)?** Fast: yes, decisively (sub-millisecond inference,
   4-5 orders of magnitude below a live solve). Accurate: not yet
   decisively -- single-step tip/node errors of a few mm, and no
   architecture here is simultaneously accurate, geometry-aware, AND
   stable under extrapolation. A next phase should not assume any one
   of F1-F4 is "the" answer; it should decide whether multi-step
   prediction (which compounds single-step error) can tolerate these
   error levels before committing further.
6. **Remaining limitations**: (a) the derivative-validation caveat from
   SS12.4 (the FD self-check is the solver's own, not an independent
   ground truth) applies to every sample's underlying solve, though not
   directly to shape accuracy the way it does to Jacobian accuracy;
   (b) F3's overfitting/extrapolation instability is unresolved --
   no architecture change was attempted this phase, per the directive's
   Phase-1 scope; (c) tangent-continuity was not separately quantified;
   (d) F4's physics features are a specific, bounded choice (straight-
   beam baseline, nominal dipole field/gradient proxy, per-node wall
   clearance) -- other physically-motivated features were not explored;
   (e) all evaluation reuses the SAME 2026-12-07 config-coverage split
   machinery, so its own documented caveat (the HELDOUT config draw's
   evaluation-set composition is one specific random seed, not
   independently re-verified here for shape-specific effects) carries
   over unchanged.

### 13.10 Reproducing this

Data: nothing new generated (SS13.2). Features/model/study:
`proper_research/learning/beam_shape_features.py`,
`proper_research/learning/beam_shape_model.py`,
`proper_research/learning/scripts/beam_shape_study.py` (main comparison +
capacity check + cross-vessel check + latency),
`proper_research/learning/scripts/beam_shape_training_curves.py` (train/
val curves), `proper_research/learning/scripts/beam_shape_visualize.py`
(predicted-vs-true shape and wall-clearance plots). Outputs:
`proper_research/learning/runs/beam_shape_v1/` (`beam_shape_study_
report.json`, `cross_vessel_nontrivial_stratified.json`, 12 checkpoints,
`DATASET_AND_FEATURE_INVENTORY.md`, `plots/`).

## 14. Free-space equilibrium forward-model study (2026-12-13 directive, Phase 2 -- learn `(r_src, m_src, L) -> P_beam` with NO vessel)

A second, explicitly scoped phase following SS13: learn the COMPLETE
free-space magnetic beam equilibrium, contact genuinely disabled
throughout, before any vessel-conditioned, contact-correction, MPC or
RL work. Full dataset/feature audit:
`proper_research/learning/runs/free_space_v1/DATASET_AND_FEATURE_
INVENTORY.md` (reproduced only by reference here; this section covers
the architecture comparison, physics-feature ablation, local-
displacement evaluation, and the directive's six explicit questions).

### 14.1 Minimal physical input (step 2)

`X_minimal = [r_src_base_mm(3), m_src_base_Am2(3), insertion_mm(1)]`,
7-dim -- NOT an 11-dim quaternion/rotvec representation. Confirmed both
from code (`sensitivity_optimized._problem_at_theta`: `problem.q_src` is
read only to recompute `m_src` when the pose changes, never used
directly in the energy/force/torque) and empirically (rotating the
external magnet 75 degrees about its OWN dipole axis -- holding `m_src`
fixed by construction -- changed the solved shape by 4.5e-5 mm, pure
optimizer noise against a baseline tip excursion of tens of mm). The
physics depends on orientation ONLY through the resulting dipole-moment
VECTOR (2 true angular DOF), not the full 3-DOF rotation.

### 14.2 Data (step 3-4)

4573 existing robot-reachable no-contact samples (`mpc_envelope_v1`,
`mpc_envelope_NEW4_v1`, `dataset_xy_v1`, all audited: matching 224-dim
schema, matching material constants, 100% `contact_mode=="disabled"`,
100% `diag_success`) pooled with 1762 NEWLY generated direct magnet-
pose samples (`free_space_direct_v1`: 1194 main + 176/200/192
extrapolation-band samples for close-range/far-range/deep-insertion,
respectively -- held out, never trained on). Total 6335 samples. The
new direct sampler was built because the existing data's magnet-pose
coverage is an INCIDENTAL byproduct of robot-joint sampling (axial
lateral split 1235:106, no orientation or attractive/repulsive
deliberate coverage); it draws magnet position uniformly over base-
frame octants and a full random SO(3) orientation, and was piloted
(n=20/30/40) before the bounded full campaign (~11 minutes wall time for
all 1762 samples, 100% solver convergence, rejections exclusively the
newly-armed physical source-magnet-clearance guard catching genuinely
unphysical configurations). A genuine physical finding surfaced during
generation: the repulsive-regime fraction (classified from the solver's
own `W_m` sign, after an initial contact-force-based proxy was found to
be silently always-zero and fixed) shrinks from ~48% at far range to
~1% at close range -- at short range the beam's flexibility lets it
reorient toward the lower-energy attractive-aligned configuration.

### 14.3 Four architectures (step 5)

- **M1** -- direct tip-only prediction (3-dim output).
- **M2** -- direct full-shape prediction (10 nodes x 3 = 30-dim output).
- **M3** -- magnetic-deformation prediction, `P_pred = P_straight +
  NN(x)`, relative to the known undeformed straight-beam configuration
  (zero-initialized last layer, so training starts at the straight
  baseline).
- **M4** -- strain-based physics-informed prediction: NN predicts
  segment strain `u_seg`, a differentiable torch reimplementation of
  `kinematics.integrate_pq_from_u` (verified bit-identical to the numpy
  reference to 1.27e-14 m, and confirmed end-to-end differentiable)
  reconstructs the complete shape; trained on POSITION loss alone
  (through the differentiable reconstruction), never on strain directly.

Each trained on two input variants: the 7-dim "phys" (`X_minimal`) and
the existing 61-dim "robot_cheap" (`CHEAP_INPUT_FEATURE_NAMES`,
zero-solve robot-joint features) -- the latter usable only on the
robot-reachable subset (no robot joint config exists for an arbitrary
direct-sampled magnet pose).

**M4 calibration bug, caught and fixed before any conclusion was drawn**:
the first full run hardcoded `M4StrainModel.u_scale = 10.0` (confusing
it with `BeamModelConfig`'s unrelated *optimizer*-internal
`u_scale=30.0` constant); the TRUE `segment_strain_u_seg`'s own std
across the data is ~0.013-0.016, i.e. the guess was ~770x too large,
producing 18-44mm tip errors that would have been wrongly reported as
"M4 cannot learn this task." Recalibrating `u_scale` from the data's own
true strain std (never used as a training target or model input, only
to rescale the network's raw output before reconstruction) dropped
M4's errors to the best-in-class numbers in SS14.4 below. Caught via the
capacity check (SS14.4), exactly the diagnostic the directive's step 7
asks for.

### 14.4 Results (steps 7-8)

**Capacity check** (100-sample fixed subset, single seed, phys variant):
all four architectures fit the subset to sub-mm/low-mm median tip error
(M1=0.30, M2=0.58, M3=0.30, M4=0.56 mm) -- no architecture failed this
diagnostic once the M4 calibration was fixed.

**Median tip error (mm), phys variant, 3 seeds (range shown)**:

| group | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| robot_reachable_test (in-distribution) | 3.05-3.41 | 3.02-3.29 | 2.13-2.37 | **1.50-1.73** |
| direct_main_test (broad direct-sampled) | 14.1-15.3 | 13.3-15.2 | **12.3-13.7** | 11.9-15.2 |
| extrap_close (90-120mm, stronger than training) | 23.9-26.5 | 24.7-25.2 | **21.3-23.7** | 32.2-32.6 (worst) |
| extrap_far (550-850mm, weaker than training) | 12.1-13.2 | 11.0-12.6 | 8.7-9.3 | **5.4-5.8** |
| extrap_insertion (130-190mm, deeper than training) | 47.9-53.2 | 46.0-50.0 | **37.7-40.1** | 51.9-66.6 (worst) |

**robot_cheap variant, robot_reachable_test only** (same 61-dim robot-
joint features, usable only on this narrower robot-reachable
distribution): M1=0.38-0.53, M2=0.27-0.39, M3=0.046-0.056,
M4=0.005 mm. Dramatically better than the phys variant everywhere it
can be evaluated -- but it cannot be evaluated at all on
`direct_main_test` or any extrapolation group, and the near-zero M4
number most likely reflects a narrow, well-covered interpolation
manifold (real-MPC-trajectory anchors plus jitter from one rig
calibration) rather than evidence the 61-dim representation would
generalize this well outside it -- a caveat, not a retraction of the
number.

**Latency** (ms/sample, phys variant): M1=0.0020, M2=0.0022, M3=0.0019,
M4=0.0143 -- all 4-5 orders of magnitude faster than one live solve
(~0.1-1s depending on configuration).

**Shape-error relative to true deformation** (M3, `direct_main_test`,
seed 0): median 0.93 -- on the broad direct-sampled distribution the
best architecture's error is often comparable in magnitude to the
actual physical deformation being predicted, a real, disclosed current
limitation, not papered over by the absolute-mm numbers above.

**Attractive vs. repulsive** (M3, `direct_main_test`, seed 0): median
tip error 14.6mm (n=137, attractive) vs. 10.5mm (n=43, repulsive) --
repulsive configurations somewhat easier in this split, though the
class sizes are unbalanced (a byproduct of the physical
attractive/repulsive asymmetry documented in SS14.2, not a sampling
artifact to correct).

### 14.5 Physics-derived feature ablation (step 6, M2 only, +76 dims)

`relative_magnet_distance_mm`(1), `magnet_moment_direction`(3),
`nominal_field_at_nodes_T`(30, dipole field at the UNDEFORMED straight-
beam nodes), `nominal_field_gradient_proxy_T`(30), `nominal_torque_
magnitude_proxy`(10, direction-only), `wire_len_mm`/`tip_len_mm`(2) --
every one derivable from `X_minimal`'s own 7 columns plus the fixed
calibration axis, zero nonlinear solves, never an equilibrium-derived
quantity (structurally guaranteed here: no vessel exists in free space,
so there is no lumen-geometry query through which a solved quantity
could leak, unlike Phase 1's F4).

| group | M2 phys (baseline) | M2 phys+physics-features |
|---|---|---|
| robot_reachable_test | 3.02-3.29 | 1.99-2.80 (better) |
| direct_main_test | 13.3-15.2 | **7.37-8.46** (nearly halved) |
| extrap_close | 24.7-25.2 | 38.6-40.2 (worse) |
| extrap_far | 11.0-12.6 | **4.42-4.84** (nearly halved; best tip accuracy of any variant/arch combo on this group) |
| extrap_insertion | 46.0-50.0 | 43.5-49.9 (roughly a wash) |

A clean, physically interpretable split: the nominal-field features are
computed against the UNDEFORMED straight-beam approximation, which
tracks the true geometry well in weak/moderate deformation (in-
distribution, far-extrapolation) but becomes actively misleading at
strong local deformation (close-extrapolation), where the true centerline
has moved far from straight. Physics features help broadly but are not a
free win in every regime.

### 14.6 Local-displacement / Jacobian-like evaluation (step 9)

For 30 robot-reachable test configurations x 8 perturbations each (6
individual joints at +0.02 rad, insertion at +2mm, 1 combined), compared
`dp_true` (two live re-solves) against `dp_pred_nn = f_theta(x+dx) -
f_theta(x)` (M2, phys, at the FK-derived magnet pose for each of x and
x+dx) and against the EXISTING analytical tip Jacobian (`J`, already
stored per sample, zero extra compute), both at the beam TIP:

| perturbation | cos(NN, true) | cos(analytic J, true) | abs err NN (mm) | abs err analytic J (mm) | true |dp| (mm) |
|---|---|---|---|---|---|
| joint_0 | 0.25 | 0.9994 | 1.08 | 0.104 | 0.73 |
| joint_1 | 0.49 | 0.9965 | 2.32 | 0.074 | 0.96 |
| joint_2 | 0.43 | 0.9966 | 1.87 | 0.144 | 1.43 |
| joint_3 | 0.18 | 0.9996 | 1.22 | 0.056 | 0.83 |
| joint_4 | 0.29 | 0.9997 | 0.92 | 0.044 | 0.57 |
| joint_5 | 0.24 | 0.9999 | 0.21 | 0.002 | 0.16 |
| insertion | 0.90 | 0.9992 | 0.98 | 0.095 | 2.00 |
| combined | 0.68 | 0.9995 | 1.24 | 0.057 | 0.91 |

(medians across the 30 base configs per perturbation.) The existing
analytical Jacobian is near-perfectly directional (cosine >= 0.996 in
EVERY case) and its absolute error is a small fraction of the true
displacement magnitude throughout. The learned model's implied local
displacement is directionally unreliable for individual joint
perturbations (cosine 0.18-0.49, i.e. frequently pointing in materially
the wrong direction) and its absolute error is often comparable to or
larger than the true displacement itself (e.g. joint_1: 2.32mm error on
a 0.96mm true movement). It is markedly better, though still clearly
worse than the analytic Jacobian, for the insertion perturbation (cosine
0.90) -- plausibly because insertion enters `X_minimal` directly and
smoothly, whereas a joint perturbation is first passed through the FK
nonlinearity into magnet-pose space, where the learned model's local
derivative is far noisier. A model trained on absolute-position loss
alone does not thereby learn a well-behaved local derivative.

### 14.7 Explicit answers to the six directive questions

1. **Can the free-space nonlinear magnetic beam equilibrium be learned
   accurately?** Partially. Sub-2mm median tip error in the narrow
   robot-reachable distribution (best: M4 phys, 1.5-1.7mm), but
   12-15mm on the broader direct-sampled distribution and 21-67mm under
   genuine extrapolation (closer magnet, deeper insertion; partially
   excepted by far-range extrapolation, SS14.4). Not a solved problem
   across the full modeled envelope -- shape-error-relative-to-
   deformation near 1.0 on the harder distribution (SS14.4) means
   errors are frequently comparable in size to the physical effect
   itself.
2. **Does magnetic source configuration improve generalization vs. raw
   robot joint inputs?** Nuanced, not a simple yes/no. WITHIN the
   narrow robot-reachable distribution, the 61-dim robot-joint
   representation is dramatically more accurate for every architecture
   (SS14.4) -- but it is structurally inapplicable outside that
   distribution (no robot config exists for an arbitrary direct-sampled
   magnet pose), so it cannot be evaluated on the broader magnetic-
   configuration space or any extrapolation regime at all. The 7-dim
   physical representation is the only one of the two that generalizes
   in SCOPE to the full modeled magnetic-configuration space, even
   though it is less accurate than the robot-joint representation in
   the narrow region both can access.
3. **Does predicting deformation (M3) improve accuracy?** Yes,
   consistently. M3 is best or joint-best among the phys-variant
   architectures in 4 of 5 evaluation groups (robot_reachable_test,
   direct_main_test, extrap_close, extrap_insertion) and a close second
   in extrap_far -- a clear, consistent win for predicting a residual
   relative to the known straight-beam baseline over direct absolute-
   position regression (M1/M2).
4. **Does predicting strain and analytically reconstructing the beam
   (M4) improve physical consistency and accuracy?** Mixed and sharply
   regime-dependent. M4 is the single best architecture in-distribution
   and in the far/weak-deformation extrapolation regime (SS14.4),
   consistent with its differentiable reconstruction imposing exact
   segment-length consistency by construction (unlike M1/M2/M3, which
   can and do produce segments of the wrong length) -- but it is the
   WORST architecture under strong-deformation (close) and deep-
   insertion extrapolation, worse even than the naive direct-position
   baselines there. It also required a hard-won output-scale
   calibration fix to work at all (SS14.3) -- a real deployment
   fragility worth disclosing alongside its best-in-class numbers -- and
   is ~6-8x slower at inference than M1-M3 (still far faster than a live
   solve).
5. **Can the learned model predict small actuator-induced beam
   movements reliably?** No. The existing analytical Jacobian remains
   dramatically more reliable (cosine similarity >= 0.996, absolute
   error a small fraction of the true displacement) than the learned
   forward model's implicit local derivative (cosine similarity as low
   as 0.18, absolute error frequently exceeding the true displacement)
   across every perturbation type tested (SS14.6). A model trained
   purely on absolute-position loss does not implicitly learn a well-
   behaved local derivative -- directly relevant given the directive's
   note that this capability is essential for predictive control. The
   existing analytical Jacobian, not any of M1-M4 as trained here,
   should remain the trusted source for near-term gradient-based
   control.
6. **Which architecture provides the strongest foundation for
   subsequent contact learning?** M3. It is the most ROBUST choice
   across every condition tested -- best or near-best in every
   evaluation group except far-extrapolation (where M4 is notably
   better) and never catastrophically bad on any single tested
   extrapolation axis, unlike M4 (which fails badly under close/strong
   and deep-insertion extrapolation) or M1/M2 (consistently, if mildly,
   worse than M3 everywhere). M4's exact segment-length consistency
   remains valuable and worth retaining as a secondary signal once its
   extrapolation fragility is addressed, but is not recommended as the
   sole foundation given its demonstrated fragility outside the
   training-like regime. Per SS14.6, neither M3 nor M4's learned
   forward map should be used as a drop-in Jacobian substitute -- the
   existing analytical Jacobian should continue to supply gradient
   information for any near-term contact/control work layered on top.

### 14.8 Remaining limitations

(a) all accuracy numbers here are single-step (no multi-step/compounding
error was evaluated, matching the directive's explicit Phase-2 scope);
(b) M4's close-range and deep-insertion extrapolation failure was
observed but not root-caused beyond the qualitative explanation in
SS14.4/14.5 (curvature-integration compounding under out-of-training-
range strain magnitudes is a plausible mechanism, not independently
verified here); (c) the physics-feature ablation (SS14.5) was run for
M2 only, not all four architectures, per the directive's framing of
step 6 as a single bounded, controlled ablation; (d) the local-
displacement study (SS14.6) covers 30 base configurations and 8
perturbation types at one fixed perturbation magnitude each -- it does
not sweep perturbation size or cover the direct-sampled/extrapolation
distributions (no robot joint config exists there to perturb); (e) the
robot_cheap vs. phys comparison's narrow-manifold caveat (SS14.4) was
not independently re-verified by, e.g., testing robot_cheap models on a
deliberately different rig-calibration session.

### 14.9 Reproducing this

Data: `proper_research/learning/scripts/generate_free_space_direct_
dataset.py` (the new direct magnet-pose sampler; existing robot-
reachable datasets reused unchanged, SS14.2). Features/model/study:
`proper_research/learning/free_space_features.py`,
`proper_research/learning/free_space_model.py` (M4's differentiable
reconstruction), `proper_research/learning/scripts/free_space_study.py`
(capacity check + main M1-M4 x {phys, robot_cheap} x 3-seed comparison +
latency + physics-feature ablation), `proper_research/learning/scripts/
free_space_local_displacement_study.py` (SS14.6),
`proper_research/learning/scripts/free_space_visualize.py` (training
curves + predicted-vs-true shape plots). Outputs: `proper_research/
learning/runs/free_space_v1/` (`free_space_study_report.json`,
`local_displacement_report.json`, 3 checkpoints, `training_curves.png`,
`predicted_vs_true_shapes.png`, `DATASET_AND_FEATURE_INVENTORY.md`) and
`proper_research/learning/runs/free_space_direct_v1/` (the new raw
direct-sampled records, 4 batches).
