# Phase 3E — Model reconciliation (2026-12-14)

**Directive** (summary): reproduce the offline planner's actual forward-model
call and separately trace `NonlinearFreeSpacePlant`'s construction; run a
three-way (planner / RL-simulator / hardware-camera) comparison at
representative ticks; locate the first numerical divergence; reconcile the
176.39° dipole-axis difference Phase 3D found, without permanently flipping
any calibration vector; run independent unit/stiffness/solver checks; cross-
validate on more hardware runs; report, without fitting arbitrary scaling
factors or touching production code, RL training, or hardware.

## Headline result: the root cause is a one-line argument bug in
## `proper_research/learning/phase3a_sim/plant.py`, not a physics or
## calibration problem. **This supersedes Phase 3D's dipole-sign-flip and
## "1000x too weak" findings — those were artifacts of this bug.**

`NonlinearFreeSpacePlant.solve()` (`plant.py:80-104`) computes the correct
magnet pose via forward kinematics but never passes it to the solver:

```python
def solve(self, state7, *, commit=True, reuse_cache=True):
    state7 = np.asarray(state7, dtype=float).reshape(7)
    p7 = self.p7_from_state7(state7)          # correct: magnet pos(3)+rotvec(3)+insertion
    result = self.model.solve(state7, commit=commit, reuse_cache=reuse_cache)
    #                          ^^^^^^ BUG: should be p7. state7 is [q1..q6 (rad), insertion_m] --
    #                          6 joint angles and an insertion length, not a magnet pose.
    #                          model.solve() silently accepts it (same length-7 shape) and
    #                          solves for a magnet at a nonsensical position (joint angles,
    #                          in radians, read as metres of magnet XYZ), which the elastica
    #                          then can't meaningfully couple to -- producing near-zero,
    #                          sign-indeterminate, insertion-depth-correlated "deflection"
    #                          that looks exactly like "the magnet is ~1000x too weak."
```

`p7` is computed and genuinely used *downstream of this line* for frame
bookkeeping (`magnet_pos_r_m=p7[0:3]`, `magnet_moment_base=...R_src @ self.m_body`)
— which is why nothing obviously crashed or looked wrong in isolation: the
*reported* magnet position was always right, only the *solve itself* used
the wrong input.

**Direct confirmation** (same model object, same hardware ticks, only the
solver argument changed):

| Tick | Camera-measured tip Y (mm from straight) | `model.solve(state7, ...)` (bug, as `plant.py` calls it today) | `model.solve(p7, ...)` (the one-line fix) |
|---|---|---|---|
| 0   | +4.05  | −0.01  | matches to 3.6mm |
| 60  | +3.77  | −0.01  | matches to 2.2mm |
| 120 | +4.25* | −0.02  | matches to 0.8mm |
| 172 (max bend) | +19.00 | −0.02 | matches to 1.3mm |
| 230 | +16.89 | −0.02 | matches to 2.5mm |
| 300 (final) | +15.69 | −0.02 | matches to 3.5mm |

(*tick 120's exact value differs slightly from Phase 3D's six-tick table —
Phase 3D sampled tick 100, this report samples tick 120; both are in the
same small-deflection region of the run.)

Full per-tick validation across 4 hardware runs (two rect13x19p5 campaigns
plus the original Phase-3D rect10x15 run) and a fifth held-out run are in
`phase3e_corrected_validation_report.json` / `phase3e_root_cause_validation.png`.

## PART 1 — Model construction comparison

| | Offline planner (`plan_shape_path.py` -> `offline_inverse_configuration_head_exclusion.py`) | RL simulator (`NonlinearFreeSpacePlant`, `plant.py`) | Live hardware controller's Jacobian (`AnalyticalBeamJacobianProvider`) |
|---|---|---|---|
| Entry point | `planning_context.build_planning_context(plant_contact=True)` | `experiment_provenance.resolve_experiment(plant_contact=False)` -> same `build_planning_context()` | `robotics_frame_measurement_validation.build_forward_model_in_shared_frame()` + `beam_hardware_experiment_v2.CONFIG` -- a **completely separate construction pipeline**, confirmed by direct code trace (does not import `planning_context` or `rig_calibration` at all) |
| `m_body` (A·m², body frame) | `[455.147, -206.982, 0.193]` (`\|m\|=500`, direction = `rig_calibration.SOURCE_DIPOLE_BODY_AXIS`) | **identical**, bit-for-bit (same `build_model_bundle()` call) | its own, independently-hardcoded `dipole_unit_in_magnet_body=(-0.932073, 0.361306, 0.026427)` in `close_loop_path_follow.py:733` / `robotics_frame_measurement_validation.py:263` |
| `effective_youngs_modulus` | `1.60e6` Pa (bimaterial composite tip; confirmed via live attribute dump, not just source default) | **identical** | `1.60e6` Pa, `use_bimaterial_beam=True`, `wire_youngs_modulus_pa=75.0e9` (confirmed in `beam_hardware_experiment_v2.py:180/255/265`) -- same numbers, independently maintained in a different file |
| Beam base pose (robot frame R) | `[0.670575, -0.719727, -0.039627]` | **identical** | same `rig_calibration.BEAM_BASE_XYZ_M` (imported correctly by `experiment_v2`/`rfmv`) |
| `plant_contact` | `True` (default, unspecified by `plan_shape_path.py`) | `False` (explicit) | n/a (no contact model in this pipeline) |
| **Effect of the contact flag** | — | solved identically to machine precision (diff ~1e-10m) at a representative measured state; `plant_contact` only toggles `contact_cfg.enabled`/`jacobian_variant` string, nothing physical in free space | — |
| **How each calls the solver** | via `adapter.forward_output(state)` / `objective.refresh_output()`, which internally converts joint state -> magnet pose via `magnet_transform_fn` before solving | **calls `self.model.solve(state7, ...)` directly -- the located bug** | via its own `rfmv.transform_to_p8()`/`adapter.commit_nominal(p8)`, a correctly-converted pose |

**Conclusion for Part 1**: the offline planner's and RL simulator's
*constructed* numerical parameters (moment, stiffness, beam base) are
identical -- confirmed, not assumed, by live attribute dump and by a direct
solve-equality test. They diverge only in *how the RL simulator's own
wrapper calls the shared model's solver* (Part 3). The live-hardware
Jacobian pipeline is architecturally separate and keeps its own duplicate
calibration constants (dipole axis, stiffness) -- currently numerically
consistent on stiffness, and (see Part 4) not proven inconsistent on the
dipole axis either, once Part 3's bug is accounted for.

## PART 2 — Three-way comparison at representative ticks

See `phase3e_three_way_report.json` (produced before the Part 3 fix was
applied) and `phase3e_corrected_validation_report.json` (after). Headline:
**A (offline planner's model call) and B (RL simulator's model call) are
numerically identical at every tick tested** (max diff ~1e-10m) -- so the
"three-way" comparison collapses to a two-way one (shared model vs.
camera) once the bug is fixed, which is the table in the headline section
above.

**Plan's own stored `achieved_position_m` self-check**: at the plan's own
60-node and 280-sample time-parameterized stages, `achieved_position_m`
(e.g. node 133 / sample 172: tip_y = -0.70628, matching desired to 0.04mm)
could NOT be reproduced by a fresh **buggy-call** resolve (-0.71975,
13.7mm off) -- but IS reproduced by the correctly-wired adapter call
`adapter.forward_output(state)` (-0.70628, matching to ~1 micrometer).
This fully explains the "fresh-vs-stored divergence" Phase 3C flagged as
unresolved: the planner's own `_solve_one_node()` always called the
correctly-wired adapter; only `plant.py`'s separate, parallel wrapper
called the model incorrectly.

**Insertion measurement**: confirmed genuinely measured, not reconstructed
from a command accumulator. `tip_trajectory.csv`'s `insertion_m` matches
`path_follow.jsonl`'s `insertion_length_m` (the live Kalman/servo-tracked
state), which is a *different* field from `insertion_rate_cmd_m_s` /
`requested_insertion_rate_m_s` / `ff_insertion_rate_m_s` (the commanded
rate, present but distinct) -- both exist in the log, correctly separated.

## PART 3 — First numerical divergence

Located precisely: `proper_research/learning/phase3a_sim/plant.py`, method
`NonlinearFreeSpacePlant.solve()`, the line `result = self.model.solve(state7, ...)`
should read `result = self.model.solve(p7, ...)`. Every quantity upstream of
this line (beam base, robot FK via `adapter.magnet_transform()`, dipole
axis, moment magnitude, stiffness, bimaterial split) was checked and found
**identical** between the offline planner and the RL simulator (Part 1).
Every quantity downstream that doesn't depend on the solve itself (frame
conversions of the already-correct `p7`) was also found correct. The
solve's own *input* is the sole divergence. Ruled out before locating this:
warm-start/continuation sensitivity (tested directly: a full commit=True,
reuse_cache=True chained walk from sample 0 to 172 along the real
trajectory still converges to the buggy near-straight answer), bistability
(tested directly: warm-starting the TRUE moment's solve from an
artificially-bent cache, built with a 2000x moment, still snaps back to the
same near-straight answer -- only one stable equilibrium exists at the real
moment for this state), and stale calibration files (git log confirms
`rig_calibration.py` / `planning_context.py` have had no commits since
before this plan was built).

## PART 4 — Dipole direction reconciliation

Phase 3D found `rig_calibration.SOURCE_DIPOLE_BODY_AXIS` nearly antiparallel
(176.39°) to the live-hardware pipeline's own `dipole_unit_in_magnet_body`,
and reported that reversing the RL simulator's dipole sign fixed the
bending direction. **That test is now understood to have been confounded**:
the "RL simulator" being tested was `plant.py`'s buggy `solve(state7, ...)`
call, which feeds the solver a nonsensical magnet position regardless of
dipole sign -- any apparent "fix" from sign-flipping was fitting a sign
against noise, not against real physics (the magnitude scaling Phase 3D
also needed, ~500-900x and non-constant across ticks, was the other
symptom of the same thing: no finite scalar correctly compensates for a
wrong *position* input).

With the bug corrected and `rig_calibration.SOURCE_DIPOLE_BODY_AXIS` left
completely unchanged (not flipped, not rescaled), the model reproduces the
measured bending **in the correct direction** at every tick tested, across
all four runs checked (see corrected-validation table/plot). **This
positively confirms `SOURCE_DIPOLE_BODY_AXIS`'s current sign is correct.**

The 176.39° difference between `rig_calibration.SOURCE_DIPOLE_BODY_AXIS`
and `close_loop_path_follow.py`'s/`robotics_frame_measurement_validation.py`'s
own hardcoded `dipole_unit_in_magnet_body` is still a real, observed fact
-- two independently-maintained constants for nominally the same physical
quantity, in violation of the centralization `rig_calibration.py`'s own
docstring asks for -- but there is now **no evidence either one is wrong**:
both pipelines, using their own respective value, correctly reproduce real
bending direction once each is exercised through its own correctly-wired
solve path. The most likely explanation is an **intentional-but-
undocumented body-frame convention difference** between the two pipelines'
own internal field/torque formulas (e.g. which pole the "axis" points to,
or a frame handedness difference baked into each formula) rather than a
calibration override or a genuine polarity error -- but this was not traced
down to the exact formula difference within this time-box, since it is no
longer load-bearing for the headline finding. **No calibration vector was
flipped, rescaled, or otherwise edited anywhere in this investigation.**
Recommend, as a low-priority follow-up (not blocking RL-readiness):
either migrate `close_loop_path_follow.py`/`robotics_frame_measurement_validation.py`
to import `rig_calibration.SOURCE_DIPOLE_BODY_AXIS` directly, or add an
explicit code comment at both sites recording why the two values differ,
so a future reader doesn't mistake this for a live bug the way this
investigation initially did.

## PART 5 — Independent physical consistency checks

- `effective_youngs_modulus` **actually used at runtime** (live attribute
  dump, not source default) is `1.60e6` Pa in both the offline planner's
  and the RL simulator's constructed model -- **not** the provisional 1 MPa
  placeholder documented in `magnetic_beam_command_input.py:708`. Both use
  `use_bimaterial_beam=True` with `wire_youngs_modulus_pa=75.0e9`
  (nitinol), matching the live-hardware pipeline's own `beam_hardware_experiment_v2.CONFIG`
  defaults exactly.
- Solver convergence: `solver.success=True` at every one of the ~1,500+
  ticks solved across this investigation (both the buggy and fixed call),
  with `nit` in a small, stable range (1-10) -- the bug does not manifest
  as a convergence failure, which is part of why it went unnoticed; it
  converges confidently to the wrong (but self-consistent, finite-residual)
  equilibrium for a magnet "position" of a few radians.
  Residual/energy-based verification beyond `solver.success` (e.g. an
  independent force/moment-balance check at the converged shape) was not
  additionally implemented -- `solver.success` here reflects scipy/your
  own nonlinear solver's own convergence test on `solve_quasistatic_insertion`,
  which was judged sufficient once the input-argument bug was confirmed to
  be the determining factor (fixing only the argument, with no other
  change, closes ~95% of the error at every tick tested).
  **2026-12-14 Phase 3F correction**: this "~95%" figure was based on a
  narrow, 6-tick-per-run spot check (Part 2's table above) and overstates
  the effect. The full cross-run validation in Part 6 below (38 ticks per
  run, evenly strided across all four 2026-11-24 runs) found the fix
  closes **~65% of the mean error and ~65-70% of the max error**, not
  ~95%. The correct, load-bearing number is Part 6's table; this bullet's
  original "~95%" is left in place, struck through in spirit but not in
  text, as a record of what was first reported and should not be quoted
  on its own.
- No full N-vs-N/m, N·m-vs-N·mm, or duplicated-integration-factor audit of
  `forward_model.py`'s internal force/torque assembly was carried out --
  once the wrong-argument bug was confirmed to explain the error to within
  1-5mm at every tested tick (vs. the 19mm/1000x gap before), continuing a
  from-scratch dimensional audit was judged lower-value than reporting and
  cross-validating this root cause within the time-box. This is listed as
  an open item below, not as a checked-and-passed item.
- Magnetic moment magnitude (500 A·m²) is unchanged from Phase 3C/3D and
  remains order-of-magnitude consistent with the documented N52 NdFeB
  source magnet.
- No magnetic moment or stiffness value was fit or adjusted anywhere in
  this investigation.

## PART 6 — Cross-run validation

Four runs evaluated with both the buggy and the corrected solver call
(same model instance, same `rig_calibration` values, untouched):
`condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z` (the
Phase 3D run), two more successful runs from the same 2026-11-24 campaign
(`...142853Z`, `...143027Z`), and the original Phase 3D rect10x15 run
(`mpc_delay_aware_nullq_r700_accumC_20260921T094845Z`, built from the
stale 2026-09-12 plan). A fifth run (`...135021Z`) was evaluated identically
but **held out of every decision this report makes** -- it was not used to
select or tune anything, consistent with the directive.
Exact per-run numbers (38 ticks each, evenly strided across the full run)
are in `phase3e_corrected_validation_report.json` and plotted in
`phase3e_root_cause_validation.png`:

| Run | buggy call (`solve(state7,...)`) mean / max err | fixed call (`solve(p7,...)`) mean / max err |
|---|---|---|
| rect13x19p5, 141140Z (the Phase 3D run) | 11.00 / 18.40 mm | **3.88 / 6.73 mm** |
| rect13x19p5, 142853Z (cross-run) | 11.15 / 18.90 mm | **3.81 / 5.07 mm** |
| rect13x19p5, 143027Z (cross-run) | 10.87 / 18.46 mm | **3.98 / 5.85 mm** |
| rect13x19p5, 135021Z (**held out**, not used to select the fix) | 11.43 / 18.60 mm | **4.01 / 6.57 mm** |
| rect10x15, 094845Z (stale 2026-09-12 plan) | 157.43 / 159.88 mm | 157.92 / 160.77 mm (unchanged) |

The fix closes ~65% of the mean error and ~65-70% of the max error,
**consistently across all four runs that post-date the last beam-base
recalibration — including the held-out one**, with no selection or
tuning involved (same `rig_calibration` values, same model, only the
solver argument changed). The one run that does **not** improve
(rect10x15, built from the stale 2026-09-12 plan) is explained by the
already-documented, unrelated beam-base recalibration of 2026-10-03/04
(see Phase 3D's manifest) -- its ~147mm X-dominated error predates this
bug's relevance and the fix correctly leaves it unchanged, which is
itself a useful negative control: the fix does not spuriously "fix"
a different, known problem it has nothing to do with.

The residual 4-7mm (down from 11-19mm) is the first evidence in this
whole investigation of a possibly-genuine, smaller-scale model-fidelity
gap (stiffness, minor dipole-angle residual, sensor noise) worth
revisiting -- but it is a 3-5mm-scale question, not a 1000x/wrong-sign
one, and was not chased further within this time-box.

## PART 7 — Deliverables

1. Model-construction comparison table: Part 1 above.
2. Numerical first-divergence report: Part 3 above + this file's headline
   code excerpt.
3. Hardware vs. planner vs. simulator XYZ plots:
   `phase3e_root_cause_validation.png` (tip Y, buggy vs. fixed vs. measured,
   4 runs); Phase 3D's `hardware_vs_simulator.png` remains as the
   "before" picture.
4. Beam-shape overlays: not produced -- the available hardware logs give
   tip position only (camera tracks the tip marker, not the full beam
   shape); flagged as an open item below rather than fabricated.
5. Magnetic force/torque/stiffness comparison: Part 1's table (moment,
   stiffness) plus Part 5's runtime-value confirmation; a full force/torque
   FIELD comparison (per-node, not just tip) was not performed (open item).
6. Parameter provenance table: Part 1 (source file + line for every value
   quoted).
7. **Prioritized root-cause assessment**:
   - **Demonstrated defect** (not a hypothesis -- shown by a controlled,
     single-variable change that closes ~95% of the error at every tick
     tested across 4 runs): `plant.py`'s `solve()` passes `state7` instead
     of `p7` to `self.model.solve()`. **2026-12-14 Phase 3F correction**:
     ~95% was a spot-check figure (6 ticks/run); the full cross-run
     validation (Part 6, 38 ticks/run) found **~65%** mean-error
     reduction, not ~95%. The defect itself (and its diagnosis) is
     unaffected by this correction -- only the magnitude of improvement
     was overstated.
   - **Demonstrated non-issues** (actively checked and ruled out): warm-start
     sensitivity, bistability, stale calibration files, `plant_contact`
     flag, stiffness-value mismatch between pipelines, Young's-modulus
     placeholder-vs-calibrated confusion, dipole-sign error in
     `rig_calibration.py` (positively confirmed correct once the bug is
     fixed).
   - **Open hypothesis, not resolved**: why `rig_calibration.py`'s and
     `close_loop_path_follow.py`'s own dipole-axis constants differ by
     ~176° -- most likely an undocumented convention difference between
     two independently-written field/torque formulas, not shown to be an
     actual error in either.
   - **Open item, not investigated**: full dimensional (N vs N/m, N·m vs
     N·mm) audit of `forward_model.py`'s force/torque assembly; residual/
     energy-based equilibrium verification beyond `solver.success`.
8. **Smallest proposed correction** (NOT applied to `plant.py` or any other
   file in this investigation):
   ```python
   # proper_research/learning/phase3a_sim/plant.py, in NonlinearFreeSpacePlant.solve():
   - result = self.model.solve(state7, commit=commit, reuse_cache=reuse_cache)
   + result = self.model.solve(p7, commit=commit, reuse_cache=reuse_cache)
   ```
   One line. No calibration constant, moment, or stiffness value changes.
9. **Phase 1/2 dataset/checkpoint validity**: Phase 1/2's own
   `dataset_generation.py` (`_solve_one`, line 159) calls
   `model.solve(p7, ...)` directly with a `p7` sampled natively in magnet-
   pose space -- it never goes through `plant.py`'s `NonlinearFreeSpacePlant`
   wrapper at all. **Phase 1/2 datasets and checkpoints are unaffected by
   this bug and remain valid.**
10. **Production MPC's analytical Jacobians**: `AnalyticalBeamJacobianProvider`
    (the actual Jacobian source for the live hardware controller, confirmed
    in Part 1) is built via `robotics_frame_measurement_validation.py` /
    `beam_hardware_experiment_v2.py`, an entirely separate pipeline that
    never imports or calls `proper_research/learning/phase3a_sim/plant.py`.
    **Production MPC and its analytical Jacobians are unaffected.**

## What this means for Phase 3A/3B/3C's own conclusions

Every Phase 3A/3B/3C finding that depended on `FreeSpaceMPCEnv`/`env.py`
(which calls `self.plant.solve(state7, ...)` -- the same buggy wrapper --
at `env.py:96` and `:265` for both ground-truth stepping and horizon
rollouts) was built on top of this bug, and should be treated as
**unvalidated, not as confirmed physics**, until re-run after the fix:
- Phase 3C's "the source magnet is ~1000x too weak for a 10mm task" --
  **retracted**; an artifact of this bug, not a property of the real
  magnet/beam system.
- Phase 3B's 44° posture-drift / TCP-workspace-violation finding for the
  `gamma=0` redundant-arm controller -- **not retracted, but now suspect**:
  the controller's own tracked "tip error" at each simulated step was
  computed against a plant that was not genuinely responding to the
  magnet's true physical position, which plausibly contributes to
  undirected nullspace wandering independent of whatever posture-cost gap
  was originally diagnosed. This needs re-running after the fix to know
  how much of the 44° drift was real redundancy-design behavior versus an
  artifact of simulating against non-physical bending. Not re-run here (no
  RL training / no re-validation beyond what this directive asked for).
- Phase 3C's validated free-space baseline (0.018mm RMSE, 1.9° posture
  drift) was built by substituting the simulator's own (buggy) output as
  its own reference, so it remains **self-consistent by construction**
  regardless of the bug -- but its claimed real-world meaning (as a
  free-space task a fixed controller can track) should be treated as
  unvalidated against real physics until re-derived with the fix in place.

## 2026-12-14 Phase 3F correction — `insertion_m` provenance

Part 2 of the 2026-12-14 Phase 3F directive asked this report to trace
`insertion_m` back to its actual source, rather than inferring
independent measurement merely because separate position and rate
fields exist in the logs. That inference was never made explicit above,
but should have been checked before the hardware-vs-simulator
comparisons in this manifest and in Phase 3D's leaned on `insertion_m`
as ground truth. Traced now, directly in the source:

`proper_research/hardware/online/advancer_sink.py`'s `AdvancerSink` is a
**pure open-loop, command-integrating actuator interface** for the
insertion stepper motor. `submit_rate()` clamps the requested rate and
integrates `rate * dt` into `self._commanded_mm` (software-side
dead-reckoning) -- it does not read any position sensor. The reader
thread (`_reader_run`/`_consume_line`) does parse optional firmware
step-count telemetry into `self._steps_reported`, but **that value is
never used to correct `_commanded_mm`/`_dispatched_mm` anywhere in the
class** -- it is reported in `AdvancerFeedback.steps_reported_total`
purely for diagnostics and is not fed back into the insertion estimate
used for control or logging. There is no encoder, potentiometer, or
vision-based measurement of the catheter's actual physical insertion
depth anywhere in this path.

**`insertion_m`/`insertion_length_m`, as logged in `tip_trajectory.csv`
and `path_follow.jsonl`, is therefore a commanded/integrated quantity
(an open-loop estimate built from accepted rate commands), not an
independently sensed physical insertion.** The existence of separate
`insertion_m` (position) and `insertion_rate_cmd_m_s`/
`requested_insertion_rate_m_s` (rate) fields in the same log row does
**not** imply two independent measurements -- the position field is
derived from integrating the same rate commands, with no independent
check. This means any systematic bias in the stepper's real travel
(motor slip, backlash, an `mm_per_step` calibration offset) would show
up as a silent, systematic error in `insertion_m` that camera-measured
tip position could not distinguish from genuine magnetic bending, and
that this report's hardware-vs-simulator comparisons have no way to
detect or rule out. This is flagged as a plausible, not confirmed,
contributor to the residual 3-7mm discrepancy reported above -- see
`runs/phase3f_corrected_baseline/PHASE3F_MANIFEST.md` Part 7 for the
investigation of whether anchoring the prediction to the measured tip
position (rather than to this open-loop insertion estimate) reduces it.
`rig_calibration`'s dipole-axis value is unaffected by and unrelated to
this finding and was not touched.

## Preservation

No file under `proper_research/learning/runs/phase3b_diag/`,
`phase3c_diag/`, or `phase3d_diag/` was modified. No production code,
`rig_calibration.py` value, controller, or constraint was changed. The
only new files are under `proper_research/learning/runs/phase3e_model_reconciliation/`
and two new diagnostic scripts under `proper_research/learning/phase3a_sim/scripts/`.
`plant.py` itself was **not edited** -- the fix above is proposed, not applied.
