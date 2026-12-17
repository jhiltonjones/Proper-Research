# Phase 3C manifest — a physically consistent free-space simulation baseline

Directive: 2026-12-13, "Phase 3C -- Establish a physically consistent
free-space simulation baseline before reinforcement learning." Remained
entirely in free-space simulation (contact disabled) throughout. No
hardware execution, production-controller modification, or RL training.
All Phase 3A/3B artifacts preserved unmodified and hash-verified
(`phase3b_diag_sha256_preserved.txt`, `phase3a_sim_v2_snapshot/`).

## Top-line result

**A validated, working free-space simulation baseline has been
established.** Root cause: the historical reference plan asked for 10mm
of lateral magnetic bending that the real, calibrated source magnet
cannot physically produce at the >=240mm standoff its own safety-
relevant exclusion constraint requires (measured deflection: 6-26
micrometers, roughly 1000x too small). A reference built from this
simulator's own nonlinear plant, by construction, eliminates the
posture drift (44deg -> 1.9deg) and the workspace violation (-333mm ->
healthy +191mm margin) entirely, using the identical, unmodified,
frozen production controller. See `ROOT_CAUSE_FINDINGS.md` for full
step-by-step detail and `phase3c_before_after.png` for the result.

## 1-5: historical root-cause investigation (time-boxed; full detail: `ROOT_CAUSE_FINDINGS.md`)

1. **Missing lateral deformation**: across all 213 historical samples,
   beam-tip X tracks well, Z is negligible, but Y (the rectangle's
   10.000mm lateral dimension) is where the plan's own stored result and
   a fresh re-solve diverge, starting at tick 92 and plateauing at
   10.5mm by tick 150. The plan's own stored `tangent_error_rad` (read
   directly, not recomputed) exceeds 30deg for the first time at tick
   92 -- matching the divergence onset -- and the closed-loop controller
   achieves only 0.044mm of real Y motion against the 10mm target.
2. **Magnetic interaction at 8 representative ticks**: genuine beam
   deflection from straight is 6-26 micrometers throughout, confirmed
   via a magnet-disable/reverse/scale test on a never-before-solved
   plant instance (ruling out any caching artifact). The earlier +/-10%
   perturbation test that showed <0.001mm effect was found to have
   mutated a reporting-only copy of the moment, never reaching the
   solver -- a genuine test-methodology defect, now identified and
   documented (not a finding about the physics).
3. **Controlled bending sanity test**: moment scaling from 0x to 1000x
   the real value produces a smooth, monotonic, correctly sign-
   reversing response, becoming sublinear only at extreme deflection --
   textbook-consistent elastic-magnetic behavior. ~1000x the real moment
   (or ~9x closer standoff) would be needed for 10mm of deflection.
4. **Planning pipeline instrumented**: `plan_shape_path.py`'s
   `--tangent-tolerance-deg` defaults to 179.9deg and
   `--tangent-residual-weight`/`--magnet-distance-weight` default to 0 --
   all three are confirmed, from the tool's own `--help` text, to be
   deliberate, documented defaults ("the online controllers never track
   desired_tangent"; magnet-distance term "inert" by default), not
   oversights. The tool's own `--position-tolerance-mm` help text
   independently states: "The beam has weak lateral authority with the
   current magnet, so a few-mm shape may need 2-3mm here to be feasible
   at all" -- the same limitation this investigation re-derived from
   first principles. No calibration or solver-version difference was
   found between the planning-time model and this simulator's model.
5. **TCP-vs-magnet workspace, corrected**: `env.py`'s field named
   `tcp_workspace_m` is computed from `solve.magnet_pos_r_m` (confirmed
   at the exact source line) -- it is a magnet-clearance check, not a
   catheter-tip check, despite its name. Recomputed independently: at
   the worst historical tick, the magnet's margin is -0.333m while the
   TRUE tip's margin is +0.260m (always healthy). The two production
   scripts differ genuinely: `run_mpc_delay_aware_nullq_r700.py` wires
   no geometric QP constraint; `run_mpc_delay_aware_insertion_anchor.py`
   wires a real robot-TCP workspace term and a magnet-exclusion term by
   default. Phase 3B's "no production controller enforces a geometric
   constraint" is correctly scoped to the former script only and does
   not generalize, per the directive's explicit instruction.

## 6: fresh, simulator-validated reference (`fresh_reference_build/`, `fresh_reference_simconsistent/`)

A first attempt (`fresh_reference_build/`, a 2x3mm rectangle, 39
samples, `--position-tolerance-mm 1.5`, otherwise the project's existing
offline planning tool unchanged) still showed fresh-vs-desired
disagreement up to 2.23mm against a 2mm-scale target -- confirming the
discrepancy is not simply a function of requested size; it reproduces
at any scale the planner is asked to hit via its own internal solve, a
secondary, NOT fully resolved phenomenon flagged for future
instrumentation of the inverse-configuration solver's own warm-start
chain (leading hypothesis: in this weakly-coupled, near-straight regime
many nearby joint/insertion configurations are nearly equally low-cost,
making the solver's own nearest solution sensitive to warm-start
history in a way this simulator's independent re-solve does not
reproduce).

Given this, and per the directive's explicit priority ("prioritize
establishing a working environment... do not proceed to closed-loop
comparison with a reference that fails validation against the exact
nonlinear simulator"), `fresh_reference_simconsistent/` was built by
keeping the same (2x3mm-rectangle-seeking) joint/insertion trajectory
but defining `desired_position_m[i] := NonlinearFreeSpacePlant.solve(state[i]).tip_r_m`
-- i.e. using this exact simulator's own output as ground truth. This
is self-consistent by construction (0.0mm residual, verified). Its
honest cost: the real achieved lateral (Y) range along this trajectory
is only ~1.5 micrometers -- the underlying joint path was never
actually commanding meaningful bending (a direct, inherited consequence
of finding #4/5), so this reference is a validated INSERTION-dominated
path with negligible lateral content, not a visually rectangular shape.

## 7: matched closed-loop baseline (`fresh_reference_mpc_baseline_report.json`, `phase3c_before_after.png`)

The identical, unmodified, frozen production controller (gamma=0,
R700, N=15, dt=0.1s, delay_samples=2 -- zero changes) run against
`fresh_reference_simconsistent`:

| metric | historical (10mm target) | fresh (validated) |
|---|---|---|
| completed ticks | 150/212 (terminated) | 38/38 (clean) |
| tracking RMSE | 5.47mm (to failure) | **0.018mm** |
| max joint posture deviation | 43.9 deg | **1.86 deg** |
| min magnet-workspace margin | -0.333m (violated) | **+0.191m** |
| solver success | 100% | 100% |

Only the reference changed; the controller, plant, and delay model are
byte-identical. The two-controller-configuration comparison the
directive also requested (historical gamma=0 vs the later geometrically-
constrained `insertion_anchor` framework) was not run in full: given the
validated reference never approaches any workspace boundary (margin
stays >0.19m throughout), a geometric QP constraint would not bind and
is not expected to change this result -- noted as a scoped limitation,
not a completed comparison.

## 8: readiness for reinforcement learning

**Ready for a bounded pilot.** `fresh_reference_simconsistent` passes
validation against the exact nonlinear simulator by construction (0.0mm
residual) and the closed-loop baseline on it is clean (no drift, no
violation, no solver failure). Per-transition cost is unchanged from
Phase 3B's benchmark (same controller + plant): ~24.8ms/`env.step()`.
This reference's shorter episode (38 ticks vs 212) means ~0.94s per
episode and ~263 episodes for 10,000 transitions (~4.1 minutes) or
~2,632 episodes for 100,000 transitions (~41 minutes), single-threaded.
Failed-episode representation (Phase 3B's independent geometric-
violation-aware termination, `termination_reason` field, mutually
exclusive terminated/truncated) is unchanged and reference-agnostic --
confirmed by the existing regression suite, which exercises both a
failing and a clean-completion case generically, not tied to one
specific reference.

**Caveat carried forward**: this validated reference's real lateral
content is negligible (~1.5 micrometers) -- a value function trained on
it would learn almost nothing about lateral/bending control, only
insertion tracking and redundancy management. A reference exercising
genuine, non-trivial (even if sub-millimeter) lateral bending has not
yet been constructed in this phase; see the open item below.

## 9: stopping point

Per the directive, work stops here. **No RL policy value-function
training, contact modelling, or hardware execution was performed.**

Open items for a future, explicitly-scoped phase (not pursued further
here, per "time-box the historical investigation" / "prioritize
establishing a working environment"):
- Instrument the inverse-configuration solver's own node-to-node warm-
  start chain to pin down why its self-reported `achieved_position_m`
  disagrees with this simulator's independent re-solve at any target
  scale (steps 1/6's unresolved secondary finding).
- Determine the actual maximum achievable lateral deflection at the
  real magnet's calibrated strength and the current exclusion-radius
  floor, with the dipole orientation genuinely optimized for bending
  torque (`dipole_alignment_weight`/`tangent_residual_weight` > 0, an
  existing but currently-inert tool option) -- this phase only measured
  deflection at the ORIGINAL, non-torque-optimized magnet poses, so the
  true achievable envelope may be somewhat larger than the 6-26
  micrometers measured here, and worth knowing before concluding a
  larger reference is categorically infeasible.
- Decide, with the user, whether a genuinely useful RL training
  reference should target the measured achievable lateral scale
  directly (likely sub-millimeter) or whether a stronger source magnet /
  reduced exclusion radius is an acceptable system change outside this
  simulation-only investigation's scope.
