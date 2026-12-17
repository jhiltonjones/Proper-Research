# Phase 3C root-cause findings (steps 1-5)

Directive: 2026-12-13, "Phase 3C -- Establish a physically consistent
free-space simulation baseline before reinforcement learning." All work
remained in free-space simulation (contact disabled); no hardware
execution, production-controller modification, or RL training.

## Headline conclusion

**The rectangle's 10mm lateral (Y) deflection target is not achievable
by the real, calibrated magnetic-steering physics at the magnet-standoff
distance (>=240mm) the system's own safety/exclusion constraint
requires.** This is a genuine physical-feasibility gap in the
`rectangle_10x15mm_skipglobal_basecorrected_2026-11-03` plan's task
specification -- not a calibration drift, not a solver-version
difference, and not primarily a simulation bug (one real naming/labeling
defect was found, and is documented, but it is cosmetic, not causal).
It was masked at planning time by `plan_shape_path.py`'s own
`--tangent-tolerance-deg` argument, which defaults to **179.9 degrees**
-- **correction, found directly in the tool's own `--help` text**: this
default is a deliberate, documented design choice for CLOSED shapes
(whose tip tangent is legitimately ~antiparallel to the forward path on
a return edge), not an oversight, and the tool's own
`--tangent-error-selection-weight` help text states plainly "the online
controllers never track desired_tangent" -- i.e. tangent was never
meant to be a tracked quantity for this system at all; only position
matters to the deployed controllers. The *actually* causal, also-tool-
documented fact is `--position-tolerance-mm`'s own help text: **"The
beam has weak lateral authority with the current magnet, so a few-mm
shape may need 2-3 mm here to be feasible at all."** The tool's author
already knew and documented the magnetic-authority limitation this
investigation independently re-derived from first principles (steps 2-3
below); the historical plan's defect was requesting a 10mm lateral
excursion -- well outside the "few-mm... 2-3mm tolerance" regime the
tool itself says is the realistic envelope -- while the loose tangent
tolerance only let an already-infeasible-sized request through
`position_error` bookkeeping without a true positional fit either (see
step 1's tangent-error correlation with position divergence).

These two facts together explain every Phase 3B observation:
- the forward-model/reference inconsistency growing from tick ~92 and
  plateauing at ~10.5mm (Phase 3B, unresolved at the time);
- the closed-loop controller's beam-tip Y staying flat for the entire
  212-tick run (Phase 3B's RMSE number, previously unexplained);
- the magnet swinging across nearly the entire workspace box while the
  tip barely moved (this session's beam/magnet visualization);
- the posture drift's onset and persistence (Phase 3A/3B).

## Step 1: the reference's missing lateral deformation (full detail + plot: `lateral_deformation_report.json`, `lateral_deformation_xyz.png`)

For all 213 samples, X/Y/Z were compared across desired, the plan's own
stored (L1-solve) achieved position, a fresh nonlinear re-solve of the
plan's own `reference.state[i]`, the undeformed-straight-beam tip, and
the Phase 3B closed-loop achieved tip:

- **X** (axial/insertion-dominated): all series track closely throughout
  -- insertion depth alone explains most of X, and that part of the
  reference is fine.
- **Y** (the rectangle's lateral dimension, exactly a 10.000mm desired
  step): the plan's own stored achieved position and a fresh re-solve
  both show the step up to tick ~90, then the fresh re-solve and the
  plan's own stored value **diverge from each other** from tick ~92.
  The **closed-loop achieved Y moves only 0.044mm total** across the
  whole run (vs the 10.000mm desired) -- the real controller never
  executes the lateral motion the path calls for, at all.
- **Z**: negligible throughout for all series.
- The plan's own `tangent_error_rad` array (read directly from
  `time_parameterized_configuration_path.npz`, not recomputed) exceeds
  30 deg for the first time at **tick 92** -- matching the fresh-re-solve
  divergence onset almost exactly -- and exceeds 80 deg for 100/213
  samples (47%), reaching 156 deg maximum, while the plan's own
  position_error_m stays under 0.05mm throughout (because position WAS
  tightly checked; orientation was not).
- The beam **does** remain close to straight relative to how much it
  would need to bend: see step 2.

## Step 2: the actual magnetic interaction at representative ticks (full detail: `magnetic_interaction_report.json`)

At ticks 0, 60, 79, 92, 120, 150, 188, 212, the nonlinear plant was
solved directly at `reference.state[i]` (no MPC feedback) with the
magnet at its full strength, disabled, and reversed:

| tick | magnet-tip dist (mm) | deflection from straight (mm) | tangent err (deg) |
|---|---|---|---|
| 0 | 255.0 | 0.006 | 0.9 |
| 60 | 245.9 | 0.017 | 0.6 |
| 79 | 243.0 | 0.022 | 0.6 |
| 92 | 240.6 | 0.026 | 30.3 |
| 120 | 241.1 | 0.025 | 73.5 |
| 150 | 258.1 | 0.020 | 154.7 |
| 188 | 261.9 | 0.011 | 148.4 |
| 212 | 255.3 | 0.008 | 142.9 |

The beam deflects only **6-26 micrometers** from straight at every one
of these ticks (against a 10mm target) -- the magnet-to-beam distance
stays pinned at 240-262mm throughout, right against the 240mm magnet-
exclusion floor (confirmed from the plan's own Layer-1 solve diagnostics:
`minimum_margin_m: -1.0e-10`, i.e. the constraint is active to floating-
point precision).

A fresh, never-before-solved plant instance with `model.m_body` zeroed
**before** its first solve call gives the identical result to a warm
instance zeroed via `reset_cache()` -- ruling out a caching/propagation
artifact. Reversing the moment sign flips the bending direction
symmetrically around the straight-beam value, as physically expected.
The source magnet's own moment (500 A*m^2) is order-of-magnitude
consistent with the project's documented real hardware magnet (an N52
NdFeB cylinder, 100x100mm, `paper/framework_main_v2.tex`) -- there is no
evidence of a units or parameter bug in the moment value itself.

**Why the earlier +/-10% moment-perturbation test showed <0.001mm
effect** (the question Phase 3B/this directive raised): that test
mutated `NonlinearFreeSpacePlant.m_body`, a reporting-only copy taken at
construction time and used solely to compute the diagnostic
`magnet_moment_base` field -- it is a *different array* from
`plant.model.m_body` (confirmed: `plant.m_body is plant.model.m_body`
is `False`, and they do not share memory), and mutating it never reached
the solver at all. This was a genuine test-methodology defect (fixed
here, scoped to this diagnostic code only, not to any controller or
production path) -- not evidence that the moment doesn't matter.

## Step 3: controlled magnetic-bending sanity test (`magnetic_interaction_report.json`, `moment_scaling_test_tick150`)

With position/orientation and insertion fixed at the plan's own tick-150
state, scaling the (correctly-targeted) source moment:

| moment factor | \|m\| (A*m^2) | tip Y deflection (mm) |
|---|---|---|
| 0.0 (disabled) | 0 | 0.000 |
| 0.5 | 250 | -0.007 |
| 1.0 (real) | 500 | -0.014 |
| 2.0 | 1000 | -0.028 |
| 10.0 | 5000 | -0.140 |
| 100.0 | 50,000 | -1.335 |
| 1000.0 | 500,000 | -8.135 |

The response is smooth, monotonic, correctly sign-reversing, and
linear at small factors (bending scales with moment as expected),
becoming sublinear only once deflection grows large relative to the
beam -- textbook consistent elastic-magnetic response, not a solver
artifact. It takes approximately **1000x the real source moment** (or,
equivalently, reducing the magnet standoff from ~250mm to ~28mm, since
dipole field falls as 1/distance^3) to reach the plan's 10mm target --
confirming the physical-feasibility gap is roughly three orders of
magnitude, not a marginal shortfall.

## Step 4: instrumenting the offline planning pipeline (code-path evidence, no speculation)

The exact code path: `proper_research/planning/plan_shape_path.py`
(`--skip-global` branch, confirmed used: `plan_shape_summary.json` has
`"skipped_global": true`) calls
`time_parameterize_saved_inverse_path()` -> `load_saved_inverse_configuration_path()`,
which builds its `GeometricConfigurationPath` directly from
`offline_inverse_configuration_60/inverse_configuration_summary.json`'s
own stored `configuration.tangent_tolerance_rad`. That stored value for
this plan is **3.1398 rad = 179.9 deg** -- which is exactly
`plan_shape_path.py --tangent-tolerance-deg`'s own default
(`add_argument("--tangent-tolerance-deg", type=float, default=179.9, ...)`,
line 339). No override was passed when this plan was built. This is
confirmed BY THE TOOL'S OWN `--help` TEXT to be an intentional default
for closed/returning shapes, not an oversight (see corrected framing
above) -- `--tangent-residual-weight`'s help text additionally confirms
"was a hardcoded *0; 0.0 default reproduces the exact old dead-tangent
behavior," i.e. tangent has never been optimized by this tool by
design. `dipole_alignment_weight` is also 0.0 in that same stored
configuration (the inverse-configuration solver does not optimize
magnet orientation for bending torque either) -- also a documented
tool default (`--magnet-distance-weight`'s help text: "0.0 (default)
reproduces the exact old behavior -- the term is inert"), not a
plan-specific override.

Comparing the planning pipeline's forward-model inputs against this
simulator's: both ultimately resolve through the same
`resolve_experiment()` / `rig_calibration.py` path (confirmed:
`analytical_predictor.py`'s own docstring records that this
"_basecorrected_2026-11-03" plan family was built and verified to match
the model current at build time to ~0.2mm at sample 0 -- reproduced
here: fresh-vs-desired at tick 0 is 0.24mm). **No differing numerical
quantity was found between the planning-time model and the simulator's
model** for beam parameters, magnetic parameters, calibration, frame
transforms, gravity (off in both), solver tolerances, or discretization.
The discrepancy is NOT a calibration-or-solver-version difference, per
the direct evidence above -- it is the compounding of (a) the
179.9-degree tangent-tolerance default and (b) the genuine physical
weakness of the magnetic bending at the required standoff distance
(step 2/3).

## Step 5: TCP-versus-magnet workspace interpretation (corrected)

Read directly from `proper_research/learning/phase3a_sim/env.py:114`:
```
"tcp_workspace_m": tcp_workspace_margin_m(solve.magnet_pos_r_m, self.limits),
```
**The simulation's field named `tcp_workspace_m` is computed from the
MAGNET position, not the beam/catheter tip.** This is confirmed by
direct, independent recomputation: at tick 188, the magnet's own margin
is -0.3333m (matching the previously-reported value exactly) while the
TRUE tip's margin, computed independently from the same tick's
`nonlinear_tip_r_m`, is **+0.260m (healthy, never violated)**. Phase
3B's "TCP workspace violation" is therefore more accurately a *magnet*
workspace violation; the catheter tip itself never left its safe
envelope. This is a naming/labeling defect in the simulation's
diagnostic field, not a physical-constraint error -- evaluating the
magnet's position for a workspace/clearance check is in fact the
physically correct thing to do for an actuator-clearance constraint; it
was simply mislabeled "tcp."

Comparing the two production controller scripts directly (reading their
construction code, not CLI defaults):
- `run_mpc_delay_aware_nullq_r700.py` (the historical, live-validated
  script Phase 3B compared against): confirmed in Phase 3B,
  `_tcp_ws_min`/`_magnet_excl_radius`/`_magnet_ws_z_min` are all `None`
  -- no geometric constraint of any kind is wired into its QP.
- `run_mpc_delay_aware_insertion_anchor.py` (the later controller
  framework): **does** wire a `tcp_workspace_kwargs` term into the QP by
  default (`_TCP_WORKSPACE_IN_QP = not args.disable_tcp_workspace_in_qp`,
  default enabled), built from `urik.forward_kinematics()`'s own
  `T_R_target` -- the robot's genuine TCP/flange-to-tool transform (here
  effectively the magnet-mount point, a third, legitimate meaning of
  "TCP" distinct from both the simulation's mislabeled magnet-position
  field and the beam/catheter tip). It also wires a
  `magnet_exclusion_kwargs` term by default.

**Per the directive's explicit instruction, this does not generalize**:
Phase 3B's "no production controller enforces a geometric constraint"
claim is true only of the specific `nullq_r700.py` script it compared
against, not of the later `insertion_anchor.py` framework, which does
enforce one. The simulation (`phase3a_sim/env.py`) currently matches
`nullq_r700.py`'s behavior (no QP-level constraint) since that was the
live-validated script being reproduced in Phase 3A; this is correctly
scoped, not an oversight, but should not be read as "the project's
controllers never enforce workspace limits."
