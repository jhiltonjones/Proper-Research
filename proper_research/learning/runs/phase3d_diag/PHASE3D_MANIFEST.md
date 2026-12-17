# Phase 3D — Hardware-vs-simulator cross-check (2026-12-13)

**Directive** (verbatim): retrieve a previously successful hardware rectangle
experiment; extract measured robot joints, insertion commands, and
camera-measured beam-tip positions; feed those exact configurations through
the nonlinear simulator; compare simulated vs measured beam deformation in
X/Y/Z; verify magnetic moments, beam stiffness, magnetisation, units,
coordinate transformations and solver convergence; determine whether the
offline planner and RL simulator genuinely evaluate the same physical model.
Keep the existing magnetic and geometric constraints unchanged.

**No code was modified.** No magnetic/geometric constraint parameter was
changed anywhere in the repo. This is a read-only diagnostic: it ran
`NonlinearFreeSpacePlant.solve()` (the same class Phase 3A/3B/3C used) on
measured states pulled from logged hardware runs, nothing else.

## This supersedes the "physically infeasible" framing in Phase 3C

Phase 3C's root-cause finding was: the source magnet, at the ≥230mm standoff
its own exclusion constraint requires, produces only 6–26 micrometers of real
deflection in this simulator — ~1000x too small for a 10mm task — and that
finding was independently corroborated by the planning tool's own `--help`
text ("weak lateral authority with the current magnet"). That measurement
was correct **as a statement about this simulator**. This phase shows it is
**not true of the real rig**: real hardware, under a frozen production
controller, achieves successful multi-mm-to-cm lateral tracking at a
comparable magnet standoff, while the simulator predicts almost none of it
even when fed the real run's own measured states. The two phases aren't
contradictory once this is understood as a **simulator-vs-reality mismatch**,
not a property of the physical rig: Phase 3C correctly characterized what
the current `NonlinearFreeSpacePlant` computes; it incorrectly attributed
that to physical infeasibility of the task on real hardware.

## 1. Hardware run retrieved

Two independent, successful (`stop_reason: path_complete`) closed-loop
hardware rectangle runs were pulled from `close_loop_logs/`:

| Run | Plan | Controller | Insertion range | Measured lateral (Y) range | HW tracking error (final/max) |
|---|---|---|---|---|---|
| `condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z` | `plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24` | `nullspace_Q_R700_frame_fix` (γ=0, N=15, TCP-workspace + magnet-exclusion in QP) | 35.1–56.5mm | 16.2mm | 0.141mm / 2.08mm |
| `close_loop_logs/myrun/mpc_delay_aware_nullq_r700_accumC_20260921T094845Z` | `plans/rectangle_10x15mm_skipglobal_2026-09-12` | `nullq_r700` (γ=0, no geometric constraints) | 24.0–39.1mm | 13.0mm | 2.119mm / 3.42mm |

Both are genuine successes on real hardware: sub-3mm final tracking error
against a 10–19.5mm rectangle target, over 274–301 ticks each. Per-tick data
(`tip_trajectory.csv`) carries measured `q1..q6` (`q_meas_rad`, confirmed
byte-identical to `path_follow.jsonl`'s own `q_meas_rad` field — this is the
real, Kalman/servo-tracked joint state, not a commanded target), measured
`insertion_m`, and the camera-measured tip `tip_x_m/tip_y_m/tip_z_m`
(confirmed identical to `path_follow.jsonl`'s `tip_raw_mm`/1000 — the raw
vision measurement, not a filtered/smoothed one), all in robot frame R.

## 2. Replay through the nonlinear simulator

For every tick of both runs, `state7 = [q_meas_rad (6), insertion_m]` was
fed directly into `NonlinearFreeSpacePlant.solve(state7)` — the exact same
class/model/calibration Phase 3A/3B/3C used — and the solver's `tip_r_m`
was compared against the camera-measured tip. Script:
`proper_research/learning/phase3a_sim/scripts/diag_hardware_vs_simulator.py`.
Full per-tick plot: `hardware_vs_simulator.png`. Full numeric report:
`hardware_vs_simulator_report.json`.

**Run 1 (2026-11-24, rect13x19p5, insertion 35–56mm):**
sim-vs-measured error grows from 4.24mm (tick 0) to a max of 19.10mm
(tick 172, insertion 54.7mm), concentrated almost entirely in Y
(max |err_X|=2.76mm, max |err_Y|=19.02mm, max |err_Z|=0.03mm). The simulator
predicts essentially **zero** lateral deflection from straight at every
sampled tick (−0.009 to −0.023mm), while the camera measured real,
systematic deflection growing to +19.0mm. All solves converged
(`solver.success=True` at every tick, `nit` 1–6).

**Run 2 (2026-09-21 live run on the 2026-09-12 plan, insertion 24–39mm):**
sim-vs-measured error is 147–160mm, dominated by X (147.8mm). This matches —
almost to the millimeter — a mismatch already known and documented
elsewhere in this codebase (`analytical_predictor.py`'s own comment records
solving this same stale plan's own `state[0]` against the *current* model
gives a tip ~145mm away from the plan's own stored target). This is
**pre-existing, already-explained calibration drift** between 2026-09-12
and the present (the `rig_calibration.py` X/Y beam-base recalibrations of
2026-10-03/2026-10-04, applied after this plan was built), not a new
finding — it is reported here only as a sanity check that this replay
methodology correctly reproduces an already-known discrepancy.

Run 1 is the one that matters: it postdates the 2026-10-04 recalibration by
seven weeks, so beam-base staleness does not explain its 4–19mm, strongly
Y-localized, insertion-depth-correlated gap.

## 3. Verification checks (per the directive)

- **Units**: confirmed `tip_x/y/z_m` are metres, robot frame R (same frame
  `NonlinearFreeSpacePlant.solve()` returns `tip_r_m` in); `insertion_m` and
  `q1..q6` (rad) match the controller's own `state_layout` field
  (`q1_q2_q3_q4_q5_q6_insertion`). No unit mismatch found.
- **Coordinate transformations**: `q_meas_rad` in `tip_trajectory.csv` is
  byte-identical to `path_follow.jsonl`'s `q_meas_rad`; the measured tip
  matches `tip_raw_mm`/1000. `p7_from_state7()` (the same forward-kinematics
  call the production adapter uses) was used unchanged. No transform bug
  found in this replay path.
- **Solver convergence**: `solver.success == True` and `nit` in [1, 6] at
  every one of the 575 replayed ticks across both runs. Not a convergence
  problem.
- **Magnetic moment — sign**: this run's own logged config field
  `dipole_unit_in_magnet_body = [-0.932073, 0.361306, 0.026427]` is **nearly
  exactly antiparallel** to `rig_calibration.SOURCE_DIPOLE_BODY_AXIS =
  (0.910293410, -0.413963475, 0.000386004)` — `dot = -0.998`, `angle =
  176.4°`. Reversing the sign of `plant.model.m_body` (keeping the real
  calibrated magnitude, 500 A·m²) flips the simulator's predicted bending
  from the wrong direction to the measured direction at every tick tested
  (e.g. tick 0: sim goes from −0.009mm to +0.009mm against a measured
  +4.047mm; tick 172: −0.023mm to +0.023mm against +18.996mm). **This is a
  real, identified discrepancy between the axis convention this run's own
  controller logged and what `rig_calibration.py` currently stores** — not
  fixed here (constraints/parameters were kept unchanged per the directive),
  but it is the single most concrete, actionable lead this investigation
  produced.
- **Magnetic moment — magnitude**: even with the sign corrected, matching
  the measured deflection at a single tick needs the moment scaled by
  roughly −500x to −1000x beyond the sign flip (tick 0: ≈−500x; tick 172:
  ≈−900x; not a single constant factor across ticks — see below). The
  direction fix is clean and tick-invariant; the magnitude fix is not,
  which is itself informative (next point).
- **Beam stiffness**: a pure moment-magnitude rescale does not reproduce
  the pattern with one constant factor across all four sampled ticks
  (required factor ranged ~−200 to ~−900, increasing with insertion
  depth) — consistent with the compliance (not just the drive torque)
  being under-estimated too, since deflection under a magnetic end-moment
  scales with insertion/exposed length as well as with the moment. The
  model's own stiffness parameter is explicitly flagged in its source as
  provisional: `magnetic_beam_command_input.py:708` — *"`effective_youngs_
  modulus=1 MPa` is a provisional runnable value. Replace..."*. This was
  not independently swept in this investigation (time-boxed per the
  standing directive); it is flagged as the most likely second
  contributing factor, not confirmed as a magnitude-exact fix.
- **Magnetisation / dipole magnitude** (500 A·m², N52 NdFeB 100x100mm
  cylinder): unchanged from Phase 3C's check; still order-of-magnitude
  consistent with the documented hardware magnet. Not itself the source of
  the sign error (a correctly-signed, correctly-scaled dipole is a
  separate question from whether the *axis convention* used to apply it is
  mirrored).

## 4. Does the offline planner and RL simulator evaluate the same physical model?

**No, not demonstrably** — this investigation surfaces a concrete,
measured divergence (not merely a theoretical risk) between what
`NonlinearFreeSpacePlant` (the planner's and this RL simulator's shared
ground truth, per `plant.py`'s own docstring: *"the ONLY source of ground
truth... every reward, episode-termination check... scored against what
THIS class returns"*) predicts, and what the real rig's camera actually
measured, for the same joint/insertion states, on a run that post-dates the
last known calibration fix by seven weeks. The discrepancy is not noise: it
is smooth, systematic, grows with insertion depth, and is overwhelmingly
confined to Y (the beam's actual bending-plane axis) — the signature of a
genuine, structural modeling gap (most plausibly the dipole-axis sign
convention plus an under-estimated effective stiffness), not of frame
confusion, unit error, or solver failure.

## 5. Implication for Phase 3C and RL readiness

Phase 3C's fresh, validated free-space baseline (0.018mm closed-loop RMSE,
44°→1.9° posture-drift fix) remains a correctly-built, internally-consistent
simulation environment — but its real lateral content (~1.5 micrometers)
is an artifact of the same under-prediction this phase now has direct
hardware evidence for, not a genuine property of the physical system. A
value function trained on the current simulator would learn correctly
*for the current simulator's (wrong) physics*, which would not transfer to
the real rig's actual (much stronger) bending authority. **Before RL
training resumes, the dipole-axis sign convention and the stiffness
parameter should be reconciled against this hardware evidence** — this is
a modeling-fidelity blocker, not merely an open item, and is a stronger
statement than anything in Phase 3C: it says the free-space simulator, as
currently calibrated, is not yet a correct model of the real system's
magnetic bending, independent of whether the chosen reference is 1.5µm or
10mm of lateral content.

## Open items (not pursued further, time-boxed)

- The exact code location producing the sign mismatch between
  `rig_calibration.SOURCE_DIPOLE_BODY_AXIS` and the live controller's
  logged `dipole_unit_in_magnet_body` was not located (would require
  tracing the live hardware controller's own magnet-axis pipeline, a
  different codepath from `resolve_experiment()`/`rig_calibration.py`
  alone) — flagged for whoever owns magnetic calibration, not fixed here
  per the standing "keep constraints unchanged" instruction.
  **Caution for that follow-up**: a sign-convention difference between two
  independently-authored fields does not by itself prove which one (if
  either) is wrong in an absolute sense — it was only cross-checked here
  against which sign reproduces the measured bending *direction*, which is
  unambiguous evidence for the simulator's current sign being backwards,
  but not a derivation of why.
- No single scalar correction (moment-only, or stiffness-only) was found
  that matches the measured deflection at all sampled ticks simultaneously;
  a joint moment+stiffness re-fit against this hardware trajectory was not
  attempted (out of scope for a verification pass; would be a legitimate
  next step before resuming RL).
- Only one post-recalibration hardware run (`condition_A...141140Z`) was
  analyzed in full per-tick detail; the sibling runs in the same campaign
  (`...133206Z`, `...133618Z`, `...135021Z`, `...142853Z`, `...143027Z`)
  were not replayed — cross-run consistency of the sign/magnitude finding
  was not verified beyond the two runs in the table above.
