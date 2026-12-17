# Phase 3B — root-cause findings (steps 2-6)

## Summary verdict

The user's caution was correct: **Phase 3A's conclusion that `gamma=1`
proves the drift is purely a controller-design limitation was
premature.** Steps 1-4 clear the simulation's delay/accumulator
machinery and confirm the controller is instantiated identically to
the live-validated production script, including the shared (not
sim-only) absence of a TCP-workspace QP constraint. But step 2 found a
genuine, unexplained forward-model/reference inconsistency starting
around tick ~90 of this specific plan, and step 6's detailed trace
shows posture drift actually *begins* even earlier (tick 79) and the
controller's own linearized prediction increasingly disagrees with the
nonlinear plant (up to 3.9mm) in the same region it has drifted into.
The evidence supports a **compound explanation**, not a single cause:
gamma=0's weak nullspace cost permits an initial, small drift; that
drift (for reasons not fully isolated in this bounded pass) carries
the configuration into a region where the forward model becomes less
reliable, which removes the controller's ability to self-correct, and
drift compounds until the magnet leaves the documented workspace
envelope — an envelope that was never enforced as a hard QP constraint
in either the simulation or the actual production script.

## Step 2 (full detail: `forward_model_consistency_report.json`)

Evaluating the nonlinear plant at every one of the 213 reference
samples' own `state[i]` and comparing to the plan's own
`desired_position_m[i]`:

- Tick 0-91: error <0.5mm, consistent with the plan's own stored
  `planned_position_error_m` (max 0.046mm).
- Tick ~92 onward: error grows smoothly to 10.4mm by tick ~150, then
  **plateaus** at 10.4-10.6mm through tick 212 — even though insertion
  *decreases* back from 41mm toward its starting 25-28mm over that same
  window, ruling out a simple "more insertion = more error" explanation.
- Ruled out directly, by test: the `plant_contact` flag (identical
  result either way), warm-started-sequential vs. cold-isolated solves
  (identical to >=4 decimals — the solver is not warm-start-path-
  dependent here), magnet-moment magnitude (±10% scaling changes the
  tick-212 error by <0.001mm), and a rotation-vector/quaternion
  coordinate singularity near 180° (round-trip agrees to 1e-16 at every
  checked tick; the true physical rotation varies smoothly).
- Moderate-to-strong correlation (r=0.84) with joint-0 (shoulder_pan)
  deviation from its own tick-0 value, which — unlike insertion — does
  not reverse over the back half of the path.
- **Not fully resolved**: the precise mechanism. The leading candidate
  is a difference between this diagnostic's direct `model.solve()`
  calls and whatever code path the planning pipeline's own per-sample
  beam-validation step used on 2026-11-03 (possibly a solver/version
  change since then) — this would need the planning pipeline
  instrumented directly to confirm, which is out of scope for this
  phase.

## Step 3 (full detail: `open_loop_consistency_report.json`)

Feeding the reference plan's own feedforward `input` sequence through
`DelayAccumulator` with zero MPC feedback reproduces the plan's own
`state` sequence to within 0.22° max / 0.03° mean (pure numerical-
integration-scheme residual between the plan's cubic-spline timing grid
and simple Euler integration) — **136x smaller** than the 30°+ drift
seen in the closed-loop MPC run. The delay/accumulator machinery is
cleared as a cause of the large drift.

## Step 4 (full detail: `production_vs_sim_equivalence.md`)

No configuration difference found between the simulation's
instantiated controller and the live-validated `run_mpc_delay_aware_
nullq_r700.py` script, at the instantiated-attribute level. Notably,
**neither** configures `tcp_workspace`/`magnet_exclusion`/`magnet_
workspace` as QP rows — this is a property shared with production, not
introduced by the simulation.

## Step 5 — the TCP workspace violation (full detail: `closed_loop_detailed_report.json`, `closed_loop_detailed_all_ticks.json`)

- First negative TCP margin: **tick 149** (control_index 149).
- Minimum margin: **-0.333m at tick 188**, where the magnet's own
  solved position is `[1.040, 0.133, 0.557]` (robot frame R) — note the
  **positive Y** (+0.133), while the entire reference path's magnet
  stays in negative Y (~-0.72 to -0.53 early on). This is not a subtle
  few-cm excursion: the arm has swung to the geometrically opposite
  side of the workspace, consistent with large-amplitude redundant
  self-motion (gamma=0 does not penalize this at all, since the tip
  stays near its target while the arm's null-space posture is free to
  move almost anywhere).
- QP solver status: `success=True`, `status="solved"` at **every** tick
  (212/212) — confirms the directive's warning that solver feasibility
  says nothing about nonlinear geometric compliance. There is no
  TCP-workspace row in `self.A` to be infeasible against (step 4):
  `ctrl._tcp_ws_min is None` for the whole run.
- Velocity/acceleration clipping (`ActuatorLimits.clip_velocity`) is
  continuously active and bounds each tick's command magnitude, but
  this is a **rate** constraint, not a **position** constraint — it
  cannot prevent many small, within-limit commands from integrating
  into a large geometric excursion over 149+ ticks. These are
  independent mechanisms (explicitly distinguished per the directive).
- The controller's own linearized stage-0 beam-position prediction
  disagrees with the nonlinear plant's realized tip by up to 3.9mm in
  this drifted region (vs <0.1mm pre-drift) — the controller is
  increasingly relying on an inaccurate local model exactly where it
  has drifted to, which plausibly prevents self-correction.

**Conclusion for step 5**: the violation is real, and the *mechanism
that allows it* (no TCP-workspace QP constraint) is confirmed identical
to production, not a simulation defect. The *trigger* (why posture
drifts far enough to reach that envelope at all) is the compound
drift-onset + forward-model-degradation story below, not resolved to a
single root cause.

## Step 6 — posture drift onset (full detail: `closed_loop_detailed_all_ticks.json`)

- First tick with max per-joint deviation >1°: **tick 79** (ctrl_idx
  79), i.e. *before* step 2's forward-model-inconsistency onset
  (~tick 92) — the drift does not appear to be purely a downstream
  consequence of that inconsistency; it starts on its own.
- At tick 79: max|q_dev|=1.01°, tcp_margin=0.190 (healthy),
  lin-vs-nonlin tip disagreement 0.055mm (negligible), command norm
  0.0024 (small) — a genuinely small, unremarkable-looking departure at
  onset; nothing here looks like a solver failure or a sudden event.
- By tick 120: max|q_dev|=8.97°, lin-vs-nonlin disagreement 1.74mm,
  command norm jumps to 0.145 (≈60x its tick-79 value) — the controller
  is now issuing much larger corrective commands while its own local
  model is measurably less accurate.
- By tick 150-188: max|q_dev| grows to 25-44°, well past the region
  where the forward-model inconsistency (step 2) is also active.
- **Gamma=1 diagnostic comparison** (from Phase 3A, re-affirmed here as
  diagnostic only, not causal proof per the user's instruction): bounds
  the drift (≈10-15° plateau vs. unbounded growth past 44°) without
  eliminating it — consistent with gamma being *a* contributing factor
  to how far drift can go, but not by itself an explanation for why
  drift *starts* at tick 79 or why it correlates with the step-2
  forward-model region.

**Conclusion for step 6**: posture drift onset is gradual and does not
coincide with any solver failure, QP infeasibility, or discrete event —
it is a genuine, slow divergence consistent with gamma=0's known weak
nullspace cost, but the evidence does not support attributing the
*full* ~17-44° magnitude of drift to that cost alone; the forward-model
inconsistency found in step 2 measurably degrades the controller's own
local-model accuracy (up to 3.9mm) in the same region, which is a
second, independent contributor this phase cannot yet fully separate
from the first.
