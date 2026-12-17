# Phase 3B manifest — validate the free-space MPC simulation; investigate the posture-drift finding

Directive: 2026-12-13, "Phase 3B — Validate the free-space MPC
simulation and investigate the analytical controller's posture drift."
Remained entirely in free-space simulation throughout. No contact,
hardware execution, RL policy training, or production-controller
tuning. All files under `proper_research/learning/runs/phase3b_diag/`
unless noted; Phase 3A's own `runs/phase3a_v1/` artifacts and the
`phase3a_sim_v1_snapshot/` code copy are preserved unmodified (step 1,
hashes in `phase3a_v1_sha256_preserved.txt` / `phase3a_sim_code_sha256_
preserved.txt`).

## Top-line verdict

The user's caution was justified: **Phase 3A's framing — that a
gamma=1 comparison "proves" the drift is a controller-design
limitation — was premature.** This phase traced the drift down to its
onset and found a **compound cause**, not a single one:

1. A genuine, unexplained forward-model/reference inconsistency exists
   in `rectangle_10x15mm_skipglobal_basecorrected_2026-11-03` from
   roughly tick 92 onward (step 2) — present even with ZERO MPC
   feedback, zero contact, and warm-starting ruled out as a cause.
2. Posture drift actually *begins* slightly earlier (tick 79, step 6),
   gradually and without any solver failure — consistent with, but not
   conclusively proven to be caused solely by, `gamma=0`'s known weak
   nullspace cost.
3. The TCP-workspace violation (step 5) is real, but the MECHANISM
   that allows it (no QP-level TCP geometric constraint) is **confirmed
   identical between the simulation and the actual live-validated
   production script** (step 4) — it is not a simulation-only gap.
4. The simulation's RL-environment termination logic had a genuine,
   now-fixed bug (step 7): it continued through the geometric violation
   and reported a clean "truncation," which would have silently taught
   a future value function that this was a successful episode.

None of steps 1-4's checks (plant_contact flag, warm-start sequencing,
delay/accumulator bookkeeping, magnet-moment magnitude, rotation-vector
numerics, full controller-config equivalence) turned out to be the
cause of the forward-model inconsistency or the drift. Full detail,
all ruled-out hypotheses, and exact numbers are in
`ROOT_CAUSE_FINDINGS.md`; this manifest summarizes and answers the
directive's explicit items.

## 1. Evidence preservation

`phase3a_v1_sha256_preserved.txt` and `phase3a_sim_code_sha256_
preserved.txt` hash every Phase 3A report/array/script as they stood
before this phase began. `phase3a_sim_v1_snapshot/` is a full byte-copy
of the Phase 3A `phase3a_sim/` package. No gamma, cost weight, physical
constraint, reference trajectory, or solver setting was changed
anywhere in this phase — the ONLY code change is the step-7 environment
termination fix (`env.py`'s `step()`), which does not touch the
controller, plant, or delay model at all.

## 2. Forward-model consistency (full detail + numbers: `forward_model_consistency_report.json`)

Evaluated the nonlinear plant at every one of 213 reference samples'
own `state[i]`, independent of any MPC. Error is <0.5mm for ticks 0-91
(matching the plan's own stored validation, max 0.046mm), then grows
smoothly to 10.4mm by tick ~150 and **plateaus** there through tick 212
— even as insertion reverses back toward its starting value, ruling out
a simple insertion-magnitude explanation. Four specific candidate
causes were tested and ruled out directly (not merely considered):
`plant_contact` flag, warm-start-vs-cold-start sequencing, magnet-
moment magnitude (±10% sweep, <0.001mm effect), and a rotation-
vector/quaternion coordinate singularity near 180° (round-trip exact to
1e-16 throughout). Correlates moderately-strongly (r=0.84) with
joint-0 deviation from its start value. **Not conclusively resolved**
to a single mechanism within this bounded pass — flagged as a specific
follow-up (instrument the planning pipeline's own beam-validation call
directly) rather than guessed at.

## 3. Open-loop execution consistency (full detail: `open_loop_consistency_report.json`)

Feeding the reference's own feedforward input through the real
`DelayAccumulator` with zero MPC feedback reproduces the reference's
own state trajectory to within 0.22° max (pure numerical-integration
residual, 136x smaller than the 30°+ closed-loop drift). Velocity vs.
increment convention, integration timestep, 2-sample joint delay,
undelayed insertion, and initial/terminal handling are all confirmed
correct. **The delay/accumulator machinery is cleared.**

## 4. Production-controller equivalence (full detail + table: `production_vs_sim_equivalence.md`)

Every instantiated attribute of the simulation's controller (class,
gamma, horizon, dt, delay_samples, beta_d, all cost weights and scales,
all actuator limits, residual estimator, jacobian_adaptation absence,
nominal-position default) was compared against the ACTUAL construction
code of `run_mpc_delay_aware_nullq_r700.py` — the real script behind
the live-validated rectangle run — not CLI defaults or documentation.
**No difference found.** Critically: `tcp_workspace`/`magnet_exclusion`/
`magnet_workspace` are confirmed absent from BOTH, by direct instance
inspection (`ctrl._tcp_ws_min is None` etc.) and by grepping the real
script and its shared builders — this is a property shared with
production, not a simulation gap.

## 5. The TCP workspace violation (full detail + per-tick table: `closed_loop_detailed_report.json`, `closed_loop_detailed_all_ticks.json`)

First negative margin at tick 149; worst at tick 188
(`magnet_pos_r_m=[1.040, 0.133, 0.557]` — note the **positive Y** while
the entire path's magnet stays in negative Y; the arm has swung to the
geometrically opposite side of the workspace, not drifted a few cm).
QP solver status is `success=True`/`"solved"` at every one of 212
ticks — there is no TCP-workspace row to be infeasible against, so
solver feasibility says nothing about this (per the directive's
warning, confirmed directly rather than assumed). Velocity/acceleration
clipping is explicitly distinguished from geometric enforcement: the
former bounds each tick's command magnitude and is always active; it
cannot prevent many small, in-limit commands from integrating into a
large geometric excursion over 149+ ticks, because no mechanism bounds
the *destination*. The controller's own linearized prediction
disagrees with the nonlinear plant by up to 3.9mm in this region (vs
<0.1mm pre-drift) — plausibly preventing self-correction.

## 6. Posture drift onset (full detail: `closed_loop_detailed_all_ticks.json`)

First tick with max per-joint deviation >1°: **tick 79** — gradual,
with a small, unremarkable command magnitude and a tiny (0.055mm)
linearized-vs-nonlinear disagreement at onset; nothing resembles a
discrete event or solver failure. By tick 120, command magnitude has
grown ~60x and the linearized/nonlinear disagreement has grown to
1.74mm. The gamma=1 diagnostic comparison (carried over from Phase 3A,
explicitly treated as diagnostic only per the user's instruction, not
causal proof) bounds the drift without eliminating it. **Verdict**: the
evidence is consistent with gamma=0 permitting the drift to *start*,
but does not support attributing its *full magnitude* to gamma alone —
the step-2 forward-model inconsistency measurably degrades the
controller's own local model in the same region and is at least a
second, independent, compounding contributor.

## 7. RL environment reward/termination fix (`env.py`, `test_env_regression.py`)

`FreeSpaceMPCEnv.step()` now computes `geometric_violation` (TCP-
workspace or joint/insertion margin <0) independently of solver status
and terminates (not truncates) on it, with an explicit
`termination_reason` in `info` (`"solver_failure"` /
`"geometric_violation_tcp_workspace"` / `"geometric_violation_joint_
insertion"` / `"none"`). `terminated` and `truncated` are now mutually
exclusive. `ConfigurableReward`'s `failure_penalty`/`completion_bonus`
are applied accordingly. Progress-reward anti-farming (arc-length-
based, monotonic credit) was re-verified, not re-derived — it already
satisfied this requirement in Phase 3A. Two regression tests updated/
added: the production-MPC episode on this plan now correctly
TERMINATES at tick 150 (not truncates at 212) with reason
`geometric_violation_tcp_workspace`; a healthy 50-tick prefix (before
drift onset) still truncates cleanly, confirming no spurious
termination. All 7 regression tests (`test_env_regression.py`) and all
4 delay-model tests (`test_delay_model.py`) pass.

## 8. Before/after re-run (full detail: `before_after_report.md`, `before_after_comparison.png`)

Same controller, same config, same plant, same reference — only the
step-7 termination fix changed. The episode now ends at tick 150/212
(71%) with `termination_reason=geometric_violation_tcp_workspace`
instead of running to completion. Tracking RMSE/mean/max all drop
substantially simply because the run is shorter (truncated at the real
failure instead of continuing through it) — **this is not the
controller performing better**, and is reported as such; the drift
itself is not tuned away, per the directive.

## 9. RL-training computational benchmark (full detail: `rl_training_cost_benchmark.json`)

| operation | mean wall time |
|---|---|
| one nonlinear plant transition | 16.7 ms |
| one analytical MPC call | 1.8 ms |
| one full env.step (MPC + plant) | 24.8 ms |
| env.reset() | 7.0 ms |
| one full episode (149 ticks) | 4.03 s |
| batch of 10 transitions | 0.29 s |

Extrapolated, single-threaded, no parallelism attempted:

| transitions | full env.step | plant-solve-only |
|---|---|---|
| 10,000 | 0.069 h | 0.046 h |
| 100,000 | 0.69 h | 0.46 h |
| 1,000,000 | **6.9 h** | **4.6 h** |

Simulation-collection time is reported entirely separately from any
neural-network training time (none occurred this phase). **Direct
nonlinear-plant RL training is not practically ruled out for a bounded
pilot** (10k-100k transitions, well under an hour) **but becomes
impractical at the 1M-transition scale** typical of iterative training,
confirming the plant — not the MPC call — is the bottleneck. This
benchmark does NOT by itself establish that M3 is a trustworthy
surrogate; it only quantifies the cost of not using one (Phase 3A's
Q4/Q6 candidate-ranking-fidelity gap remains the open question for
that decision).

## 10. Readiness assessment for a bounded value-function learning pilot

**Not yet ready**, for two concrete, now better-evidenced reasons:

1. The reference trajectory this whole investigation depends on is only
   validated against the current model for ticks 0-~89 of 213 (step 2).
   Any rollout collection beyond that region trains on states with a
   known, unexplained forward-model/reference disagreement.
2. The posture-drift mechanism is not yet attributable to a single,
   well-understood cause (step 6) — training a value function on
   rollouts that include this drift would bake in a not-yet-understood
   failure mode rather than a characterized one.

Recommended next steps before any training pilot (not performed this
phase): (a) instrument the planning pipeline's own per-sample beam-
validation call directly to localize the step-2 discrepancy's source;
(b) re-run the Phase 3A candidate-ranking study restricted to ticks
0-89 (the validated region) to get a ranking-fidelity number not
confounded by the forward-model issue; (c) only then decide whether a
bounded pilot on the validated region, or a newly-generated/re-validated
longer reference, is the right next step.
