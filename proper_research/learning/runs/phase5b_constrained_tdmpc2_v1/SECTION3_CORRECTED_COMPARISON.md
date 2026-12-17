# Phase 5B Section 3 -- Correcting the Phase 5A Performance Comparison

## 3.1 What was wrong with Phase 5A's comparison

Phase 5A's `section14_15_baseline_comparison.py` computed
`mean_tracking_error_mm` by averaging every tick a controller survived,
mixing completed and prematurely-terminated episodes with no control
for how much of the task each controller actually attempted. Section 2
established that **every** TD-MPC2 evaluation episode terminates at
tick ~45 of a ~212-tick full reference, due to a missing TCP-workspace
check (now fixed in Section 4). That means Phase 5A's TD-MPC2 number
was computed almost entirely over the task's easiest early portion,
while baselines that survive to the full 212 ticks accumulate error
over the harder, later portion too -- not a fair comparison, exactly as
the directive states.

`phase5b_constrained_tdmpc2/scripts/section3_corrected_comparison.py`
reruns all 6 Phase 5A controllers (zero, random, analytical-linearized
MPC, Model-B predictive, policy-prior-alone, full TD-MPC2) over the
SAME 10 seeds for every controller (literal matched initial
conditions), and reports the required corrected measures.

## 3.2 An intermediate finding: the default reference barely moves insertion

Before the corrected numbers can be interpreted, a measurement error in
this script's own first draft is worth recording, since it reveals a
real property of the evaluation task. The first version of this script
gated "genuine task completion" on reaching >=90% of the full
actuator insertion range (`DEFAULT_LIMITS`: -50mm to 200mm). Under that
criterion every controller, including ones that plainly survive and
steer well, scored a 0.00 completion rate.

Direct measurement showed why: the default rectangle reference plan
(`DEFAULT_PLAN_DIR`) starts at insertion = 25.0mm and ends at insertion
= **27.7mm** -- a 2.7mm change over its entire 212-tick length. This
reference is almost entirely a LATERAL steering maneuver (the "10x15mm
rectangle") at a near-constant insertion depth, not a deep-insertion
task. No controller, however good, can reach a large insertion-based
progress fraction on this particular reference. The 90%-of-actuator-
range completion criterion was therefore miscalibrated to this task and
was corrected (Section 3's script now defines completion using the
final-segment tracking error instead -- see 3.3). This is now recorded
explicitly so the fix itself is auditable, not silently rewritten.

## 3.3 Corrected task-completion criterion

Directly measuring final-tick tracking error across controllers (one
seed) showed a clean separation: `zero`/`random`/`model_b_predictive`
all plateau near 10-13mm and are flat or still rising at the episode's
end, while `analytical_linearized_mpc` (which does steer) decreases to
~3.2mm by the end. This is the genuine "stationary vs. actually
tracking" signal for this reference. Task completion (requirement B,
and the directive's "a stationary controller reaching the simulation
time limit must not automatically count as successful navigation") is
therefore defined as:

```
reached_full_task = truncated AND NOT terminated
                     AND mean(tracking_error_mm over final 20% of ticks) <= 8.0mm
```

`final_progress_fraction` (insertion-based, relative to the FULL
actuator range) is still reported per episode for requirement E, but no
longer gates completion -- disclosed here as a measurement-accuracy
correction, not a loosened standard.

## 3.4 Corrected comparison table

10 episodes per controller, SAME 10 seeds (3000-3009) across every
controller. All numbers in mm except completion rate (fraction).

| controller | completion rate | naive mixed (Phase 5A-style) | matched-prefix | tracking \| completion (mean) | failure-inclusive score |
|---|---|---|---|---|---|
| zero | 0.00 | 10.93 | 3.73 | N/A (0 completed) | 200.00 |
| random | 0.10 | 11.86 | 4.16 | 9.94 | 180.39 |
| analytical_linearized_mpc | **1.00** | 9.56 | 4.09 | 9.56 | **4.09** |
| model_b_predictive | 0.00 | 12.77 | 4.39 | N/A (0 completed) | 200.00 |
| policy_prior_alone | 0.00 | 8.52 | 8.87 | N/A (0 completed) | 200.00 |
| full_tdmpc2 (Phase 5A checkpoint) | 0.00 | 3.95 | 3.95 | N/A (0 completed) | 200.00 |

Episode survival (ticks, identical for all 10 seeds per controller
since Phase 5A's checkpoint and all these baselines are deterministic
given a seed, and dynamics randomization is off by default):

| controller | n_steps | termination reason (all 10 episodes) |
|---|---|---|
| zero | 212 (full reference) | none (truncated) |
| random | 212 | none (truncated) |
| analytical_linearized_mpc | 212 | none (truncated) |
| model_b_predictive | 212 | none (truncated) |
| policy_prior_alone | 79 | geometric_violation_tcp_workspace |
| full_tdmpc2 | 45 | geometric_violation_tcp_workspace |

## 3.5 What this actually shows

Phase 5A's ORIGINAL claim ("TD-MPC2 tracks more than twice as well as
every baseline") used exactly the `naive_mixed` column above, where
`full_tdmpc2`'s 3.95mm does look like the best number. Once failure is
scored instead of silently ignored:

- **`full_tdmpc2` (the frozen Phase 5A checkpoint) completes 0/10
  episodes** -- every one terminates at tick 45 from the same
  TCP-workspace violation Section 2 diagnosed. Its "3.95mm" was real,
  but measured only over the task's easiest first 45 ticks, which
  every OTHER controller also tracks at a similarly good 3.73-4.39mm
  matched-prefix error. TD-MPC2 shows NO measured tracking advantage
  over the baselines on the portion of the task it actually survived.
- **`analytical_linearized_mpc` is the only controller that genuinely
  completes the task** (10/10, ending near 9.6mm mean tracking error) --
  it is also the only non-trivial controller that reaches a
  LOWER tracking error by the end of the episode than at the start
  (actively steering), as opposed to zero/random/model_b_predictive,
  which all plateau near 9-13mm and are flat or non-decreasing (i.e.
  they do not meaningfully correct toward the reference).
- **`model_b_predictive` and `policy_prior_alone` both fail to
  complete** -- Model B's one-step predictive control does not resolve
  into active steering competitive with the analytical baseline on
  this reference, and Phase 5A's untrained-at-evaluation-time actor
  (`policy_prior_alone`) still trips the same TCP-workspace violation
  (at tick 79, later than the full planner's tick 45, consistent with
  the planner adding SOME benefit over the bare actor even without
  constraint awareness, but not enough to avoid the same failure mode).

**Conclusion**: Phase 5A's reported advantage was an artifact of
comparing tracking error over mismatched portions of the task. Once
corrected, the frozen Phase 5A TD-MPC2 checkpoint shows **no verified
tracking advantage** over the existing baselines -- it has not yet been
shown to complete the task at all. Any real advantage for a
constrained, retrained TD-MPC2 controller must come from Sections 4-9's
work (this phase's own corrected planner/reward/curriculum), evaluated
properly in Section 11, not from re-reading Phase 5A's numbers.

## 3.6 The four required separate breakdowns

- **Episode survival**: ticks survived per controller/episode (raw JSON: `episode_survival`).
- **Actual tracking success**: mean/RMS tracking error CONDITIONAL on `reached_full_task=True` only -- never averaged over failed episodes (raw JSON: `tracking_conditional_on_completion`; reported as `None` when zero episodes of that controller completed, never fabricated).
- **Task completion**: `task_completion_rate`, using the corrected criterion in 3.3.
- **Constraint violations**: per-controller count of each `termination_reason` (raw JSON: `constraint_violations`).

## 3.7 Requirement D: failure-inclusive score

Each episode scores its own matched-prefix mean tracking error (mm) if
it reached full-task completion, else a fixed, disclosed-arbitrary
failure cost of 200.0mm (chosen well above any tracking error ever
observed on a completed episode). Averaged per controller
(`failure_inclusive_score_mm`), this gives one comparable number that
cannot be gamed by terminating early, since any failure (however early
or late) pays the same fixed cost.

## 3.8 Scope note

This recomputation uses the SAME frozen Phase 5A `world_model_pilot.pt`
checkpoint as Section 2 -- it establishes what the ORIGINAL Phase 5A
training run actually achieved, measured correctly, not what the
Section 4-8 corrected system achieves (that comparison is Section 11's
job, after Section 9's training campaign produces a checkpoint trained
under the corrected reward/planner/curriculum).

## 3.9 Addendum (found during Section 10/11 prep): the 10 "episodes" per
controller were not independent trials

Checked directly while building Section 10: `GuidewireTrackingEnv.reset(seed=s)`
returns a bit-identical starting observation regardless of `s` for this
default file-backed rectangle reference -- it is a fully deterministic
environment given a fixed `start_index=0`, with no seed-dependent
randomization wired into `reset()`. For the controllers with no internal
stochasticity (`zero`, `analytical_linearized_mpc`, `model_b_predictive`,
`policy_prior_alone` with `deterministic=True`), this means the 10 nominal
episodes in the table above are 10 repeats of the SAME single trial, not 10
independent samples -- the headline per-controller numbers are real and
reproducible, but carry no seed-to-seed variance. `random` (i.i.d. sampling
every call) and `full_tdmpc2` (stochastic MPPI candidate sampling, RNG state
not reset per episode) are the only two controllers for which the 10
episodes genuinely differ from one another. This does not change the
reported comparison's conclusion (frozen Phase 5A TD-MPC2: 0/10 completion
either way), but it is a real limitation being disclosed rather than glossed
over. Section 11 uses genuine `start_index` variation across the same
file-backed reference to avoid repeating this.
