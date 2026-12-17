# Phase 5B Section 4 — Full-Horizon Geometric Constraint Checking

Code:
`phase5b_constrained_tdmpc2/models/constraint_checker.py` (`FullHorizonConstraintChecker`, `acceleration_margin`),
`phase5b_constrained_tdmpc2/models/constrained_planner.py` (`ConstrainedMPPIPlanner`).
Tests: `tests/test_constraint_checker.py` (8 tests), `tests/test_constrained_planner.py` (4 tests). All 12 pass.

## 4.1 What changed, and why

Section 2 established the exact, confirmed root cause of every Phase 5A
evaluation failure: the planner's own feasibility check never computed
`tcp_workspace_margin_m` at all (Phase 5A's own docstring already
disclosed this gap), so the magnet could — and did — drift steadily out
of its workspace box over ~30 ticks while the planner reported
`independent_feasibility_passed=True` on every single one of those
ticks.

`FullHorizonConstraintChecker` fixes this by, for every candidate
action **sequence** (not a single action):

1. Independently propagating the real `DelayAccumulator` bookkeeping
   (`c_hist`/`L`) forward — the exact same 2-sample joint delay / undelayed
   insertion convention used by the real environment (`delay_model.py`),
   never the learned latent dynamics.
2. At every horizon stage, computing the **physical** (delay-adjusted)
   joint configuration and insertion, then calling the plant's own
   forward kinematics (`NonlinearFreeSpacePlant.p7_from_state7` — a
   closed-form kinematic transform, confirmed by reading `plant.py`,
   **not** the nonlinear beam-equilibrium solve `plant.solve()` — measured
   at ~0.15ms/call) to get the real magnet/TCP position in the robot
   frame.
3. Enforcing, with real deployed `ActuatorLimits` values: joint/insertion
   box margin, TCP-workspace box margin, raw velocity margin, and a
   **new** command-increment (joint-acceleration) margin —
   `ActuatorLimits.joint_acceleration_limit_rad_s2` is a real, already-
   deployed limit that was **never checked anywhere in the Phase 5A/5B
   learning pipeline before this** (confirmed by grep: `constraints.py`
   only ever had `velocity_margin`, never an acceleration margin).
4. Also checking the **pending delayed-command tail**: commands from the
   last `delay_samples` (=2) ticks of a candidate have not yet become
   physical by the end of its own horizon; the checker evaluates the
   physical states those commands will eventually produce too. A
   dedicated regression test demonstrates this is not vacuous: a 2-tick
   candidate whose own actions never appear in-horizon (due to the
   2-sample lag) is shown to only be properly exercised through the tail.
5. Magnet-exclusion-radius / magnet-Z-workspace margins are **not**
   computed — confirmed by grep that the rectangle plan used throughout
   this environment never sets the `magnet_exclusion`/
   `magnet_exclusion_clearance` metadata those need (only a standalone
   Phase 3F comparison script uses them); same disclosed-inapplicable
   status `constraints.py` itself already states, not silently dropped.

## 4.2 Non-convexity is real here, not a hypothetical caveat

The directive explicitly warns that the mean of individually-feasible
candidates is not necessarily feasible. This was verified directly, not
assumed: a random search over real forward-kinematics evaluations (seed
1, trial 1182) found two joint-offset directions `da`, `db` from the
environment's real initial configuration such that moving by `da` alone
and by `db` alone each land the magnet inside the TCP-workspace box, but
moving by their arithmetic mean `(da+db)/2` lands it **outside** —
confirmed by `test_constraint_checker.py::
test_final_mean_reverification_can_differ_from_individual_feasibility`.
`ConstrainedMPPIPlanner.plan()` therefore always independently
re-verifies the full elite-averaged mean action sequence after the MPPI
loop, and falls back to the best individually-verified feasible
candidate (not the averaged mean) when the mean itself fails.

## 4.3 Disclosed cost/safety tradeoff

Checking the FK-based TCP-workspace margin for every candidate at every
MPPI iteration would cost roughly
`iterations x candidates x (horizon + delay_samples) x ~0.15ms`, which
does not fit the control period at Phase 5A's candidate counts (measured
directly: ~63ms for one full screening pass of 72 candidates over 6
stages). `ConstrainedMPPIPlanner` therefore:

- runs the cheap checks (box, velocity, acceleration — pure arithmetic,
  no FK) on **every** iteration, keeping optimization away from grossly
  infeasible regions throughout, as the directive requires;
- runs the expensive FK-based TCP check once per decision, on the
  **final** iteration's candidate pool (the one that actually produces
  the output);
- always independently re-verifies the final elite-averaged mean
  (all families, including TCP) regardless of iteration.

This is a measured, disclosed scope decision — real end-to-end planner
timing (including this checker) is reported honestly in Section 13, not
assumed favorable here.

## 4.4 Explicit infeasibility handling

If the elite-averaged mean fails re-verification, the planner falls back
to the best individually-feasible candidate from the final iteration's
pool. If **no** candidate in that pool is feasible, it tries an
independently-verified zero/hold action — the directive explicitly warns
a zero command is not automatically feasible when delayed commands
remain outstanding, which this correctly accounts for (the hold candidate
is re-verified through the same full pending-tail check, not assumed
safe). If even the verified zero/hold action is infeasible, the planner
sets `diagnostics["infeasibility_termination"] = True` and still returns
a (zero) action, since an action must be returned, but the flag is
available for the caller/environment to register a genuine infeasibility
termination rather than silently continuing. This exact path is
exercised directly by
`test_constrained_planner.py::test_infeasibility_termination_when_already_unrecoverable`
(an already-unrecoverable starting insertion far past the box).

## 4.5 Recorded diagnostics (every decision)

`num_candidates_proposed`, `num_feasible_final_iter`,
`rejection_reasons_final_iter` (counts by constraint family: box,
velocity, acceleration, tcp_workspace), `min_margin_box`,
`min_margin_tcp`, `min_margin_vel`, `min_margin_accel`, `fallback_used`,
`fallback_reason`, `infeasibility_termination`, `final_selected_margin`.

## 4.6 What this does not (yet) address

This section only replaces the planner's own feasibility layer; it does
not change the reward (Section 5), the fixed-task-vector bug (Section 6),
or retrain a policy under it (Section 9). The environment's own
independent nonlinear violation detection (`FreeSpaceMPCEnv.step()`'s
`termination_reason`) is unchanged and remains the final, separate,
ground-truth check — this planner-level screening is a *prevention*
layer in front of it, not a replacement for it.

## 4.7 Addendum (found during Section 10): candidate generation was not acceleration-aware

Found while preparing Section 10's horizon comparison, not at the time
this section was first written: with the REALISTIC default
`PlannerConfig()` (not the smaller config used in this file's own
regression tests), `plan()` fell back to the verified zero-hold on
EVERY single decision, for every horizon tried. Root cause: candidate
generation (Gaussian sampling + policy-prior rollouts, inherited
UNCHANGED from Phase 5A's `MPPIPlanner` per 4's own opening docstring,
"not what was wrong") has no awareness of the acceleration constraint
this section added to the feasibility CHECK. The feasible band
(+/-0.04 rad/tick) is far narrower than `init_std=0.5`, and 3 MPPI
iterations of elite re-centering did not reliably find it, so
`num_feasible_final_iter` was 0 at essentially every decision,
triggering the zero-hold fallback path every time.

This went undetected by this section's own original tests because they
asserted structural properties (`infeasibility_termination is False`,
margins present) but never asserted the chosen action was non-zero /
not a fallback -- a real test-coverage gap, now fixed.

Fixed with `clip_candidates_to_acceleration_feasible`: after generating
each MPPI iteration's raw candidates, their joint components are
clipped sequentially across the horizon to the nearest acceleration-
feasible delta from the real previous action (same 0.99 safety-factor
pattern as `section9_train_campaign.select_training_action`'s fix,
needed to avoid floating-point boundary rejection). The cost rollout
and elite mean/std update are recomputed from the CLIPPED candidates
(not the pre-clip raw samples), so the optimizer's notion of "best"
candidate is consistent with what is actually checked for feasibility.
Confirmed directly: candidate feasibility at the final iteration went
from 0/216 to ~50-66/216, and the planner now produces genuine,
non-zero actions across consecutive decisions. Two new regression
tests lock this in:
`test_plan_with_default_config_does_not_always_degenerate_to_zero_fallback`
and `test_clip_candidates_to_acceleration_feasible_respects_the_limit`.
Full planner test suite re-run after the fix: 6/6 passing.

This means every number that would have come from Section 11's
controller comparison or Section 13's timing, had they been run against
the PRE-fix planner, would have measured a degenerate always-zero
controller, not the constrained planner the directive actually asked
for. Caught before either section was run.
