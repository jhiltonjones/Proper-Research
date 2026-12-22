# Phase 5D Section 7 — structured controller closed-loop evaluation (no RL)

Script: `phase5d_structured_prediction/scripts/section7_closed_loop.py`
Data: `runs/phase5d_structured_prediction/section7_closed_loop.json`

## 7.1 Method and a mid-flight compute correction

Five controllers run closed-loop on 4 **held-out initial conditions** (episode ids 200, 201,
203, 205 — chosen under an RNG seed, 999, independent of Section 4's generation seed 12345, and
all ≥60, entirely outside Section 4's 60-episode generation; see the reproducibility caveat
appended to `SECTION4_DATA_AND_TRAINING.md` for why Section 4's own literal `test_episode_ids`
could not be exactly replayed in a fresh process):

1. **frozen_tdmpc2** — the preserved Phase 5C checkpoint through its own unmodified
   `ConstrainedMPPIPlanner` (horizon 5, its own original configuration, never retrained or
   retuned here).
2. **structured_planner_B** — `StructuredMPPIPlanner` (Section 7, new) with the Phase 5D
   structured learned predictor + the explicit V2 objective.
3. **structured_planner_A_jacobian** — the same planner with the analytical Jacobian predictor
   instead of the learned model (isolates what learning adds over simple linearization).
4. **analytical_teacher** — the existing teacher baseline, un-wrapped, acting directly.
5. **zero_hold** — the trivial baseline.

**A genuine compute problem was found and fixed during this run, not hidden**: an initial
full-scale attempt (horizon 5, 16 samples, 2 CEM iterations, 8 episodes) measured 258s per
structured-planner episode on one held-out episode (id 59) but **1901s (~32 minutes)** on
another (id 200) — a ~7x difference for the identical configuration, traced (via direct
profiling) to real, episode-dependent variation in how many candidates the CEM loop evaluates
combined with per-candidate FK/IK cost, not a bug. The structured/Jacobian planners' horizon
and CEM budget were reduced (horizon 5→3, samples 16→8, iterations 2→1) and the held-out set
cut from 8 to 4 episodes to keep this phase's compute genuinely bounded, as the directive
requires; the frozen TD-MPC2 checkpoint's own planning horizon (5) was left unchanged, since it
is the preserved comparison and was not to be retuned.

## 7.2 Closed-loop return and tracking error

| Controller | Mean discounted return (90% CI, n=4 episodes) | Mean tracking error (mm) |
|---|---|---|
| frozen_tdmpc2 | −30.43 (−34.24, −26.47) | ~32.4 (per-episode: 32.4/21.4/43.5/…) |
| structured_planner_B | −29.76 (−33.00, −24.49) | ~30.9 |
| structured_planner_A (Jacobian) | −29.24 (−32.92, −23.31) | ~34.5 |
| analytical_teacher | −29.37 (−32.50, −23.53) | ~30.4 |
| zero_hold | −29.93 (−32.38, −25.65) | ~32.4 |

At n=4 independent episodes, all five controllers are **statistically indistinguishable** —
the confidence intervals overlap almost entirely. No controller, including the structured
planner, demonstrates a closed-loop advantage over the others at this sample size; this is
reported as the genuinely inconclusive result it is, not oversold in either direction.

## 7.3 Early termination and fallback usage

`frozen_tdmpc2` terminated early (`solver_failure`) on 1 of 4 held-out episodes (id 200, at
tick 29/33) and used its own fallback chain on **every single tick** of a different episode
(id 203) — its trained actor's proposal was essentially never directly verifiable-feasible on
that particular held-out start, and the planner's fallback machinery carried the whole episode
instead. Neither structured planner (B or A) nor the teacher nor zero-hold terminated early or
used a fallback on any episode. This is a real, disclosable finding about the preserved frozen
checkpoint's generalization to initial conditions outside wherever it was originally
calibrated/trained — not a claim that the structured planners are more "robust" in general,
since they operate the explicit V2 objective and real feasibility checker identically at every
tick regardless of initial condition, by construction, rather than depending on a trained
policy's own coverage.

## 7.4 Feasibility of the applied action — two different findings, not one

`fraction_all_applied_actions_feasible` (an independent post-hoc check, separate from each
controller's own internal verification) was 1.0 for frozen_tdmpc2 and zero_hold, but only 0.25
for structured_planner_B/A and **0.0 for analytical_teacher**. Inspecting the actual margin
values shows these are two unrelated findings:

- **structured_planner_B/A's "infeasible" ticks are a floating-point boundary artifact, not a
  real violation.** Every flagged tick has `margin_vel` in the range **−1.5e-9 to −9.5e-11** —
  several orders of magnitude below any physically meaningful tolerance. The CEM candidates are
  clipped to exactly the velocity limit boundary, and floating-point representation occasionally
  lands a hair past it on re-check. No actual over-speed command was ever applied.
- **analytical_teacher's infeasibility is real.** Every episode shows a genuine acceleration
  margin violation (−0.10 to −0.19, i.e. 10–19% over the acceleration limit) at tick 0, and
  episode 203 shows 24 of its ~33 ticks violating the acceleration margin, some substantially.
  This is expected and instructive, not a flaw in this evaluation: `analytical_teacher` here is
  run **unwrapped** — its raw candidate, with no independent feasibility re-verification or
  fallback — exactly the comparison needed to show *why* every other controller in this project
  (the frozen planner, and both structured planners here) always wraps its candidate selection
  in exactly that re-verification-and-fallback step before acting. The bare teacher is a
  reasonable predictor/ranker (Sections 4/6) but not, by itself, a safe controller.

## Task status

Task #202 complete. Proceeding to §9 (timing profile) and §10 (deliverables + decision
manifest). §8 (the gated RL pilot) was already written up and decided against in
`SECTION8_RL_GATE_DECISION.md`, based on §4/§5/§6's evidence; this section's closed-loop
results (all controllers statistically indistinguishable at n=4) do not surface any new
evidence that would reopen that gate.
