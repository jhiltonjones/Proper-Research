# Phase 5D — revised decision manifest (response to the 5-point correction)

This supersedes, where noted, the conclusions in `SECTION8_RL_GATE_DECISION.md` and
`SECTION10_DELIVERABLES_AND_DECISION_MANIFEST.md`. Nothing is deleted; both are kept with
dated append-only corrections, per the project's convention. This section is the single place
that answers the 5-point correction directly.

## 1. "Restore the previously verified fixed-target case... Check repeatability and apply
identical constraints to the teacher and comparators."

Done. `SECTION11_REPEATABLE_SNAPSHOT_AND_UNIFORM_CONSTRAINTS.md`. The complete environment
state (`GuidewireTrackingEnv.save_state()` — env state, delay queue, reward history, task) for
the fixed-target-regulation case at seed=0 is pickled to disk once
(`fixed_target_case_verified_snapshot.pkl`) and restored directly, replacing the earlier
seed-replay approach that Section 7's own investigation had found non-reproducible across
processes for several specific episodes. Repeatability verified bit-for-bit, both within one
process and across two independent process invocations. Every comparator in the closed-loop
re-run, including the analytical teacher, is now wrapped in the identical feasibility
re-verification and zero-hold fallback (`feasibility_wrapper.feasibility_gated_action`) —
the previous unwrapped teacher's 0% feasible-action rate in Section 7 is now understood to
have been an artifact of that asymmetry, not a property of the teacher's planning itself.

## 2. "Profile the structured planner and explain the seconds-long decision time before
reducing its horizon further."

Done. `SECTION12_PLANNER_PROFILING.md`. cProfile + direct re-timing conclusively identified the
cause: the optional teacher-candidate added to the structured/Jacobian planners' CEM pool
(`get_teacher_sequence`, which calls the teacher's own nonlinear quasi-static energy-
minimization solve H times per planning call) accounted for ~99% of decision latency (13.96s
of 17.88s profiled; 12.77s vs. 0.078s with/without, at identical horizon=5). This fully
explains the earlier anomalous 32-minute single-episode runtime (configuration-dependent
nonlinear-solver cost, compounded over ~165 calls/episode) without needing horizon or sample-
count reduction at all. The earlier horizon cut (5→3) is now understood to have been
unnecessary; the teacher-candidate was dropped from the CEM pool instead, and horizon=5 is
used throughout the revised work.

## 3. "Run the small-dataset fitting and displacement-sensitivity checks. Then compare
one-step and multi-step training using the same architecture and data."

Done. `SECTION13_DIAGNOSTICS_AND_MULTISTEP_TRAINING.md`. The architecture/pipeline can overfit
a small subset (16 points, 3000 epochs → 0.0069mm train MAE), ruling out a pipeline bug as the
explanation for Section 4's negative result. The trained model is not output-degenerate
(responds to its inputs) but is ~400–1000x more sensitive to magnet dipole direction than to
magnet position — physically the wrong primary signal for an action's effect on tip
displacement, and a plausible mechanism for the model's weak ranking/prediction performance
elsewhere. Multi-step curriculum training (K=1,3,5,10,15), tested directly rather than assumed
away, made the same architecture **dramatically worse** at every metric (one-step MAE 9.6x
worse; multi-step open-loop error 14–29x worse at every lead time) — confirming, by test, that
the original directive's caution about assuming multi-step training helps was warranted for
this specific memoryless, FK-anchored design.

## 4. "Repeat prediction, feasible-candidate ranking and closed-loop control at matched
horizons. Keep the analytical predictor as the reference."

Prediction (Sections 4 and 13) and ranking (Section 6) were already run at horizon=5
(matching the frozen checkpoint's own planning horizon) using fresh, independent episodes with
no RNG-replay dependency — not affected by the reproducibility issue point 1 addresses, so not
rebuilt. Closed-loop control (Section 14) was rebuilt entirely at the matched horizon=5, on the
verified reproducible snapshot, with every comparator — including the analytical predictor,
kept throughout as the reference — held to identical feasibility constraints. All three stages
now report at the same horizon, closing the methodological gap between Section 6 (H=5/15) and
the original Section 7 (forced to H=3).

**The result materially changed the picture.** Properly constrained and matched, the
Jacobian-based structured planner (A) clearly outperformed the frozen TD-MPC2 checkpoint, the
wrapped analytical teacher, and zero-hold at every decision point tested — a genuinely
positive, reproducible demonstration of useful control that the earlier, under-constrained
Section 7 comparison (all controllers statistically indistinguishable) did not show. The
learned structured predictor (B) did not show this advantage, consistent with its weaker
prediction and ranking performance.

## 5. "Start the bounded RL pilot only if useful constrained control is demonstrated. Nominal
superiority over the analytical Jacobian is not required."

**The gate, under this corrected standard, is met** — not by the learned structured predictor,
but by the explicit, audited, constrained-planning architecture driven by the analytical
Jacobian. This replaces Part B's gate decision, which had incorrectly required the structured
model specifically to beat the Jacobian (see the dated correction appended to
`SECTION8_RL_GATE_DECISION.md`). A bounded RL pilot was started per `SECTION15_BOUNDED_RL_
PILOT.md`: a single small value function, fit by Monte-Carlo regression on data collected
under the demonstrated-useful planner (not a new policy or world model, no large-scale
training). It showed a value signal is learnable at this small scale (96% in-sample error
reduction vs. predict-the-mean, non-degenerate state-sensitivity) but — honestly disclosed,
not glossed over — 106 transitions across 4 correlated (not independent) trajectories is not
enough to support any claim that this value function generalizes or that bootstrapping it into
the planner would improve closed-loop performance. That remains the natural next-scale step,
explicitly out of scope for a pilot bounded enough to fit within this correction's remit.

## Bottom line

The structured, explicit-kinematics predictor itself still does not earn its place over the
simpler analytical Jacobian — that finding survives this entire round of corrections unchanged
and is now better-evidenced (Section 13's sensitivity/multi-step diagnostics), not merely
asserted. What changed is the gate: useful constrained control is not the same question as
"does the new learned predictor beat the old analytical one," and under the corrected
standard, this phase's own planning architecture — not the new predictor — is what
demonstrated it, which is what justified starting (not completing) the bounded RL pilot.

## Architecture naming, unchanged from the original directive's requirement

This phase's new work is **structured model-based planning with constrained predictive
control**, evaluated here specifically in its analytical-Jacobian-driven form (variant A) and
its learned-structured-predictor form (variant B) — never "unchanged TD-MPC2," which remains
the separate, frozen comparison checkpoint throughout.
