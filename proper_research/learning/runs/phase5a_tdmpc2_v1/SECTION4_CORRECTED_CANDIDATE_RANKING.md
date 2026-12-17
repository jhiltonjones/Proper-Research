# Phase 5A Section 4 — Corrected Candidate-Ranking Diagnostic

Script: `phase5a_tdmpc2/scripts/section4_corrected_candidate_ranking.py`.
36 test episodes, t0=20, horizon=15, same 8-candidate generator as Phase
4D Section 10 (`mpc/hold/zero/perturb_0-2/alt_orientation_wrist3_±`).
Two genuine corrections over Section 10: (1) the TRUE and every model's
rollout now goes through the real `DelayAccumulator` (2-step joint delay,
undelayed insertion, correctly seeded by replaying the episode's own
logged actions tick 0..t0-1 so the delay queue isn't silently reset);
(2) cost is now **tracking error against a genuine future reference**
(the episode's own true future tip path, used as the "desired" path) —
summed squared 3D error over the horizon — not lateral displacement
magnitude from the starting point. Independent geometric/actuator
feasibility margins (`constraints.py`, reused unchanged) are checked at
every rollout step. Model C (physics-residual, no persistent context)
is included for the first time — Phase 4D's Section 10 never tested it,
a gap flagged there explicitly.

## 4.1 Was Phase 4D Section 10's concern correct? Yes, confirmed decisively.

| objective | winning candidate, 36/36 episodes |
|---|---|
| OLD (lateral displacement magnitude from t0) | **`zero` wins all 36** |
| NEW (genuine tracking error vs. future reference) | **`mpc` wins all 36** |

Under the old objective, standing still is optimal **by construction**
every single time — confirmed directly, not inferred: lateral
displacement from a fixed starting point is minimized by not moving, and
moving in any direction from rest essentially always creates *some*
nonzero displacement, so `zero`/`hold` trivially dominate. Phase 4D
Section 10's "ranking accuracy" numbers were therefore largely measuring
"does the model also guess zero/hold is best," not real ranking skill —
this materially undercuts that section's conclusions and is the reason
this rerun was needed. Under the corrected tracking objective, `mpc`
(built from the episode's own real action sequence, which was already
tracking some reference reasonably well) wins every time — close to
tautological, since the reference path IS what that action sequence
produced, but a sane, non-degenerate result rather than a trivial one.

## 4.2 Feasibility

0/288 candidate rollouts (36 episodes × 8 candidates) violated the
independent geometric/actuator feasibility margin (`joint_insertion_box_margin`
/ `tcp_workspace_margin_m`, both ≥ 0 throughout). This is a genuine,
checked result, not an assumption — but it only means these particular
8 bounded candidates never approached the limits on this dataset; it is
not evidence that infeasibility cannot occur for a real planner's wider
candidate distribution.

## 4.3 Ranking results, low- vs. high-motion split

30 of 36 episodes are "low-motion" (true h=15 reference displacement
< 3mm) — in these, **every genuine tracking-cost regret is exactly
0.0** for model_A/model_C/BP/DP (model_B's is tiny but nonzero): when the
reference barely moves, almost any candidate tracks it adequately, so
this subset is nearly as uninformative as the old all-zero-wins result,
for a different reason. The 6 "high-motion" episodes are where the
ranking task is actually hard and informative:

| model | all 36: top-1 / τ | high-motion (n=6): top-1 / τ |
|---|---|---|
| Model A (analytical, episode-start frozen Jacobian) | 0.833 / 0.814 | **0.000** / 0.190 |
| model_B (plain learned) | 0.806 / 0.678 | 0.167 / 0.774 |
| **model_C** (physics-residual, no persistent context) | **0.917** / 0.808 | **0.500** / 0.714 |
| BP (persistent, fully learned) | 0.889 / 0.728 | 0.333 / 0.750 |
| DP (persistent, physics-residual) | 0.889 / 0.743 | 0.333 / 0.667 |

## 4.4 This reverses Phase 4D Section 10's ranking conclusion

Section 10 (uncorrected objective) found Model A near-perfect and BP the
worst ranker, concluding the physics anchor — not the persistent context
— was what drove good ranking. **Under the corrected, non-degenerate
objective, the opposite pattern emerges in the informative (high-motion)
subset: Model A's ranking collapses to 0% top-1 agreement, while every
learned model (model_B, model_C, BP, DP) does meaningfully better, with
model_C — a physics-residual model with no persistent context at all —
now the best ranker overall (0.917 all-episode top-1, 0.500 high-motion
top-1).** This makes physical sense in hindsight: Model A is a single
frozen Jacobian linearization from episode-start; it should be expected
to degrade precisely in the genuinely large-motion cases where the true
dynamics depart most from that linear approximation — exactly where a
learned nonlinear residual (model_C/BP/DP) has room to help, and exactly
the regime the old, degenerate objective never actually tested (every
episode's ranking task was trivially solved by "pick zero" regardless of
motion level). **Phase 4D Section 12's manifest, which cited Section
10's ranking finding as part of its model-selection reasoning, should be
read with this correction in mind**: the claim that "physics anchoring,
not persistent context, drives reliable candidate ranking" is not
supported once the degenerate objective is fixed — if anything, this
small, bounded rerun points the other way (model_C, BP, DP all beat
Model A in the cases that matter), though with only 6 high-motion
episodes this is a modest-confidence signal, not a reversal to be taken
as final.

## 4.5 Scope and limitations (bounded diagnostic, not a new campaign)

- 36 episodes, single seed per model, one specific low-motion threshold
  (3mm) chosen for this report — not tuned or validated independently.
- The "desired path" is the episode's own real future continuation, a
  convenient and defensible choice but not an independently specified
  reference trajectory; Section 11 (curriculum) will use genuinely
  independent reference paths.
- Per the directive's own instruction, this is treated as a bounded
  baseline and diagnostic — it does not block proceeding to Section 5's
  environment work, and no further ranking experiments were run beyond
  what is reported here.
