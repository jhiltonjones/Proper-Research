# Phase 5D revision — the bounded RL pilot

Script: `phase5d_structured_prediction/scripts/section15_bounded_rl_pilot.py`
Data: `runs/phase5d_structured_prediction/section15_bounded_rl_pilot.json`,
`runs/phase5d_structured_prediction/value_net_pilot.pt`

## Why this was started

Point 5 of the corrected directive: *"Start the bounded RL pilot only if useful constrained
control is demonstrated. Nominal superiority over the analytical Jacobian is not required."*
Section 14 demonstrated exactly that — the Jacobian-based structured planner (A) produced
clearly better closed-loop return and tracking than the frozen TD-MPC2 checkpoint, the
analytical teacher, and zero-hold, at every one of the 4 matched-horizon decision points
tested. The gate is met under the corrected standard. (It would **not** have been met under
Part B's original, incorrect standard — "the structured predictor must beat the Jacobian" —
since the structured learned predictor never did. That standard has been superseded; see
Section 16.)

## Scope, deliberately bounded

No new policy network, no new world model, no large-scale training campaign. The smallest
thing that tests what RL could add on top of the already-demonstrated-useful planner: a single
small value function, fit by Monte-Carlo return regression (a form of fitted value
iteration/offline RL, not a new control architecture), on rollouts collected **under the
planner already shown to work** (A, the Jacobian-based structured planner, horizon=5, no
teacher-candidate) — not a random or arbitrary behavior policy.

## What was done

Ran planner A, feasibility-gated and identically constrained to every other comparator, from
each of the 4 reproducible lead-in snapshots (ticks 0, 5, 10, 15 of the verified case) to
episode end, recording the physical state (tip position + 6 joint angles + insertion, 10-dim)
and the realized discounted return-to-go at every tick — **106 transitions total across 4
trajectories**. Fit a small 2-hidden-layer (32-unit) MLP by MSE regression against these
Monte-Carlo targets.

## Results

| Check | Result |
|---|---|
| Training MSE | 50.41 → **0.13** (in-sample) |
| In-sample MAE | 0.21 (vs. target std 5.57 — a ~96% reduction from the predict-the-mean baseline) |
| Non-degeneracy (finite-difference sensitivity, 20 random states, 1-std perturbation per dim) | Every one of the 10 state dimensions produces a non-trivial output change (0.22–4.13); output std across a random batch (5.01) is comparable to the target distribution's own std (5.57) — the value function is not a near-constant function |

**The value signal is learnable at this small scale**: a value function fit from only 106
transitions collected under the demonstrated-useful planner drives in-sample error down by
~96% relative to predicting the mean, and the fitted function is genuinely state-dependent, not
degenerate.

## The honest limitation — this is a feasibility check, not a validated RL improvement

106 transitions across **4 correlated trajectories** (one verified case, stepped from 4 points
along the same underlying rollout) is not enough data, and not independent enough data, to
support any generalization claim. There is no genuinely held-out trajectory to test whether
this value function extrapolates to states the behavior policy didn't visit, and no closed-
loop test of whether bootstrapping it into the planner's finite-horizon objective
(return(H=5) + γ^5·V(s_5)) changes action selection or improves performance beyond what the
strictly-finite-horizon planner (A) already achieves on its own. Extending this pilot to a
genuinely validated RL result — independent training episodes/seeds (deliberately out of scope
this round, whose focus per point 1 was establishing one verified, reproducible case first),
a held-out evaluation set, and a closed-loop ablation with vs. without the value bootstrap —
is the natural next-scale step, not attempted here because it would no longer be "bounded."

## Task status

Done (#210, in combination with Section 16's gate write-up below). The bounded pilot was
started, as the corrected gate directed; it shows a value signal is learnable at this scale
from data collected under the one architecture already shown to produce useful control, and it
stops at a disclosed, deliberate limitation rather than overclaiming.
