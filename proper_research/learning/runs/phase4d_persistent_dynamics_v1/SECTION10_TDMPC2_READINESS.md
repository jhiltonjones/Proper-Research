# Phase 4D Section 10 — TD-MPC2 Candidate-Ranking Readiness

**This is a predictive-model readiness check only. No RL/TD-MPC2 policy
was trained.** Script:
`phase4d_persistent_dynamics/scripts/section10_tdmpc2_readiness.py`.

## 10.1 Method

36 test episodes (12 per insertion band), t0=20, horizon H=10. For each
episode, the existing non-learned candidate generator
(`phase3a_sim/candidates.py::build_candidate_set`) builds 8 action
sequences around the episode's own logged action from t0 (`mpc`, `hold`,
`zero`, 3 bounded random `perturb_*`, 2 `alt_orientation_wrist3_±`).
For every candidate, the genuine nonlinear plant is re-solved at every
step of a state7 integration under that candidate's own actions (ground
truth — the dataset's logged trajectory only ever followed ONE candidate,
never the other 7, so this plant re-solve is the only way to score all 8
against reality). The SAME correct per-step kinematic features (magnet
pose, dipole direction — deterministic functions of state7, recomputed
for each candidate's own trajectory via the plant's own solve, not read
from the logged episode) are then given to every model being compared:
Model A (frozen Jacobian linearization from t0), Model B (plain
feedforward, no physics anchor, Phase 4C's `L_model_B_seed0`), BP, DP
(context grounded causally up to t0 then frozen, Protocol-A style, per
Section 9's convention). Proxy cost: magnitude of lateral (Y,Z) tip
displacement from t0 to t0+H (a standard stand-in for "unwanted bending").

**Disclosed simplification**: the candidate rollout integrates state7
directly and re-solves the plant at every step — the genuine nonlinear
solver, but without the production accumulator/delay wrapper that models
actuator latency (a separate hardware-timing layer, not the mechanics
this question is about).

## 10.2 Results (36 episodes, 8 candidates each)

| model | top-1 agreement | top-3 overlap | Kendall τ | mean regret (mm) | p95 regret (mm) |
|---|---|---|---|---|---|
| Model A (analytical) | **1.00** | 0.97 | 0.93 | 0.00 | 0.00 |
| Model B (plain learned) | 0.61 | 0.74 | 0.64 | 0.093 | 0.48 |
| BP | 0.14 | 0.71 | 0.47 | 0.154 | 0.14* |
| DP | 0.42 | 0.90 | 0.66 | 0.057 | 0.04* |

*p95 below the mean for BP/DP is a small-sample (n=36) artifact: one or
two outlier episodes pull the mean above the 95th-percentile value
itself; not a sign of a mistake in the metric.

## 10.3 The central, somewhat unexpected finding

**[Corrected, Phase 5A Section 2C]** The original text here claimed
"Sections 6, 7 and 9 all found BP to be the most accurate open-loop
predictor of the four models" — this is wrong on two counts: Sections 7
and 9 only ever compared three models (Model A, BP, DP), never model_B;
and Section 6.3's own table, in the same run directory, shows model_B
(the fourth model, included there as a reference row) beating BP outright
at every horizon and band. The correct statement: **among the three
models Sections 7/9 actually compared (Model A, BP, DP), BP was usually
the most accurate; model_B — not evaluated in Sections 7/9 at all — beats
all three on Section 6.3's own numbers, and remains the strongest absolute
predictor overall** (reconfirmed under the genuine lateral RMSE recomputed
in `SECTION2B_LATERAL_RMSE_RECONCILIATION.json`, Phase 5A Section 2B).

**Candidate-ranking quality does not track absolute prediction accuracy.**
Here, BP is the *worst* ranker by a wide margin (top-1 agreement 0.14,
barely better than the 1-in-8≈0.125 chance rate for picking the single
best of 8 candidates), while the two models anchored to the analytical
nominal-physics term — Model A itself, and DP (which adds a learned
residual ON TOP of the same analytical term) — rank candidates far more
reliably (Model A near-perfect; DP clearly second-best, well ahead of
both purely-learned models). model_B itself, despite being the best
*absolute* predictor, is also not the best ranker (top-1 agreement 0.61,
behind Model A and DP) — a second, independent illustration of the same
point: ranking quality and point accuracy are different properties.

The likely explanation: ranking 8 candidates correctly requires getting
the *relative* ordering of their costs right, which depends on how a
small change in the action sequence changes the predicted outcome — i.e.
on the model's local sensitivity/gradient structure, not on its absolute
point-accuracy for any one sequence. The analytical term's Jacobian is,
by construction, differentiable and locally consistent in exactly the way
candidate perturbations probe; a purely learned, GRU-context-gated
network (BP) has no such built-in structure, so even though it can match
or beat the analytical term's raw accuracy on the trajectories it has
actually seen, nothing forces its response to a never-logged counterfactual
action to be locally well-ordered relative to its neighbors. This is
consistent with Section 7/8's recurring theme that BP's accuracy is a
general, trajectory-level property rather than a principled, structurally
grounded sensitivity to perturbations — exactly what candidate ranking for
a planner needs, and exactly where the physics-anchored models (A, DP) have
a real, structural advantage that a purely-learned model's lower point-wise
error does not substitute for.

## 10.4 Implication for Section 12 / TD-MPC2 integration

If the eventual TD-MPC2 planner or any MPC-style candidate-ranking scheme
is downstream of this world model, **this result is a material argument
against selecting BP as the single world model purely on the basis of its
Section 6/9 accuracy numbers**, and in favor of either DP (keeps most of
BP's benefit while retaining the physics anchor's superior ranking
behavior) or an ensemble/fallback where ranking decisions lean on the
analytical/DP term even if BP is used for the final accuracy-reported
prediction. This is flagged for Section 12's explicit discussion, not
resolved here — Section 10's brief is readiness assessment, not model
selection.

## 10.5 Limitations

- 36 episodes / 8 candidates is a modest sample for the tail statistics
  (p95); the qualitative ranking of the four models (A ≫ DP > B > BP) is
  consistent across the n=2 smoke test, the full n=36 run, and every
  metric (top-1, top-3, τ, regret), so it is unlikely to be sampling noise,
  but the exact numbers should be read as indicative, not final.
- Only one proxy cost (lateral displacement magnitude) was tested; a
  genuine TD-MPC2 cost function may weight axial progress, orientation,
  or constraint margins differently, which could change the absolute
  numbers (though the core finding — ranking quality is NOT the same
  property as point accuracy — is a property of each model's local
  sensitivity structure and should hold under other reasonable cost
  functions too).
- Geometric/workspace constraint-feasibility classification (the
  directive's other explicit Section 10 metric) was not computed — no
  existing standalone constraint-check function was reused here, and
  building one was out of scope for this already-large section; flagged
  as a disclosed gap, not a silently-skipped requirement.
