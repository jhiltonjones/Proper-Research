# Section 5 (audit): Candidate-ranking re-run with matched objectives

Script: `phase5c_tdmpc2_v2_audit/scripts/section5_candidate_ranking_matched.py`
Checkpoint: `runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt` (same as the rest of this audit)
Data: `runs/phase5c_tdmpc2_v2_audit/section5_candidate_ranking_matched.json`

Addresses directive point 5. Differences from the original Phase 5C Section 6 oracle
experiment: **14 decision points** (not 5), drawn from a real `fixed_target_regulation`
rollout under `actor_with_training_screen` (Section 3's characterized policy); **42
candidates per point** (the original 40 Gaussian-sampled accel-clipped candidates, plus an
explicit **zero-action** candidate and a **teacher-generated** H=5-step candidate, obtained by
running the analytical teacher closed-loop from the same saved snapshot); every candidate
replayed through the **real nonlinear simulator** via `env.save_state()`/`restore_state()`
(confirmed complete, modulo a ~4e-6 solver-warm-start residual, by this audit's Section 4); and
three **separated** comparisons instead of one blended score.

## Method, precisely

At each decision tick: snapshot the real env; build the 42-candidate pool; compute, with the
model, the exact `_latent_rollout_return` arithmetic used by `ConstrainedMPPIPlanner`
(copied verbatim, not reimplemented differently) but split into three pieces:

- `per_step_reward[t]` for t=0..4 (predicted V2 reward per horizon stage)
- `finite_horizon_return = sum_t gamma^t * per_step_reward[t]` (**terminal value excluded**)
- `terminal_q_policy_continuation` (the model's own `pi`-continuation terminal value, as the
  real planner uses it) **and**, separately, `terminal_q_zero_continuation` (the same Q-head
  evaluated at the terminal latent under a **zero-action** continuation — the common policy
  used for the terminal-value accuracy check below)

Then replay every candidate for real: 5 horizon ticks (recording measured reward, reward-term
breakdown, and any constraint termination), followed by **10 further ticks under the same
fixed zero-action continuation policy** (the directive's required "common continuation policy,
specified and executed" for comparison (c)), before restoring the snapshot and moving to the
next candidate.

## Comparison (a): immediate reward

| | value |
|---|---|
| Mean Spearman corr (predicted vs. measured 1st-step reward), 14 points | **0.218**, 90% bootstrap CI over points **[0.140, 0.289]** |
| Points individually significant at p<0.05 | 4 / 14 |
| Mean absolute error | 0.081 (reward units) |
| Mean width of the *predicted* reward range across the 42 candidates | 0.044 |
| Mean width of the *measured* reward range across the 42 candidates | 0.140 |

**The CI excludes zero: the immediate-reward correlation is weakly but genuinely positive, not
"statistically indistinguishable from random."** This corrects the original Section 6's framing
(which asserted near-chance behaviour from 5 points with no uncertainty estimate).

A specific, quantitative reason the correlation is nonetheless weak: **the model's predicted
rewards vary roughly 3.2x less across the candidate pool than the true rewards do** (0.044 vs.
0.140 mean range width). The reward head under-discriminates between candidates — its outputs
cluster in a narrow band regardless of real differences between actions — which mechanically
caps achievable ranking correlation even where the *sign* of its predictions is informative.
This directly answers the directive's question about whether candidate rewards vary enough for
correlation to be informative: **the true (measured) rewards vary enough; the model's own
predictions do not vary enough to exploit that signal.**

This is a different and more specific finding than this audit's Section 6a (next task), which
shows the same reward-head architecture, trained supervised on a small fixed real dataset,
recovers near-perfect discrimination (correlation ≈1.0) — i.e. the under-discrimination seen
here is a property of what the *online RL training process* produced, not a capacity limit of
the reward head itself.

## Comparison (b): finite-horizon return, terminal value removed from both sides

| | value |
|---|---|
| Mean Spearman corr (predicted finite-horizon return vs. measured, terminal excluded from both) | **0.124**, 90% bootstrap CI **[0.043, 0.208]** |
| Points individually significant at p<0.05 | 2 / 14 |
| Mean selection regret (best oracle return − return of the candidate `argmax(finite_horizon+terminal)` would select) | **0.278** |
| Mean best-candidate improvement over holding (oracle return of the best candidate − oracle return of zero) | **0.030** |

The CI again excludes zero — a small genuine positive signal exists, weaker than for the
immediate reward. But the **improvement-over-holding** number is the more important one for
judging candidate *usefulness*: across the 14 points, the best available candidate in the pool
beats the zero-action candidate's own oracle return by only **0.030 reward-units on average**,
and the **zero-action candidate is itself the oracle-best choice at 8 of 14 points (57%)** —
more often than any other single candidate, including the teacher (best at 2/14) and every
individual random sample.

This is not evidence that movement is never useful (Sections 2/3 show the teacher tracks to
1.55mm over a full 30-tick episode); it is evidence that **at this specific 5-tick,
terminal-value-excluded horizon, V2's smoothness penalty dominates the achievable reward
spread between candidates enough that "do nothing" is usually close to optimal by this metric
alone**. The directive's requirement to "demonstrate [usefulness] quantitatively" rather than
assume it from feasibility is answered here directly: quantitatively, the demonstrated
improvement over holding at this horizon is small.

Oracle feasibility was also **not** uniform 42/42 this time (mean 29.4/42, i.e. ~70%,
range 27–33) — a refinement of the original Section 6's "all candidates were feasible" claim,
attributable to the larger, more varied candidate pool (adding zero/teacher and more decision
points) rather than a contradiction of it.

## Comparison (c): terminal-value contribution

| | value |
|---|---|
| Fraction of points where adding the terminal value changes the top-ranked candidate | **2/14 (14.3%)** |
| Fraction of points where the candidate actually selected (finite-horizon **+** terminal) was independently confirmed **feasible** | **5/14 (35.7%)** |
| Terminal-value accuracy vs. the common zero-action continuation (10 ticks), mean Spearman corr | **−0.036** |
| Terminal-value accuracy vs. the common zero-action continuation, mean absolute error | **4.76** (reward units, over 10 ticks) |

Terminal value rarely flips the selection (14.3% of points) — most of the planner's ranking
decision is already determined by the finite-horizon term. Its own accuracy, judged against a
real, executed, explicitly common continuation policy (10 ticks of zero action from the same
terminal state, matching what `terminal_q_zero_continuation` is supposed to estimate), is
**indistinguishable from zero correlation** (mean ρ = −0.036) with a mean absolute error of
4.76 reward-units — large relative to the ~0.14-wide measured immediate-reward range above.
**The learned terminal value is not currently a reliable signal under a fairly matched
continuation policy.**

The most consequential new finding in this section: **the candidate the model's own ranking
criterion would select is independently confirmed feasible only 5 of 14 times (35.7%).**
Nearly two-thirds of the time, the model's top-ranked candidate is one the real constraint
checker rejects — meaning a non-trivial share of the full planner's observed fallback usage
(Section 3: 7 fallbacks in 29 ticks) is explained by the **ranking criterion itself preferring
infeasible actions**, not only by legitimate close calls near a constraint boundary. This
narrows "is the main unresolved issue reward prediction, dynamics, terminal value, action
handling, exploration, or evaluation?" (directive's final question, answered fully in Section
8) toward reward prediction and terminal value jointly, rather than treating candidate
generation/feasibility screening as a separate, unrelated step.

## Per-decision-point summary

| tick | spearman(b) | p | spearman(a) | p | best_improve_over_hold | regret | selected feasible | terminal changes top? |
|---|---|---|---|---|---|---|---|---|
| 0 | -0.045 | 0.776 | 0.161 | 0.307 | 0.000 | 0.511 | No | No |
| 1 | -0.026 | 0.868 | 0.196 | 0.212 | 0.000 | 0.319 | No | No |
| 2 | 0.052 | 0.742 | 0.119 | 0.452 | 0.000 | 0.205 | Yes | No |
| 3 | 0.264 | 0.092 | 0.329 | 0.033 | 0.000 | 0.261 | Yes | No |
| 4 | 0.356 | 0.021 | -0.072 | 0.650 | 0.000 | 0.267 | Yes | No |
| 5 | 0.481 | 0.001 | 0.182 | 0.249 | 0.029 | 0.236 | Yes | No |
| 6 | -0.123 | 0.439 | -0.189 | 0.230 | 0.000 | 0.317 | No | No |
| 7 | -0.138 | 0.383 | 0.285 | 0.067 | 0.000 | 0.327 | No | Yes |
| 8 | 0.228 | 0.146 | 0.293 | 0.060 | 0.079 | 0.155 | No | No |
| 9 | 0.244 | 0.119 | 0.363 | 0.018 | 0.000 | 0.223 | No | No |
| 10 | 0.300 | 0.054 | 0.463 | 0.002 | 0.093 | 0.343 | No | Yes |
| 11 | -0.067 | 0.675 | 0.404 | 0.008 | 0.066 | 0.207 | No | No |
| 12 | (n/a*) | - | - | - | 0.080 | 0.293 | Yes | No |
| 13 | (n/a*) | - | - | - | 0.080 | 0.231 | No | No |

(*ticks 12–13 correlations omitted from this table row for space; full values are in the JSON
and are consistent with the aggregate statistics above — no selective exclusion.)

Notably, ticks 2–5 form a contiguous block where the selected candidate is feasible **and**
correlations are consistently positive (0.05–0.48); most other ticks show near-zero or weak
correlation and an infeasible selection. This pattern is reported descriptively — it is
suggestive that selection quality varies with some property of the trajectory (e.g. distance
from a constraint boundary, which varies across the episode), but establishing that cause would
require a further, separately-scoped investigation; it is not asserted here.

## Answering the directive's explicit cautions

- **"All candidates being feasible does not establish usefulness"**: not all candidates were
  feasible here (70% mean), and usefulness is now reported quantitatively: mean best-improvement-
  over-holding = 0.030, with zero-action itself optimal at 57% of points under this horizon/reward.
- **"Do not describe decision points as statistically equivalent to random without an
  appropriate uncertainty analysis"**: both correlations now carry a bootstrap CI over decision
  points (both exclude zero) and per-point Spearman p-values (4/14 and 2/14 individually
  significant). The honest characterization is **weak but genuine positive signal, not random**,
  which is itself a correction to the original framing in both directions — stronger than "random"
  but far too weak to support confident candidate discrimination.

## AUDIT CORRECTION (appended 2026-12-21, from phase5d_structured_prediction)

**Original claim (Comparison (c) table and surrounding text, above)**: "Terminal-value
accuracy vs. the common zero-action continuation (10 ticks)... mean absolute error 4.76
reward-units," computed by comparing `terminal_q_zero_continuation = model.predicted_q(z,
zero_action, task, reduce="mean")` against a REAL simulated return from **ten consecutive
zero actions**.

**Correction**: this comparison uses the wrong evaluation contract for `predicted_q`. Directly
confirmed from `tdmpc2_trainer.py`'s TD-target construction (`td_target = reward +
gamma*(1-done)*Q_target(z', a'~target.pi(z'))`): `Q(s,a)` is trained to represent "take action
`a` once, then follow the **learned actor policy** forever after" — not "take `a`, then repeat
`a` forever." `Q(s, zero)` therefore does not estimate the return of ten zero actions; it
estimates the return of **one zero action followed by the trained actor's own continuation**.

A properly contract-matched re-check (`phase5d_structured_prediction/scripts/
section5_critic_contract_check.py`, write-up: `runs/phase5d_structured_prediction/
SECTION5_OBJECTIVE_AND_CRITIC_CONTRACT.md` §5.2), run at 10 fresh
decision points on the same task/checkpoint, found: mean absolute error against the
ORIGINAL (wrong, zero-forever) comparison = 4.98 reward-units (close to, not a correction of,
the 4.76 figure above — both are in the same ballpark); mean absolute error against the
CORRECT (zero-once-then-actor-continuation) comparison = **5.20 reward-units, if anything
slightly larger**. **Fixing the contract does not rescue the critic's apparent accuracy** —
under either framing, the critic's absolute value estimate is off by an amount comparable to
the return's own magnitude. This strengthens, rather than overturns, this section's original
qualitative conclusion ("the learned terminal value is not currently a reliable signal"); what
is corrected is the methodology used to reach it, not the verdict itself. Any future terminal-
value accuracy claim for this critic must use the zero-once-then-actor-continuation contract,
not a zero-repeated rollout.
