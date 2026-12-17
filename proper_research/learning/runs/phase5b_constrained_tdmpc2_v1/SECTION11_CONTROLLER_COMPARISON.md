# Section 11 — Expanded controller comparison (7 controllers)

## 11.1 Setup

7 controllers, identical conditions, on the SAME file-backed default
rectangle reference used throughout this campaign:

1. `zero` — always outputs the zero action
2. `random` — i.i.d. `env.action_space.sample()` every tick
3. `analytical_linearized_mpc` — re-linearizes the real nonlinear plant about
   the true current state every decision (Phase 5A baseline #2)
4. `model_b_predictive` — Phase 4's strongest learned one-step predictor,
   used as a memoryless predictive controller (Phase 5A baseline #3)
5. `policy_prior_alone` — the trained TD-MPC2 actor acting alone, no planning
   ("trained actor alone", Phase 5A baseline #4)
6. `constrained_tdmpc2` — **Section 4/10's full constrained planner (new in
   Phase 5B)**, `world_model_pilot_seed1_pretrained.pt`, default
   `PlannerConfig` (horizon=4, the best horizon found in Section 10)
7. `scheduled_analytical_mpc` — **new in Phase 5B**: wraps
   `FreeSpaceMPCEnv.analytical_default_action`, the REAL, currently-deployed
   `AnalyticalDelayAwareMPC` driven by an offline Jacobian schedule
   (`DEFAULT_SCHEDULE_CACHE`) built for this exact reference

Genuinely distinct conditions (directive's requirement, and fixing the
non-independence limitation found and disclosed in Section 3.9 /
Section 10.1): 10 episodes per controller, each starting at a DIFFERENT
`start_index` evenly spread across the reference's 213-sample length
(`[0, 18, 36, 54, 72, 90, 108, 126, 144, 162]`), each run for a fixed 50-tick
segment. This gives genuinely different starting insertion depths and
target positions per episode, not 10 repeats of the same trial. Held out
from training: Section 9's training campaign used only the Section 8
curriculum's synthetic target references, never this file-backed rectangle
reference at all — so every number below is on data the learned controllers
(`policy_prior_alone`, `constrained_tdmpc2`) never trained on.

Completion criterion for this shorter, bounded setup: `tracking_success` =
survived the full 50-tick segment with no constraint violation AND the
final-20%-of-segment mean tracking error ≤ 8.0mm (same threshold as Section
3). `failure_inclusive_score_mm` = mean tracking error over the whole
segment if survived, else a fixed 200.0mm failure cost (same convention as
Section 3) — no controller triggered the failure cost here (0 crashes, 0
violations, 10/10 survival for all 7).

## 11.2 Disclosed information advantages

| Controller | Information advantage |
|---|---|
| zero | none |
| random | none |
| analytical_linearized_mpc | **Privileged**: re-linearizes the real nonlinear plant about the true current state every decision — not available to any learned controller |
| model_b_predictive | trained offline on privileged simulation data, but uses only observation-equivalent inputs at inference |
| policy_prior_alone | none beyond what the RL agent itself observes |
| constrained_tdmpc2 | none beyond what the RL agent itself observes, plus the same real `DelayAccumulator` state used only for feasibility screening (never for cost/reward) |
| scheduled_analytical_mpc | **Largest advantage of any controller here**: driven by an offline Jacobian schedule built with knowledge of the real plant AND the specific reference trajectory it is then evaluated against. This is the real, currently-deployed component-B baseline — not a fair comparison point for what a learned controller could achieve |

## 11.3 Results

| Controller | Survival | Tracking success | Mean track err (survived, mm) | Failure-inclusive score (mm) |
|---|---|---|---|---|
| zero | 1.00 | 0.80 | 4.64 | 4.64 |
| random | 1.00 | 0.50 | 5.28 | 5.28 |
| analytical_linearized_mpc | 1.00 | 0.80 | 4.24 | 4.24 |
| model_b_predictive | 1.00 | 0.20 | 5.44 | 5.44 |
| policy_prior_alone | 1.00 | 0.40 | 8.94 | 8.94 |
| **constrained_tdmpc2** | 1.00 | 0.30 | 6.10 | 6.10 |
| scheduled_analytical_mpc | 1.00 | 1.00 | 0.20 | 0.20 |

All 7 controllers survived every episode with zero constraint violations and
zero crashes — the Section 4 constrained planner's feasibility screening
(after the acceleration-awareness fix in §4.7) held up across all 10
genuinely different starting conditions.

## 11.4 The honest, negative finding

**`constrained_tdmpc2` (score 6.10mm, tracking success 0.30) is worse than
`random` action selection (score 5.28mm, tracking success 0.50) on this
genuinely held-out evaluation, and both are worse than simply doing nothing
(`zero`: score 4.64mm, tracking success 0.80).** `policy_prior_alone` (the
raw trained actor with no planning at all) is worse still — the single worst
score of any of the 7 controllers (8.94mm, tracking success 0.40, though not
the single worst success rate).

This is a direct, disclosed negative result after the full Section 4–9
correction campaign: planner feasibility screening (Section 4), reward audit
(Section 5), fixed predictive reference tracking (Section 6), reconciled
pretraining (Section 7), skill-based curriculum (Section 8), and an extended
multi-seed training campaign (Section 9) did NOT produce a controller that
outperforms acting randomly, let alone outperforms doing nothing, on this
specific held-out, genuinely-varied test distribution. Section 9.8 already
found "no consistent pretraining advantage" across seeds at its tested
budget; this section adds a sharper, independent finding: even the single
best-available checkpoint selected by that section's own criterion does not
clear the bar set by `random`.

A plausible, partial explanation for why `zero` and `analytical_linearized_mpc`
do comparatively well here: with a 50-tick (5-second) segment starting at an
arbitrary point along a reference that moves slowly relative to that window,
the tip may already be close to where the reference will be several seconds
later, making "do nothing" or "small, locally-correct linearized corrections"
a strong policy by construction of the task's own short timescale — this is
the same "stationary-but-surviving must not count as success" risk the
directive warned about in Section 3, now showing up in a different guise:
not as a reward-hacking failure mode, but as a property of this specific
short-segment evaluation design that happens to favor low-effort controllers.
This is named as a limitation of THIS evaluation's design, not swept under
the rug — a longer-segment or larger-motion-required evaluation might change
which controllers look strong, and that was not tested here (out of this
bounded campaign's remaining scope).

As expected given its information advantage, `scheduled_analytical_mpc`
dominates every other controller by a wide margin (0.20mm vs. the next-best
4.24mm) — consistent with it being the real, deployed, schedule-privileged
baseline rather than a fair comparison point (§11.2).

## 11.5 Comparison against Section 3's earlier numbers

Section 3 evaluated the FROZEN Phase 5A checkpoint over the FULL 212-tick
task (single repeated trial, not genuinely varied — see its own §3.9
addendum) and found 0/10 full-task completion for `full_tdmpc2`
(unconstrained planner) against 10/10 for `analytical_linearized_mpc`. This
section evaluates a DIFFERENT checkpoint (`world_model_pilot_seed1_pretrained.pt`,
post-Section-9-training) with a DIFFERENT controller (`constrained_tdmpc2`,
the Section 4 constrained planner) over SHORTER, genuinely-varied segments —
the two are not directly comparable number-for-number, but the qualitative
conclusion is consistent across both: **no evaluation in this entire Phase
5B campaign has shown the learned TD-MPC2 system (in either its Phase 5A
unconstrained or Phase 5B constrained form) outperforming the
privileged/analytical baselines**, and this section additionally shows it
does not even reliably outperform `random`.

## 11.6 What this does not resolve

This section does not retrain under a longer evaluation horizon, does not
try additional seeds/checkpoints beyond the one Section 9.10 already
selected, and does not change the reward/curriculum further — all of that
is out of this bounded campaign's remaining scope (Sections 12–15). The
finding here is reported as-is, including its negative result, per the
directive's explicit instruction to report negative findings rather than
omit or soften them.
