# Phase 5D Section 6 — matched candidate-ranking experiment (A/B/C), horizons 5 and 15

Script: `phase5d_structured_prediction/scripts/section6_matched_ranking.py`
Data: `runs/phase5d_structured_prediction/section6_matched_ranking.json`

## 6.1 Method

10 **independent episodes** (fresh `env.reset(seed=1000+ep)` each, 0–3 ticks of varied
lead-in under the frozen actor) — not adjacent ticks of one rollout. This directly corrects
this project's own earlier practice: the Phase 5C audit's Section 5 drew its 14 decision
points from adjacent ticks of a handful of rollouts and treated them as 14 independent
repetitions for its bootstrap CI. A correction note pointing here has been appended to
`runs/phase5c_tdmpc2_v2_audit/SECTION5_CANDIDATE_RANKING_MATCHED.md`.

At each episode's one decision point, an **identical candidate set** (zero, the analytical
teacher's own proposal, the frozen TD-MPC2 actor's own latent-dynamics-unrolled proposal, and
15 bounded Gaussian/accel-clipped exploratory candidates — 18 total) is scored by three
evaluators using the exact same explicit V2 objective (`score_tip_trajectory`, Section 5):

- **A. Analytical Jacobian** — one local linearization about the present state, reused for
  every stage.
- **B. Structured learned predictor** — the Phase 5D seed-0 anchored model, open-loop,
  feeding back its own prediction.
- **C. Real nonlinear plant** — an executed, save/restored rollout; the offline oracle every
  ranking/regret number below is measured against.

Unfiltered rankings (by raw score) are reported separately from feasibility (checked
independently via `FullHorizonConstraintChecker`, never folded into the score itself) — the
directive's explicit requirement.

## 6.2 Is holding still oracle-best, and does a longer horizon change that?

| Horizon | Fraction of episodes where the REAL oracle's own best candidate is `zero` |
|---|---|
| H=5  | 4/10 (40%) |
| H=15 | 3/10 (30%) |

Lower than the original Phase 5C audit's 8/14 (~57%) figure, and it falls further at the
longer horizon — some support for "useful motion becomes preferable at a longer horizon,"
but holding is still oracle-best in a substantial minority of states at both horizons. This
is not an artifact of a weak objective: the SAME V2 reward is used throughout, and no reward
term was adjusted to make either outcome more likely.

**Oracle-best candidate's improvement over holding** (mean finite-horizon return advantage,
bootstrapped 90% CI across the 10 independent episodes):

| Horizon | Mean improvement over `zero` |
|---|---|
| H=5  | 0.046 (0.012 – 0.084) |
| H=15 | 0.129 (0.066 – 0.199) |

The improvement available from the best possible motion is roughly **3x larger at H=15** than
at H=5. Where motion helps, a longer horizon makes it help more — consistent with (not
contradicting) the finding above that holding is *less often* oracle-best at the longer
horizon too. If the objective still prefers holding in the remaining 30–40% of states despite
this, that is reported as the real trade-off it is, not tuned away.

## 6.3 Ranking quality and regret (A vs. B, against the oracle)

| Horizon | Spearman A vs. oracle | Spearman B vs. oracle | Regret A (selected vs. oracle-best) | Regret B |
|---|---|---|---|---|
| H=5  | 0.715 (0.453–0.947) | 0.444 (0.275–0.607) | 0.170 (0.018–0.328) | 0.328 (0.158–0.539) |
| H=15 | 0.484 (0.254–0.700) | 0.279 (0.181–0.376) | 0.800 (0.379–1.267) | 1.532 (0.958–2.100) |

Both evaluators' ranking quality degrades substantially at the longer horizon (expected: a
single present-state linearization, and an open-loop learned model with no error-correction,
both compound error over more stages). **At every horizon, the analytical Jacobian ranks
candidates better and picks a lower-regret candidate than the structured learned model** —
consistent with, and a second independent confirmation of, Section 4's one-step/multi-step
finding: explicit FK-based input structure alone does not make the learned model competitive
with a simple local linearization in this regime.

## 6.4 Unfiltered ranking vs. feasibility-filtered selection

| Horizon | Selected-by-A feasible | Selected-by-B feasible |
|---|---|---|
| H=5  | 50% | 100% |
| H=15 | 70% | 100% |

The raw objective score alone (no feasibility term in it, by design — Section 5) is **not**
safety-aware: picking the analytical evaluator's top-scored candidate directly would select a
geometrically infeasible one nearly half the time at H=5. This is exactly why both
`ConstrainedMPPIPlanner` and this phase's own `StructuredMPPIPlanner` (Section 7) never select
the raw top-scored candidate directly — every one of them re-verifies feasibility and falls
back (to the best individually-feasible candidate, then to a verified zero-hold) before
acting. B's selections are 100% feasible here only because its absolute return estimates are
poorly calibrated in a way that happens, in this sample, to still land on feasible points —
not evidence that the structured evaluator is intrinsically safer; §6.3's regret numbers show
its ranking is the less accurate of the two.

## Task status

Task #201 complete. Proceeding to §7 (structured controller closed-loop evaluation, no RL;
background run in progress on the 8 held-out initial conditions).
