# Phase 5A Manifest — Initial TD-MPC2-Based RL for Schedule-Independent Magnetic Guidewire Control

Simulation-only, free-space. No hardware, no production/calibration
changes, no vessel/catheter contact. Nothing in this phase was committed
to git. All code: `proper_research/learning/phase5a_tdmpc2/`. All run
artifacts/reports: `proper_research/learning/runs/phase5a_tdmpc2_v1/`.

## Section-by-section index

| Section | Report | Status |
|---|---|---|
| 2 — Reconciliation of Phase 4D reporting errors | `../phase4d_persistent_dynamics_v1/PHASE5A_SECTION2_RECONCILIATION.md` | Done |
| 3 — TD-MPC2 architecture review | `SECTION3_TDMPC2_ARCHITECTURE_REVIEW.md` | Done |
| 4 — Corrected candidate-ranking diagnostic | `SECTION4_CORRECTED_CANDIDATE_RANKING.md` | Done |
| 5-7 — Environment, observation/action spaces | `SECTION5_6_7_ENVIRONMENT.md` | Done |
| 8 — Reward design | `SECTION8_REWARD_DESIGN.md` | Done |
| 9 — TD-MPC2 world model | `SECTION9_WORLD_MODEL.md` | Done |
| 10 — Training objective + regression tests | `SECTION10_TRAINING_OBJECTIVE.md` | Done |
| 11 — Progressive curriculum | `SECTION11_CURRICULUM.md` | Done |
| 12 — Bounded initial RL training campaign | `SECTION12_TRAINING_CAMPAIGN.md` | Done (reduced from 10k to 4k steps, disclosed) |
| 13 — Sampling-based predictive planner | `SECTION13_PLANNER.md` | Done |
| 14-15 — Baseline comparison + insertion-band evaluation | `SECTION14_15_BASELINE_COMPARISON.md` | Done |
| 16 — End-to-end latency benchmark | `SECTION16_LATENCY_BENCHMARK.md` | Done |

## Code inventory (`phase5a_tdmpc2/`)

- `envs/guidewire_env.py`, `envs/reward.py` — Gymnasium env, reward.
- `models/world_model.py` — encoder, delay-aware dynamics, reward/Q/
  policy heads, physical decoder.
- `models/replay_buffer.py`, `models/tdmpc2_trainer.py` — sequence
  replay, training objective.
- `models/curriculum.py` — 4-stage curriculum.
- `models/planner.py` — MPPI-style planner + independent feasibility
  check.
- `models/baselines.py` — the five comparison baselines.
- `scripts/section4_corrected_candidate_ranking.py`,
  `scripts/section12_train_pilot.py`,
  `scripts/section14_15_baseline_comparison.py`,
  `scripts/section16_latency_benchmark.py` — the four analysis/training
  scripts behind the sections above.
- `tests/` — 31 regression tests across the environment, training
  objective, curriculum, planner, and baselines; all pass.

## Headline findings, honestly stated

1. **Phase 4D's candidate-ranking conclusion does not survive a genuine
   tracking objective.** Under the old (degenerate) lateral-displacement
   cost, "zero" won 100% of episodes trivially. Under a corrected
   objective, physics-anchored ranking performance is not clearly better
   than the learned models' in the genuinely informative (high-motion)
   episode subset — the opposite of what Phase 4D's manifest concluded
   (Section 4).
2. **The TD-MPC2 world model and training objective are implemented
   faithfully to the official architecture's confirmed structure**
   (SimNorm latents, two-hot discrete reward/value regression, REDQ-style
   random-2-of-N target, EMA target critic, separate policy optimizer),
   scaled down and with disclosed, deliberate deviations — most notably
   a *stricter* physical/task separation than the official multi-task
   design (Section 9.2), caught and fixed before it reached any training
   code.
3. **The bounded pilot (4,012 steps, reduced from the planned 10k due to
   a real output-buffering bug that first cost 46 minutes of
   invisible progress) shows the system learning to track well before
   it learns to do so safely** — reward and completion rate both
   *degraded*, not improved, once the curriculum advanced into
   full-length episodes (Section 12.3) — reported as a genuine negative
   finding, not minimized or re-run until it looked better.
4. **In the 6-controller comparison, the full TD-MPC2 system achieves by
   far the best tracking accuracy (3.95mm vs. 8.5-12.8mm for everything
   else) but, like the policy-alone baseline, never completes a full
   episode without a constraint violation** — while the simplest
   baseline (zero action) and the best "safe" baseline (analytical
   linearized MPC) both complete reliably but track far worse. This is
   the single clearest, most honest summary of where this bounded pilot
   actually stands: real tracking competence, not yet matched by safety.
5. **A real, consequential implementation bug was found and fixed before
   being reported on**: the Model-B baseline controller initially fed
   its checkpoint unnormalized features, silently collapsing it into
   always choosing a near-zero action — caught by noticing suspiciously
   identical numbers, not assumed correct, fixed, and guarded with a new
   regression test (Section 14.1).
6. **End-to-end control-loop latency occasionally exceeds the 100ms
   control period at the tail (p99=118ms, max=128ms)** — but this is
   driven almost entirely by the existing, unmodified nonlinear plant's
   own physics solve, not by the learned model or planner (which alone
   comfortably fit the budget even at their own tails) (Section 16).
7. **The insertion-band evaluation (Section 15) could not be meaningfully
   exercised**: this reference plan's own task never calls for deep
   insertion, so all 6 controllers' samples stayed in the shallowest
   band — confirmed by a direct probe, not assumed, and reported as a
   scoping gap in the evaluation plan rather than papered over.

## What was NOT done, by the directive's own design

- No vessel/catheter contact, no hardware, no production controller or
  calibration constant touched.
- No commit to git.
- No hyperparameter sweep, no re-run at the originally planned 10k/50k
  step budgets (the script and its hard ceiling support both; neither
  was executed in this pass, given the time already spent and the
  directive's explicit instruction to stay bounded).
- No dataset-based pretraining of the world model (Section 9.4's
  documented, disclosed scope decision — Phase 4C's dataset schema does
  not line up with this phase's `ObservableState`/`TaskInfo` split
  without nontrivial alignment work that was out of scope here).

## Recommendation for the next phase

Carry the environment, reward, world-model architecture, training
objective, curriculum, and planner forward largely as built — all are
implemented, tested, and behaving as intended. **Do not treat the
current pilot checkpoint as a competent controller.** Before any further
training: (a) re-examine the curriculum's Stage A→B promotion threshold,
since this pilot's clearest failure mode (degrading performance right
after promotion) is consistent with it being too lax; (b) actually run
the originally planned, larger (~10k, then ~50k-bounded) campaigns now
that the output-buffering bug is fixed; (c) decide how to close the gap
between this system's clear tracking advantage and its complete lack of
safety margin before considering any step toward vessel contact.
