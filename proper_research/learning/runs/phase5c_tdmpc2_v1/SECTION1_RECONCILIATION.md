# Phase 5C Section 1 — Reconciliation of the current implementation

All 7 claims below are verified from source and, where the directive
requires it, via executable tests
(`phase5b_constrained_tdmpc2/tests/test_phase5c_section1_reconciliation.py`,
6/6 passing) or a direct runtime experiment, not by reading documentation
and trusting it.

## 1.1 Which reward function generated each checkpoint

**V1 (`phase5a_tdmpc2.envs.reward.RewardConfig`) for every Phase 5B
checkpoint that involved any reward-driven learning.** Confirmed two ways:

- `GuidewireTrackingEnv.step()` — the REAL reward computation path — calls
  `compute_step_reward(..., self._reward_cfg)`, where `self._reward_cfg`
  defaults to `RewardConfig()` (V1) unless a caller explicitly overrides it.
  No Phase 5B or Phase 5C training/evaluation script ever passes a
  `RewardConfigV2` instance in. (`test_claim1_section9_training_uses_v1_reward_not_v2`)
- A separate, LOWER-level hook, `FreeSpaceMPCEnv.reward_fn`, exists and is
  what a naive reading of `env.py` might assume is "the" reward function —
  it is `None` by default and unused by this entire training/evaluation
  pipeline. Worth flagging precisely because it is easy to check the wrong
  attribute and draw a false conclusion (this is exactly what my own first
  draft of this test did, before fixing it against the real call site).
- `world_model_pretrained.pt` (Section 7) used NO reward signal at all — a
  reward/value-free supervised pretraining of encoder/dynamics/decoder only.

## 1.2 Training and evaluation action definitions, normalization, limits

**Identical**, confirmed via direct numeric comparison
(`test_claim2_training_and_evaluation_use_identical_action_scaling_and_limits`):
training's `scale_policy_action(a_unit, env) = a_unit * env.action_space.high`
and evaluation's `MPPIPlanner.limits_high()` resolve to the exact same
`DEFAULT_LIMITS`-derived vector (`[joint_velocity_limit_rad_s]*6 +
[insertion_rate_limit_m_s]`), and both match `env.action_space.high`
itself. No silent divergence between the unit-interval policy-action
convention used in training and in evaluation.

## 1.3 Is the constrained planner used during data collection? — No, confirmed, a real train/eval mismatch

**Confirmed directly, not assumed**
(`test_claim3_constrained_mppi_planner_is_not_used_during_data_collection`):
`section9_train_campaign.py` never imports or constructs
`ConstrainedMPPIPlanner`. Every one of Section 9's 9 training runs
collected data using `select_training_action` — a single-step
(`FullHorizonConstraintChecker.check_single`, H=1) accept/zero-hold screen
around the raw actor (or, during warmup, random) action — never the full
multi-step `ConstrainedMPPIPlanner` that every Section 10/11/13 EVALUATION
used.

**This is a real, consequential finding for Phase 5C**, not a restatement
of something already known: the policy was trained entirely on a
single-step-screened action distribution, then evaluated (Phase 5B
Sections 10/11/13) through a completely different, multi-step
planner that re-samples around the policy and re-ranks candidates by a
learned-model rollout cost. The policy never experienced, during training,
the kind of action the planner would actually select for it at evaluation
time. This is a plausible, previously-undiagnosed contributor to Phase
5B Section 11's finding that `constrained_tdmpc2` did not reliably
outperform `random`/`policy_prior_alone` — Section 6 of this phase
(isolate the failure source) should test this directly, e.g. by training
with the full planner in the loop (expensive, previously avoided for cost
reasons) or at minimum including a training-distribution-shift check.

## 1.4 Requested vs. applied actions in training

**The replay buffer stores the APPLIED (post-screening) action**, confirmed
by direct construction
(`test_claim4_replay_buffer_receives_the_applied_not_the_requested_action`):
forcing an obviously-infeasible huge proposed action, `select_training_action`
returns the verified zero-hold, and `run_episode`'s
`ep.actions.append(action)` stores exactly that returned value — never the
original request.

Read further into `TDMPC2Trainer.update()` (not previously disclosed at
this level of detail): this applied action is correctly used for
EVERY transition-dependent loss — the dynamics-consistency loss
(`m.dynamics(z, action_window[:, t])`), the reward-prediction loss
(`m.reward_head(z, action[:, t], task[:, t])`), and the Q/value loss
(`m.qs(z, action[:, t], task[:, t])`) all condition on the applied action,
matching what the real environment actually transitioned on — correct,
standard off-policy RL practice. The ACTOR loss (`pi_loss`), however, is
independent of any stored action: it samples a FRESH action from the
current policy at the replayed state and maximizes `Q(s, pi(s))`. So there
is no naive "the policy is behavior-cloned toward zero" bug. There IS a
more subtle, worth-flagging effect for Section 6: in the actual pilot run
inspected (`world_model_pilot_seed1_pretrained.pt`), 14.0% of all training
actions (1,405 / 10,020) were screened to a zero-hold — meaning the critic
has comparatively dense, accurate data on `Q(s, zero)` in those states but
only ever sees the few accel/box/TCP-feasible non-zero actions the
clip-then-check pipeline actually let through, which is a plausible source
of conservative-action bias in the trained critic, not confirmed causal
here but flagged for Section 6's component-isolation work.

## 1.5 Delayed joint-command history representation

**Already verified correct** in Phase 5B Section 6.4
(`SECTION6_PREDICTIVE_REFERENCE_TRACKING.md`), re-confirmed here as an
executable test rather than cited from prose alone
(`test_claim5_delay_history_window_convention_matches_between_controller_and_buffer`):
the live controller's zero-padded-at-reset sliding window
(`(delay_window-1, 7)`, oldest-first) and `SequenceReplayBuffer._action_window`
use the identical convention. No train/deploy mismatch here, and this
finding is unaffected by Section 1.3's planner-vs-training-screen
distinction (both the planner's controller wrapper and the training
loop's own in-episode bookkeeping would use the same convention — training
simply never needs a multi-step action window at ALL for its single-step
`model.act()` policy query, only the replay buffer's `_action_window` does,
for the dynamics-loss unroll).

## 1.6 Future reference progression in training

**Correct, confirmed at the source level**
(`test_claim6_training_loss_indexes_task_per_timestep_not_a_frozen_one`):
`TDMPC2Trainer.update()`'s n-step unroll indexes `task[:, t]` /
`task[:, t + 1]` — a DIFFERENT, correctly-advancing real task vector per
unrolled step, read from the REPLAYED real observation at that real tick —
never a single frozen task vector held constant across the loop (confirmed
absent from the loop body specifically, not just absent somewhere in the
function). Phase 5B Section 6's frozen-task-vector bug was specific to
`ConstrainedMPPIPlanner`'s IMAGINED, model-only rollout (where no real
future observation exists yet, so the fix needed to explicitly re-index
into the preview); the real-replay-based training loss never had an
analogous bug, because it never imagines anything — every step of its
unroll already has a real, correctly-built future observation available
from the buffer.

## 1.7 Does the observed state contain sufficient information to solve Stage A?

**Tested directly, not assumed**: ran `AnalyticalLinearizedMPCBaseline` —
a non-learned controller using ONLY observation-equivalent inputs (plus
the same disclosed, legitimate per-tick local-Jacobian re-linearization
every other baseline in this project uses) — closed-loop on 10 real Stage
A episodes (60-tick, frozen point targets from the Section 8 target pool).

| Metric | Result |
|---|---|
| Completion rate (no constraint violation) | 10/10 = 100% |
| Mean final-20%-segment tracking error | 9.46mm |
| Tracking success rate (≤10mm Stage A threshold) | 5/10 = 50% |
| Per-episode final-segment error range | 0.85mm – 18.96mm |

**Nuanced finding, reported honestly rather than rounded to a clean yes/no**:
the observation is evidently SUFFICIENT to solve Stage A at least some of
the time with a simple, non-learned proportional-control approach (never
once violating a constraint, and landing under the 10mm threshold in half
the trials) — this weighs against a strong "the observation is missing
information needed to solve Stage A" hypothesis. But it is also clearly
**not a trivially easy task even for a privileged classical baseline**:
50% success against Stage A's own 70%-completion-rate promotion
requirement means even this simple controller would not itself clear
Stage A's promotion bar, and the large episode-to-episode spread (0.85mm
to 18.96mm) shows real, non-negligible task difficulty depending on which
target is drawn. This means Phase 5B's finding that no training run ever
promoted past Stage A in 10,000 transitions should NOT be read as "the
agent failed an easy task" — it is closer to "the agent failed a task
that a reasonable classical baseline also only clears about half the
time," which is a materially different, more measured conclusion.

## 1.8 Summary table

| Claim | Finding |
|---|---|
| 1. Reward that produced each checkpoint | V1 for all RL-trained checkpoints; no reward at all for the pretraining-only checkpoint |
| 2. Action definitions/normalization/limits | Identical between training and evaluation |
| 3. Constrained planner used in data collection? | **No** — only a single-step screen; full planner reserved for evaluation only. Real, disclosed train/eval mismatch |
| 4. Requested vs. applied actions | Applied action stored and used correctly everywhere except the (by-design, action-independent) actor loss; 14.0% zero-hold substitution rate measured in one actual pilot run |
| 5. Delayed command history | Already verified correct (Phase 5B §6.4), re-confirmed |
| 6. Future reference progression in training | Correct — real, per-tick task vectors, no frozen-horizon bug (that bug was planner-specific) |
| 7. Observation sufficiency for Stage A | Sufficient to succeed sometimes (100% survival, 50% threshold success with a simple baseline) but Stage A is not a trivially easy task even then |

## 1.9 What this means for the rest of Phase 5C

Section 1.3's finding (training never exercises the full planner) is the
single most actionable lead from this reconciliation — it directly informs
Section 6's component-isolation work (is the TD-MPC2 failure a
distribution-shift problem between how the policy was trained and how it
is evaluated?) and should be weighed when designing Section 4's single-task
training campaign (consider whether to train with the full planner in the
loop at least once, cost permitting, as a controlled comparison). Section
1.7's finding recalibrates expectations for Section 3's benchmark design
and Section 4's single-task campaign: Stage-A-style point reaching is a
genuinely non-trivial task in this simulator, not a sanity-check-level
trivial one, so a single-task campaign should not assume near-100%
achievable performance as the bar for "has learned the task."
