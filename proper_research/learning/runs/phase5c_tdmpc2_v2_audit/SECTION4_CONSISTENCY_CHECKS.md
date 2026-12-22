# Phase 5C audit, Section 4 — Executable reward/input-consistency verification

Script: `phase5c_tdmpc2_v2_audit/scripts/section4_consistency_checks.py`.
Results: `runs/phase5c_tdmpc2_v2_audit/section4_consistency_checks.json`.
**All 8 checks are executable numerical assertions against real
objects** (the real env, the real replay buffer, the real trainer, the
real `shift_task_for_stage` helper) — none infer correctness from
reading configuration labels alone.

**8/8 checks pass.**

| # | Check | Result |
|---|---|---|
| 1 | Reward V2 active everywhere intended | **PASS** — `env._reward_cfg` is a real `RewardConfigV2` instance; the SAME action from the SAME state gives a measurably different reward under v2 (-1.175318) vs. v1 (-1.106352) |
| 2 | Action units/normalization consistent across every network's inputs | **PASS** — `env.action_space.high` exactly equals the BC-baseline module's `_ACTION_HIGH` constant; `WorldModel.act()`'s raw output stays within `[-1,1]`; the scaled action stays within the env's action-space bounds |
| 3 | Stored actions correspond to the transitions being learned | **PASS** — 8 distinct, per-tick marker actions run through a real episode, stored in `SequenceReplayBuffer`, sampled, and every sampled action matched its correctly-identified real tick exactly (no off-by-one) |
| 4 | Requested-action penalties / applied-action dynamics consistent | **PASS, with a structural finding** — see 4.1 below |
| 5 | Observation normalization / task construction match training | **PASS** — the env's own internally-returned flat observation is bit-identical to the independently-called `_flatten_observation()` helper every baseline/BC controller in Sections 5/8 uses, both at reset and after a step |
| 6 | Delay history / future reference indexing match | **PASS** — `shift_task_for_stage(task0, t)` for t=0..4 matched the REAL environment's actual future `desired_tip_rel_base_m` at the corresponding real tick, exactly, for every t tested |
| 7 | V2 history-dependent quantities (prev action, accumulated tracking error) restored correctly | **PASS, with a disclosed small residual** — see 4.2 below |
| 8 | Termination/truncation produce the intended value targets | **PASS** — see 4.3 below |

## 4.1 Check 4 — there is no separate "requested" action signal to reconcile

This codebase has no point anywhere in the pipeline where a "requested"
action (e.g. the actor's raw proposal) and an "applied" action (post-
screening) are both separately fed to different downstream consumers.
The training screen (`select_training_action`) and the full planner's
fallback chain both resolve to a single final action value **before**
`env.step()` is ever called — that single value is what reward,
dynamics-model training targets, and the replay buffer all see.
Confirmed directly: the action object passed into `env.step()` is
bit-identical to what the buffer would store and what the reward
function computed from. There is no "requested-vs-applied" consistency
bug to find because there is only ever one action per tick in this
pipeline — this check passes trivially but for a substantive, confirmed
reason, not an untested assumption.

## 4.2 Check 7 — history fields are bit-exact; replayed rewards are close but not bit-identical, for an understood reason

`_prev_insertion_m`, `_tracking_err_sum`, and `_tracking_err_count` —
the 3 fields `save_state()`/`restore_state()` were extended to carry in
Phase 5C Section 2 — are restored **bit-exactly** after a round trip.
Replaying the identical 4 actions after a restore reproduces V2 rewards
that are close but **not** bit-identical to the original forward pass
(max absolute difference across 4 ticks: **4.071e-06**). This is
disclosed precisely rather than rounded up to "bit-identical": the
residual is consistent with the nonlinear plant solver's
`reuse_cache=True` warm-start differing slightly between the original
forward pass (which had accumulated a different solver cache history by
that point) and the restored replay (which starts the replay from a
freshly-restored cache state) — not a bug in the 3 V2-specific history
fields themselves, which are independently confirmed exact. This
distinction matters for Section 6's oracle-ranking re-run (audit §5),
which also uses save/restore: a ~4e-6-scale numerical residual from
solver warm-starting is far too small to explain a near-zero rank
correlation, so it does not undermine that finding, but it is reported
here rather than silently assumed away.

## 4.3 Check 8 — truncation correctly continues bootstrapping; only genuine termination zeroes it

`TDMPC2Trainer`'s TD-target (`reward + gamma*(1-done)*target_q`,
confirmed by direct source reading) depends entirely on `done`, which
`SequenceReplayBuffer.sample()` sets via `1.0 if (is_last_transition_of_episode
and ep.terminated_at_end) else 0.0`. Two synthetic episodes (one
genuinely terminated, one truncated-only), distinguished unambiguously
by a reward marker, were added to a real buffer and sampled 200 times:
**`done=1` never once appeared on a transition from the truncated-only
episode, and did appear on the terminated episode's final transition.**
This is the correct RL convention — a mere time-limit truncation should
not be treated as a true terminal state for bootstrapping purposes —
and it is confirmed numerically here, not merely by reading the source.

## 4.4 Overall conclusion

No input-consistency defect was found anywhere in the 8 checks. The
original Phase 5C's reward-V2 wiring (Section 2), observation
construction, delay/reference indexing, and the training buffer's
termination/truncation handling all check out under direct numerical
verification. **This strengthens, rather than undermines, Section 6's
original finding**: the near-chance candidate-ranking correlation is
not attributable to an input-plumbing bug of the kind this section
checks for — it is consistent with Section 6's own conclusion that the
defect is in what the reward/value heads have actually learned to
predict from otherwise-correct inputs.

## 4.5 Reproduction command

```
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section4_consistency_checks.py
```
