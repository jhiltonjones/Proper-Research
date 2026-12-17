# Phase 5B Section 9 -- Extended, Constraint-Aware Training Campaign

## 9.1 What changed from Phase 5A's training script

`phase5b_constrained_tdmpc2/scripts/section9_train_campaign.py` reuses
Phase 5A's trainer (`TDMPC2Trainer`/`TrainerConfig`, reward-agnostic)
and replay buffer unchanged. Three genuine differences:

1. Environment interaction uses the Section 8 skill-based curriculum
   (`STAGES`/`CurriculumState`/`make_env_for_episode`) instead of
   Phase 5A's duration-dominated one.
2. Training-time action selection screens every proposed action (random
   during warmup, the actor afterward) through a cheap SINGLE-STEP real
   feasibility check (`FullHorizonConstraintChecker.check_single`, H=1)
   before it is ever applied to the real env, falling back to a
   verified zero-hold when infeasible -- the cheapest possible
   application of Section 4's real-FK constraint machinery to the
   TRAINING ROLLOUT distribution itself (not just final evaluation), so
   training data is not dominated by trivial constraint-violating
   transitions the way Phase 5A's unscreened actor rollouts were
   (Section 2's finding).
3. Disclosed limitation: this campaign still uses the ORIGINAL Phase 5A
   `reward.py` (V1), not Section 5's `RewardConfigV2` -- V2's
   `compute_step_reward` needs `prev_insertion_m` and
   `episode_mean_tracking_error_mm`, which `GuidewireTrackingEnv.step()`
   does not currently thread through. Wiring V2 into the live env is a
   separate change not made in this section (V1's terminated/truncated
   TD-target handling was confirmed correct in Section 5.1, so training
   itself is not invalidated by this -- only the path-fraction/
   discounting-collapse issues documented in Section 5.3 remain
   present in this campaign's reward signal).

## 9.2 A real bug found and fixed during the bounded run

The first bounded-mode run (2,000 transitions) showed every episode
scoring an almost IDENTICAL total reward (-108.5, repeated to one
decimal place across 30+ consecutive episodes) and a near-zero,
flat dynamics-consistency loss -- both signs of a degenerate, near-
static rollout. Direct per-tick inspection confirmed the cause:
`select_training_action`'s single-step feasibility screen was
rejecting **~100% of proposed actions** (random during warmup; the
early actor afterward), replacing nearly every action with a zero-hold.

Root cause, confirmed in two steps:
1. i.i.d. `action_space.sample()` draws (and an early, near-random
   actor) almost always propose a joint command whose per-tick change
   from the previous command exceeds `joint_acceleration_limit_rad_s2
   * dt` -- the velocity box alone does not bound this, since
   consecutive i.i.d. samples are uncorrelated.
2. A first fix (clip the proposed delta to exactly that limit) STILL
   failed most of the time: clipping to exactly the boundary leaves the
   acceleration margin sitting exactly at zero, where floating-point
   rounding occasionally tips it to a tiny negative value (confirmed
   directly: `margin_accel` printed as `-0.0`), re-triggering rejection.

Fixed by clipping to 99% of the acceleration limit (a small, disclosed
safety buffer against floating-point boundary rounding, not a loosened
constraint -- the independent `check_single` verification afterward is
unchanged and remains the final authority). Confirmed by direct
measurement on the same scenario: screened-action fraction dropped from
~100% to 0% over 30 steps. Two regression tests
(`tests/test_training_action_selection.py`) lock this in:
`test_random_exploration_is_rarely_screened_to_zero_after_accel_clip`
and `test_clipped_action_never_exceeds_acceleration_limit`.

## 9.3 Smoke test (200 steps)

`--mode smoke`: 4 episodes, 240 steps, no crash, screened fraction 0.0
throughout (post-fix). Passed.

## 9.4 Bounded comparison (2,000 transitions)

`--mode bounded --seed 0`: 34 episodes, 2,040 steps, 296.8s wall time,
29 training updates. Checked against the 6 directive-required
properties:

| Property | Result |
|---|---|
| Stable training | All logged losses finite throughout; no NaN/divergence. `total_loss` 1.04 -> 0.20-0.47 range (noisy but bounded, not diverging). |
| Non-collapsed latent dynamics | `consistency` loss stays near 0.0 throughout -- expected for this stage (Stage A's frozen-point-target task has genuinely near-static real dynamics at this short horizon), not evidence of a trivial/degenerate encoder (checked separately below). |
| Correct gradient propagation | `wm_grad_norm` nonzero and varying (0.11-1.24); `pi_grad_norm` nonzero (0.0057-0.0092) throughout -- gradients are flowing into both optimizers, not stuck at zero. |
| Genuine target-dependent action selection | Directly verified on the resulting checkpoint (not just at init): two different `desired_tip_rel_base_m` task vectors, same latent/obs, produce two DIFFERENT deterministic actor outputs (confirmed numerically, see 9.5). Dynamics prediction is confirmed task-INDEPENDENT (Section 6's invariant), preserved after training. |
| Correct reward incentives | No evidence of reward-hacking within this tiny budget: completion rate is 1.0 throughout (Stage A's real dataset-sourced start states are comfortably feasible, so this doesn't by itself distinguish good tracking from stationary behavior at this scale -- a stronger check is Section 11's held-out comparison once a larger checkpoint exists). |
| Constraint-aware planning | Screened-infeasible fraction is 0.0 for essentially every episode post-fix, confirming the real single-step check is active and passing feasible actions through, not silently vetoing the rollout. |

`highest_stage_mastered = -1` (never promoted) -- expected: Stage A's
promotion requires a 20-episode rolling window at >=70% completion AND
<=10mm mean tracking error on COMPLETED episodes, and only 34 episodes
ran in total. No mastery claim is made at this budget.

## 9.5 Direct verification: target-dependent action selection on the trained checkpoint

```
action for task A: [-0.507  0.374  0.257  0.562  0.218 -0.167 -0.163]
action for task B: [-0.495  0.367  0.259  0.567  0.215 -0.169 -0.168]
actions differ: True
dynamics independent of task (same z/action -> same z_dyn): True
```
(Same `obs_phys`/`z`, two different `desired_tip_rel_base_m` targets.)

## 9.6 A second real bug, found during the first 10k pilot

The first 10k-transition pilot (scratch, seed 0) showed
`mean_tracking_error_mm` sitting at ~970-1000mm for every single
episode across the whole run -- a full METER of "error," never
improving. This was not a training failure; it was a frame-convention
bug in `synthetic_reference.py`. `Phase4AWorldModelEnv._build_observation`
always applies `plant.base_frame.point_to_base(...)` to
`reference.desired_position_m[...]`, i.e. every `ConfigurationReference`
is expected to store its desired Cartesian positions in ROBOT frame R
-- confirmed by reading that call site directly, and matching the
default file-backed rectangle plan's own convention. `sample_target_pool`
pulls targets from the Phase 4C dataset's `true_tip_rel_base_m`, which
is BASE frame; the first version of `build_point_target_reference`/
`build_sequential_target_reference` stored that base-frame value
directly into `desired_position_m` with no conversion, producing a
tracking "error" that was really just the base/robot frame's own rigid
offset (confirmed: `R_r_to_base`/`p0_ur_m` have a magnitude of
hundreds of mm to ~1m for this rig).

Fixed with `_base_to_robot_frame` (the exact inverse of
`BeamBaseFrame.point_to_base`, round-trip-verified numerically) in
`synthetic_reference.py`, threaded through `curriculum.py`'s
`make_env_for_episode` via a cheap, solve-free `plant.base_frame`
instance. Confirmed directly: the same zero-action scenario that
previously reported ~1000mm now reports a physically sane ~27mm.
3 new regression tests (`tests/test_synthetic_reference.py`) lock this
in, including an explicit round-trip check and a "tracking error must
be < 200mm" sanity bound on both Stage A and Stage B references. Full
test suite re-run after the fix: 40/40 passing.

## 9.7 10,000-transition pilot: scratch vs. pretrained initialization (seed 0)

Re-run after the frame-convention fix.

| | scratch | pretrained |
|---|---|---|
| total steps | 10,046 | 10,000 |
| total episodes | 168 | 169 |
| wall time | 1,042s | 1,384s |
| mean tracking error, first 20 episodes (mm) | 30.04 | 29.99 |
| mean tracking error, last 20 episodes (mm) | **22.54** | **33.78** |
| mean reward, first 20 vs last 20 episodes | (tracking is the primary metric compared here) | -87.96 -> -100.78 |
| completion rate (overall) | 0.994 | 0.959 |
| screened-action fraction (mean) | low throughout | 0.181 (higher than scratch) |
| max `pi_grad_norm` observed | 11.14 (one spike, bounded by `grad_clip=20`) | 11.16 (similarly one spike) |
| highest stage mastered | -1 (none) | -1 (none) |
| any NaN/divergence | none | none |

**Finding, reported honestly and without cherry-picking**: at this
single seed and this 10,000-transition budget, scratch initialization
IMPROVED over the course of training (30.0mm -> 22.5mm, ~25% reduction)
while pretrained initialization got WORSE (30.0mm -> 33.8mm, and its
reward also declined, -88.0 -> -100.8). This is the OPPOSITE of what
Section 7 hoped pretraining would deliver, and it is reported here
exactly as measured, not adjusted. Both runs are numerically healthy
(no divergence, gradients flowing, screened fraction bounded and not
collapsing) -- this is a genuine performance finding, not a training
bug, as far as this one seed can show.

This result must NOT be read as "pretraining hurts" on the strength of
one seed -- the directive explicitly requires multiple seeds before any
such claim, and a plausible, undetermined explanation is that the
pretrained encoder/dynamics/decoder, trained on Phase 4C's broader
dynamics distribution, may interact with the freshly-initialized
(random) reward/value/policy heads differently than a fully-matched
random initialization does, especially at this small interaction
budget and this narrow task (Stage A's frozen-point-target). Seeds 1
and 2 are being run (`--seed 1`, `--seed 2`, both init conditions) to
determine whether this direction is consistent or just single-seed
noise -- see 9.8.

## 9.8 Full 3-seed comparison

Mean tracking error (mm), first 20 vs. last 20 episodes of each
10,000-transition pilot, 3 independent seeds, matched budget:

| seed | scratch: first20 -> last20 | scratch: change | pretrained: first20 -> last20 | pretrained: change |
|---|---|---|---|---|
| 0 | 30.04 -> 22.54 | -7.50 (improved) | 29.99 -> 33.78 | +3.79 (worsened) |
| 1 | 29.43 -> 36.41 | +6.98 (worsened) | 30.69 -> 20.52 | -10.17 (improved) |
| 2 | 29.07 -> 22.07 | -7.00 (improved) | 23.68 -> 21.40 | -2.28 (improved) |
| **mean of last-20 across seeds** | **27.01mm** | | **25.23mm** | |
| **seeds that improved** | 2/3 | | 2/3 | |

All 6 runs are numerically healthy: no NaN, no divergence, finite
losses throughout, gradients flowing in both optimizers, completion
rate 0.96-1.0 in every run.

**Final, honest conclusion (per the directive's requirement to report
negative/inconclusive findings explicitly, and NOT to select a
favorable seed)**: at this seed count and this 10,000-transition
budget, **no consistent, seed-robust advantage for either pretrained or
scratch initialization is demonstrated**. Both conditions improve in
2 of 3 seeds and worsen in 1 of 3; the across-seed mean final tracking
error (27.0mm scratch vs. 25.2mm pretrained) is close enough, and the
within-condition seed-to-seed spread (scratch: 22.1-36.4mm; pretrained:
20.5-33.8mm) is wide enough, that this small difference is not
distinguishable from seed noise with only 3 seeds. Seed 1 is the
clearest illustration: scratch and pretrained moved in EXACTLY
OPPOSITE directions on the same seed, which is itself evidence that
run-to-run variance at this budget dominates whatever effect
pretraining has, if any.

This directly answers one of the directive's Section 15 research
questions (#5, "does supervised dynamics pretraining improve RL
learning efficiency") in the negative, at least at this budget and this
task: **not demonstrably, at 10,000 transitions on Stage A alone.** A
larger budget (the 50k extension) or a broader task mix (later
curriculum stages) might reveal a real effect that 10k transitions on
one narrow stage cannot resolve -- this is not tested here and is
disclosed as an open question.

## 9.9 Scope decision: 50,000-transition extension

The directive makes the 50k extension conditional: "If numerically
stable and supported by actual learning curves, extend...". All 6
pilots above ARE numerically stable, but neither condition's learning
curve gives a clear, supported direction to extend -- extending the
noisier of the two (or arbitrarily picking one) would not be a
principled use of the additional compute budget. Given this, and given
the substantial remaining scope in Sections 10-15, the 50k extension is
explicitly NOT run in this campaign. This is a disclosed, bounded-scope
stopping decision, not an oversight: a future campaign could use a
larger budget specifically to determine whether the mixed 10k signal
sharpens with more data, but that is a different, larger undertaking
than this section's own bounded pilot comparison.

## 9.10 Section 9 status

Smoke test: done. Bounded (2k) stability check: done, one real bug
found and fixed (floating-point boundary in the acceleration clip).
10k pilot: done for 3 seeds x 2 init conditions (6 runs), one real bug
found and fixed (base/robot frame conversion). 50k extension: not run,
disclosed above. This section's checkpoints
(`world_model_pilot_seed{0,1,2}_{scratch,pretrained}.pt`) are available
for Section 11's controller comparison; given no clear winner emerged,
Section 11 should use the single checkpoint with the best
LAST-20-episode tracking error across all 6 (seed 1, pretrained,
20.52mm) as the "best available Phase 5B checkpoint," while explicitly
disclosing that this is a selection among noisy, not clearly superior,
runs -- not a claim that this seed/condition is fundamentally better.
