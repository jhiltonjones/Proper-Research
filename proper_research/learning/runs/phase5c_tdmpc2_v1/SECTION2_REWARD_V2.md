# Phase 5C Section 2 — Wiring `RewardConfigV2` into live training

Script: `phase5c_tdmpc2/scripts/section2_reward_v2_wiring.py`.
Raw results: `runs/phase5c_tdmpc2_v1/section2_reward_v2_wiring.json`.

## 2.1 The wiring itself

`GuidewireTrackingEnv` (`phase5a_tdmpc2/envs/guidewire_env.py`) gained a new
`reward_version: str = "v1"` constructor argument. `"v1"` (the default, so
every existing Phase 5A/5B caller and test is completely unaffected —
confirmed: the full existing `test_guidewire_env.py` / `test_baselines.py`
/ `phase5b_constrained_tdmpc2/tests/` suites, 63 tests, still pass
unmodified) keeps calling Phase 5A's original `compute_step_reward`.
`"v2"` calls Phase 5B's `RewardConfigV2`/`compute_step_reward` from
`phase5b_constrained_tdmpc2/envs/reward.py` instead, now threading through
the two extra quantities its signature needs that `GuidewireTrackingEnv`
did not previously track: `prev_insertion_m` (one extra field,
`self._prev_insertion_m`, updated identically to the existing
`self._prev_action` pattern) and `episode_mean_tracking_error_mm` (a
running mean of `tracking_error_mm`, accumulated in
`self._tracking_err_sum`/`self._tracking_err_count`, reset at `reset()`).
Both new fields are included in `save_state()`/`restore_state()` so
`evaluate_candidate_sequences`-style save/restore rollouts (used by every
planner) remain correct under V2 too, not just V1. The original V1
reward module (`phase5a_tdmpc2/envs/reward.py`) was not touched.

## 2.2 Runtime-instrumented confirmation (not read-the-code-and-trust-it)

Ran the SAME 29-tick action sequence through a `reward_version="v1"` env
and a `reward_version="v2"` env side by side:

- Per-tick rewards genuinely differ (`rewards_differ: true`) — e.g. tick 0:
  V1 = -0.0792, V2 = -0.0884.
- The `Episode` object's `.rewards` built from the `"v2"` env, once added
  to `SequenceReplayBuffer`, are stored byte-for-byte unaltered
  (`reward_reaches_replay_buffer_unaltered: true`).
- `TDMPC2Trainer.update()` on a batch sampled from that buffer produces
  finite losses for every component (`trainer_losses_all_finite: true`,
  e.g. `reward_loss=7.62`, `value_loss=8.06`, `pi_loss=0.48`) — the V2
  reward genuinely reaches the reward-prediction loss and, via the TD
  target (`reward + gamma * (1-done) * target_Q`), the value loss too.
- `info["reward_terms"]` from the live `"v2"` env includes the
  V2-specific fields (`actual_progress_fraction`, the real-insertion-based
  `progress` term, the accuracy-conditioned `completion` term) —
  confirming the actual computation path exercised, not a stub.

This establishes the wiring end-to-end: V2 reward -> replay buffer ->
reward/value losses, with V1 fully preserved and still the default.

## 2.3 Effective discount factor and representative discounted contributions

`TDMPC2Trainer`'s real `gamma=0.95` (read from `TrainerConfig`, not
assumed). A unit reward's contribution to the (undiscounted-weight-summed)
episode return collapses fast:

| Tick | Discount factor (0.95^t) |
|---|---|
| t=2 (early) | 0.9025 |
| t=100 (middle) | 0.00592 |
| t=190 (late) | 5.85e-5 |

A late-tick reward is worth **~1.5e-4x** an early-tick reward of the same
magnitude in the episode-return sum. This is exactly Section 5's own
already-confirmed finding, re-surfaced here in the terms Section 2 asks
for: a flat terminal completion bonus and a flat terminal failure penalty
become numerically indistinguishable once discounted this far — Section
5 measured disc(V1) = 0.188 for "good tracking for 190/212 ticks then a
violation" vs. 0.189 for "good tracking the full 212 ticks and
completing." V2 does not fight the discount factor (the directive
explicitly disallows simply raising the penalty's magnitude); instead it
makes the completion bonus accuracy-conditioned and the failure penalty
forfeited-progress-scaled, and it also lets a real, non-flat per-tick
`progress` term carry signal throughout the WHOLE episode rather than
concentrating all of the "did this succeed" information into one
heavily-discounted terminal event.

## 2.4 V1 vs V2 on 6 identical, REAL (not synthetic) recorded trajectories

Unlike Section 5's own audit (which used fabricated numeric error/action
curves to isolate specific effects cleanly — still useful and cited
above), these 6 trajectories are genuine recordings from the real
`GuidewireTrackingEnv`/nonlinear simulator, each scenario's exact per-tick
(task info, true tip, action, insertion, terminated/truncated) sequence
recorded once and then scored by BOTH reward functions on the identical
data, so the comparison is apples-to-apples.

| Scenario | n | term | trunc | raw(V1) | disc(V1) | raw(V2) | disc(V2) |
|---|---|---|---|---|---|---|---|
| successful_tracking | 60 | F | T | -66.48 | -27.52 | -76.39 | -28.41 |
| slow_but_successful | 60 | F | T | -55.24 | -21.04 | -66.76 | -22.01 |
| zero_action | 60 | F | T | -62.76 | -22.65 | -74.27 | -23.62 |
| random_feasible | 60 | F | T | -77.22 | -27.27 | -88.60 | -28.23 |
| early_violation | 53 | T | F | -10117.7 | -10045.5 | -10123.5 | -10046.3 |
| late_violation (120-tick env) | 63 | T | F | -10092.4 | -6010.5 | -10099.5 | -6010.9 |

Construction notes, reported honestly:
- `successful_tracking`/`slow_but_successful`: a single real local-Jacobian
  linearization at reset (the same disclosed-privileged approach used
  throughout this project, e.g. `AnalyticalLinearizedMPCBaseline`), aimed
  once at the real Stage A target, then applied **open-loop** for the
  whole episode at full/35% magnitude respectively — "slow" moves toward
  the target more slowly and arrives with a larger residual error, both
  without ever violating.
- `early_violation`/`late_violation`: a deliberately enormous commanded
  action (±200 rad/s). Measured directly: raising this from ±20 to ±200
  did not change the number of ticks to violation (53 either way) —
  confirming the real env clips/saturates the commanded action at the
  actual actuator limit before integrating it, so only the REWARD's
  smoothness term (computed from the raw, unclipped command) scales with
  the requested magnitude, not the real physical trajectory. This is an
  existing property of both V1 and V2 (neither recomputes smoothness from
  the clipped, applied action), not something new introduced here — but it
  does mean these two scenarios' raw magnitudes are dominated by the
  smoothness-of-raw-command term, not primarily by the terminal
  failure-penalty term the discount-factor analysis in Section 2.3 is
  really about. `late_violation` additionally needed a longer (120-tick)
  env, since from a Stage A reset it takes ~53 ticks of sustained
  max-velocity motion to leave bounds at all, which does not fit inside
  Stage A's own 60-tick cap if the agent is also meant to behave well
  first — reported as 120-tick, not silently treated as equivalent to the
  60-tick Stage A scenarios above it.

**Finding**: V2 is confirmed to produce systematically different (more
negative in every one of these 6 cases, driven mainly by V2's
`actual_progress_fraction`-based `progress` term crediting less than V1's
tick-count-based one in these particular short/low-insertion-progress
scenarios) but qualitatively consistent reward values from V1 on real
recorded data — the wiring is genuine and produces sensible numbers, not
just a passing unit test. The clean, controlled early-vs-late-failure
discounting comparison itself is better answered by Section 5's synthetic
audit (Section 2.3 above), which isolates that specific question without
the smoothness-term confound these 2 real violation scenarios introduce.

## 2.5 Preserved original implementation

`phase5a_tdmpc2/envs/reward.py` (V1) is untouched; `reward_version="v1"`
remains `GuidewireTrackingEnv`'s default, so every prior script, test, and
Section 9 checkpoint's reproducibility is unaffected by this change.
