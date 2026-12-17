# Phase 5A Section 10 — Training Objective

Code: `phase5a_tdmpc2/models/replay_buffer.py` (`SequenceReplayBuffer`),
`phase5a_tdmpc2/models/tdmpc2_trainer.py` (`TDMPC2Trainer`). Tests:
`tests/test_tdmpc2_trainer.py`, 6/6 pass.

## 10.1 Loss structure (matches official TD-MPC2's confirmed structure, Section 3)

Per sampled horizon-H sequence: latent-consistency MSE (model's own
predicted rollout `z_{t+1}` vs. the *target* encoder's `z_{t+1}` from the
real next observation, stop-gradient on the target side), discrete
two-hot reward regression, discrete two-hot TD-value regression against
a random-2-of-3 EMA target-critic minimum (REDQ-style, scaled from the
official 5 to our `NUM_Q=3`), all time-weighted by `rho^t` (rho=0.5,
official default) and accumulated into one world-model loss with one
optimizer. The policy-prior loss (max-entropy actor: `entropy_coef ·
log_prob − Q`) is computed and optimized **separately**, with its own
optimizer, from a detached encoded latent — exactly matching the
official implementation's two-optimizer separation (confirmed by direct
source read, Section 3), so policy gradients never leak into the encoder
or dynamics. Our own disclosed extension — the physical decoder's
supervised MSE loss against true tip position — is added into the
world-model loss with its own weight (`decoder_coef`).

## 10.2 Regression tests (all explicitly required by the directive)

| test | what it proves |
|---|---|
| `test_replay_never_crosses_episode_boundary` | sampled sequences' validity mask never goes 0→1 (i.e. never splices in a second episode's data after the first one's end) |
| `test_delay_window_matches_manual_reconstruction` | the buffer's action-window extraction exactly matches a manual, independent reconstruction of "last 3 actions, zero-padded at episode start" |
| `test_training_step_no_nan_and_gradients_reach_all_components` | after 2 updates, every parameter tensor in the model has moved; all loss terms stay finite. (1 update is not enough by itself — the reward head and one Q-ensemble member deliberately zero-init their final layer, official TD-MPC2's own init trick, which mathematically zeroes the backward pass through *that one layer* for exactly one step; this is disclosed in the test's own docstring, not silently worked around) |
| `test_repeated_updates_do_not_collapse_or_diverge` | 25 consecutive updates on random (non-task) data stay finite and bounded — no NaN, no explosion |
| `test_target_network_tracks_slowly_via_ema_not_copied_instantly` | the target network moves after an update (not frozen/dead) but stays measurably different from the online network after one small-tau step (not an instant hard copy) |
| `test_task_vector_does_not_affect_dynamics_through_training_path` | the by-construction physical/task separation (Section 9.2) still holds inside the full training update, not just in an isolated unit test of the model alone |

## 10.3 No privileged leakage — verified by code structure, not just by test

`true_tip` (`PrivilegedState`, never policy-visible) is read in
`TDMPC2Trainer.update()` exactly once, as the MSE target for the decoder
loss — it is never concatenated into any `encoder`/`dynamics`/
`reward_head`/`qs`/`pi` input (confirmed by direct reading of
`update()`'s own source: the only tensors passed to those five modules
are `z`, `action`, `action_window`, and `task` — `true_tip` appears only
in the `decoder_err` line).

## 10.4 Disclosed deviations/limitations

- `NUM_Q=3` (vs. official 5) and `horizon` used in tests (4) vs. the
  eventual training horizon (Section 11/12 will set this per curriculum
  stage) — not yet tuned against a real task.
- `rho=0.5`, `gamma=0.95`, coefficients largely kept at official-scale
  defaults except `decoder_coef` (our own addition, no official
  reference value) — these are first-pass choices, to be revisited if
  Section 12's pilot run shows instability.
- Tests use random (non-physical) data by design — they verify the
  training *mechanism* (gradients, boundaries, delay windows, EMA), not
  that the loss decreases on real guidewire data; that is Section 12's
  job.
