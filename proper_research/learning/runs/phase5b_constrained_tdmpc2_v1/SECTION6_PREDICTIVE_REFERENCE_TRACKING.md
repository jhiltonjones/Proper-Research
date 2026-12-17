# Phase 5B Section 6 — Predictive Reference Tracking and Delay-History Audit

Code: `phase5b_constrained_tdmpc2/models/constrained_planner.py`
(`shift_task_for_stage`, and `_latent_rollout_return`/the `pi_trajs` loop
inside `plan()`, both now call it). Tests:
`tests/test_section6_predictive_reference.py`, 6/6 pass.

## 6.1 Confirmed bug: the planner froze the ENTIRE task vector across the whole imagined horizon

Read directly out of Phase 5A's `planner.py`: `_latent_rollout_return`
expands the current tick's 20-dim `task` vector
(`desired_tip(3) + preview(15) + path_fraction(1) + tracking_error(1)`,
confirmed field layout from `world_model.py`'s `TASK_DIM=20`) once, via
`task = task0.expand(N, -1)`, and then reuses that SAME expanded tensor,
unindexed by the horizon step `t`, at every stage of the imagined
rollout (`r = self.model.predicted_reward(z, a_t, task)`), including the
`pi_trajs` policy-prior rollout (`task_pi = task.expand(...)`, also
never advanced by `t`). So a planner imagining 4-5 steps into the future
was scoring every one of those imagined steps against the reference
position **as of right now**, never the position the reference will
actually be at by then — exactly the bug the directive names.

**Fix**: `shift_task_for_stage(task0, t)` re-indexes the desired-tip and
preview portions of the task vector using **only the 5-step Cartesian
preview already present in the current real observation**
(`guidewire_env.py`'s `REFERENCE_PREVIEW_HORIZON_USED=5`, confirmed to
already be flattened into the observation — the information was already
there, just never consulted per-stage). For imagined stage `t`
(0-indexed), it selects the reference position `t+1` real ticks ahead —
i.e. the position relevant to the **transition produced by** action
`a_t` — and shifts the remaining preview window forward to match. Once
the horizon runs past the 5-step preview (e.g. Section 10's horizon=15
comparison), it pads with the **last available** preview point
(terminal padding) rather than extrapolating invented positions or
crashing. Both `_latent_rollout_return` and the `pi_trajs` rollout now
call this at every stage.

Never a future *realized* measurement: everything `shift_task_for_stage`
uses comes from the single preview snapshot already computed by the real
environment at the current decision tick — nothing from later in the
actual episode is consulted, satisfying the directive's explicit
"do not provide future realized measurements."

## 6.2 Verified invariant: task cannot leak into the physical dynamics prediction

`model.dynamics(z, action_window)` takes no `task` argument at all
(confirmed by its call signature in `world_model.py` and by direct test:
`test_changing_target_changes_action_but_not_dynamics_prediction` feeds
the identical action sequence through `dynamics()` with two different
targets in scope and confirms the resulting latent states are bit-
identical). So Section 6's fix can only change which reward/value/action
the planner computes for a given imagined trajectory — it cannot alter
what state that trajectory is predicted to reach. This was true before
the fix too (the invariant was never at risk), but is now exercised
directly against the corrected planner rather than only asserted by
convention.

## 6.3 Tests (static / moving / corner / reversal / terminal padding)

All required scenarios from the directive, run directly against
`shift_task_for_stage`:
- **Static target**: desired tip identical at every stage (no spurious
  drift introduced by the fix when the reference genuinely isn't moving).
- **Moving target**: each of the 5 preview points distinct; confirmed
  stage `t` selects preview point `t+1`, not the frozen current value.
- **Corner + reversal**: a preview sequence that turns laterally then
  reverses axially; confirmed each stage still pulls the exactly correct
  (not off-by-one, not frozen) point.
- **Terminal padding**: horizon stages 5, 8, 14 (beyond the 5-step
  preview) all correctly clamp to the last available preview point.
- **End-to-end wiring**: `test_planner_uses_shifted_task_not_frozen_one`
  spies on the real `ConstrainedMPPIPlanner.plan()` call to confirm the
  fix is actually wired into the live planning loop, not just available
  as an unused helper function.

## 6.4 Delay-window audit: the 3-action window used in training is genuinely available during real planning — verified correct, not a bug

The directive's concern: "The Phase 5A observation exposes only
`previous_action` while the latent transition uses a three-action
window (`DELAY_WINDOW=3`). Confirm the historical actions used during
real planning are genuinely available and match training."

Checked directly (not assumed): the single `previous_action` field in
`ObservableState.as_flat_vector()` is a per-tick encoder feature only
— the dynamics model's actual `DELAY_WINDOW-1`-length rolling history is
tracked **separately**, outside the observation, by:
- the live controller (`FullTDMPC2Baseline`/`ConstrainedMPPIPlanner`'s
  caller): `self._history = np.zeros((delay_window-1, 7))` at
  `reset()`, updated every tick by
  `self._history = concatenate([self._history[1:], action])`
  — a standard zero-padded-at-episode-start sliding window;
- the replay buffer, for training: `SequenceReplayBuffer._action_window(t)`
  builds the **identical** zero-padded-at-episode-start sliding window
  directly from the logged episode's own past actions.

Both constructions are the same convention, confirmed by direct code
comparison — there is no train/deploy mismatch here. **This part of
Phase 5A was already correct; reported as a verified finding, not a
silently-assumed one.**
