# Phase 5A Sections 5-7 — Schedule-independent Gymnasium environment

Code: `phase5a_tdmpc2/envs/guidewire_env.py` (`GuidewireTrackingEnv`),
`phase5a_tdmpc2/envs/reward.py` (Section 8, used here for completeness).
Tests: `phase5a_tdmpc2/tests/test_guidewire_env.py`, 8/8 pass.

## 5.1 Reuse, not reimplementation

`GuidewireTrackingEnv` wraps the existing `Phase4AWorldModelEnv`
(`phase4a_world_model/envs/world_model_env.py`), which itself wraps the
corrected Phase 3F `FreeSpaceMPCEnv`/`NonlinearFreeSpacePlant`. No new
magnetic-beam physics, delay model, or dynamics-randomization code was
written — this module only adds a `gym.Env` shell, the observation
flattening (Section 6), reward (Section 8), and the save/restore/
candidate-evaluation API.

## 5.2 Schedule-independence — verified, not assumed

Read `phase3a_sim/env.py` directly to confirm: `FreeSpaceMPCEnv.__init__`
builds `self.schedule`/`self.analytical`/`self.learned` (an offline
Jacobian schedule and two auxiliary predictors), but **`step()` and
`_measure_and_observe()` — the only methods this env's `reset()`/`step()`
ever call — never reference any of the three.** They are only used by
other, separate diagnostic methods (`predict_analytical`,
`predict_learned`, confirmed at lines 215/248-259) that
`GuidewireTrackingEnv` never calls. The only reference information
reaching the agent's observation is `TaskInfo.desired_tip_rel_base_m`
and `reference_preview_rel_base_m` — genuine Cartesian positions, never
a joint-space schedule or Jacobian — exactly the directive's permitted
boundary (Section 5: "may receive a desired Cartesian beam-tip path," not
a precomputed schedule/joint trajectory).

## 5.3 Required API — all present and tested

`reset()`, `step()` (standard Gymnasium 5-tuple), `get_observation()`,
`get_privileged_state()`, `render()` (returns the beam node positions,
a minimal but genuine physical-state readout — no graphical rendering
was built, a disclosed bounded choice for this phase), `save_state()`/
`restore_state()` (wrap `Phase4AWorldModelEnv.get_state/restore_state`,
already existing and already correct — confirmed by test), and
`evaluate_candidate_sequences()` (snapshots once, evaluates each
candidate from that same snapshot, restores exactly once at the end).

**Verified, not just implemented**: `evaluate_candidate_sequences` leaves
the real environment state bit-identical to before the call (tip
position and full observation checked, `test_evaluate_candidate_sequences_leaves_real_env_untouched`),
and candidates are genuinely independent of each other, not chained
(`test_evaluate_candidate_sequences_are_independent_not_chained`) —
though with one disclosed, minor caveat found while writing that test:
**the nonlinear plant's own internal equilibrium-solver warm-start cache
is not reset by `restore_state()`** (only the accumulator/episode
parameters are), so two otherwise-identical candidates evaluated back to
back warm-start from different prior solver states and differ by ~1e-8m
(tens of nanometers) — confirmed by direct measurement, several orders
of magnitude below any real "started from a displaced state" bug (which
would show mm-cm-scale divergence). Noted as a disclosed, bounded
numerical artifact, not fixed in this phase since it does not affect
correctness at any scale relevant to control or planning.

## 5.4 Termination/truncation — verified correct, reused unchanged

`FreeSpaceMPCEnv.step()` already implements exactly the directive's
requirement, including a documented historical bug fix for the exact
failure mode the directive warns about: a geometric/solver violation
**terminates** (failure) immediately, distinct from **truncation**
(reaching the episode horizon with no violation) — confirmed by a
dedicated test (`test_geometric_violation_terminates_not_truncates_and_is_never_a_success`):
driving the actuators at their limit for sustained steps triggers a real
TCP-workspace violation, `terminated=True`, `truncated=False`, and a
reward dominated by the failure penalty (-10.0) with zero completion
bonus — never confusable with success.

## 6. Observation space (Section 6)

43-dim flat vector, built by `_flatten_observation(obs, task)` — a
function whose signature takes only `ObservableState` and `TaskInfo`,
structurally incapable of reading `PrivilegedState` (verified by a
signature-inspection test, not a numeric heuristic, since a numeric
heuristic cannot actually prove an information leak's absence):

- **ObservableState (23 dims)**: `q_meas_rad`(6), `insertion_obs_m`(1,
  command-integrated estimate, never the true physical L — preserved
  provenance per the directive), `magnet_pos_rel_base_m`(3),
  `dipole_dir_rel_base`(3), `measured_tip_rel_base_m`(3),
  `previous_action`(7).
- **TaskInfo (20 dims)**: `desired_tip_rel_base_m`(3),
  `reference_preview_rel_base_m`(5 steps × 3 = 15, truncated/zero-padded
  from the env's own preview window), `path_fraction_complete`(1),
  `tracking_error_mm`(1).
- **Never exposed**: `PrivilegedState` (node positions, true insertion,
  true dynamics params, solver internals) — available only via
  `get_privileged_state()`, for evaluation/reward, never policy input.

Delay history: `previous_action` (one step) is in the observation;
`ObservableState.action_history` (configurable length, default covers
the 2-sample delay pipeline) is available from `get_observation()` but
not currently flattened into the policy's own input vector — a
deliberate first-pass scope choice (Section 9's latent dynamics model
will decide whether to consume the fuller history or rely on its own
recurrent state for delay-awareness; this is flagged there, not decided
here).

## 7. Action space (Section 7)

7-dim `Box`, bounds taken directly from `ActuatorLimits`
(`state.py`'s real deployed constants, confirmed by test):
±0.10 rad/s per joint (6), ±2.0e-3 m/s insertion rate (1). Existing
command-increment/acceleration limits, joint/insertion state-box limits,
and TCP-workspace limits are all enforced inside the reused
`FreeSpaceMPCEnv`/`constraints.py`, not reimplemented or relaxed. The
two-step joint delay is handled by the existing `DelayAccumulator`
(reused unchanged, confirmed in Section 4's own read of `delay_model.py`).
Requested vs. accepted actions: `FreeSpaceMPCEnv.step()` clips the raw
action to the velocity limits before applying it; both the raw action
passed to `step()` and the clipped value (`self._env._env.previous_input`,
reachable via `get_observation().previous_action` on the *next* tick) are
preserved, never silently conflated.

## Limitations disclosed

- `render()` returns node positions, not an image — no visualization
  pipeline was built in this section (Section 17's deliverables include
  proper trajectory plots/animations built from logged node positions,
  not from this method).
- Only one `plan_dir` (the default rectangle reference) has been
  exercised so far; Section 11's curriculum will need multiple reference
  plans for its different stages, not yet built here.
- The solver warm-start-cache non-determinism (5.3) is disclosed, not
  fixed, since it is many orders of magnitude below any scale relevant to
  training or evaluation.
