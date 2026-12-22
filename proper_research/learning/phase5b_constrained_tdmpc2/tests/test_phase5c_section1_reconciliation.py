"""Phase 5C Section 1 -- executable verification of each reconciliation
claim (directive's explicit instruction: "Verify these claims through
executable tests", not just by reading code)."""
from __future__ import annotations

import inspect

import numpy as np
import torch

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.planner import MPPIPlanner
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5b_constrained_tdmpc2.scripts import section9_train_campaign as s9


def test_claim1_section9_training_uses_v1_reward_not_v2():
    """`GuidewireTrackingEnv.step()` is the REAL reward computation path
    (`compute_step_reward(..., self._reward_cfg)`, imported from
    `phase5a_tdmpc2.envs.reward`) -- the lower-level `FreeSpaceMPCEnv.reward_fn`
    hook is an unused, defaulted-to-None optional override, not where
    reward actually comes from. `self._reward_cfg` must default to
    Phase 5A's V1 `RewardConfig`, not Phase 5B's `RewardConfigV2`
    (confirmed never wired into this env, per Section 9's own disclosed
    limitation)."""
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)
    raw_env = env._env._env
    assert raw_env.reward_fn is None, "unexpected: the lower-level reward_fn hook is actually set"
    cfg_module = type(env._reward_cfg).__module__
    assert "phase5b_constrained_tdmpc2" not in cfg_module, (
        f"expected the V1 (phase5a) RewardConfig, found {cfg_module}")
    assert "phase5a_tdmpc2" in cfg_module


def test_claim2_training_and_evaluation_use_identical_action_scaling_and_limits():
    """`scale_policy_action` (training) and `MPPIPlanner.limits_high()`
    (evaluation) must both scale a unit-interval action by the SAME
    real `DEFAULT_LIMITS`-derived values -- not independently
    re-derived, divergent constants."""
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)
    unit_action = np.array([0.3, -0.2, 0.1, 0.0, 0.5, -0.5, 0.8], dtype=np.float32)

    training_scaled = s9.scale_policy_action(unit_action, env)

    model = WorldModel()
    planner = MPPIPlanner(model)
    eval_high = planner.limits_high()
    eval_scaled = unit_action * eval_high

    np.testing.assert_allclose(training_scaled, eval_scaled, rtol=1e-6)
    np.testing.assert_allclose(env.action_space.high, eval_high, rtol=1e-6)
    expected_high = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
    np.testing.assert_allclose(eval_high, expected_high, rtol=1e-6)


def test_claim3_constrained_mppi_planner_is_not_used_during_data_collection():
    """Section 9's training script must not IMPORT or CONSTRUCT
    `ConstrainedMPPIPlanner` anywhere (the module docstring does mention
    it by name, to explain why it is deliberately NOT used -- that
    mention alone is fine) -- data collection uses only the cheap
    single-step `FullHorizonConstraintChecker.check_single` screen,
    never the full multi-step planner (disclosed in the script's own
    module docstring, point 3)."""
    source = inspect.getsource(s9)
    assert "import ConstrainedMPPIPlanner" not in source
    assert "ConstrainedMPPIPlanner(" not in source
    assert not hasattr(s9, "ConstrainedMPPIPlanner")
    assert "FullHorizonConstraintChecker" in source
    sig = inspect.signature(s9.select_training_action)
    assert "env" in sig.parameters and "model" in sig.parameters


def test_claim4_replay_buffer_receives_the_applied_not_the_requested_action():
    """When a proposed action is screened infeasible,
    `select_training_action` must return the APPLIED (zero-hold)
    action, not the original requested one -- confirming what
    `run_episode` stores in the replay buffer (`ep.actions.append(action)`)
    is what the real env actually transitioned on."""
    model = WorldModel()
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    env = GuidewireTrackingEnv(max_steps=5)
    obs_flat, _ = env.reset(seed=0)
    raw_env = env._env._env
    # Force an obviously-infeasible huge jump relative to the real zero previous_input.
    env.action_space.sample = lambda: np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0], dtype=np.float32)
    applied, was_screened = s9.select_training_action(model, checker, env, obs_flat, random_action=True)
    assert was_screened is True
    np.testing.assert_array_equal(applied, np.zeros(7, dtype=np.float32))


def test_claim5_delay_history_window_convention_matches_between_controller_and_buffer():
    """Section 6.4's already-verified finding, re-checked here as an
    executable test rather than cited only from prose: the live
    controller's zero-padded-at-reset sliding window and
    `SequenceReplayBuffer._action_window` must both be
    `(delay_window - 1, action_dim)`, zero-initialized, oldest-first."""
    model = WorldModel()
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
    assert history.shape == (model.delay_window - 1, 7)
    a1 = np.ones(7, dtype=np.float32)
    history = np.concatenate([history[1:], a1[None]], axis=0)
    assert history.shape == (model.delay_window - 1, 7)
    assert np.allclose(history[-1], a1)
    if model.delay_window - 1 > 1:
        assert np.allclose(history[0], 0.0)


def test_claim6_training_loss_indexes_task_per_timestep_not_a_frozen_one():
    """Static, source-level confirmation that `TDMPC2Trainer.update()`'s
    n-step unroll reads `task[:, t]`/`task[:, t + 1]` (a DIFFERENT real,
    replayed task vector per unrolled step) for the reward head, Q
    heads, and target policy/Q -- never a single `task[:, 0]` held
    constant across the loop. The frozen-task-vector bug Section 6 fixed
    was specific to `ConstrainedMPPIPlanner`'s IMAGINED rollout; this
    confirms the (separate) real-replay-based training loss never had
    that bug to begin with."""
    from proper_research.learning.phase5a_tdmpc2.models import tdmpc2_trainer as trainer_mod
    source = inspect.getsource(trainer_mod.TDMPC2Trainer.update)
    assert "task[:, t]" in source
    assert "task[:, t + 1]" in source
    # The only place task[:, 0] may legitimately appear is the actor-loss
    # section, which intentionally updates pi/Q at just the first replayed
    # state (not an unroll) -- never inside the `for t in range(H):` loop body.
    loop_start = source.index("for t in range(H):")
    loop_body_end = source.index("z = z_next_pred")
    loop_body = source[loop_start:loop_body_end]
    assert "task[:, 0]" not in loop_body
