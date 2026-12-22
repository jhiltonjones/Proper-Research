"""Phase 5C Section 2 -- regression tests locking in RewardConfigV2's
wiring into GuidewireTrackingEnv."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.envs.reward import RewardConfig
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import RewardConfigV2


def test_default_reward_version_is_v1_and_unchanged():
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)
    assert env._reward_version == "v1"
    assert isinstance(env._reward_cfg, RewardConfig)


def test_v2_reward_version_uses_reward_config_v2():
    env = GuidewireTrackingEnv(max_steps=5, reward_version="v2")
    env.reset(seed=0)
    assert env._reward_version == "v2"
    assert isinstance(env._reward_cfg, RewardConfigV2)


def test_v1_and_v2_envs_diverge_on_identical_actions():
    env1 = GuidewireTrackingEnv(max_steps=10, reward_version="v1")
    env2 = GuidewireTrackingEnv(max_steps=10, reward_version="v2")
    env1.reset(seed=3); env2.reset(seed=3)
    rewards1, rewards2 = [], []
    for _ in range(8):
        a = (env1.action_space.sample() * 0.2).astype(np.float32)
        _, r1, t1, tr1, _ = env1.step(a)
        _, r2, t2, tr2, _ = env2.step(a)
        rewards1.append(r1); rewards2.append(r2)
        if t1 or tr1 or t2 or tr2:
            break
    assert not np.allclose(rewards1, rewards2)


def test_v2_save_restore_preserves_extra_state_fields():
    env = GuidewireTrackingEnv(max_steps=10, reward_version="v2")
    env.reset(seed=1)
    for _ in range(3):
        env.step(np.zeros(7, dtype=np.float32))
    snapshot = env.save_state()
    assert "prev_insertion_m" in snapshot
    assert "tracking_err_sum" in snapshot
    for _ in range(3):
        env.step((env.action_space.sample() * 0.1).astype(np.float32))
    env.restore_state(snapshot)
    assert env._prev_insertion_m == snapshot["prev_insertion_m"]
    assert env._tracking_err_sum == snapshot["tracking_err_sum"]
    assert env._tracking_err_count == snapshot["tracking_err_count"]


def test_invalid_reward_version_raises():
    import pytest
    with pytest.raises(ValueError):
        GuidewireTrackingEnv(max_steps=5, reward_version="v3")
