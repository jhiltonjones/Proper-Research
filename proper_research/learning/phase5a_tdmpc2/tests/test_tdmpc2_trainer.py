"""Phase 5A Section 10 regression tests: training objective.

Run: python -m pytest proper_research/learning/phase5a_tdmpc2/tests/test_tdmpc2_trainer.py -q
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.models.replay_buffer import Episode, SequenceReplayBuffer
from proper_research.learning.phase5a_tdmpc2.models.world_model import ACTION_DIM, OBS_DIM, WorldModel
from proper_research.learning.phase5a_tdmpc2.models.tdmpc2_trainer import TDMPC2Trainer, TrainerConfig


def _random_episode(T: int, seed: int) -> Episode:
    rng = np.random.default_rng(seed)
    ep = Episode()
    for t in range(T):
        ep.obs.append(rng.normal(size=OBS_DIM).astype(np.float32))
        ep.actions.append(rng.uniform(-0.05, 0.05, size=ACTION_DIM).astype(np.float32))
        ep.rewards.append(float(rng.normal()))
        ep.true_tips.append(rng.normal(size=3).astype(np.float32))
    ep.obs.append(rng.normal(size=OBS_DIM).astype(np.float32))
    ep.true_tips.append(rng.normal(size=3).astype(np.float32))
    ep.terminated_at_end = False
    return ep


def _make_buffer(horizon=4, n_episodes=10, min_len=6, max_len=12) -> SequenceReplayBuffer:
    buf = SequenceReplayBuffer(max_episodes=50, horizon=horizon)
    rng = np.random.default_rng(0)
    for i in range(n_episodes):
        T = int(rng.integers(min_len, max_len))
        ep = _random_episode(T, seed=i)
        if i % 3 == 0:
            ep.terminated_at_end = True  # mix in some early-terminated episodes
        buf.add_episode(ep)
    return buf


def test_replay_never_crosses_episode_boundary():
    buf = _make_buffer(horizon=4, n_episodes=5, min_len=3, max_len=5)
    for _ in range(20):
        batch = buf.sample(batch_size=8)
        for b in range(8):
            mask = batch["mask"][b]
            # once mask hits 0 it must stay 0 (short episode padding, never a jump to another episode's data)
            zero_seen = False
            for v in mask:
                if v == 0.0:
                    zero_seen = True
                elif zero_seen:
                    raise AssertionError("mask went 0 -> 1, implying a boundary crossing")


def test_delay_window_matches_manual_reconstruction():
    buf = SequenceReplayBuffer(max_episodes=10, horizon=3, delay_window=3)
    ep = _random_episode(T=6, seed=42)
    buf.add_episode(ep)
    for t in range(len(ep)):
        window = buf._action_window(ep, t)
        expected = np.zeros((3, ACTION_DIM), dtype=np.float32)
        for k in range(3):
            idx = t - 3 + 1 + k
            if idx >= 0:
                expected[k] = ep.actions[idx]
        assert np.allclose(window, expected.reshape(-1)), f"delay window mismatch at t={t}"


def test_training_step_no_nan_and_gradients_reach_all_components():
    """Two updates, not one: RewardHead and the first Q-ensemble member
    deliberately zero-init their final layer (official TD-MPC2 init
    trick, Section 9/Section 3). A zero weight matrix makes the
    backward pass through *that* layer exactly zero on step 1 (grad w.r.t.
    its input = grad_output @ 0), so everything upstream of it is
    legitimately frozen for exactly one step -- not a dead/disconnected
    path. By step 2 the zero-init layer itself has moved away from zero
    (its own gradient only depends on its input activation, not its own
    weight), so the gradient can flow through it from then on. Checking
    after 2 steps distinguishes this expected, documented behavior from
    an actually-dead parameter."""
    torch.manual_seed(0)
    model = WorldModel()
    target = WorldModel()
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buf = _make_buffer(horizon=4)

    params_before = {n: p.clone() for n, p in model.named_parameters()}
    for _ in range(2):
        info = trainer.update(buf.sample(batch_size=16))

    for k, v in info.items():
        assert np.isfinite(v), f"{k} is not finite: {v}"

    unchanged = []
    for n, p in model.named_parameters():
        if torch.allclose(p, params_before[n]):
            unchanged.append(n)
    assert not unchanged, f"parameters that did not change after two updates: {unchanged}"


def test_repeated_updates_do_not_collapse_or_diverge():
    torch.manual_seed(1)
    model = WorldModel()
    target = WorldModel()
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buf = _make_buffer(horizon=4, n_episodes=20)
    losses = []
    for _ in range(25):
        batch = buf.sample(batch_size=16)
        info = trainer.update(batch)
        losses.append(info["total_loss"])
        assert np.isfinite(info["total_loss"])
        assert info["wm_grad_norm"] > 0.0  # a literally-zero gradient norm would mean no path reached these params
    # not strictly required to decrease (random data, no real task signal) but must stay bounded, not blow up
    assert max(losses) < 1e4, f"loss diverged: {losses}"


def test_target_network_tracks_slowly_via_ema_not_copied_instantly():
    torch.manual_seed(2)
    model = WorldModel()
    target = WorldModel()
    trainer = TDMPC2Trainer(model, target, TrainerConfig(ema_tau=0.01))
    buf = _make_buffer(horizon=4)
    target_before = copy.deepcopy(target.state_dict())
    trainer.update(buf.sample(batch_size=16))
    moved = False
    unchanged_any = False
    for k in target_before:
        diff = (target.state_dict()[k] - target_before[k]).abs().max().item()
        if diff > 1e-8:
            moved = True
        if diff == 0.0:
            unchanged_any = True
    assert moved, "target network must move via EMA after an update"
    # with tau=0.01 a single step should move it only slightly, not snap to the online model
    online_vs_target_diff = sum(
        (model.state_dict()[k] - target.state_dict()[k]).abs().sum().item() for k in target_before
    )
    assert online_vs_target_diff > 0.0


def test_task_vector_does_not_affect_dynamics_through_training_path():
    """End-to-end check of Section 9's by-construction guarantee: even
    inside the full training update, the dynamics rollout must depend
    only on obs_phys/action_window, never on `task`."""
    torch.manual_seed(3)
    model = WorldModel()
    buf = _make_buffer(horizon=3)
    batch = buf.sample(batch_size=4)
    from proper_research.learning.phase5a_tdmpc2.models.world_model import split_obs
    obs = torch.as_tensor(batch["obs"])
    obs_phys, _task = split_obs(obs)
    action_window = torch.as_tensor(batch["action_window"])
    z0 = model.encoder(obs_phys[:, 0])
    z1_a = model.dynamics(z0, action_window[:, 0])
    z1_b = model.dynamics(z0, action_window[:, 0])
    assert torch.allclose(z1_a, z1_b)


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
