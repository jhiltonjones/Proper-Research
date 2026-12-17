"""Phase 5A Section 10 -- full-trajectory sequence replay buffer.

Official TD-MPC2 samples fixed-length subsequences uniformly from whole
stored episodes, never crossing an episode boundary and never
subsampling within one (confirmed, Phase 5A Section 3). This buffer
follows that: each `add_episode` call stores one full episode; sampling
picks an episode uniformly, then a start index uniformly from the valid
range *inside that episode* so a sampled window of `horizon+1`
observations never spans two different episodes.

Delay-window history: for the dynamics model's `action_window` input
(Section 9.3), each sampled step's action window is the `DELAY_WINDOW`
actions ending at that step, zero-padded with the episode's own leading
actions if the episode start is closer than `DELAY_WINDOW-1` steps --
never padded with another episode's actions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from proper_research.learning.phase5a_tdmpc2.models.world_model import ACTION_DIM, DELAY_WINDOW, OBS_DIM


@dataclass
class Episode:
    obs: list = field(default_factory=list)          # flat obs, len T+1
    actions: list = field(default_factory=list)       # len T
    rewards: list = field(default_factory=list)       # len T
    true_tips: list = field(default_factory=list)     # len T+1, privileged, decoder supervision only
    terminated_at_end: bool = False                    # True iff the episode's last transition was a geometric violation

    def __len__(self) -> int:
        return len(self.actions)


class SequenceReplayBuffer:
    def __init__(self, max_episodes: int = 500, horizon: int = 5, delay_window: int = DELAY_WINDOW):
        self.max_episodes = max_episodes
        self.horizon = horizon
        self.delay_window = delay_window
        self.episodes: list[Episode] = []

    def add_episode(self, ep: Episode) -> None:
        if len(ep) < 1:
            return  # an episode with zero transitions carries no trainable signal
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)

    def __len__(self) -> int:
        return len(self.episodes)

    def total_transitions(self) -> int:
        return sum(len(e) for e in self.episodes)

    def _action_window(self, ep: Episode, t: int) -> np.ndarray:
        """DELAY_WINDOW actions ending at index t (inclusive), zero-padded
        on the left -- never reaches into a different episode."""
        lo = t - self.delay_window + 1
        window = np.zeros((self.delay_window, ACTION_DIM), dtype=np.float32)
        for k in range(self.delay_window):
            idx = lo + k
            if idx >= 0:
                window[k] = ep.actions[idx]
        return window.reshape(-1)

    def sample(self, batch_size: int) -> dict:
        eligible = [e for e in self.episodes if len(e) >= 1]
        assert eligible, "no episodes with at least 1 transition in the buffer"

        obs_seq = np.zeros((batch_size, self.horizon + 1, OBS_DIM), dtype=np.float32)
        action_seq = np.zeros((batch_size, self.horizon, ACTION_DIM), dtype=np.float32)
        action_window_seq = np.zeros((batch_size, self.horizon, ACTION_DIM * self.delay_window), dtype=np.float32)
        reward_seq = np.zeros((batch_size, self.horizon), dtype=np.float32)
        true_tip_seq = np.zeros((batch_size, self.horizon + 1, 3), dtype=np.float32)
        done_seq = np.zeros((batch_size, self.horizon), dtype=np.float32)
        mask_seq = np.zeros((batch_size, self.horizon), dtype=np.float32)  # 1 until the episode actually ends (short episodes), then 0

        for b in range(batch_size):
            ep = eligible[np.random.randint(len(eligible))]
            T = len(ep)
            usable = min(self.horizon, T)
            start = np.random.randint(0, T - usable + 1)
            for k in range(usable):
                t = start + k
                obs_seq[b, k] = ep.obs[t]
                action_seq[b, k] = ep.actions[t]
                action_window_seq[b, k] = self._action_window(ep, t)
                reward_seq[b, k] = ep.rewards[t]
                true_tip_seq[b, k] = ep.true_tips[t]
                mask_seq[b, k] = 1.0
                is_last_transition_of_episode = (t == T - 1)
                done_seq[b, k] = 1.0 if (is_last_transition_of_episode and ep.terminated_at_end) else 0.0
            obs_seq[b, usable] = ep.obs[start + usable]
            true_tip_seq[b, usable] = ep.true_tips[start + usable]
            # k >= usable stays zero-filled with mask=0 -- never crosses into another episode

        return {
            "obs": obs_seq, "action": action_seq, "action_window": action_window_seq,
            "reward": reward_seq, "true_tip": true_tip_seq, "done": done_seq, "mask": mask_seq,
        }
