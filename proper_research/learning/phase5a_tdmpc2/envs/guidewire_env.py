"""Phase 5A Sections 5-7 -- schedule-independent, Gymnasium-compatible
free-space magnetic guidewire tracking environment.

Reuses the existing `Phase4AWorldModelEnv` (which itself reuses the
corrected Phase 3F `FreeSpaceMPCEnv`/`NonlinearFreeSpacePlant`) for all
physics, delay modeling, and dynamics randomization -- no new magnetic
beam implementation is written here, per the directive's explicit
instruction. This module only adds: a thin Gymnasium `gym.Env` shell
(observation/action spaces, standard reset/step signatures), the
observable/task-info -> flat-vector encoding the learned agent actually
sees (Section 6), a reward (`reward.py`, Section 8), and the
save/restore/evaluate-candidate-sequences API Section 5 and Section 13
need for planning without touching real environment history.

Schedule-independence (confirmed, not assumed -- Phase 5A Section 3/9's
own review): `Phase4AWorldModelEnv.step()`/`_measure_and_observe()` never
reference `FreeSpaceMPCEnv.schedule`/`.analytical`/`.learned` (confirmed
by reading `env.py`'s source -- those fields are built in `__init__` for
OTHER, unused-here diagnostic methods only). The only reference
information that reaches this env's observation is
`TaskInfo.desired_tip_rel_base_m` / `reference_preview_rel_base_m` --
genuine Cartesian positions, never a joint-space schedule or Jacobian --
exactly what the directive's Section 5 explicitly permits.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import (
    DynamicsRandomizationConfig, ENVIRONMENT_A_NOMINAL,
)
from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
from proper_research.learning.phase5a_tdmpc2.envs.reward import RewardConfig, compute_step_reward
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import (
    RewardConfigV2, compute_step_reward as compute_step_reward_v2,
)

REFERENCE_PREVIEW_HORIZON_USED = 5  # how much of the env's own preview window we flatten into the observation
# ObservableState (A) fields actually exposed to the policy, Section 6:
# q(6) + insertion_obs(1) + magnet_pos(3) + dipole_dir(3) + measured_tip(3)
# + previous_action(7) = 23 (matches FLAT_VECTOR_DIM elsewhere in the repo)
OBS_A_DIM = 23
# TaskInfo (B) fields: desired_tip(3) + preview(REFERENCE_PREVIEW_HORIZON_USED*3)
# + path_fraction(1) + tracking_error_mm(1)
TASK_B_DIM = 3 + REFERENCE_PREVIEW_HORIZON_USED * 3 + 1 + 1
FLAT_OBS_DIM = OBS_A_DIM + TASK_B_DIM


def _flatten_observation(obs, task) -> np.ndarray:
    a_vec = obs.as_flat_vector()
    desired = task.desired_tip_rel_base_m if task.desired_tip_rel_base_m is not None else np.zeros(3)
    preview = task.reference_preview_rel_base_m
    if preview is None or len(preview) == 0:
        preview_flat = np.zeros(REFERENCE_PREVIEW_HORIZON_USED * 3)
    else:
        preview = np.asarray(preview)
        k = min(REFERENCE_PREVIEW_HORIZON_USED, preview.shape[0])
        preview_flat = np.zeros(REFERENCE_PREVIEW_HORIZON_USED * 3)
        preview_flat[: k * 3] = preview[:k].reshape(-1)
    path_frac = task.path_fraction_complete if task.path_fraction_complete is not None else 0.0
    track_err = task.tracking_error_mm if task.tracking_error_mm is not None else 0.0
    b_vec = np.concatenate([desired, preview_flat, [path_frac], [track_err]])
    return np.concatenate([a_vec, b_vec]).astype(np.float32)


@dataclass
class CandidateResult:
    tips_m: np.ndarray
    rewards: list
    total_reward: float
    terminated: bool
    truncated: bool
    min_feasibility_margin_m: float


class GuidewireTrackingEnv(gym.Env):
    """Gymnasium-compatible free-space magnetic guidewire tracking env.
    No precomputed Jacobian schedule or offline joint trajectory is ever
    exposed to the agent (confirmed above); the agent may receive a
    desired Cartesian tip path only."""

    metadata = {"render_modes": [None, "rgb_array"]}

    def __init__(self, *, plan_dir: str | None = None, dynamics_config: DynamicsRandomizationConfig = ENVIRONMENT_A_NOMINAL,
                 dynamics_family: str = "A_nominal", reward_config: RewardConfig | RewardConfigV2 | None = None,
                 reward_version: str = "v1",
                 render_mode: str | None = None, max_steps: int | None = None,
                 reference_override=None, start_index: int = 0) -> None:
        """`reward_version`: "v1" (default, Phase 5A's original reward --
        unchanged behavior for every existing caller that omits this arg)
        or "v2" (Phase 5B Section 5's `RewardConfigV2`, Phase 5C Section 2's
        actual wiring-in). `reward_config`, if given, must match
        `reward_version`'s type."""
        super().__init__()
        self._env = Phase4AWorldModelEnv(plan_dir=plan_dir, action_history_len=3, max_steps=max_steps,
                                          reference_override=reference_override, start_index=start_index)
        self._dynamics_config = dynamics_config
        self._dynamics_family = dynamics_family
        self._reward_version = reward_version
        if reward_version == "v2":
            self._reward_cfg = reward_config or RewardConfigV2()
            assert isinstance(self._reward_cfg, RewardConfigV2)
        elif reward_version == "v1":
            self._reward_cfg = reward_config or RewardConfig()
            assert isinstance(self._reward_cfg, RewardConfig)
        else:
            raise ValueError(f"unknown reward_version {reward_version!r}, expected 'v1' or 'v2'")
        self.render_mode = render_mode

        limits = DEFAULT_LIMITS
        low = np.array([-limits.joint_velocity_limit_rad_s] * 6 + [-limits.insertion_rate_limit_m_s], dtype=np.float32)
        high = -low
        self.action_space = spaces.Box(low=low, high=high, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(FLAT_OBS_DIM,), dtype=np.float32)

        self._last_obs = self._last_priv = self._last_task = None
        self._prev_task = None
        self._prev_action = np.zeros(7, dtype=np.float32)

    # ------------------------------------------------------------ gym.Env API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        obs, priv, task = self._env.reset(seed=seed, dynamics_config=self._dynamics_config, dynamics_family=self._dynamics_family)
        self._last_obs, self._last_priv, self._last_task = obs, priv, task
        self._prev_task = None
        self._prev_action = np.zeros(7, dtype=np.float32)
        self._prev_insertion_m = priv.true_insertion_m
        self._tracking_err_sum = 0.0
        self._tracking_err_count = 0
        info = {"true_tip_rel_base_m": priv.true_tip_rel_base_m.copy(), "true_insertion_m": priv.true_insertion_m}
        return _flatten_observation(obs, task), info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(7)
        result = self._env.step(action)
        self._prev_task, self._last_obs, self._last_priv, self._last_task = self._last_task, result.observable, result.privileged, result.task

        if result.task.tracking_error_mm is not None:
            self._tracking_err_sum += float(result.task.tracking_error_mm)
            self._tracking_err_count += 1
        episode_mean_tracking_error_mm = (
            self._tracking_err_sum / self._tracking_err_count if self._tracking_err_count > 0 else None
        )

        if self._reward_version == "v2":
            reward, reward_terms = compute_step_reward_v2(
                task_info=result.task, prev_task_info=self._prev_task, true_tip_m=result.privileged.true_tip_rel_base_m,
                action=action, previous_action=self._prev_action, terminated=result.terminated, truncated=result.truncated,
                insertion_m=result.privileged.true_insertion_m, prev_insertion_m=self._prev_insertion_m,
                episode_mean_tracking_error_mm=episode_mean_tracking_error_mm,
                cfg=self._reward_cfg,
            )
        else:
            reward, reward_terms = compute_step_reward(
                task_info=result.task, prev_task_info=self._prev_task, true_tip_m=result.privileged.true_tip_rel_base_m,
                action=action, previous_action=self._prev_action, terminated=result.terminated, truncated=result.truncated,
                cfg=self._reward_cfg,
            )
        self._prev_action = action.copy()
        self._prev_insertion_m = result.privileged.true_insertion_m

        info = dict(result.info)
        info["reward_terms"] = reward_terms
        info["true_tip_rel_base_m"] = result.privileged.true_tip_rel_base_m.copy()
        info["true_insertion_m"] = result.privileged.true_insertion_m
        info["tracking_error_mm"] = result.task.tracking_error_mm
        return _flatten_observation(result.observable, result.task), reward, result.terminated, result.truncated, info

    def render(self):
        if self._last_priv is None:
            return None
        return self._last_priv.node_positions_rel_base_m.copy()

    # ------------------------------------------------------------ Section 5's explicit extra API
    def get_observation(self):
        return self._last_obs

    def get_privileged_state(self):
        return self._last_priv

    def get_task_info(self):
        return self._last_task

    def save_state(self) -> dict:
        return {
            "env_state": self._env.get_state(), "last_obs": self._last_obs, "last_priv": self._last_priv,
            "last_task": self._last_task, "prev_task": self._prev_task, "prev_action": self._prev_action.copy(),
            "prev_insertion_m": self._prev_insertion_m,
            "tracking_err_sum": self._tracking_err_sum, "tracking_err_count": self._tracking_err_count,
        }

    def restore_state(self, state: dict) -> None:
        self._env.restore_state(state["env_state"])
        self._last_obs, self._last_priv, self._last_task = state["last_obs"], state["last_priv"], state["last_task"]
        self._prev_task = state["prev_task"]
        self._prev_action = state["prev_action"].copy()
        self._prev_insertion_m = state["prev_insertion_m"]
        self._tracking_err_sum = state["tracking_err_sum"]
        self._tracking_err_count = state["tracking_err_count"]

    def evaluate_candidate_sequences(self, action_sequences: list[np.ndarray]) -> list[CandidateResult]:
        """Evaluate several hypothetical action sequences from the CURRENT
        real state, each starting from the same snapshot (never from the
        result of a previous candidate), restoring real history exactly
        once all candidates are done -- so hypothetical rollouts can never
        contaminate the persistent real environment (directive's explicit
        Section 13 requirement, exposed here as Section 5 asks)."""
        snapshot = self.save_state()
        results = []
        for seq in action_sequences:
            self.restore_state(snapshot)
            tips, rewards = [], []
            terminated = truncated = False
            min_margin = float("inf")
            for a in seq:
                _, r, terminated, truncated, info = self.step(a)
                tips.append(info["true_tip_rel_base_m"].copy())
                rewards.append(r)
                margin = min(info.get("tcp_margin_m", float("inf")), info.get("joint_insertion_margin", float("inf")))
                min_margin = min(min_margin, margin)
                if terminated:
                    break
            results.append(CandidateResult(tips_m=np.array(tips), rewards=rewards, total_reward=float(sum(rewards)),
                                            terminated=terminated, truncated=truncated, min_feasibility_margin_m=min_margin))
        self.restore_state(snapshot)
        return results


__all__ = ["GuidewireTrackingEnv", "CandidateResult", "FLAT_OBS_DIM", "_flatten_observation"]
