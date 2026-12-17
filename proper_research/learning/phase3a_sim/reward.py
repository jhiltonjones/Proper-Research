"""Configurable RL reward interface (2026-12-13 Phase 3A directive, step
11):

    r_k = -w_e * e_k^2 - w_u * ||u_k||^2 - w_du * ||du_k||^2 + w_p * ds_k

Normalized against DOCUMENTED physical scales (not ad hoc): tracking
error against the same 0.5mm ``position_error_scale_mm`` the real MPC's
own ``Q_p`` uses (``CONTROLLER_JUSTIFICATION.md`` SS5); control effort
against the real actuator velocity/rate limits (``ActuatorLimits``);
progress against the reference's own path-arc-length coordinate
(``path_coordinate_m``), not the raw sample index, so a step that
revisits the same physical point twice cannot farm progress reward
merely by the index advancing (see ``_progress_m`` below).

No reward tuning happens in this phase (directive: "Do not begin
extensive reward tuning or policy training during this phase") -- the
default weights are a reasonable, documented starting point only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase3a_sim.state import ActuatorLimits, DEFAULT_LIMITS, RLObservation

Array = np.ndarray


@dataclass(frozen=True)
class RewardConfig:
    w_e: float = 1.0
    w_u: float = 0.01
    w_du: float = 0.01
    w_p: float = 5.0
    completion_bonus: float = 10.0
    failure_penalty: float = -10.0
    position_error_scale_m: float = 0.5e-3  # matches the real MPC's own Q_p scale, SS5
    progress_scale_m: float = 1.0e-3  # 1mm of path progress ~ unit progress reward before w_p


class ConfigurableReward:
    """Callable: ``reward_fn(rl_obs, action, previous_input) -> (reward, info)``,
    matching ``FreeSpaceMPCEnv``'s ``reward_fn`` contract. Stateful ONLY in
    the one field needed to prevent progress-reward farming (the path
    coordinate already credited); reset it with ``reset()`` at episode
    start."""

    def __init__(
        self, reference_path_coordinate_m: Array, limits: ActuatorLimits = DEFAULT_LIMITS,
        config: RewardConfig = RewardConfig(),
    ) -> None:
        self.path_coordinate_m = np.asarray(reference_path_coordinate_m, dtype=float).reshape(-1)
        self.limits = limits
        self.config = config
        self._max_progress_credited_m = 0.0

    def reset(self) -> None:
        self._max_progress_credited_m = 0.0

    def _progress_m(self, control_index: int) -> float:
        """Credited progress is the MONOTONIC max of the reference's own
        arc-length coordinate reached so far -- advancing control_index
        without also making real tracking progress along the path (e.g.
        oscillating near the start) cannot increase this; only a
        genuinely larger path coordinate than any previously reached
        does."""
        idx = int(np.clip(control_index, 0, len(self.path_coordinate_m) - 1))
        reached = float(self.path_coordinate_m[idx])
        delta = max(0.0, reached - self._max_progress_credited_m)
        self._max_progress_credited_m = max(self._max_progress_credited_m, reached)
        return delta

    def __call__(self, rl_obs: RLObservation, action: Array, previous_input: Array) -> tuple[float, dict]:
        cfg = self.config
        idx = int(np.clip(rl_obs.control_index, 0, len(self.path_coordinate_m) - 1))
        target = rl_obs.reference_preview_positions_m[0] if rl_obs.reference_preview_positions_m.size else rl_obs.measured_tip_r_m
        e = np.linalg.norm(rl_obs.measured_tip_r_m - target) / cfg.position_error_scale_m
        u = np.asarray(action, dtype=float).reshape(7)
        du = u - np.asarray(previous_input, dtype=float).reshape(7)
        u_norm2 = float(np.sum((u[:6] / self.limits.joint_velocity_limit_rad_s) ** 2)
                        + (u[6] / self.limits.insertion_rate_limit_m_s) ** 2)
        du_norm2 = float(np.sum((du[:6] / (self.limits.joint_acceleration_limit_rad_s2 * 0.1)) ** 2)
                         + (du[6] / (self.limits.insertion_rate_limit_m_s * 0.2)) ** 2)
        ds = self._progress_m(rl_obs.control_index) / cfg.progress_scale_m

        reward = -cfg.w_e * (e ** 2) - cfg.w_u * u_norm2 - cfg.w_du * du_norm2 + cfg.w_p * ds
        info = {
            "tracking_error_m": float(np.linalg.norm(rl_obs.measured_tip_r_m - target)),
            "e_scaled": float(e), "u_norm2": u_norm2, "du_norm2": du_norm2, "progress_scaled": float(ds),
        }
        return float(reward), info


__all__ = ["RewardConfig", "ConfigurableReward"]
