"""Phase 5A Section 13 -- sampling-based (MPPI-style) predictive planner.

Scaled-down version of official TD-MPC2's own planner (confirmed
structure, Phase 5A Section 3): policy-prior-seeded + Gaussian-sampled
candidate action sequences, evaluated by LATENT rollout through the
learned world model (never the real simulator -- the whole point of
planning in latent space is to be fast enough for real-time use),
iterative elite reweighting, execute-only-the-first-action-then-replan,
warm-started mean/std across planning calls. Scaled down: elite update
is a plain mean/std of the elite set (not the official's score-weighted
softmax average) and bounded sample counts -- both disclosed deviations
appropriate for this problem's much smaller action/latent space, not
claimed equivalent to the official method's own tuning.

**Independent feasibility checking (directive's explicit requirement)**:
the planner's chosen action is checked with NO involvement of the
learned world model at all -- a trusted one-step Euler extrapolation
(`q_next ~= q + u_joint*dt`, `L_next ~= L + u_L*dt`, the real control
period `dt`) through the existing, reused `constraints.py` margin
functions (`joint_insertion_box_margin`, `velocity_margin`) and the
real, deployed `ActuatorLimits`. If the extrapolated next state or the
raw requested velocity would violate a hard limit, the planner falls
back to the zero action (hold) rather than trusting the learned model's
own (possibly wrong) assessment of feasibility. Disclosed scope
limitation: `tcp_workspace_margin_m` is NOT included in this check --
it needs the magnet position in the ROBOT frame, whereas this phase's
ObservableState only carries the beam-BASE-frame magnet position
(Section 6); wiring up the frame transform was scoped out of this
already-large bounded pilot (consistent with `constraints.py`'s own
documented, disclosed scope limits).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from proper_research.learning.phase3a_sim.constraints import joint_insertion_box_margin, velocity_margin
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS, ActuatorLimits
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs

CONTROL_PERIOD_S = 0.1  # matches phase3a_sim/delay_model.py's CONTROL_PERIOD_S


@dataclass
class PlannerConfig:
    horizon: int = 4
    num_samples: int = 64
    num_pi_trajs: int = 8
    num_elites: int = 8
    iterations: int = 3
    init_std: float = 0.5
    min_std: float = 0.05
    gamma: float = 0.95


class MPPIPlanner:
    def __init__(self, model: WorldModel, cfg: PlannerConfig = PlannerConfig(), limits: ActuatorLimits = DEFAULT_LIMITS):
        self.model = model
        self.cfg = cfg
        self.limits = limits
        self._warm_mean = None  # (horizon, action_dim) in [-1, 1] units, carried across plan() calls

    @torch.no_grad()
    def _latent_rollout_return(self, z0: torch.Tensor, task0: torch.Tensor, action_window_history: torch.Tensor,
                                candidates_unit: torch.Tensor) -> torch.Tensor:
        """candidates_unit: (N, horizon, action_dim) in [-1,1]. Returns
        (N,) discounted-return-plus-terminal-value for each candidate,
        rolled forward purely through the learned model's own latent
        dynamics/reward/Q (no real simulator call -- this is what makes
        planning fast enough to be real-time-feasible)."""
        cfg = self.cfg
        N, H, A = candidates_unit.shape
        candidates_env = candidates_unit * torch.as_tensor(self.limits_high(), dtype=candidates_unit.dtype)
        z = z0.expand(N, -1).clone()
        task = task0.expand(N, -1)
        # action_window_history: (delay_window-1, action_dim) real actions before this planning call
        window_len = action_window_history.shape[0] + 1
        hist = action_window_history.unsqueeze(0).expand(N, -1, -1).clone()  # (N, delay_window-1, A)
        total_return = torch.zeros(N)
        for t in range(H):
            a_t = candidates_env[:, t]
            action_window = torch.cat([hist, a_t.unsqueeze(1)], dim=1).reshape(N, -1)
            r = self.model.predicted_reward(z, a_t, task)
            total_return += (cfg.gamma ** t) * r
            z = self.model.dynamics(z, action_window)
            hist = torch.cat([hist[:, 1:], a_t.unsqueeze(1)], dim=1)
        terminal_action, _, _ = self.model.pi(z, task, deterministic=True)
        terminal_q = self.model.predicted_q(z, terminal_action, task, reduce="mean")
        total_return += (cfg.gamma ** H) * terminal_q
        return total_return

    def limits_high(self) -> np.ndarray:
        return np.array([self.limits.joint_velocity_limit_rad_s] * 6 + [self.limits.insertion_rate_limit_m_s], dtype=np.float32)

    @torch.no_grad()
    def plan(self, obs_flat: np.ndarray, action_window_history: np.ndarray) -> tuple[np.ndarray, dict]:
        """action_window_history: (delay_window-1, action_dim) the real
        previous actions immediately before this decision (oldest first).
        Returns (chosen_action_env_units[7], diagnostics)."""
        cfg = self.cfg
        obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
        obs_phys, task = split_obs(obs_t)
        z0 = self.model.encode(obs_phys)
        hist_t = torch.as_tensor(action_window_history, dtype=torch.float32)

        action_dim = cfg_action_dim = self.model.action_dim
        mean = self._warm_mean if self._warm_mean is not None else torch.zeros(cfg.horizon, action_dim)
        std = torch.full((cfg.horizon, action_dim), cfg.init_std)

        for _ in range(cfg.iterations):
            gaussian_samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(cfg.num_samples, cfg.horizon, action_dim)

            pi_trajs = torch.zeros(cfg.num_pi_trajs, cfg.horizon, action_dim)
            z_pi = z0.expand(cfg.num_pi_trajs, -1).clone()
            task_pi = task.expand(cfg.num_pi_trajs, -1)
            hist_pi = hist_t.unsqueeze(0).expand(cfg.num_pi_trajs, -1, -1).clone()
            for t in range(cfg.horizon):
                a_unit, _, _ = self.model.pi(z_pi, task_pi, deterministic=False)
                pi_trajs[:, t] = a_unit
                a_env = a_unit * torch.as_tensor(self.limits_high())
                action_window = torch.cat([hist_pi, a_env.unsqueeze(1)], dim=1).reshape(cfg.num_pi_trajs, -1)
                z_pi = self.model.dynamics(z_pi, action_window)
                hist_pi = torch.cat([hist_pi[:, 1:], a_env.unsqueeze(1)], dim=1)

            candidates = torch.cat([gaussian_samples, pi_trajs], dim=0).clamp(-1.0, 1.0)
            returns = self._latent_rollout_return(z0, task, hist_t, candidates)

            elite_idx = torch.topk(returns, cfg.num_elites).indices
            elites = candidates[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp_min(cfg.min_std)

        self._warm_mean = torch.cat([mean[1:], mean[-1:]], dim=0)  # shift for warm-start next call (official behavior)
        chosen_unit = mean[0].numpy()
        chosen_env = (chosen_unit * self.limits_high()).astype(np.float32)

        chosen_env, feasible, reason = self._independent_feasibility_check(obs_flat, chosen_env)
        diagnostics = {
            "latent_planned_return": float(returns.max().item()),
            "independent_feasibility_passed": feasible, "feasibility_reason": reason,
        }
        return chosen_env, diagnostics

    def _independent_feasibility_check(self, obs_flat: np.ndarray, action_env: np.ndarray) -> tuple[np.ndarray, bool, str]:
        """No learned model involved. q/L come straight out of
        ObservableState's own flattened layout (Section 6:
        q_meas_rad[0:6], insertion_obs_m[6])."""
        q = obs_flat[0:6]
        L = obs_flat[6]
        vmargin = velocity_margin(action_env, self.limits)
        if vmargin < 0:
            return np.zeros(7, dtype=np.float32), False, f"raw velocity exceeds limit, margin={vmargin:.4f}"
        q_next = q + action_env[:6] * CONTROL_PERIOD_S
        L_next = L + action_env[6] * CONTROL_PERIOD_S
        state7_next = np.concatenate([q_next, [L_next]])
        bmargin = joint_insertion_box_margin(state7_next, self.limits)
        if bmargin < 0:
            return np.zeros(7, dtype=np.float32), False, f"extrapolated next state exits joint/insertion box, margin={bmargin:.4f}"
        return action_env, True, "ok"

    def reset(self) -> None:
        self._warm_mean = None


__all__ = ["MPPIPlanner", "PlannerConfig", "CONTROL_PERIOD_S"]
