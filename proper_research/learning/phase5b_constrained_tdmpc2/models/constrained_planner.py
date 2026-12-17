"""Phase 5B Section 4 -- constrained MPPI planner.

Subclasses Phase 5A's `MPPIPlanner` (reusing its latent-rollout math
`_latent_rollout_return`/`limits_high` and the policy-prior-seeded +
Gaussian candidate generation UNCHANGED -- those are not what was wrong)
and replaces ONLY its single-step, TCP-workspace-blind
`_independent_feasibility_check` with full-horizon, multi-constraint
checking against `FullHorizonConstraintChecker` (see
`constraint_checker.py` and ../../runs/phase5b_constrained_tdmpc2_v1/
SECTION2_FAILURE_DIAGNOSIS.md for why that was the confirmed root cause
of every Phase 5A evaluation failure).

Cost/safety tradeoff (disclosed, not hidden -- see
SECTION4_CONSTRAINED_PLANNER.md for the measured numbers): the
TCP-workspace check needs real forward kinematics (~0.15ms/call,
closed-form, NOT the nonlinear beam solve) across every horizon stage
of every candidate; running it on EVERY MPPI iteration would cost
roughly `iterations x candidates x (horizon + delay_samples) x 0.15ms`,
which does not fit the 100ms control period at Phase 5A's candidate
counts. This planner therefore:
  - runs the CHEAP checks (box, velocity, acceleration -- pure
    arithmetic, no FK) on every iteration, to keep the elite-selection
    process away from grossly infeasible regions throughout
    optimization, as the directive requires ("Check candidate
    trajectories throughout the prediction horizon... Reject infeasible
    candidates before elite selection");
  - runs the EXPENSIVE FK-based TCP-workspace check once per decision,
    on the FINAL iteration's candidate pool (where it matters most,
    since only the final iteration's elites produce the output), and
  - ALWAYS independently re-verifies the full elite-averaged mean
    sequence (all constraint families, including TCP-workspace) after
    the loop ends, because averaging feasible candidates is not
    guaranteed to stay feasible under non-convex geometry (proven by
    direct FK-based counterexample, see
    test_constraint_checker.py::test_final_mean_reverification_...).
This is a disclosed, measured scope decision, not an unexamined
shortcut -- real timing is in SECTION13_REALTIME_PERFORMANCE.md.

Phase 5B Section 6 fix (also in this planner, same latent-rollout loop):
Phase 5A's planner held the ENTIRE 20-dim task vector (`TASK_DIM`:
desired_tip(3) + a 5-step Cartesian preview(15) + path_fraction(1) +
tracking_error(1) -- confirmed from `world_model.py`) frozen at its
CURRENT-tick value across every imagined horizon stage (confirmed by
reading `_latent_rollout_return`/the `pi_trajs` loop: both pass the same
`task`/`task_pi` tensor, unindexed by `t`, to `predicted_reward`/
`predicted_q`/`pi` at every step). This planner instead advances the
desired-tip/preview portion of the task vector by one preview slot per
horizon stage (`_shift_task_for_stage`), using ONLY the preview
information already present in the current real observation -- never a
future REALIZED measurement, since nothing from later in the real
episode is consulted. Physical dynamics (`model.dynamics`) never take
`task` as an input at all (confirmed by its call signature), so this
change can only affect the predicted REWARD/value/action choice, never
the predicted physical state for an identical action sequence -- the
exact invariant the directive requires, and it is checked directly by
`test_constrained_planner.py::test_identical_actions_give_identical_dynamics_regardless_of_task`.
"""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS, ActuatorLimits
from proper_research.learning.phase5a_tdmpc2.models.planner import MPPIPlanner, PlannerConfig, CONTROL_PERIOD_S
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker

PREVIEW_HORIZON = 5  # matches guidewire_env.REFERENCE_PREVIEW_HORIZON_USED


def shift_task_for_stage(task0: torch.Tensor, stage_t: int) -> torch.Tensor:
    """task0: (N, 20) = [desired_tip(3), preview(15 = 5x3), path_frac(1),
    track_err(1)]. Returns the task vector appropriate for evaluating the
    TRANSITION produced by the stage_t-th imagined action (i.e. the
    reference `stage_t + 1` real ticks ahead of the current decision),
    built ONLY from the preview already contained in `task0` -- clamped
    (terminal padding) once the horizon runs past the available preview,
    never a future realized measurement."""
    N = task0.shape[0]
    desired_now = task0[:, 0:3]
    preview = task0[:, 3:3 + PREVIEW_HORIZON * 3].reshape(N, PREVIEW_HORIZON, 3)
    future = torch.cat([desired_now.unsqueeze(1), preview], dim=1)  # (N, 6, 3): idx0=now, idx1..5=preview
    last_idx = future.shape[1] - 1
    idx = min(stage_t + 1, last_idx)
    new_desired = future[:, idx]
    new_preview = torch.stack([future[:, min(idx + k, last_idx)] for k in range(1, PREVIEW_HORIZON + 1)], dim=1)
    new_task = task0.clone()
    new_task[:, 0:3] = new_desired
    new_task[:, 3:3 + PREVIEW_HORIZON * 3] = new_preview.reshape(N, -1)
    return new_task


def clip_candidates_to_acceleration_feasible(candidates_env: np.ndarray, prev_action_real: np.ndarray,
                                              limits: ActuatorLimits, dt: float = CONTROL_PERIOD_S) -> np.ndarray:
    """candidates_env: (N, H, 7). Clips the JOINT components (0:6) of
    every candidate's EVERY horizon stage to the nearest acceleration-
    feasible delta from the stage before it (stage 0 relative to the
    real previous accepted action), sequentially over H -- needed
    because i.i.d. Gaussian/policy-prior candidate generation (inherited
    unchanged from Phase 5A's `MPPIPlanner`) has no awareness of the
    acceleration constraint Section 4 added to the FEASIBILITY CHECK.

    Without this, confirmed directly: essentially NONE of a candidate
    batch satisfies the acceleration margin at any MPPI iteration (the
    feasible band is +/-0.04 rad/tick, versus `init_std=0.5` --
    `num_elites` iterative re-centering does not reliably find this
    narrow a band in 3 iterations), so `plan()` always fell back to the
    verified zero-hold, making the planner degenerate to doing nothing
    regardless of the task. 0.99 safety factor against the same
    floating-point boundary issue found in
    `section9_train_campaign.select_training_action`."""
    max_delta = 0.99 * limits.joint_acceleration_limit_rad_s2 * dt
    clipped = candidates_env.copy()
    prev = np.broadcast_to(prev_action_real[:6], (candidates_env.shape[0], 6)).copy()
    for t in range(candidates_env.shape[1]):
        delta = np.clip(clipped[:, t, :6] - prev, -max_delta, max_delta)
        clipped[:, t, :6] = prev + delta
        prev = clipped[:, t, :6]
    return clipped


class ConstrainedMPPIPlanner(MPPIPlanner):
    def __init__(self, model: WorldModel, plant: NonlinearFreeSpacePlant, cfg: PlannerConfig = PlannerConfig(),
                 limits: ActuatorLimits = DEFAULT_LIMITS):
        super().__init__(model, cfg, limits)
        self.checker = FullHorizonConstraintChecker(plant, limits)

    @torch.no_grad()
    def _latent_rollout_return(self, z0: torch.Tensor, task0: torch.Tensor, action_window_history: torch.Tensor,
                                candidates_unit: torch.Tensor) -> torch.Tensor:
        """Section 6 fix: task vector is re-indexed into the real preview
        at every horizon stage (`shift_task_for_stage`), instead of being
        held frozen at the current tick's value for the whole horizon."""
        cfg = self.cfg
        N, H, A = candidates_unit.shape
        candidates_env = candidates_unit * torch.as_tensor(self.limits_high(), dtype=candidates_unit.dtype)
        z = z0.expand(N, -1).clone()
        task_n = task0.expand(N, -1)
        window_len = action_window_history.shape[0] + 1
        hist = action_window_history.unsqueeze(0).expand(N, -1, -1).clone()
        total_return = torch.zeros(N)
        for t in range(H):
            a_t = candidates_env[:, t]
            action_window = torch.cat([hist, a_t.unsqueeze(1)], dim=1).reshape(N, -1)
            task_t = shift_task_for_stage(task_n, t)
            r = self.model.predicted_reward(z, a_t, task_t)
            total_return += (cfg.gamma ** t) * r
            z = self.model.dynamics(z, action_window)
            hist = torch.cat([hist[:, 1:], a_t.unsqueeze(1)], dim=1)
        task_terminal = shift_task_for_stage(task_n, H - 1)
        terminal_action, _, _ = self.model.pi(z, task_terminal, deterministic=True)
        terminal_q = self.model.predicted_q(z, terminal_action, task_terminal, reduce="mean")
        total_return += (cfg.gamma ** H) * terminal_q
        return total_return

    @torch.no_grad()
    def plan(self, obs_flat: np.ndarray, action_window_history: np.ndarray,
              c_hist_real: list[np.ndarray], L_real: float, prev_action_real: np.ndarray) -> tuple[np.ndarray, dict]:
        """Extra required args (not in Phase 5A's signature): the REAL
        `DelayAccumulator.c_hist`, `.L`, and the real previous accepted
        action, needed for full-horizon geometric feasibility checking
        independent of the learned model."""
        cfg = self.cfg
        obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
        obs_phys, task = split_obs(obs_t)
        z0 = self.model.encode(obs_phys)
        hist_t = torch.as_tensor(action_window_history, dtype=torch.float32)

        action_dim = self.model.action_dim
        mean = self._warm_mean if self._warm_mean is not None else torch.zeros(cfg.horizon, action_dim)
        std = torch.full((cfg.horizon, action_dim), cfg.init_std)

        diag = {
            "num_candidates_proposed": 0, "num_feasible_final_iter": 0,
            "rejection_reasons_final_iter": {}, "min_margin_box": None, "min_margin_tcp": None,
            "min_margin_vel": None, "min_margin_accel": None, "fallback_used": False,
            "fallback_reason": None, "infeasibility_termination": False, "final_selected_margin": None,
        }
        last_candidates_env = None
        last_returns = None
        last_feas = None

        for it in range(cfg.iterations):
            gaussian_samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(cfg.num_samples, cfg.horizon, action_dim)

            pi_trajs = torch.zeros(cfg.num_pi_trajs, cfg.horizon, action_dim)
            z_pi = z0.expand(cfg.num_pi_trajs, -1).clone()
            task_pi_n = task.expand(cfg.num_pi_trajs, -1)
            hist_pi = hist_t.unsqueeze(0).expand(cfg.num_pi_trajs, -1, -1).clone()
            for t in range(cfg.horizon):
                task_pi = shift_task_for_stage(task_pi_n, t)  # Section 6 fix: advance the reference, not frozen
                a_unit, _, _ = self.model.pi(z_pi, task_pi, deterministic=False)
                pi_trajs[:, t] = a_unit
                a_env = a_unit * torch.as_tensor(self.limits_high())
                action_window = torch.cat([hist_pi, a_env.unsqueeze(1)], dim=1).reshape(cfg.num_pi_trajs, -1)
                z_pi = self.model.dynamics(z_pi, action_window)
                hist_pi = torch.cat([hist_pi[:, 1:], a_env.unsqueeze(1)], dim=1)

            candidates = torch.cat([gaussian_samples, pi_trajs], dim=0).clamp(-1.0, 1.0)
            candidates_env_raw = (candidates * torch.as_tensor(self.limits_high())).numpy()
            candidates_env = clip_candidates_to_acceleration_feasible(candidates_env_raw, prev_action_real, self.limits)
            # Re-derive the UNIT-interval candidates from the clipped env actions so the
            # cost rollout and the elite mean/std update are consistent with what is
            # actually checked for feasibility below -- not the pre-clip raw samples.
            candidates = torch.as_tensor(candidates_env / self.limits_high(), dtype=torch.float32)
            returns = self._latent_rollout_return(z0, task, hist_t, candidates)

            is_final_iter = (it == cfg.iterations - 1)
            feas = self.checker.check_batch(c_hist_real, L_real, prev_action_real, candidates_env, check_tcp=is_final_iter)

            diag["num_candidates_proposed"] += candidates_env.shape[0]
            last_candidates_env, last_returns, last_feas = candidates_env, returns, feas

            returns_adj = returns.clone()
            returns_adj[~torch.as_tensor(feas.feasible)] = -1e6
            if feas.feasible.any():
                elite_idx = torch.topk(returns_adj, min(cfg.num_elites, int(feas.feasible.sum()))).indices
            else:
                elite_idx = torch.topk(returns, cfg.num_elites).indices  # exploration continues; hard gate applied only at final output
            elites = candidates[elite_idx]
            mean = elites.mean(dim=0)
            # `unbiased=False`: with feasibility screening, the elite set can
            # shrink to a SINGLE candidate (when only 1 of the batch passes
            # the acceleration/box/vel/tcp check). `.std(unbiased=True)`
            # (PyTorch's default) divides by (n-1)=0 for n=1, giving NaN,
            # which then corrupts every candidate sampled on the NEXT
            # iteration and crashes the FK call downstream (confirmed
            # directly -- this is how Section 10's first horizon-comparison
            # run crashed). `unbiased=False` gives a finite 0 for n=1,
            # which `.clamp_min(cfg.min_std)` then correctly raises.
            std = elites.std(dim=0, unbiased=False).clamp_min(cfg.min_std)

        self._warm_mean = torch.cat([mean[1:], mean[-1:]], dim=0)

        diag["num_feasible_final_iter"] = int(last_feas.feasible.sum())
        reasons = {}
        for r in last_feas.rejection_reason:
            if r is not None:
                reasons[r] = reasons.get(r, 0) + 1
        diag["rejection_reasons_final_iter"] = reasons
        diag["min_margin_box"] = float(np.min(last_feas.margin_box))
        diag["min_margin_tcp"] = float(np.nanmin(last_feas.margin_tcp)) if not np.all(np.isnan(last_feas.margin_tcp)) else None
        diag["min_margin_vel"] = float(np.min(last_feas.margin_vel))
        diag["min_margin_accel"] = float(np.min(last_feas.margin_accel))

        mean_seq_env = (mean * torch.as_tensor(self.limits_high())).numpy()
        feasible_mean, mean_margins = self.checker.check_single(c_hist_real, L_real, prev_action_real, mean_seq_env, check_tcp=True)

        if feasible_mean:
            chosen_env = mean_seq_env[0].astype(np.float32)
            diag["final_selected_margin"] = mean_margins
        else:
            diag["fallback_used"] = True
            if last_feas.feasible.any():
                feasible_idx = np.where(last_feas.feasible)[0]
                best_among_feasible = feasible_idx[torch.argmax(last_returns[torch.as_tensor(last_feas.feasible)]).item()]
                chosen_env = last_candidates_env[best_among_feasible, 0].astype(np.float32)
                diag["fallback_reason"] = "elite_mean_failed_reverification_used_best_individually_feasible_candidate"
                _, diag["final_selected_margin"] = self.checker.check_single(
                    c_hist_real, L_real, prev_action_real, last_candidates_env[best_among_feasible], check_tcp=True)
            else:
                zero_seq = np.zeros((cfg.horizon, 7))
                zero_feasible, zero_margins = self.checker.check_single(c_hist_real, L_real, prev_action_real, zero_seq, check_tcp=True)
                if zero_feasible:
                    chosen_env = zero_seq[0].astype(np.float32)
                    diag["fallback_reason"] = "no_feasible_candidate_used_verified_zero_hold"
                    diag["final_selected_margin"] = zero_margins
                else:
                    chosen_env = zero_seq[0].astype(np.float32)
                    diag["infeasibility_termination"] = True
                    diag["fallback_reason"] = "no_admissible_action_including_zero_hold"
                    diag["final_selected_margin"] = zero_margins

        return chosen_env, diag


__all__ = ["ConstrainedMPPIPlanner", "shift_task_for_stage", "PREVIEW_HORIZON"]
