"""Phase 5D Section 7 -- the structured constrained planner: the SAME
CEM/MPPI candidate-generation, feasibility-gated elite-selection, and
fallback-chain structure as `ConstrainedMPPIPlanner.plan()` (copied,
not reimplemented differently -- same iterations/num_samples/num_elites
semantics, same `FullHorizonConstraintChecker` reused unmodified, same
3-tier fallback: verified elite mean -> best individually-feasible
candidate -> verified zero-hold), but scored by the EXPLICIT V2
objective over a predicted tip trajectory (`score_tip_trajectory`)
instead of a neural world-model rollout. No learned policy prior exists
in this branch, so candidates are pure Gaussian-mean/std CEM samples
(plus the analytical teacher's own candidate, included every iteration
as a reasonable prior -- not a new architecture, the same teacher this
whole project already uses elsewhere).

This is NOT "unchanged TD-MPC2" and is not described as such anywhere:
it is a constrained predictive planner over an explicit physical
predictor and an explicit, audited reward -- "structured model-based
planning," no learned value/policy network involved at all.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import ActuatorLimits, DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import clip_candidates_to_acceleration_feasible
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5d_structured_prediction.models.explicit_objective import (
    predict_tips_jacobian, predict_tips_structured, score_tip_trajectory,
)
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import propagate_state7_sequence

Array = np.ndarray


@dataclass
class StructuredPlannerConfig:
    horizon: int = 5
    num_samples: int = 48
    num_elites: int = 8
    iterations: int = 3
    init_std: float = 0.5
    min_std: float = 0.05
    gamma: float = 0.95


class StructuredMPPIPlanner:
    def __init__(self, plant: NonlinearFreeSpacePlant, cfg: StructuredPlannerConfig = StructuredPlannerConfig(),
                 limits: ActuatorLimits = DEFAULT_LIMITS, variant: str = "structured", structured_model=None,
                 teacher=None, seed: int = 0):
        self.plant = plant
        self.cfg = cfg
        self.limits = limits
        self.checker = FullHorizonConstraintChecker(plant, limits)
        self.variant = variant  # "structured" (B) or "jacobian" (A)
        self.structured_model = structured_model
        self.teacher = teacher
        self._warm_mean: Array | None = None
        self._rng = np.random.default_rng(seed)  # own seeded RNG -- CEM sampling used the
        # unseeded global `np.random.randn` before this revision, a real source of run-to-run
        # variance across repeats that this round's emphasis on reproducibility caught.

    def limits_high(self) -> Array:
        return np.array([self.limits.joint_velocity_limit_rad_s] * 6 + [self.limits.insertion_rate_limit_m_s])

    def _predict_tips(self, present_tip: Array, present_state7: Array, state7_seq: list[Array],
                       cached_lin=None) -> Array:
        if self.variant == "jacobian":
            lin = cached_lin
            if lin is None:
                from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
                lin = linearize(self.plant, present_state7)
            return np.array([lin.predict(s7) for s7 in state7_seq])
        return predict_tips_structured(self.structured_model, self.plant, present_tip, present_state7, state7_seq)

    def plan(self, present_tip_base_m: Array, c_hist_real: list[Array], L_real: float, prev_action_real: Array,
              desired_tip_sequence_base_m: Array, episode_mean_tracking_error_mm: float | None,
              n_ticks_elapsed: int, env_for_teacher=None) -> tuple[Array, dict]:
        cfg = self.cfg
        H = cfg.horizon
        limits_high = self.limits_high()
        mean = self._warm_mean if self._warm_mean is not None else np.zeros((H, 7))
        std = np.full((H, 7), cfg.init_std)
        present_state7 = np.concatenate([c_hist_real[-1], [L_real]])

        # `present_state7` is the real, actual simulator state at this tick --
        # identical for every candidate and every CEM iteration within THIS
        # `plan()` call. The Jacobian linearizes about exactly this one point,
        # so it is computed once here and reused, instead of re-solving the
        # same linearization redundantly per candidate (a speed optimization
        # only -- the result is mathematically identical either way).
        cached_lin = None
        if self.variant == "jacobian":
            from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
            cached_lin = linearize(self.plant, present_state7)

        diag = {"fallback_used": False, "fallback_reason": None, "num_feasible_final_iter": 0}
        last_candidates_env = last_returns = last_feasible = None

        for it in range(cfg.iterations):
            gaussian_unit = (mean + std * self._rng.standard_normal((cfg.num_samples, H, 7))).clip(-1, 1)
            candidates_env_raw = gaussian_unit * limits_high
            candidates_env = clip_candidates_to_acceleration_feasible(candidates_env_raw, prev_action_real, self.limits)

            if self.teacher is not None and env_for_teacher is not None and it == 0:
                from proper_research.learning.phase5d_structured_prediction.scripts.section6_matched_ranking import get_teacher_sequence
                teacher_seq = get_teacher_sequence(env_for_teacher, self.teacher, H)
                candidates_env = np.concatenate([candidates_env, teacher_seq[None]], axis=0)

            N = candidates_env.shape[0]
            returns = np.zeros(N)
            for i in range(N):
                state7_seq_i = propagate_state7_sequence(c_hist_real, L_real, prev_action_real, candidates_env[i])
                tips_i = self._predict_tips(present_tip_base_m, present_state7, state7_seq_i, cached_lin)
                score_i = score_tip_trajectory(tips_i, state7_seq_i, prev_action_real, present_state7, candidates_env[i],
                                                 desired_tip_sequence_base_m, episode_mean_tracking_error_mm, n_ticks_elapsed, cfg.gamma)
                returns[i] = score_i["finite_horizon_return"]

            is_final_iter = (it == cfg.iterations - 1)
            feas = self.checker.check_batch(c_hist_real, L_real, prev_action_real, candidates_env, check_tcp=is_final_iter)
            last_candidates_env, last_returns, last_feasible = candidates_env, returns, feas

            returns_adj = returns.copy()
            returns_adj[~feas.feasible] = -1e6
            if feas.feasible.any():
                elite_idx = np.argsort(-returns_adj)[:min(cfg.num_elites, int(feas.feasible.sum()))]
            else:
                elite_idx = np.argsort(-returns)[:cfg.num_elites]
            elites_unit = candidates_env[elite_idx] / limits_high
            mean = elites_unit.mean(axis=0)
            std = np.maximum(elites_unit.std(axis=0), cfg.min_std)

        self._warm_mean = np.concatenate([mean[1:], mean[-1:]], axis=0)
        diag["num_feasible_final_iter"] = int(last_feasible.feasible.sum())

        mean_seq_env = mean * limits_high
        feasible_mean, mean_margins = self.checker.check_single(c_hist_real, L_real, prev_action_real, mean_seq_env, check_tcp=True)
        if feasible_mean:
            chosen = mean_seq_env[0].astype(np.float32)
            diag["final_selected_margin"] = {k: v for k, v in mean_margins.items() if k != "reason"}
        else:
            diag["fallback_used"] = True
            if last_feasible.feasible.any():
                feasible_idx = np.where(last_feasible.feasible)[0]
                best = feasible_idx[np.argmax(last_returns[last_feasible.feasible])]
                chosen = last_candidates_env[best, 0].astype(np.float32)
                diag["fallback_reason"] = "elite_mean_failed_reverification_used_best_individually_feasible_candidate"
            else:
                zero_seq = np.zeros((H, 7))
                zero_feasible, zero_margins = self.checker.check_single(c_hist_real, L_real, prev_action_real, zero_seq, check_tcp=True)
                chosen = zero_seq[0].astype(np.float32)
                diag["fallback_reason"] = "no_feasible_candidate_used_verified_zero_hold" if zero_feasible else "infeasibility_termination"
                diag["infeasibility_termination"] = not zero_feasible
        return chosen, diag


__all__ = ["StructuredMPPIPlanner", "StructuredPlannerConfig"]
