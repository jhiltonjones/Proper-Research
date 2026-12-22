"""Phase 5D Section 5 -- explicit objective wiring for the structured
planner. Reuses the SAME audited V2 reward function the real environment
and the original TD-MPC2 training use (`compute_step_reward` from
`phase5b_constrained_tdmpc2/envs/reward.py`), imported and called
directly -- never reimplemented -- fed PREDICTED physical quantities
(tip position, propagated insertion) and known command quantities
(action, previous action). No learned reward head anywhere in this
module. No learned terminal value: `rollout_structured_cost` sums
exactly H per-step rewards and stops -- the finite-horizon limitation
this implies is reported explicitly wherever this function is used
(Section 6/7 write-ups), not silently extended.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import RewardConfigV2, compute_step_reward
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import (
    StructuredTipPredictor, build_structured_input, propagate_state7_sequence,
)

Array = np.ndarray


@dataclass
class _MiniTaskInfo:
    """Only the one field `compute_step_reward` actually reads from
    `task_info`/`prev_task_info` -- avoids constructing a full TaskInfo
    for a candidate the real episode never saw."""
    desired_tip_rel_base_m: Array | None


def score_tip_trajectory(tips_base_m: Array, state7_seq: list[Array], prev_action_real: Array,
                          present_state7: Array, action_sequence_env: Array, desired_tip_sequence_base_m: Array,
                          episode_mean_tracking_error_mm_start: float | None, n_ticks_elapsed_start: int,
                          gamma: float = 0.95, cfg: RewardConfigV2 = RewardConfigV2()) -> dict:
    """Shared scorer: given an ALREADY-COMPUTED (H,3) tip trajectory --
    from any of the 3 evaluators (analytical Jacobian, structured
    learned model, or the real nonlinear-plant oracle) -- applies the
    SAME explicit V2 reward formula identically, so "same explicit
    objective for all three" holds by construction, not by re-deriving
    the formula three times. No learned reward head; no learned
    terminal value (sums exactly H steps, stops)."""
    H = action_sequence_env.shape[0]
    prev_action = np.asarray(prev_action_real, dtype=float).copy()
    prev_insertion_m = float(present_state7[6])
    err_sum = (episode_mean_tracking_error_mm_start or 0.0) * n_ticks_elapsed_start
    err_count = n_ticks_elapsed_start

    per_step_reward = np.zeros(H)
    terms_list = []
    for t in range(H):
        tip = tips_base_m[t]
        next_insertion_m = float(state7_seq[t][6])
        action_t = action_sequence_env[t]

        task_info = _MiniTaskInfo(desired_tip_rel_base_m=desired_tip_sequence_base_m[t])
        prev_task_info = _MiniTaskInfo(desired_tip_rel_base_m=desired_tip_sequence_base_m[max(0, t - 1)])
        if task_info.desired_tip_rel_base_m is not None:
            err_mm = float(np.linalg.norm((tip - task_info.desired_tip_rel_base_m) * 1000.0))
            err_sum += err_mm
            err_count += 1
        running_mean = err_sum / err_count if err_count > 0 else None

        r, terms = compute_step_reward(
            task_info=task_info, prev_task_info=prev_task_info, true_tip_m=tip,
            action=action_t, previous_action=prev_action, terminated=False, truncated=False,
            insertion_m=next_insertion_m, prev_insertion_m=prev_insertion_m,
            episode_mean_tracking_error_mm=running_mean, cfg=cfg, limits=DEFAULT_LIMITS,
        )
        per_step_reward[t] = r
        terms_list.append(terms)
        prev_action = action_t
        prev_insertion_m = next_insertion_m

    finite_horizon_return = float(sum((gamma ** t) * per_step_reward[t] for t in range(H)))
    return {
        "per_step_reward": per_step_reward, "finite_horizon_return": finite_horizon_return,
        "terms_per_step": terms_list, "terminal_value_included": False,
    }


def predict_tips_structured(predictor: StructuredTipPredictor, plant: NonlinearFreeSpacePlant,
                             present_tip_base_m: Array, present_state7: Array, state7_seq: list[Array]) -> Array:
    """Open-loop (feeds back its OWN prediction, never ground truth) --
    the structured model's tip-trajectory evaluator, B in Section 6."""
    tip = np.asarray(present_tip_base_m, dtype=float).reshape(3)
    cur = present_state7
    out = np.zeros((len(state7_seq), 3))
    for t, nxt in enumerate(state7_seq):
        X = build_structured_input(plant, tip, cur, nxt)
        tip = predictor.predict_next_tip_base_m(X.reshape(1, -1), tip).reshape(3)
        out[t] = tip
        cur = nxt
    return out


def predict_tips_jacobian(plant: NonlinearFreeSpacePlant, present_state7: Array, state7_seq: list[Array]) -> Array:
    """The existing analytical local-Jacobian baseline, A in Section 6 --
    linearized ONCE about the present state, never re-solved per stage."""
    from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
    lin = linearize(plant, present_state7)
    return np.array([lin.predict(s7) for s7 in state7_seq])


def rollout_structured_cost(predictor: StructuredTipPredictor, plant: NonlinearFreeSpacePlant,
                             present_tip_base_m: Array, c_hist_real: list[Array], L_real: float,
                             prev_action_real: Array, action_sequence_env: Array,
                             desired_tip_sequence_base_m: Array, episode_mean_tracking_error_mm_start: float | None,
                             n_ticks_elapsed_start: int, gamma: float = 0.95,
                             cfg: RewardConfigV2 = RewardConfigV2()) -> dict:
    """Backward-compatible convenience wrapper (Section 5): structured-model
    tip prediction + score_tip_trajectory, in one call."""
    state7_seq = propagate_state7_sequence(c_hist_real, L_real, prev_action_real, action_sequence_env)
    present_state7 = np.concatenate([c_hist_real[-1], [L_real]])
    tips = predict_tips_structured(predictor, plant, present_tip_base_m, present_state7, state7_seq)
    result = score_tip_trajectory(tips, state7_seq, prev_action_real, present_state7, action_sequence_env,
                                   desired_tip_sequence_base_m, episode_mean_tracking_error_mm_start,
                                   n_ticks_elapsed_start, gamma, cfg)
    result["predicted_tips_base_m"] = tips
    return result


__all__ = [
    "rollout_structured_cost", "score_tip_trajectory", "predict_tips_structured", "predict_tips_jacobian",
]
