"""Phase 5B Section 5 -- corrected reward function.

Confirmed problems in Phase 5A's reward (envs/reward.py in phase5a_tdmpc2,
left untouched -- this is a NEW module, not an in-place edit, so the
original pilot's reward remains reproducible for the Section 2/5 audits):

1. CONFIRMED BUG (not assumed -- read directly out of phase3a_sim/env.py):
   `path_fraction_complete = control_index / (sample_count - 1)` depends
   ONLY on the tick count, never on the true tip position, the action
   taken, or the beam's actual insertion state. The "progress" reward
   term therefore paid out its FULL nominal amount (confirmed by direct
   audit: section5_reward_audit.py's raw-return breakdown) to a
   synthetic "stationary, tip never moves" scenario, identical to a
   perfectly-tracking one -- purely because time elapsed, never because
   anything useful happened physically. FIXED here by redefining
   progress from the beam's own REAL insertion state
   (`ActuatorLimits.insertion_min_m/max_m`, the same real deployed
   bounds `constraints.py` already uses), which a stationary policy
   cannot move.

2. CONFIRMED (not assumed) by `section5_reward_audit.py`'s explicit
   numeric comparisons: at gamma=0.95 over a ~212-tick episode, a flat
   +-10 terminal bonus/penalty is discounted by ~0.95^190 =~ 7e-5 by the
   time a LATE failure/completion occurs, making the EPISODE-LEVEL
   discounted return of "perfect tracking for 190 ticks then a
   constraint violation" (0.188) numerically indistinguishable from
   "perfect tracking for the full 212 ticks and completing" (0.189).
   This does not mean 1-step TD bootstrapping (which this repo's trainer
   already gates correctly on `terminated` vs `truncated`, verified
   separately) is blind to this -- value propagation is local, not a
   single global sum from episode start -- but the EPISODE-RETURN METRIC
   itself (used for reporting/plotting, e.g. Section 9's learning
   curves) is. FIXED here by making the completion bonus
   accuracy-conditioned (scaled by how well the episode was actually
   tracked, not a flat constant for merely surviving) and by scaling the
   failure penalty by how much real task progress was forfeited (an
   early failure, which forfeits almost the whole task, is penalized
   more than a late one that forfeits little) -- not by simply raising
   the penalty's magnitude (explicitly disallowed by the directive).

Hard constraints remain independently enforced by the environment
(`FreeSpaceMPCEnv.step()`'s own nonlinear violation check) and the
planner (Section 4's `FullHorizonConstraintChecker`) -- nothing here
changes that; this module only shapes the training signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS, ActuatorLimits


@dataclass
class RewardConfigV2:
    tracking_scale_mm: float = 5.0
    tracking_axial_coef: float = 1.0
    tracking_lateral_coef: float = 1.0
    progress_coef: float = 2.0
    smoothness_coef: float = 0.1
    action_scale: np.ndarray | None = None
    completion_bonus_max: float = 10.0       # paid out at (truncated, not terminated), scaled by tracking accuracy
    failure_penalty_base: float = -10.0      # paid out at terminated, scaled by forfeited progress
    failure_penalty_max_multiplier: float = 2.0  # an early failure (0% real progress) costs up to this x the base


def _action_scale(cfg: RewardConfigV2) -> np.ndarray:
    if cfg.action_scale is not None:
        return cfg.action_scale
    return np.array([0.10] * 6 + [2.0e-3])


def actual_progress_fraction(insertion_m: float, limits: ActuatorLimits = DEFAULT_LIMITS) -> float:
    """REAL physical progress -- the beam's own insertion state, mapped
    through the REAL deployed insertion bounds. A stationary policy
    cannot move this; it depends on `insertion_m` only, not on elapsed
    ticks, the reference, or any other time-derived quantity."""
    span = limits.insertion_max_m - limits.insertion_min_m
    return float(np.clip((insertion_m - limits.insertion_min_m) / span, 0.0, 1.0))


def compute_step_reward(
    *, task_info, prev_task_info, true_tip_m: np.ndarray,
    action: np.ndarray, previous_action: np.ndarray, terminated: bool, truncated: bool,
    insertion_m: float, prev_insertion_m: float,
    episode_mean_tracking_error_mm: float | None = None,
    cfg: RewardConfigV2 = RewardConfigV2(), limits: ActuatorLimits = DEFAULT_LIMITS,
) -> tuple[float, dict]:
    terms: dict[str, float] = {}

    if task_info.desired_tip_rel_base_m is not None:
        error_vec_mm = (np.asarray(true_tip_m) - np.asarray(task_info.desired_tip_rel_base_m)) * 1000.0
        axial_err_mm = abs(float(error_vec_mm[0]))
        lateral_err_mm = float(np.linalg.norm(error_vec_mm[1:]))
    else:
        axial_err_mm = lateral_err_mm = 0.0
    terms["tracking_axial"] = -float(np.tanh(axial_err_mm / cfg.tracking_scale_mm))
    terms["tracking_lateral"] = -float(np.tanh(lateral_err_mm / cfg.tracking_scale_mm))

    # REAL physical progress (fixed, see module docstring point 1) --
    # NOT the reference/tick index.
    frac_now = actual_progress_fraction(insertion_m, limits)
    frac_prev = actual_progress_fraction(prev_insertion_m, limits)
    terms["progress"] = max(0.0, frac_now - frac_prev)

    scale = _action_scale(cfg)
    terms["smoothness"] = -float(np.linalg.norm((np.asarray(action) - np.asarray(previous_action)) / scale))

    if truncated and not terminated:
        if episode_mean_tracking_error_mm is not None:
            accuracy = float(np.clip(1.0 - episode_mean_tracking_error_mm / (3.0 * cfg.tracking_scale_mm), 0.0, 1.0))
        else:
            accuracy = 0.0  # no accuracy evidence provided -> no credit, never the old unconditional flat bonus
        terms["completion"] = cfg.completion_bonus_max * accuracy
    else:
        terms["completion"] = 0.0

    if terminated:
        forfeited = 1.0 - frac_now  # how much of the real task was left undone when it failed
        multiplier = 1.0 + forfeited * (cfg.failure_penalty_max_multiplier - 1.0)
        terms["failure"] = cfg.failure_penalty_base * multiplier
    else:
        terms["failure"] = 0.0

    total = (cfg.tracking_axial_coef * terms["tracking_axial"] + cfg.tracking_lateral_coef * terms["tracking_lateral"]
             + cfg.progress_coef * terms["progress"] + cfg.smoothness_coef * terms["smoothness"]
             + terms["completion"] + terms["failure"])
    terms["axial_tip_error_mm"] = axial_err_mm
    terms["lateral_tip_error_mm"] = lateral_err_mm
    terms["actual_progress_fraction"] = frac_now
    return float(total), terms


__all__ = ["RewardConfigV2", "compute_step_reward", "actual_progress_fraction"]
