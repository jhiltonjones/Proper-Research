"""Phase 5B Section 5 regression / reward sanity tests."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.envs.observation_types import TaskInfo
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import (
    compute_step_reward, RewardConfigV2, actual_progress_fraction,
)

LIMITS = DEFAULT_LIMITS


def _task():
    return TaskInfo(desired_tip_rel_base_m=np.zeros(3), reference_preview_rel_base_m=None,
                     path_fraction_complete=0.5, tracking_error_mm=None)


def test_actual_progress_fraction_bounds_and_monotonicity():
    assert actual_progress_fraction(LIMITS.insertion_min_m) == 0.0
    assert actual_progress_fraction(LIMITS.insertion_max_m) == 1.0
    assert actual_progress_fraction(LIMITS.insertion_min_m - 1.0) == 0.0  # clipped, never negative
    assert actual_progress_fraction(LIMITS.insertion_max_m + 1.0) == 1.0  # clipped, never > 1
    mid = (LIMITS.insertion_min_m + LIMITS.insertion_max_m) / 2
    assert abs(actual_progress_fraction(mid) - 0.5) < 1e-9


def test_stationary_insertion_gets_zero_progress_reward():
    """The confirmed Phase 5A bug: path_fraction_complete (tick index)
    gave full progress credit regardless of whether the beam moved. Here,
    holding insertion CONSTANT across a step must contribute exactly
    zero progress reward."""
    task = _task()
    ins = 0.05
    _, terms_a = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=False,
        insertion_m=ins, prev_insertion_m=ins)
    assert terms_a["progress"] == 0.0


def test_real_insertion_advance_gives_positive_progress_reward():
    task = _task()
    _, terms = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=False,
        insertion_m=0.06, prev_insertion_m=0.05)
    expected = (actual_progress_fraction(0.06) - actual_progress_fraction(0.05))
    assert abs(terms["progress"] - expected) < 1e-9
    assert terms["progress"] > 0.0


def test_regressing_insertion_gives_zero_not_negative_progress_reward():
    """Backward motion must not generate a NEGATIVE progress reward
    (consistent with Phase 5A's own clamp -- only NET forward advance is
    rewarded, so oscillating back and forth cannot be farmed, but it also
    must not create an extra incentive to avoid ever retreating beyond
    what tracking error already penalizes)."""
    task = _task()
    _, terms = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=False,
        insertion_m=0.04, prev_insertion_m=0.05)
    assert terms["progress"] == 0.0


def test_completion_bonus_is_zero_without_accuracy_evidence():
    """No unconditional flat bonus: if the caller does not supply
    `episode_mean_tracking_error_mm` (e.g. an incomplete integration),
    the completion bonus must default to zero, never a free +10."""
    task = _task()
    _, terms = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=True,
        insertion_m=0.1, prev_insertion_m=0.1, episode_mean_tracking_error_mm=None)
    assert terms["completion"] == 0.0


def test_completion_bonus_scales_with_tracking_accuracy():
    task = _task()
    cfg = RewardConfigV2()
    _, good = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=True,
        insertion_m=0.1, prev_insertion_m=0.1, episode_mean_tracking_error_mm=0.1, cfg=cfg)
    _, bad = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=False, truncated=True,
        insertion_m=0.1, prev_insertion_m=0.1, episode_mean_tracking_error_mm=50.0, cfg=cfg)
    assert good["completion"] > bad["completion"]
    assert good["completion"] > 0.9 * cfg.completion_bonus_max
    assert bad["completion"] == 0.0


def test_failure_penalty_scales_with_forfeited_progress_early_worse_than_late():
    task = _task()
    cfg = RewardConfigV2()
    _, early_fail = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=True, truncated=False,
        insertion_m=LIMITS.insertion_min_m, prev_insertion_m=LIMITS.insertion_min_m, cfg=cfg)
    _, late_fail = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=True, truncated=False,
        insertion_m=LIMITS.insertion_max_m * 0.95 + LIMITS.insertion_min_m * 0.05,
        prev_insertion_m=LIMITS.insertion_max_m * 0.95 + LIMITS.insertion_min_m * 0.05, cfg=cfg)
    assert early_fail["failure"] < late_fail["failure"]  # more negative = worse
    assert early_fail["failure"] < 0 and late_fail["failure"] < 0


def test_terminated_and_truncated_never_both_pay_out():
    task = _task()
    _, terms = compute_step_reward(
        task_info=task, prev_task_info=task, true_tip_m=np.zeros(3),
        action=np.zeros(7), previous_action=np.zeros(7), terminated=True, truncated=True,  # pathological input
        insertion_m=0.1, prev_insertion_m=0.1, episode_mean_tracking_error_mm=0.1)
    # terminated takes precedence in this implementation's `if truncated and not terminated` gate
    assert terms["completion"] == 0.0
    assert terms["failure"] != 0.0
