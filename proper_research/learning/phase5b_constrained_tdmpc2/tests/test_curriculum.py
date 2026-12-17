"""Phase 5B Section 8 regression tests: skill-based curriculum."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase5b_constrained_tdmpc2.models.curriculum import (
    STAGES, CurriculumState, make_env_for_episode,
)
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import sample_target_pool


def test_all_seven_stages_defined_with_both_criteria():
    assert len(STAGES) == 7
    names = [s.name for s in STAGES]
    assert names == ["A_point_reaching", "B_sequential_targets", "C_insertion_plus_steering",
                      "D_smooth_moving_reference", "E_corners_reversals_curvature",
                      "F_extended_insertion_range", "G_mechanical_variability"]
    for s in STAGES:
        assert 0.0 < s.completion_rate_threshold <= 1.0
        assert s.tracking_threshold_mm > 0.0
        assert s.max_episodes_budget > 0


def test_promotion_requires_both_completion_and_tracking_not_either_alone():
    state = CurriculumState()
    stage = state.stage
    # Good completion rate but BAD tracking -- must NOT promote.
    for _ in range(stage.rolling_window):
        result = state.record_episode(completed_without_violation=True, mean_tracking_error_mm=999.0)
    assert result["action"] == "continuing", "high completion rate alone must not promote without tracking accuracy"

    # Reset and try the opposite: good tracking but BAD completion rate.
    state2 = CurriculumState()
    stage2 = state2.stage
    for _ in range(stage2.rolling_window):
        result2 = state2.record_episode(completed_without_violation=False, mean_tracking_error_mm=None)
    assert result2["action"] in ("continuing", "stalled"), \
        "low completion rate alone must not promote regardless of tracking"
    assert state2.stage_idx == 0


def test_promotion_when_both_criteria_met():
    state = CurriculumState()
    stage = state.stage
    for _ in range(stage.rolling_window):
        result = state.record_episode(completed_without_violation=True,
                                        mean_tracking_error_mm=stage.tracking_threshold_mm / 2)
    assert result["action"] == "promoted"
    assert state.stage_idx == 1
    assert state.highest_stage_mastered == 0


def test_stalled_when_budget_exhausted_without_meeting_criteria_never_auto_advances():
    state = CurriculumState()
    stage = state.stage
    for i in range(stage.max_episodes_budget):
        result = state.record_episode(completed_without_violation=False, mean_tracking_error_mm=None)
    assert state.stalled is True
    assert state.stage_idx == 0, "a stalled stage must NOT have auto-advanced"
    # further episodes after stalling are inert, not silently continuing to count
    before = state.episodes_in_stage
    state.record_episode(completed_without_violation=True, mean_tracking_error_mm=0.1)
    assert state.episodes_in_stage == before


def test_make_env_for_episode_runs_for_every_stage():
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0)
    rng = np.random.default_rng(0)
    for stage in STAGES:
        env = make_env_for_episode(stage, rng, target_pool=pool)
        obs, info = env.reset(seed=0)
        assert obs.shape[0] == 43
        a = env.action_space.sample() * 0.05
        obs2, r, term, trunc, info2 = env.step(a)
        assert np.isfinite(r)


def test_stage_a_targets_include_both_lateral_signs_reachable():
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0)
    signs = {p.lateral_sign for p in pool}
    assert signs == {"positive", "negative"}, "Stage A must exercise genuine +/- lateral bending"
