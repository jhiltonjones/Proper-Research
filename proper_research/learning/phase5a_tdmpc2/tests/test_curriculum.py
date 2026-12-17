"""Phase 5A Section 11 regression tests: curriculum stage machine."""
from __future__ import annotations

from proper_research.learning.phase5a_tdmpc2.models.curriculum import STAGES, CurriculumState


def test_four_stages_strictly_increasing_difficulty_markers():
    assert len(STAGES) == 4
    assert STAGES[0].max_steps is not None and STAGES[0].max_steps < 100
    assert STAGES[1].max_steps is None
    assert STAGES[0].dynamics_family == STAGES[1].dynamics_family == "A_nominal"
    assert STAGES[2].dynamics_family == "B_episode_level"
    assert STAGES[3].dynamics_family == "C_within_episode"


def test_advances_only_after_window_filled_and_threshold_met():
    st = CurriculumState()
    stage0 = st.stage
    for _ in range(stage0.window - 1):
        st.record_episode(completed_without_violation=True)
    assert not st.should_advance(), "must not advance before the rolling window is even full"
    st.record_episode(completed_without_violation=True)
    assert st.rolling_completion_rate() == 1.0
    assert st.should_advance()
    st.advance()
    assert st.stage_idx == 1
    assert st.episodes_in_stage == 0
    assert len(st.completion_history) == 0


def test_hard_cap_forces_advance_even_at_low_completion_rate():
    st = CurriculumState()
    cap = st.stage.max_episodes_per_stage
    for _ in range(cap):
        st.record_episode(completed_without_violation=False)
    assert st.rolling_completion_rate() == 0.0
    assert st.should_advance(), "hard episode cap must force advancement regardless of performance"


def test_never_advances_past_final_stage():
    st = CurriculumState(stage_idx=len(STAGES) - 1)
    for _ in range(STAGES[-1].max_episodes_per_stage + 10):
        st.record_episode(completed_without_violation=True)
    st.advance()
    assert st.stage_idx == len(STAGES) - 1
    assert st.is_finished()
