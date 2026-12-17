"""Phase 5A Sections 5-7 regression tests for GuidewireTrackingEnv.
Run: python -m pytest proper_research/learning/phase5a_tdmpc2/tests/test_guidewire_env.py -q
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, FLAT_OBS_DIM


def test_reset_and_step_shapes():
    env = GuidewireTrackingEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (FLAT_OBS_DIM,)
    assert env.observation_space.contains(obs)
    a = env.action_space.sample()
    obs2, r, term, trunc, info2 = env.step(a)
    assert obs2.shape == (FLAT_OBS_DIM,)
    assert isinstance(r, float)
    assert isinstance(term, bool) and isinstance(trunc, bool)


def test_deterministic_seed_reproducibility():
    env1 = GuidewireTrackingEnv()
    env2 = GuidewireTrackingEnv()
    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)
    assert np.allclose(obs1, obs2)
    rng = np.random.default_rng(7)
    for _ in range(5):
        a = rng.uniform(-0.05, 0.05, size=7).astype(np.float32)
        o1, r1, t1, tr1, _ = env1.step(a)
        o2, r2, t2, tr2, _ = env2.step(a)
        assert np.allclose(o1, o2)
        assert r1 == r2


def test_evaluate_candidate_sequences_leaves_real_env_untouched():
    env = GuidewireTrackingEnv()
    env.reset(seed=0)
    for _ in range(5):
        env.step(env.action_space.sample())
    tip_before = env.get_privileged_state().true_tip_rel_base_m.copy()
    obs_before = env.get_observation().as_flat_vector().copy()

    candidates = [np.tile(env.action_space.sample(), (8, 1)) for _ in range(4)]
    results = env.evaluate_candidate_sequences(candidates)
    assert len(results) == 4

    tip_after = env.get_privileged_state().true_tip_rel_base_m.copy()
    obs_after = env.get_observation().as_flat_vector().copy()
    assert np.allclose(tip_before, tip_after), "real environment state must be unchanged by candidate evaluation"
    assert np.allclose(obs_before, obs_after)


def test_evaluate_candidate_sequences_are_independent_not_chained():
    """Each candidate must start from the SAME snapshot, not from the
    previous candidate's end state -- verified by checking two identical
    candidate sequences give nearly-identical results. 'Nearly': the
    nonlinear plant's internal warm-start cache is not reset by
    restore_state() (only the accumulator/episode state is), so
    consecutive solves warm-start from whatever the previous candidate's
    last solve left behind -- confirmed (not assumed) to cause ~1e-8m
    (tens of nanometers) numerical noise between otherwise-identical
    rollouts, many orders of magnitude below any real divergence a true
    'started from a different, already-displaced state' bug would cause
    (which would show up at the mm-cm scale, not nm). 1e-6m atol is a
    tolerance for that known, bounded, disclosed solver-cache artifact --
    not a loosened bug tolerance."""
    env = GuidewireTrackingEnv()
    env.reset(seed=1)
    for _ in range(3):
        env.step(env.action_space.sample())
    seq = np.tile(env.action_space.sample(), (6, 1))
    results = env.evaluate_candidate_sequences([seq, seq.copy()])
    assert np.allclose(results[0].tips_m, results[1].tips_m, atol=1e-6)
    assert np.isclose(results[0].total_reward, results[1].total_reward, atol=1e-4)


def test_save_restore_roundtrip():
    env = GuidewireTrackingEnv()
    env.reset(seed=2)
    for _ in range(4):
        env.step(env.action_space.sample())
    snap = env.save_state()
    tip_at_snap = env.get_privileged_state().true_tip_rel_base_m.copy()
    for _ in range(3):
        env.step(env.action_space.sample())
    tip_after_more_steps = env.get_privileged_state().true_tip_rel_base_m.copy()
    assert not np.allclose(tip_at_snap, tip_after_more_steps)
    env.restore_state(snap)
    assert np.allclose(env.get_privileged_state().true_tip_rel_base_m, tip_at_snap)


def test_geometric_violation_terminates_not_truncates_and_is_never_a_success():
    env = GuidewireTrackingEnv()
    env.reset(seed=3)
    big_action = env.action_space.high
    saw_termination = False
    for _ in range(500):
        obs, r, term, trunc, info = env.step(big_action)
        if term:
            saw_termination = True
            assert info["geometric_violation"] is True
            assert info["reward_terms"]["failure"] < 0
            assert info["reward_terms"]["completion"] == 0.0
            assert not trunc, "terminated and truncated must never both be true"
            break
        if trunc:
            break
    assert saw_termination, "sustained max-magnitude action should eventually violate a geometric constraint"


def test_action_space_bounds_match_actuator_limits():
    env = GuidewireTrackingEnv()
    np.testing.assert_allclose(env.action_space.high[:6], 0.10)
    np.testing.assert_allclose(env.action_space.high[6], 2.0e-3)


def test_no_privileged_fields_in_observation_vector():
    """The flattened observation must be built only from ObservableState
    + TaskInfo fields -- never privileged state (Section 6's explicit
    A/B/C separation). Verified structurally: _flatten_observation's own
    signature takes only (obs, task), so it is impossible for it to read
    a PrivilegedState field even by accident -- a numeric heuristic (e.g.
    comparing sizes) is not used here since it can't actually prove the
    absence of a leak, only suggest one."""
    import inspect
    from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import _flatten_observation
    params = list(inspect.signature(_flatten_observation).parameters)
    assert params == ["obs", "task"], f"expected exactly (obs, task), got {params}"

    env = GuidewireTrackingEnv()
    obs, _ = env.reset(seed=4)
    assert obs.shape[0] == FLAT_OBS_DIM


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
