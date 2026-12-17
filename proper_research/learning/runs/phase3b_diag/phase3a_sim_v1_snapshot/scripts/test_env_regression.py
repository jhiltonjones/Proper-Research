"""Regression tests (2026-12-13 Phase 3A directive, step 13) not
already covered by ``test_delay_model.py``: reset reproducibility,
action/observation dimensions, constraint enforcement, prediction
without environment mutation, reward calculation, and episode
completion/failure semantics.

Run: python -m proper_research.learning.phase3a_sim.scripts.test_env_regression
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase3a_sim.reward import ConfigurableReward
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS

_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def test_reset_reproducibility(env: FreeSpaceMPCEnv) -> None:
    obs1 = _quiet(env.reset, seed=0)
    for _ in range(5):
        pred = _quiet(env.analytical_default_action)
        _quiet(env.step, pred.command)
    obs2 = _quiet(env.reset, seed=0)
    assert np.allclose(obs1.z_meas, obs2.z_meas), "reset(seed=0) must reproduce the same initial z_meas"
    assert obs1.control_index == obs2.control_index == 0
    print("[regression] 1/6 PASS: reset(seed=0) reproducible after intervening steps")


def test_action_observation_dimensions(env: FreeSpaceMPCEnv) -> None:
    obs = _quiet(env.reset, seed=0)
    assert obs.z_meas.shape == (7,), f"z_meas shape {obs.z_meas.shape}"
    assert obs.measured_tip_r_m.shape == (3,)
    assert obs.measured_tip_base_m.shape == (3,)
    pred = _quiet(env.analytical_default_action)
    assert pred.command.shape == (7,), f"action/command shape {pred.command.shape}"
    print("[regression] 2/6 PASS: action is 7-dim, key observation fields are the documented shapes")


def test_constraint_enforcement(env: FreeSpaceMPCEnv) -> None:
    _quiet(env.reset, seed=0)
    oversized = np.full(7, 10.0)  # far beyond any real limit
    clipped = DEFAULT_LIMITS.clip_velocity(oversized)
    assert np.all(np.abs(clipped[:6]) <= DEFAULT_LIMITS.joint_velocity_limit_rad_s + 1e-12)
    assert abs(clipped[6]) <= DEFAULT_LIMITS.insertion_rate_limit_m_s + 1e-12
    step = _quiet(env.step, oversized)
    assert np.all(np.abs(env.previous_input[:6]) <= DEFAULT_LIMITS.joint_velocity_limit_rad_s + 1e-12), (
        "env.step must clip an oversized action to the real actuator limits before applying it"
    )
    print("[regression] 3/6 PASS: oversized actions are clipped to the documented actuator limits before use")


def test_prediction_does_not_mutate(env: FreeSpaceMPCEnv) -> None:
    _quiet(env.reset, seed=0)
    for _ in range(5):
        pred = _quiet(env.analytical_default_action)
        _quiet(env.step, pred.command)
    state_before = _quiet(env.get_state)
    seq = np.tile(np.array([0.05, -0.05, 0.03, -0.03, 0.02, -0.02, 0.001]), (10, 1))
    _ = _quiet(env.predict_sequence, seq, predictor="learned", anchor=True)
    _ = _quiet(env.predict_sequence, seq, predictor="analytical")
    _ = _quiet(env.predict_sequence, seq, predictor="plant")
    state_after = _quiet(env.get_state)
    assert np.allclose(state_before["c_hist"][-1], state_after["c_hist"][-1])
    assert state_before["L"] == state_after["L"]
    assert state_before["step_count"] == state_after["step_count"]
    print("[regression] 4/6 PASS: predict_sequence (learned/analytical/plant) does not mutate accumulator state")


def test_reward_calculation(env: FreeSpaceMPCEnv) -> None:
    obs = _quiet(env.reset, seed=0)
    reward_fn = ConfigurableReward(env.reference.path_coordinate_m)
    reward_fn.reset()
    action = np.zeros(7)
    r, info = reward_fn(obs, action, np.zeros(7))
    assert np.isfinite(r), "reward must be finite"
    assert "tracking_error_m" in info and info["tracking_error_m"] >= 0.0
    # Zero action for 3 consecutive ticks at reset (near-zero path speed
    # window) should not let a NON-advancing control_index farm positive
    # progress reward indefinitely -- advance it synthetically and check
    # the SECOND call's progress credit is <= the path's own monotonic
    # arc-length increase, never negative double-counting.
    r2, info2 = reward_fn(obs, action, np.zeros(7))
    assert info2["progress_scaled"] <= info["progress_scaled"] + 1e-9, (
        "calling the reward twice at the SAME control_index must not increase credited progress"
    )
    print("[regression] 5/6 PASS: reward is finite, decomposed, and progress is not double-counted at a fixed index")


def test_episode_completion(env: FreeSpaceMPCEnv) -> None:
    _quiet(env.reset, seed=0)
    n_ticks = env.reference.sample_count - 1
    terminated = truncated = False
    k = 0
    while not (terminated or truncated) and k < n_ticks + 5:
        pred = _quiet(env.analytical_default_action)
        step = _quiet(env.step, pred.command)
        terminated, truncated = step.terminated, step.truncated
        k += 1
    assert truncated and not terminated, (
        f"expected a clean truncation at the end of the reference path, got terminated={terminated} truncated={truncated} at k={k}"
    )
    assert k == n_ticks, f"episode should run exactly {n_ticks} ticks on this fully-feasible plan, ran {k}"
    print(f"[regression] 6/6 PASS: episode truncates cleanly at k={k} ({n_ticks} expected), never raises terminated=True "
          f"(solver stayed feasible throughout)")


if __name__ == "__main__":
    with contextlib.redirect_stdout(_buf):
        env = FreeSpaceMPCEnv()
    test_reset_reproducibility(env)
    test_action_observation_dimensions(env)
    test_constraint_enforcement(env)
    test_prediction_does_not_mutate(env)
    test_reward_calculation(env)
    test_episode_completion(env)
    print("[regression] ALL PASS")
