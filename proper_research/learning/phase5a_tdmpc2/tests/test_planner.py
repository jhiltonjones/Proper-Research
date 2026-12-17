"""Phase 5A Section 13 regression tests: MPPI-style planner."""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, OBS_DIM, DELAY_WINDOW
from proper_research.learning.phase5a_tdmpc2.models.planner import MPPIPlanner, PlannerConfig
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS


def _small_cfg():
    return PlannerConfig(horizon=3, num_samples=16, num_pi_trajs=4, num_elites=4, iterations=2)


def test_plan_returns_action_within_bounds():
    torch.manual_seed(0)
    model = WorldModel()
    planner = MPPIPlanner(model, _small_cfg())
    obs = np.random.default_rng(0).normal(size=OBS_DIM).astype(np.float32)
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    action, diag = planner.plan(obs, hist)
    high = planner.limits_high()
    assert np.all(action <= high + 1e-6) and np.all(action >= -high - 1e-6)
    assert diag["independent_feasibility_passed"] in (True, False)


def test_warm_start_carries_across_calls():
    torch.manual_seed(1)
    model = WorldModel()
    planner = MPPIPlanner(model, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    assert planner._warm_mean is None
    planner.plan(obs, hist)
    assert planner._warm_mean is not None
    mean_after_1 = planner._warm_mean.clone()
    planner.plan(obs, hist)
    assert planner._warm_mean is not None  # still populated, not reset


def test_reset_clears_warm_start():
    model = WorldModel()
    planner = MPPIPlanner(model, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    planner.plan(obs, hist)
    assert planner._warm_mean is not None
    planner.reset()
    assert planner._warm_mean is None


def test_independent_feasibility_veto_falls_back_to_zero():
    model = WorldModel()
    planner = MPPIPlanner(model, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    big_action = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s * 1.5] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s * 1.5], dtype=np.float32)
    out, feasible, reason = planner._independent_feasibility_check(obs, big_action)
    assert not feasible
    assert np.allclose(out, 0.0)


def test_independent_feasibility_check_never_calls_the_model():
    """The feasibility check must be computable with the world model
    entirely absent -- confirmed structurally: it takes only (obs_flat,
    action) and never touches self.model."""
    import inspect
    src = inspect.getsource(MPPIPlanner._independent_feasibility_check)
    assert "self.model" not in src, "independent feasibility check must never reference the learned model"


def test_safe_small_action_passes_feasibility_check():
    model = WorldModel()
    planner = MPPIPlanner(model, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    small_action = np.array([0.001] * 6 + [0.00001], dtype=np.float32)
    out, feasible, _reason = planner._independent_feasibility_check(obs, small_action)
    assert feasible
    assert np.allclose(out, small_action)
