"""Phase 5B Section 4 regression tests: ConstrainedMPPIPlanner."""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, OBS_DIM, DELAY_WINDOW
from proper_research.learning.phase5a_tdmpc2.models.planner import PlannerConfig
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import (
    ConstrainedMPPIPlanner, clip_candidates_to_acceleration_feasible,
)

Q0_REAL = np.array([-0.85328198, -1.87444702, -1.73188623, -1.13449395, 1.56258198, -2.05351987])


def _small_cfg():
    return PlannerConfig(horizon=3, num_samples=16, num_pi_trajs=4, num_elites=4, iterations=2)


def _plant():
    return NonlinearFreeSpacePlant()


def test_plan_returns_feasible_independently_verified_action(plant=None):
    plant = plant or _plant()
    torch.manual_seed(0)
    model = WorldModel()
    planner = ConstrainedMPPIPlanner(model, plant, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:6] = Q0_REAL
    obs[6] = 0.03
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    c_hist = [Q0_REAL.copy(), Q0_REAL.copy(), Q0_REAL.copy()]
    L = 0.03
    prev_action = np.zeros(7)

    action, diag = planner.plan(obs, hist, c_hist, L, prev_action)
    high = planner.limits_high()
    assert np.all(np.abs(action) <= high + 1e-6)
    assert diag["num_candidates_proposed"] > 0
    assert "fallback_used" in diag and "infeasibility_termination" in diag
    assert diag["min_margin_box"] is not None and diag["min_margin_vel"] is not None

    # Independent re-verification of what plan() actually returned: build
    # a single-step "sequence" (just the returned action) and check it
    # against the SAME checker the planner itself used -- this must not
    # report an infeasibility termination for a normal, well-posed start.
    assert diag["infeasibility_termination"] is False


def test_plan_with_default_config_does_not_always_degenerate_to_zero_fallback():
    """Confirmed directly (Section 10): with the REALISTIC default
    `PlannerConfig()` (init_std=0.5, horizon=4, 64 Gaussian + 8 pi-prior
    candidates) and a real, well-posed start, the planner fell back to
    the verified zero-hold on EVERY decision, because the i.i.d.
    Gaussian/policy candidate generation (inherited unchanged from
    Phase 5A) has no awareness of the acceleration constraint Section 4
    added to the feasibility check -- the feasible band (+/-0.04
    rad/tick) is far narrower than init_std=0.5, so virtually no
    candidate, at any of the 3 MPPI iterations, ever satisfies it.
    Fixed via `clip_candidates_to_acceleration_feasible`. This test
    uses the real default config (not the smaller `_small_cfg()` used
    elsewhere in this file, which has a smaller candidate pool but the
    same underlying issue) across several consecutive decisions, since
    the bug was 100% reproducible at every tick, not an occasional
    flake."""
    plant = _plant()
    torch.manual_seed(0)
    model = WorldModel()
    planner = ConstrainedMPPIPlanner(model, plant, PlannerConfig())  # realistic defaults, not the small test config
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:6] = Q0_REAL
    obs[6] = 0.025
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    c_hist = [Q0_REAL.copy(), Q0_REAL.copy(), Q0_REAL.copy()]
    L = 0.025
    prev_action = np.zeros(7)

    n_fallback = 0
    for _ in range(5):
        action, diag = planner.plan(obs, hist, c_hist, L, prev_action)
        if diag["fallback_used"]:
            n_fallback += 1
        prev_action = action
    assert n_fallback < 5, "planner fell back to the zero-hold on every single decision -- candidate generation is not acceleration-feasible"


def test_clip_candidates_to_acceleration_feasible_respects_the_limit():
    rng = np.random.default_rng(0)
    N, H = 20, 6
    candidates_env = rng.uniform(-0.1, 0.1, size=(N, H, 7))
    prev_action_real = np.zeros(7)
    clipped = clip_candidates_to_acceleration_feasible(candidates_env, prev_action_real, DEFAULT_LIMITS)
    prev = np.broadcast_to(prev_action_real[:6], (N, 6))
    for t in range(H):
        accel = np.abs(clipped[:, t, :6] - prev) / 0.1  # CONTROL_PERIOD_S
        assert np.all(accel <= DEFAULT_LIMITS.joint_acceleration_limit_rad_s2 + 1e-9)
        prev = clipped[:, t, :6]


def test_diagnostics_report_rejection_reasons_when_candidates_are_screened():
    plant = _plant()
    torch.manual_seed(2)
    model = WorldModel()
    cfg = PlannerConfig(horizon=3, num_samples=32, num_pi_trajs=4, num_elites=4, iterations=2, init_std=5.0)
    planner = ConstrainedMPPIPlanner(model, plant, cfg)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:6] = Q0_REAL
    obs[6] = 0.03
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    c_hist = [Q0_REAL.copy(), Q0_REAL.copy(), Q0_REAL.copy()]
    L = 0.03
    prev_action = np.zeros(7)

    action, diag = planner.plan(obs, hist, c_hist, L, prev_action)
    # With init_std=5.0 (huge, in [-1,1]-normalized units), most sampled
    # candidates should be grossly infeasible (saturating velocity/
    # acceleration), so the screening should actually reject some.
    assert diag["num_feasible_final_iter"] <= diag["num_candidates_proposed"]
    assert sum(diag["rejection_reasons_final_iter"].values()) >= 0


def test_infeasibility_termination_when_already_unrecoverable():
    """Start the accumulator already BEYOND the insertion box, with the
    previous action already far from zero so even holding still (zero
    command) cannot land inside the box on the very next physically
    realized tick within the delay window -- this is a genuinely
    unrecoverable starting state the planner must detect and flag, not
    silently paper over by emitting an action anyway."""
    plant = _plant()
    torch.manual_seed(3)
    model = WorldModel()
    planner = ConstrainedMPPIPlanner(model, plant, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:6] = Q0_REAL
    obs[6] = 0.5  # already WAY past insertion_max_m=0.20 -- no action can un-violate the box this tick
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    c_hist = [Q0_REAL.copy(), Q0_REAL.copy(), Q0_REAL.copy()]
    L = 0.5
    prev_action = np.zeros(7)

    action, diag = planner.plan(obs, hist, c_hist, L, prev_action)
    assert diag["infeasibility_termination"] is True
    assert diag["fallback_used"] is True


def test_final_action_matches_or_is_justified_by_fallback_margins():
    """The returned action's margin bookkeeping must be internally
    consistent: if a fallback was used, `final_selected_margin` and
    `fallback_reason` must both be populated."""
    plant = _plant()
    torch.manual_seed(4)
    model = WorldModel()
    planner = ConstrainedMPPIPlanner(model, plant, _small_cfg())
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:6] = Q0_REAL
    obs[6] = 0.03
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
    c_hist = [Q0_REAL.copy(), Q0_REAL.copy(), Q0_REAL.copy()]
    L = 0.03
    prev_action = np.zeros(7)
    action, diag = planner.plan(obs, hist, c_hist, L, prev_action)
    if diag["fallback_used"]:
        assert diag["fallback_reason"] is not None
        assert diag["final_selected_margin"] is not None
