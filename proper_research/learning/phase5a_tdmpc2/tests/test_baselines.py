"""Phase 5A Section 14 regression tests: the five baseline controllers."""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline,
    PolicyPriorBaseline, FullTDMPC2Baseline,
)

MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"


def test_zero_baseline_always_zero():
    ctrl = ZeroBaseline()
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)
    for _ in range(3):
        a = ctrl.act(env)
        assert np.allclose(a, 0.0)
        env.step(a)


def test_random_baseline_within_action_space():
    ctrl = RandomBaseline()
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)
    for _ in range(3):
        a = ctrl.act(env)
        assert env.action_space.contains(a)
        env.step(a)


def test_analytical_and_model_b_baselines_run_and_stay_within_bounds():
    env = GuidewireTrackingEnv(max_steps=6)
    env.reset(seed=0)
    for ctrl in [AnalyticalLinearizedMPCBaseline(horizon=4), ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=4)]:
        env.reset(seed=0)
        ctrl.reset()
        for _ in range(4):
            a = ctrl.act(env)
            assert a.shape == (7,)
            high = env.action_space.high
            assert np.all(np.abs(a) <= high + 1e-5), f"{ctrl.name} produced an out-of-bounds action: {a}"
            env.step(a)


def test_policy_prior_and_full_tdmpc2_run():
    torch.manual_seed(0)
    model = WorldModel()
    env = GuidewireTrackingEnv(max_steps=6)
    for ctrl in [PolicyPriorBaseline(model), FullTDMPC2Baseline(model)]:
        env.reset(seed=0)
        ctrl.reset()
        for _ in range(4):
            a = ctrl.act(env)
            assert a.shape == (7,)
            env.step(a)


def test_candidate_based_controllers_never_execute_an_infeasible_candidate_without_fallback():
    """If every candidate is flagged infeasible, the controller must
    fall back to zero, never silently execute a flagged-unsafe one."""
    from proper_research.learning.phase5a_tdmpc2.models import baselines as bmod

    ctrl = AnalyticalLinearizedMPCBaseline(horizon=3)
    env = GuidewireTrackingEnv(max_steps=5)
    env.reset(seed=0)

    original = bmod._candidate_tip_rollout
    def _always_infeasible(*a, **kw):
        out = original(*a, **kw)
        out["feasible"] = False
        return out
    bmod._candidate_tip_rollout = _always_infeasible
    try:
        a = ctrl.act(env)
        assert np.allclose(a, 0.0), "must fall back to zero when every candidate is infeasible"
    finally:
        bmod._candidate_tip_rollout = original


def test_model_b_baseline_produces_distinguishable_costs_across_candidates():
    """Regression test for a real bug found and fixed during Section
    14/15: ModelBPredictiveBaseline originally fed the checkpoint raw,
    unnormalized features, which made its predictions INSENSITIVE to
    the candidate action -- every candidate, however different, got the
    exact same predicted cost, silently collapsing the controller into
    always picking whichever near-zero candidate came first. Confirms
    this cannot happen silently again: candidates with substantially
    different action magnitudes must produce measurably different costs."""
    from proper_research.learning.phase5a_tdmpc2.models.baselines import (
        ModelBPredictiveBaseline, _candidate_tip_rollout, _reference_tips_from_preview, _tracking_cost,
    )
    from proper_research.learning.phase3a_sim.candidates import build_candidate_set

    ctrl = ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5)
    env = GuidewireTrackingEnv(max_steps=8)
    env.reset(seed=0)
    free_space_env = env._env._env
    plant, acc = free_space_env.plant, free_space_env.accumulator
    prev_action = np.zeros(7, dtype=np.float32)
    hold_seq = np.tile(prev_action, (5, 1))
    candidates = build_candidate_set(mpc_sequence=hold_seq, last_action=prev_action, horizon=5, seed=0)
    reference_tips = _reference_tips_from_preview(env.get_task_info(), 5)

    costs = {}
    for name, seq in candidates.items():
        kin = _candidate_tip_rollout(plant, acc, seq, prev_action)
        pred_tips = ctrl._predict_tip_sequence(kin)
        costs[name] = _tracking_cost(pred_tips, reference_tips)

    distinct_values = len(set(round(c, 12) for c in costs.values()))
    assert distinct_values >= 3, f"candidate costs are degenerate (only {distinct_values} distinct values): {costs}"


def test_candidate_rollout_never_mutates_the_real_accumulator():
    """`_candidate_tip_rollout` must operate on a COPY of the live
    accumulator, never advancing the real one -- confirmed by running it
    twice with the same action sequence and checking the real
    environment's own state is unaffected."""
    from proper_research.learning.phase5a_tdmpc2.models.baselines import _candidate_tip_rollout

    env = GuidewireTrackingEnv(max_steps=10)
    env.reset(seed=0)
    free_space_env = env._env._env
    plant, acc = free_space_env.plant, free_space_env.accumulator
    L_before = acc.L
    q_before = acc.q_phys().copy()

    seq = np.tile(env.action_space.sample(), (4, 1))
    _candidate_tip_rollout(plant, acc, seq, np.zeros(7, dtype=np.float32))
    _candidate_tip_rollout(plant, acc, seq, np.zeros(7, dtype=np.float32))

    assert acc.L == L_before
    assert np.allclose(acc.q_phys(), q_before)
