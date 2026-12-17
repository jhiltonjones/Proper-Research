"""Phase 5B Section 9 regression test: `select_training_action`'s
acceleration-aware clip.

Confirmed directly during an actual bounded training run (2,000
transitions): without this clip, i.i.d. `action_space.sample()` and an
early actor almost always propose a joint command further from the
previous one than `joint_acceleration_limit_rad_s2 * dt` allows, so the
single-step feasibility check rejected essentially 100% of proposed
actions, degenerating the whole rollout to a near-static zero-action
trajectory (flat reward across every episode, near-zero dynamics-
prediction loss). A first fix (clip to exactly the limit) still failed
most of the time -- clipping to EXACTLY the acceleration boundary lands
the margin check on a razor's edge where floating-point rounding
occasionally tips it negative (`margin_accel` printed as `-0.0`),
re-triggering the same rejection. The 0.99 safety factor fixes this."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase5b_constrained_tdmpc2.models.curriculum import STAGES, make_env_for_episode
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import sample_target_pool
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.scripts.section9_train_campaign import select_training_action


def test_random_exploration_is_rarely_screened_to_zero_after_accel_clip():
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0)
    rng = np.random.default_rng(0)
    env = make_env_for_episode(STAGES[0], rng, target_pool=pool)
    obs, _ = env.reset(seed=0)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    model = WorldModel()

    n_screened = 0
    N = 30
    for _ in range(N):
        action, was_screened = select_training_action(model, checker, env, obs, random_action=True)
        n_screened += int(was_screened)
        obs, r, term, trunc, info = env.step(action)
        if term or trunc:
            break

    # Before the fix this was ~100% (effectively every single step).
    # After the accel-aware clip (with its 0.99 safety factor against
    # floating-point boundary rounding), screening should be rare.
    assert n_screened / N < 0.2, f"too many actions screened to zero: {n_screened}/{N}"


def test_clipped_action_never_exceeds_acceleration_limit():
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0)
    rng = np.random.default_rng(1)
    env = make_env_for_episode(STAGES[0], rng, target_pool=pool)
    obs, _ = env.reset(seed=0)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    model = WorldModel()
    raw_env = env._env._env
    limits = raw_env.limits
    dt = raw_env.accumulator.dt

    for _ in range(10):
        prev_action = raw_env.previous_input.copy()
        action, _was_screened = select_training_action(model, checker, env, obs, random_action=True)
        accel = np.abs(action[:6] - prev_action[:6]) / dt
        assert np.all(accel <= limits.joint_acceleration_limit_rad_s2 + 1e-9)
        obs, r, term, trunc, info = env.step(action)
        if term or trunc:
            break
