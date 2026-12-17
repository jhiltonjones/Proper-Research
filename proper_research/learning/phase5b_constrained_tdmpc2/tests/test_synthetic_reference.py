"""Phase 5B Section 8/9 regression test: the base-frame/robot-frame
conversion in `synthetic_reference.py`.

Confirmed directly during an actual 10,000-step Section 9 training
pilot: without `_base_to_robot_frame`, `desired_position_m` was stored
directly in BASE frame (as the Phase 4C dataset provides it), but
`Phase4AWorldModelEnv._build_observation` always applies
`plant.base_frame.point_to_base(...)` to it (expecting ROBOT frame,
matching the default file-backed reference plan's own convention).
That mismatch produced a spurious, roughly CONSTANT ~970-1000mm
tracking error for the entire run -- the rigid frame-offset magnitude,
not a real tracking failure. Fixed by converting the dataset's
base-frame target back to robot frame before storing it."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import (
    TargetExample, _base_to_robot_frame, build_point_target_reference, build_sequential_target_reference,
    sample_target_pool,
)
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv


def test_base_to_robot_frame_round_trips_with_point_to_base():
    bf = NonlinearFreeSpacePlant().base_frame
    rng = np.random.default_rng(0)
    for _ in range(5):
        v_r = rng.uniform(-1.0, 1.0, size=3)
        v_base = bf.point_to_base(v_r)
        v_r_recovered = _base_to_robot_frame(v_base, bf)
        assert np.allclose(v_r, v_r_recovered, atol=1e-9)


def test_point_target_reference_produces_physically_sane_tracking_error():
    """A frozen-point-target episode's tracking error right after reset
    should be on the order of the dataset's own filtering threshold
    (a few mm to tens of mm), never on the order of the base/robot
    frame's own rigid-offset magnitude (hundreds of mm)."""
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0, max_shards=1)
    bf = NonlinearFreeSpacePlant().base_frame
    ref = build_point_target_reference(pool[0], bf, n_samples=20)
    env = GuidewireTrackingEnv(reference_override=ref, max_steps=10)
    obs, info = env.reset(seed=0)
    obs2, r, term, trunc, info2 = env.step(np.zeros(7, dtype=np.float32))
    err = info2["tracking_error_mm"]
    assert err is not None
    assert err < 200.0, f"tracking error {err}mm is implausibly large -- likely a frame-convention regression"


def test_sequential_target_reference_also_uses_robot_frame():
    pool = sample_target_pool(8, min_lateral_mm=5.0, seed=0, max_shards=1)
    bf = NonlinearFreeSpacePlant().base_frame
    ref = build_sequential_target_reference(pool[:3], bf, segment_len=10)
    env = GuidewireTrackingEnv(reference_override=ref, max_steps=25)
    obs, info = env.reset(seed=0)
    obs2, r, term, trunc, info2 = env.step(np.zeros(7, dtype=np.float32))
    err = info2["tracking_error_mm"]
    assert err is not None
    assert err < 200.0, f"tracking error {err}mm is implausibly large -- likely a frame-convention regression"
