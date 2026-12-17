"""Deterministic regression test (2026-12-13 Phase 3A directive, step 6):
demonstrate exactly WHEN a commanded joint increment first affects the
SIMULATED physical state, using ``DelayAccumulator`` alone (no plant
solve needed -- this is pure bookkeeping).

Run: python -m proper_research.learning.phase3a_sim.scripts.test_delay_model
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.delay_model import DelayAccumulator


def test_joint_delay_first_effect() -> None:
    acc = DelayAccumulator(dt=0.1)
    q0 = np.zeros(6)
    acc.reset(q0=q0, L0=0.0)

    # A nonzero command applied from tick 0 onward.
    u = np.full(6, 0.3)  # rad/s, within the 0.1 rad/s... deliberately
    # oversized here ONLY to make the effect obviously nonzero in this
    # unit-only test; limit clipping is the env's job, not the
    # accumulator's.

    q_phys_by_tick = [acc.q_phys().copy()]
    for _ in range(6):
        acc.advance(u, 0.0)
        q_phys_by_tick.append(acc.q_phys().copy())

    # q_phys_by_tick[k] is q_phys AFTER k applications of u (i.e. at the
    # tick whose accumulator history now has k+1 entries, c_0..c_k).
    for k in range(6):
        changed = not np.allclose(q_phys_by_tick[k + 1], q0)
        expected_changed = k + 1 >= acc.delay_samples + 1  # first nonzero at tick index = delay_samples
        assert changed == expected_changed, (
            f"tick {k + 1}: q_phys changed={changed}, expected={expected_changed}"
        )
    print("[test_delay_model] 1/3 PASS: q_phys stays at q0 for ticks 1-2, first moves at tick 3 "
          f"(c_hist len={len(acc.c_hist)}, delay_samples={acc.delay_samples})")

    # Exact value check: at tick 3, q_phys should equal c_1 = q0 + dt*u
    # (ONE application of u, not three), matching "u_0 first appears at
    # q_phys_3 with sensitivity dt*I" from prediction.py's own self-test.
    expected_q_phys_tick3 = q0 + acc.dt * u
    assert np.allclose(q_phys_by_tick[3], expected_q_phys_tick3), (
        f"q_phys at tick 3 = {q_phys_by_tick[3]}, expected {expected_q_phys_tick3}"
    )
    print("[test_delay_model] 2/3 PASS: q_phys at tick 3 == c_1 == q0 + dt*u (exactly ONE tick's worth)")


def test_insertion_is_undelayed() -> None:
    acc = DelayAccumulator(dt=0.1)
    acc.reset(q0=np.zeros(6), L0=0.0)
    acc.advance(np.zeros(6), 0.01)  # 10 mm/s insertion rate for one tick
    assert abs(acc.L - 0.001) < 1e-12, f"L after one tick = {acc.L}, expected 0.001 (undelayed, immediate)"
    print("[test_delay_model] 3/3 PASS: insertion is undelayed -- L moves on the SAME tick its rate is commanded")


def test_q_cmd_pair_matches_real_system_convention() -> None:
    """Matches replay_common.reconstruct_solve_inputs's own i==0/i==1
    special-case convention exactly (q_cmd=c_k, q_cmd_prev=c_{k-1},
    c_{-1}:=c_0 for the first tick)."""
    acc = DelayAccumulator(dt=0.1)
    q0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    acc.reset(q0=q0, L0=0.0)
    q_cmd, q_cmd_prev = acc.q_cmd_pair()
    assert np.allclose(q_cmd, q0) and np.allclose(q_cmd_prev, q0), "tick 0: q_cmd==q_cmd_prev==q0"
    acc.advance(np.ones(6), 0.0)
    q_cmd, q_cmd_prev = acc.q_cmd_pair()
    assert np.allclose(q_cmd, q0 + 0.1 * np.ones(6)) and np.allclose(q_cmd_prev, q0), (
        "tick 1: q_cmd should be the just-advanced c_1, q_cmd_prev should be c_0"
    )
    print("[test_delay_model] 4/4 (bonus) PASS: q_cmd/q_cmd_prev match the real system's own convention")


if __name__ == "__main__":
    test_joint_delay_first_effect()
    test_insertion_is_undelayed()
    test_q_cmd_pair_matches_real_system_convention()
    print("[test_delay_model] ALL PASS")
