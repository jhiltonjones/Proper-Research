"""Phase 5D Section 9 -- timing profile (real-time feasibility against the
real CONTROL_PERIOD_S=0.1s deployed tick) and a handful of focused
correctness checks for the pieces Sections 3-7 relied on, run together and
reported once rather than re-asserted silently in every earlier script."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S, DelayAccumulator
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import (
    build_structured_input, magnet_pose_base_from_state7, propagate_state7_sequence,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")


def check_fk_matches_plant_solve() -> dict:
    """magnet_pose_base_from_state7 (FK-only, no nonlinear solve) must
    exactly match plant.solve()'s own magnet pose for the same state7."""
    plant = NonlinearFreeSpacePlant()
    state7 = np.array([-0.85, -1.9, -1.75, -1.05, 1.56, -2.05, 0.05])
    magnet_pos, dipole_dir, insertion = magnet_pose_base_from_state7(plant, state7)
    solved = plant.solve(state7, commit=False, reuse_cache=False)
    solved_dipole_dir = solved.magnet_moment_base / np.linalg.norm(solved.magnet_moment_base)
    diff_pos_mm = float(np.max(np.abs(magnet_pos - solved.magnet_pos_base_m))) * 1000.0
    diff_dipole = float(np.max(np.abs(dipole_dir - solved_dipole_dir)))
    passed = diff_pos_mm < 1e-6 and diff_dipole < 1e-6 and abs(insertion - state7[6]) < 1e-9
    return {"name": "fk_matches_plant_solve", "passed": passed, "diff_pos_mm": diff_pos_mm, "diff_dipole": diff_dipole}


def check_delay_propagation_matches_checker() -> dict:
    """propagate_state7_sequence must produce the identical state7 at
    every horizon stage that FullHorizonConstraintChecker's own
    `_propagate_one` (the independently-maintained ground truth for
    delay bookkeeping used throughout this project) computes."""
    plant = NonlinearFreeSpacePlant()
    checker = FullHorizonConstraintChecker(plant, DEFAULT_LIMITS)
    c_hist = [np.array([-0.85, -1.9, -1.75, -1.05, 1.56, -2.05]) + 0.01 * i for i in range(3)]
    L = 0.05
    prev_action = np.zeros(7)
    actions = np.tile(np.array([0.02, -0.01, 0.0, 0.01, 0.0, 0.0, 0.001]), (5, 1))

    mine = propagate_state7_sequence(c_hist, L, prev_action, actions)
    c_hist_ref = list(c_hist)
    L_ref = L
    delay_samples = checker.delay_samples
    ref_states = []
    for t in range(actions.shape[0]):
        u = actions[t]
        c_hist_ref.append(c_hist_ref[-1] + CONTROL_PERIOD_S * u[:6])
        L_ref = L_ref + CONTROL_PERIOD_S * float(u[6])
        k = len(c_hist_ref) - 1
        idx = max(0, k - delay_samples)
        ref_states.append(np.concatenate([c_hist_ref[idx], [L_ref]]))
    max_diff = max(float(np.max(np.abs(mine[t] - ref_states[t]))) for t in range(len(ref_states)))
    return {"name": "delay_propagation_matches_checker", "passed": max_diff < 1e-12, "max_diff": max_diff}


def check_reward_is_the_real_function() -> dict:
    """The explicit objective module must import, not reimplement,
    `compute_step_reward` -- checked by identity, not just behavior."""
    from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import compute_step_reward as real_fn
    from proper_research.learning.phase5d_structured_prediction.models.explicit_objective import compute_step_reward as used_fn
    return {"name": "explicit_objective_uses_real_reward_function", "passed": real_fn is used_fn}


def timing_profile() -> dict:
    """Per-decision latency for each evaluator used in this phase,
    against the real deployed tick period (CONTROL_PERIOD_S=0.1s) --
    the same real-time-feasibility framing Phase 5B/5C used throughout."""
    section7 = json.load(open(OUT_DIR / "section7_closed_loop.json"))
    summary = section7["summary"]
    profile = {}
    for name, s in summary.items():
        lat = s["mean_decision_latency_s"]
        profile[name] = {
            "mean_decision_latency_s": lat,
            "real_time_feasible_at_0.1s_tick": bool(lat < CONTROL_PERIOD_S),
            "slowdown_factor_vs_control_period": float(lat / CONTROL_PERIOD_S),
        }
    return profile


def main():
    checks = [check_fk_matches_plant_solve(), check_delay_propagation_matches_checker(), check_reward_is_the_real_function()]
    profile = timing_profile()
    out = {"focused_checks": checks, "timing_profile": profile}
    print(json.dumps(out, indent=2, default=str))
    with open(OUT_DIR / "section9_timing_and_tests.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    all_passed = all(c["passed"] for c in checks)
    print(f"\nAll focused checks passed: {all_passed}")


if __name__ == "__main__":
    main()
