"""Phase 5B Section 12 -- corrected candidate-ranking evaluation.

Phase 5A's Section 4 diagnostic (`SECTION4_CORRECTED_CANDIDATE_RANKING.md`,
already a correction of an even earlier bug) used "the episode's own real
future continuation" as the tracking reference, and included the `mpc`
candidate -- literally the real action sequence that GENERATED that future
-- in the candidate set. Its own §4.5 discloses this plainly: "a convenient
and defensible choice but not an independently specified reference
trajectory." With that choice, `mpc` wins by construction (zero tracking
error against a reference built from itself) whenever the comparison isn't
otherwise dominated by a near-motionless segment -- exactly the directive's
"36/36 wins by construction" complaint.

This section fixes it two ways at once:
  1. The reference is now a single INDEPENDENTLY specified, already-verified-
     reachable Cartesian target (Section 8's `sample_target_pool` -- a real
     later-tick tip position from an actual Phase 4C episode, paired with an
     EARLIER tick's start state from that same episode; the target tick's
     own generating joint trajectory is never exposed to anything below).
  2. The "mpc-like" candidate is no longer the generating trajectory for
     anything -- it's a genuinely separate, imperfect proportional-control
     sequence built from a LOCAL Jacobian linearization (same privileged-
     but-disclosed local-linearization access `AnalyticalLinearizedMPCBaseline`
     already uses), aimed at the independent target. It can lose, and does
     (see 12.3) -- there is nothing here that wins by construction.

All 8 candidates (`mpc`-like, `hold`, `zero`, `perturb_0/1/2`,
`alt_orientation_wrist3_pos/neg` -- Phase 3A's own `build_candidate_set`,
reused unchanged) are rolled through the REAL nonlinear env (ground truth,
not any model's prediction) from a saved/restored state, so the ranking
ground truth itself carries no model bias.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section12_candidate_ranking
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.candidates import build_candidate_set
from proper_research.learning.phase3a_sim.constraints import joint_insertion_box_margin, velocity_margin
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import (
    _base_to_robot_frame, build_point_target_reference, sample_target_pool,
)

OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
N_SCENARIOS = 15
HORIZON = 10
CONTROL_PERIOD_S = 0.1


def aim_toward_target_sequence(plant, state7_0: np.ndarray, target_tip_base_m: np.ndarray, horizon: int) -> np.ndarray:
    """A genuinely separate, imperfect candidate -- NOT the generating
    trajectory for anything. Local Jacobian pseudo-inverse proportional
    control, same disclosed privileged-local-linearization access
    `AnalyticalLinearizedMPCBaseline` already uses, aimed at the
    independently specified target. Deliberately simple (constant
    velocity for the whole horizon) -- expected to degrade for large
    motions exactly like Phase 5A's Section 4 addendum found for "Model
    A," which is the point: this must be a candidate that can lose."""
    lin = linearize(plant, state7_0)
    delta_tip_base = target_tip_base_m - lin.tip0_base_m
    delta_state7 = np.linalg.pinv(lin.dtip_dstate7) @ delta_tip_base
    velocity = delta_state7 / (horizon * CONTROL_PERIOD_S)
    velocity = DEFAULT_LIMITS.clip_velocity(velocity)
    return np.tile(velocity.reshape(1, 7), (horizon, 1))


def rollout_candidate_real(raw_env, saved_state: dict, action_seq: np.ndarray, target_r: np.ndarray) -> dict:
    raw_env.restore_state(saved_state)
    sse = 0.0
    n_violations = 0
    for t in range(action_seq.shape[0]):
        result = raw_env.step(action_seq[t])
        tip_r = result.observation.measured_tip_r_m
        sse += float(np.sum((tip_r - target_r) ** 2))
        q, L = raw_env.accumulator.c_hist[-1], raw_env.accumulator.L
        state7 = np.concatenate([q, [L]])
        if joint_insertion_box_margin(state7, DEFAULT_LIMITS) < 0 or velocity_margin(action_seq[t], DEFAULT_LIMITS) < 0:
            n_violations += 1
    final_tip_r = result.observation.measured_tip_r_m
    final_err_mm = float(np.linalg.norm(final_tip_r - target_r) * 1000)
    return {"sse": sse, "final_err_mm": final_err_mm, "n_violations": n_violations}


def main():
    plant = NonlinearFreeSpacePlant()
    base_frame = plant.base_frame
    examples = sample_target_pool(N_SCENARIOS, seed=42, max_shards=2)
    print(f"Sampled {len(examples)} independent target examples", flush=True)

    all_scenarios = []
    win_counts = {}
    total_violations = 0
    total_rollouts = 0

    for i, example in enumerate(examples):
        ref = build_point_target_reference(example, base_frame, n_samples=HORIZON + 2)
        env = GuidewireTrackingEnv(reference_override=ref, max_steps=HORIZON)
        obs, info = env.reset(seed=0)
        raw_env = env._env._env
        saved_state = raw_env.get_state()
        target_r = _base_to_robot_frame(example.target_tip_base_m, base_frame)

        aim_seq = aim_toward_target_sequence(plant, example.start_state7, example.target_tip_base_m, HORIZON)
        candidates = build_candidate_set(mpc_sequence=aim_seq, last_action=np.zeros(7), horizon=HORIZON, seed=i)

        scenario_results = {}
        for cname, cseq in candidates.items():
            r = rollout_candidate_real(raw_env, saved_state, cseq, target_r)
            scenario_results[cname] = r
            total_violations += r["n_violations"]
            total_rollouts += 1

        winner = min(scenario_results, key=lambda k: scenario_results[k]["sse"])
        win_counts[winner] = win_counts.get(winner, 0) + 1
        ranking = sorted(scenario_results.keys(), key=lambda k: scenario_results[k]["sse"])
        all_scenarios.append({
            "scenario": i, "winner": winner, "ranking": ranking,
            "target_displacement_mm": float(np.linalg.norm(
                target_r - _base_to_robot_frame(linearize(plant, example.start_state7).tip0_base_m, base_frame)) * 1000),
            "costs_sse": {k: v["sse"] for k, v in scenario_results.items()},
            "final_err_mm": {k: v["final_err_mm"] for k, v in scenario_results.items()},
        })
        print(f"scenario {i}: winner={winner} displacement_mm={all_scenarios[-1]['target_displacement_mm']:.2f} "
              f"ranking={ranking}", flush=True)

    out = {
        "n_scenarios": N_SCENARIOS, "horizon": HORIZON,
        "win_counts": win_counts, "total_violations": total_violations, "total_rollouts": total_rollouts,
        "scenarios": all_scenarios,
    }
    with open(OUT_DIR / "section12_candidate_ranking.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"win_counts: {win_counts}")
    print(f"violations: {total_violations}/{total_rollouts}")
    print(f"Saved {OUT_DIR / 'section12_candidate_ranking.json'}")


if __name__ == "__main__":
    main()
