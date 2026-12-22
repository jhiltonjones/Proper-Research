"""Phase 5C audit, Section 7 -- verify the original Section 7 timing
instrumentation's fidelity, then re-measure the REAL, uninstrumented
controller path (black-box, no internal timers) over >=1000 decisions.

Does not implement batched FK/constraint evaluation (that remains a
recommendation per the original Section 7 and this audit's directive
point 7); only verifies and re-measures. No production files modified.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import ConstrainedMPPIPlanner, PlannerConfig
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks
from proper_research.learning.phase5c_tdmpc2.scripts.section7_timing_decomposition import instrumented_plan

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
N_DECISIONS = 1200

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env():
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def verify_instrumented_matches_real(model, plant, cfg, n_points=20):
    """At n_points real decision states, call the REAL planner.plan() and
    the SEPARATE instrumented_plan() with the SAME torch RNG seed
    immediately before each call, and confirm they choose the identical
    action (same candidate generation, same elite selection, same
    fallback decision)."""
    env = make_env()
    planner = ConstrainedMPPIPlanner(model, plant, cfg, DEFAULT_LIMITS)
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
    obs, _ = env.reset(seed=0)
    mismatches = []
    max_abs_diffs = []
    for i in range(n_points):
        raw_env = env._env._env
        c_hist_real = list(raw_env.accumulator.c_hist)
        L_real = float(raw_env.accumulator.L)
        prev_action_real = np.asarray(raw_env.previous_input, dtype=float).copy()
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())

        SEED = 777 + i
        warm_mean_before = planner._warm_mean

        torch.manual_seed(SEED)
        planner._warm_mean = warm_mean_before
        real_action, real_diag = planner.plan(obs_flat, history, c_hist_real, L_real, prev_action_real)

        timers = {k: 0.0 for k in ["candidate_generation", "policy_conditioned_rollout", "neural_rollout_and_value",
                                     "forward_kinematics", "constraint_evaluation", "_checker_wrapper_overhead",
                                     "candidate_rejection", "elite_selection", "final_command_verification"]}
        torch.manual_seed(SEED)
        instr_action, instr_warm_mean = instrumented_plan(model, cfg, DEFAULT_LIMITS, plant, obs_flat, history,
                                                            c_hist_real, L_real, prev_action_real, warm_mean_before, timers)

        max_abs_diff = float(np.max(np.abs(real_action - instr_action)))
        max_abs_diffs.append(max_abs_diff)
        if max_abs_diff > 1e-5:
            mismatches.append({"decision_index": i, "max_abs_diff": max_abs_diff,
                                "real_action": real_action.tolist(), "instrumented_action": instr_action.tolist()})

        action = real_action
        obs, r, terminated, truncated, info = env.step(action.astype(np.float32))
        history = np.concatenate([history[1:], action[None]], axis=0)
        if terminated or truncated:
            obs, _ = env.reset(seed=i + 1)
            history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
            planner._warm_mean = None

    return {
        "n_points_checked": n_points,
        "n_mismatches_above_1e-5": len(mismatches),
        "max_abs_diff_overall": float(np.max(max_abs_diffs)),
        "mean_abs_diff_overall": float(np.mean(max_abs_diffs)),
        "mismatches": mismatches,
    }


def percentile_report(samples_ms: np.ndarray) -> dict:
    return {
        "median": float(np.median(samples_ms)), "p95": float(np.percentile(samples_ms, 95)),
        "p99": float(np.percentile(samples_ms, 99)), "max": float(np.max(samples_ms)),
        "miss_at_70ms": float(np.mean(samples_ms > 70.0)), "miss_at_100ms": float(np.mean(samples_ms > 100.0)),
    }


def measure_real_controller_path(model, plant, cfg, n_decisions=N_DECISIONS):
    """Black-box timing of the REAL, unmodified controller path: one
    perf_counter wrap around planner.plan() (planner computation,
    including its own internal FK/constraint calls -- not decomposed
    further here, since that decomposition already exists and is
    verified above) and a separate wrap around env.step() (plant
    evaluation, the real nonlinear simulator -- a distinct cost from
    planning, paid regardless of which controller is used)."""
    env = make_env()
    planner = ConstrainedMPPIPlanner(model, plant, cfg, DEFAULT_LIMITS)
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
    obs, _ = env.reset(seed=0)
    planner_times_ms, plant_times_ms = [], []
    ep = 0
    n = 0
    while n < n_decisions:
        raw_env = env._env._env
        c_hist_real = list(raw_env.accumulator.c_hist)
        L_real = float(raw_env.accumulator.L)
        prev_action_real = np.asarray(raw_env.previous_input, dtype=float).copy()
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())

        t0 = time.perf_counter()
        action, diag = planner.plan(obs_flat, history, c_hist_real, L_real, prev_action_real)
        planner_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        obs, r, terminated, truncated, info = env.step(action.astype(np.float32))
        plant_times_ms.append((time.perf_counter() - t0) * 1000.0)

        history = np.concatenate([history[1:], action[None]], axis=0)
        n += 1
        if terminated or truncated:
            ep += 1
            obs, _ = env.reset(seed=ep)
            history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
            planner._warm_mean = None
        if n % 200 == 0:
            print(f"  ...{n}/{n_decisions} decisions timed", flush=True)

    return {
        "n_decisions": n,
        "planner_plan_ms": percentile_report(np.array(planner_times_ms)),
        "plant_env_step_ms": percentile_report(np.array(plant_times_ms)),
        "total_per_tick_ms_approx": percentile_report(np.array(planner_times_ms) + np.array(plant_times_ms)),
    }


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    cfg = PlannerConfig()  # default horizon/num_samples/num_pi_trajs/iterations, matching original Section 7

    print("Verifying instrumented copy matches the real production planner under identical RNG draws...", flush=True)
    equivalence = verify_instrumented_matches_real(model, plant, cfg, n_points=20)
    print(json.dumps(equivalence, indent=2, default=str))

    print(f"\nMeasuring the REAL (uninstrumented) controller path over {N_DECISIONS} decisions...", flush=True)
    timing = measure_real_controller_path(model, plant, cfg, n_decisions=N_DECISIONS)
    print(json.dumps(timing, indent=2, default=str))

    with open(OUT_DIR / "section7_timing_verification.json", "w") as f:
        json.dump({"instrumentation_equivalence_check": equivalence, "real_controller_timing": timing}, f, indent=2, default=str)
    print(f"\nSaved {OUT_DIR / 'section7_timing_verification.json'}")


if __name__ == "__main__":
    main()
