"""Phase 5D revision -- the closed-loop comparison, redone to address
every specific issue found:

1. Starting conditions are genuinely reproducible snapshots (not a
   seed + override recipe replayed across processes, which Section 7
   found unreliable), built from the one previously-verified
   fixed-target case (seed=0) by stepping it forward under one fixed,
   deterministic, already feasibility-gated policy -- no RNG-override
   fragility anywhere.
2. Every comparator -- including the analytical teacher -- is wrapped
   in the identical feasibility re-verification and zero-hold fallback
   every planner already applies internally (`feasibility_wrapper`).
3. The structured/Jacobian planners use the FULL horizon=5 (matching
   Section 6's ranking experiment and the frozen TD-MPC2 checkpoint's
   own horizon), not a reduced one -- profiling (#207) showed the
   teacher-candidate addition, not planner horizon, was responsible
   for the earlier multi-minute decision times, so dropping that
   candidate (keeping the teacher as its own separate, reference
   comparator) removes the need for any horizon cut at all.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import PlannerConfig, ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5d_structured_prediction.models.feasibility_wrapper import feasibility_gated_action
from proper_research.learning.phase5d_structured_prediction.models.structured_planner import StructuredMPPIPlanner, StructuredPlannerConfig
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import StructuredTipPredictor
from proper_research.learning.phase5d_structured_prediction.scripts.section_repeatable_snapshot import (
    SEGMENT_LEN, VERIFIED_SEED, load_snapshot, make_env,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
STRUCTURED_CHECKPOINT = OUT_DIR / "structured_predictor_anchored_seed0.pt"
H = 5  # matched across prediction (Section 4/13), ranking (Section 6), and this closed-loop re-run
LEAD_IN_TICKS = [0, 5, 10, 15]  # multiple reproducible decision points along ONE verified trajectory
GAMMA = 0.95


def build_lead_in_snapshots() -> dict:
    """Steps the one verified case forward under its own wrapped teacher
    (a fixed, deterministic, already feasibility-gated policy -- no RNG
    involved) and saves a snapshot at each requested tick. Pure
    deterministic stepping from an already-verified start; nothing here
    depends on reconstructing state from a seed+override recipe."""
    base_snapshot = load_snapshot()
    env = make_env()
    env.reset(seed=VERIFIED_SEED)
    env.restore_state(base_snapshot)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    teacher = AnalyticalLinearizedMPCBaseline(horizon=H, seed=0)
    teacher.reset()

    snapshots = {}
    max_tick = max(LEAD_IN_TICKS)
    for tick in range(max_tick + 1):
        if tick in LEAD_IN_TICKS:
            snapshots[tick] = env.save_state()
        if tick == max_tick:
            break
        raw_env = env._env._env
        c_hist, L = list(raw_env.accumulator.c_hist), float(raw_env.accumulator.L)
        prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()
        proposed = teacher.act(env)
        gated_action, _ = feasibility_gated_action(proposed, checker, c_hist, L, prev_action)
        env.step(gated_action)
    path = OUT_DIR / "lead_in_snapshots.pkl"
    with open(path, "wb") as f:
        pickle.dump(snapshots, f)
    return snapshots


def run_rollout(name: str, snapshot: dict, step_fn) -> dict:
    env = make_env()
    env.reset(seed=VERIFIED_SEED)
    env.restore_state(snapshot)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    per_tick = []
    terminated = truncated = False
    tick = 0
    while not (terminated or truncated) and tick < SEGMENT_LEN:
        raw_env = env._env._env
        c_hist = list(raw_env.accumulator.c_hist)
        L = float(raw_env.accumulator.L)
        prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()

        t0 = time.time()
        applied, diag = step_fn(env, tick, checker, c_hist, L, prev_action)
        decision_latency_s = time.time() - t0
        applied = np.asarray(applied, dtype=np.float32).reshape(7)
        feasible_applied, margins_applied = checker.check_single(c_hist, L, prev_action, applied.reshape(1, 7), check_tcp=True)

        obs, r, terminated, truncated, info = env.step(applied)
        per_tick.append({
            "tick": tick, "reward": float(r), "decision_latency_s": decision_latency_s,
            "fallback_used": diag.get("fallback_used", False),
            "applied_action_was_feasible_by_independent_checker": bool(feasible_applied),
            "tracking_error_mm": info.get("tracking_error_mm"),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "termination_reason": info.get("termination_reason"),
        })
        tick += 1

    rewards = [p["reward"] for p in per_tick]
    tracking_errs = [p["tracking_error_mm"] for p in per_tick if p["tracking_error_mm"] is not None]
    discounted_return = float(sum((GAMMA ** t) * r for t, r in enumerate(rewards)))
    return {
        "name": name, "n_ticks": tick, "terminated": terminated, "truncated": truncated,
        "discounted_return": discounted_return,
        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        "n_fallback_used": sum(1 for p in per_tick if p["fallback_used"]),
        "mean_decision_latency_s": float(np.mean([p["decision_latency_s"] for p in per_tick])),
        "fraction_applied_actions_feasible": float(np.mean([p["applied_action_was_feasible_by_independent_checker"] for p in per_tick])),
        "per_tick": per_tick,
    }


def main():
    print("Building reproducible lead-in snapshots (deterministic stepping from the verified case)...", flush=True)
    snapshots = build_lead_in_snapshots()
    print(f"Snapshots ready at ticks: {sorted(snapshots.keys())}", flush=True)

    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    structured = StructuredTipPredictor.load(STRUCTURED_CHECKPOINT)

    tdmpc2_planner = ConstrainedMPPIPlanner(model, plant, PlannerConfig(horizon=H), DEFAULT_LIMITS)
    struct_cfg = StructuredPlannerConfig(horizon=H, num_samples=16, num_elites=4, iterations=2)
    planner_B = StructuredMPPIPlanner(plant, struct_cfg, DEFAULT_LIMITS, variant="structured", structured_model=structured, teacher=None)
    planner_A = StructuredMPPIPlanner(plant, struct_cfg, DEFAULT_LIMITS, variant="jacobian", teacher=None)
    teacher_alone = AnalyticalLinearizedMPCBaseline(horizon=H, seed=0)

    def step_tdmpc2(env, tick, checker, c_hist, L, prev_action, hist_state={"hist": None}):
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        if tick == 0:
            hist_state["hist"] = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
            tdmpc2_planner._warm_mean = None
        action, diag = tdmpc2_planner.plan(obs_flat, hist_state["hist"], c_hist, L, prev_action)
        hist_state["hist"] = np.concatenate([hist_state["hist"][1:], action[None]], axis=0)
        return action, {"fallback_used": diag.get("fallback_used", False)}

    def make_structured_step(planner):
        def step_structured(env, tick, checker, c_hist, L, prev_action):
            if tick == 0:
                planner._warm_mean = None
            present_tip = env.get_privileged_state().true_tip_rel_base_m.copy()
            task_info = env.get_task_info()
            preview = (np.asarray(task_info.reference_preview_rel_base_m) if task_info.reference_preview_rel_base_m is not None else None)
            if preview is not None and preview.shape[0] >= H:
                desired_seq = preview[:H]
            elif task_info.desired_tip_rel_base_m is not None:
                desired_seq = np.tile(task_info.desired_tip_rel_base_m, (H, 1))
            else:
                desired_seq = np.zeros((H, 3))
            action, diag = planner.plan(present_tip, c_hist, L, prev_action, desired_seq, None, tick, env_for_teacher=None)
            return action, {"fallback_used": diag.get("fallback_used", False)}
        return step_structured

    def step_teacher_wrapped(env, tick, checker, c_hist, L, prev_action):
        if tick == 0:
            teacher_alone.reset()
        proposed = teacher_alone.act(env)
        gated, diag = feasibility_gated_action(proposed, checker, c_hist, L, prev_action)
        return gated, diag

    def step_zero(env, tick, checker, c_hist, L, prev_action):
        return np.zeros(7, dtype=np.float32), {"fallback_used": False}

    controllers = {
        "frozen_tdmpc2": step_tdmpc2,
        "structured_planner_B": make_structured_step(planner_B),
        "structured_planner_A_jacobian": make_structured_step(planner_A),
        "analytical_teacher_wrapped": step_teacher_wrapped,
        "zero_hold": step_zero,
    }

    all_results = {name: [] for name in controllers}
    for lead_in in LEAD_IN_TICKS:
        for name, step_fn in controllers.items():
            t0 = time.time()
            res = run_rollout(f"{name}_lead{lead_in}", snapshots[lead_in], step_fn)
            all_results[name].append(res)
            print(f"lead_in={lead_in} {name}: n_ticks={res['n_ticks']} return={res['discounted_return']:.3f} "
                  f"track_err_mm={res['mean_tracking_error_mm']} fallback={res['n_fallback_used']} "
                  f"feasible_frac={res['fraction_applied_actions_feasible']:.2f} "
                  f"latency={res['mean_decision_latency_s']:.3f}s wall={time.time()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(0)
    def boot_ci(x):
        x = np.asarray(x, dtype=float)
        b = [float(np.mean(rng.choice(x, size=len(x), replace=True))) for _ in range(5000)]
        return float(np.mean(x)), float(np.percentile(b, 5)), float(np.percentile(b, 95))

    summary = {}
    for name, episodes in all_results.items():
        returns = [e["discounted_return"] for e in episodes]
        track = [e["mean_tracking_error_mm"] for e in episodes if e["mean_tracking_error_mm"] is not None]
        summary[name] = {
            "n_lead_in_points": len(episodes),
            "mean_discounted_return": boot_ci(returns),
            "mean_tracking_error_mm": boot_ci(track) if track else None,
            "fraction_terminated_early": float(np.mean([e["terminated"] for e in episodes])),
            "fraction_fallback_used_any_tick": float(np.mean([e["n_fallback_used"] > 0 for e in episodes])),
            "mean_decision_latency_s": float(np.mean([e["mean_decision_latency_s"] for e in episodes])),
            "mean_fraction_applied_actions_feasible": float(np.mean([e["fraction_applied_actions_feasible"] for e in episodes])),
        }
    print(json.dumps(summary, indent=2, default=str))
    with open(OUT_DIR / "section14_matched_horizon_closed_loop.json", "w") as f:
        json.dump({"summary": summary, "per_lead_in": all_results}, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section14_matched_horizon_closed_loop.json'}")


if __name__ == "__main__":
    main()
