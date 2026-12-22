"""Phase 5C audit, Section 3 -- 7-way controller comparison on the
verified `fixed_target_regulation` benchmark (audit Section 2), same
checkpoint, identical initial conditions, full per-tick diagnostics.

Controllers: (1) raw actor, (2) actor + its training-time screen,
(3) the FULL constrained predictive planner (never evaluated end-to-end
on this task anywhere in the original Phase 5C -- see SECTION5 audit
correction 5.6), (4) analytical teacher, (5) BC student, (6) zero
action, (7) random feasible actions.

No production controller, calibration, or constraint is touched. No
training campaign is started (the checkpoint is Section 4's existing
10,000-transition one, reused read-only).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.delay_model import DELAY_SAMPLES_JOINTS
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    AnalyticalLinearizedMPCBaseline, RandomBaseline, ZeroBaseline,
)
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import PlannerConfig, ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks
from proper_research.learning.phase5c_tdmpc2.scripts.section5_teacher_bc_comparison import (
    BCStudentController, TDMPC2ActorAloneController, _flatten_observation, _ACTION_HIGH,
    collect_teacher_demonstrations, train_bc_student,
)

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
HORIZON = 5
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
RESET_SEED = 0

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env() -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def margins_dict(checker: FullHorizonConstraintChecker, c_hist, L, prev_action, action_env):
    feasible, margins = checker.check_single(c_hist, L, prev_action, action_env.reshape(1, 7), check_tcp=True)
    out = {}
    for k, v in margins.items():
        if k == "reason":
            out[k] = v
        elif v is None or (isinstance(v, float) and np.isnan(v)):
            out[k] = None
        else:
            out[k] = float(v)
    return bool(feasible), out


def run_rollout(name: str, step_fn, n_trials: int = 1, seed0: int = RESET_SEED) -> dict:
    """step_fn(env, tick, checker) -> (applied_action, diag_dict). diag_dict
    may include proposed_action/screened_action/fallback_used/fallback_reason."""
    trials = []
    for trial in range(n_trials):
        env = make_env()
        obs, _ = env.reset(seed=seed0 + trial)
        checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
        per_tick = []
        terminated = truncated = False
        tick = 0
        while not (terminated or truncated):
            raw_env = env._env._env
            c_hist = list(raw_env.accumulator.c_hist)
            L = float(raw_env.accumulator.L)
            prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()
            n_pending = len(c_hist)

            applied, diag = step_fn(env, tick, checker, c_hist, L, prev_action)
            applied = np.asarray(applied, dtype=np.float32).reshape(7)
            feasible_applied, margins_applied = margins_dict(checker, c_hist, L, prev_action, applied)

            obs, r, terminated, truncated, info = env.step(applied)
            tick_record = {
                "tick": tick,
                "proposed_action": diag.get("proposed_action"),
                "screened_action": diag.get("screened_action"),
                "applied_action": applied.tolist(),
                "fallback_used": diag.get("fallback_used", False),
                "fallback_reason": diag.get("fallback_reason"),
                "planner_diag": diag.get("planner_diag"),
                "n_pending_delayed_commands": min(n_pending, DELAY_SAMPLES_JOINTS),
                "applied_action_was_feasible_by_independent_checker": feasible_applied,
                "margins_at_applied_action": margins_applied,
                "tracking_error_mm": info.get("tracking_error_mm"),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_reason": info.get("termination_reason"),
            }
            per_tick.append(tick_record)
            tick += 1

        tracking_errs = [p["tracking_error_mm"] for p in per_tick if p["tracking_error_mm"] is not None]
        trials.append({
            "n_ticks": tick, "terminated": terminated, "truncated": truncated,
            "termination_reason": per_tick[-1]["termination_reason"] if per_tick else None,
            "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
            "final_tracking_error_mm": tracking_errs[-1] if tracking_errs else None,
            "n_fallback_used": sum(1 for p in per_tick if p["fallback_used"]),
            "per_tick": per_tick,
        })
    return {"name": name, "n_trials": n_trials, "trials": trials}


def matched_window_metrics(all_results: dict, window: int) -> dict:
    out = {}
    for name, res in all_results.items():
        t = res["trials"][0]
        errs = [p["tracking_error_mm"] for p in t["per_tick"][:window] if p["tracking_error_mm"] is not None]
        out[name] = {
            "n_ticks_available": len(t["per_tick"]),
            f"mean_tracking_error_mm_first_{window}_ticks": float(np.mean(errs)) if errs else None,
            f"final_tracking_error_mm_at_tick_{window-1}": (errs[-1] if len(errs) == window else None),
        }
    return out


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    limits_high = _ACTION_HIGH

    # --- 1. Raw actor (deterministic, matches TDMPC2ActorAloneController convention) ---
    def step_raw_actor(env, tick, checker, c_hist, L, prev_action):
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a_unit, _z, _logp, _ent = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        a = (a_unit.squeeze(0).numpy() * limits_high).astype(np.float32)
        return a, {"proposed_action": a.tolist(), "screened_action": a.tolist(), "fallback_used": False, "fallback_reason": None}

    # --- 2. Actor + training-time screen (exact logic from section9_train_campaign.select_training_action) ---
    def step_actor_with_screen(env, tick, checker, c_hist, L, prev_action):
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a_unit, _z, _logp, _ent = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        proposed = (a_unit.squeeze(0).numpy() * limits_high).astype(np.float64)
        dt = 0.1
        max_delta = 0.99 * DEFAULT_LIMITS.joint_acceleration_limit_rad_s2 * dt
        screened = proposed.copy()
        screened[:6] = prev_action[:6] + np.clip(proposed[:6] - prev_action[:6], -max_delta, max_delta)
        feasible, _m = checker.check_single(c_hist, L, prev_action, screened.reshape(1, 7), check_tcp=True)
        if feasible:
            return screened.astype(np.float32), {"proposed_action": proposed.tolist(), "screened_action": screened.tolist(),
                                                   "fallback_used": False, "fallback_reason": None}
        zero = np.zeros(7, dtype=np.float32)
        return zero, {"proposed_action": proposed.tolist(), "screened_action": screened.tolist(),
                       "fallback_used": True, "fallback_reason": "training_screen_infeasible_unverified_zero_hold"}

    # --- 3. Full constrained predictive planner ---
    planner = ConstrainedMPPIPlanner(model, plant, PlannerConfig(horizon=HORIZON), DEFAULT_LIMITS)
    planner._warm_mean = None
    history_state = {"hist": None}

    def step_full_planner(env, tick, checker, c_hist, L, prev_action):
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        if history_state["hist"] is None:
            history_state["hist"] = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
        action, diag = planner.plan(obs_flat, history_state["hist"], c_hist, L, prev_action)
        history_state["hist"] = np.concatenate([history_state["hist"][1:], action[None]], axis=0)
        return action, {"proposed_action": None, "screened_action": None,
                         "fallback_used": diag.get("fallback_used", False), "fallback_reason": diag.get("fallback_reason"),
                         "planner_diag": {k: v for k, v in diag.items() if k not in ("rejection_reasons_final_iter",)}}

    results = {}
    results["raw_actor"] = run_rollout("raw_actor", step_raw_actor)
    history_state["hist"] = None  # reset shared state before next controller reuses env/planner objects freshly anyway
    results["actor_with_training_screen"] = run_rollout("actor_with_training_screen", step_actor_with_screen)
    planner._warm_mean = None
    history_state["hist"] = None
    results["full_constrained_planner"] = run_rollout("full_constrained_planner", step_full_planner)

    # --- 4. Analytical teacher ---
    teacher = AnalyticalLinearizedMPCBaseline(horizon=HORIZON, seed=0)
    def step_teacher(env, tick, checker, c_hist, L, prev_action):
        if tick == 0:
            teacher.reset()
        a = teacher.act(env)
        return a, {"proposed_action": a.tolist(), "screened_action": a.tolist(), "fallback_used": False, "fallback_reason": None}
    results["analytical_mpc_teacher"] = run_rollout("analytical_mpc_teacher", step_teacher)

    # --- 5. BC student (fresh demo collection + training, seed=0, matching original Section 5) ---
    print("Collecting teacher demonstrations for BC student...", flush=True)
    pairs = collect_teacher_demonstrations(n_episodes=8, perturb_ticks=3, perturb_scale=0.3, seed=0)
    bc_model, bc_info = train_bc_student(pairs, epochs=300, seed=0)
    print(f"BC student trained: final_loss={bc_info['final_loss']:.5f}", flush=True)
    def step_bc(env, tick, checker, c_hist, L, prev_action):
        if tick == 0:
            pass
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a = bc_model(torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        return a.astype(np.float32), {"proposed_action": a.tolist(), "screened_action": a.tolist(), "fallback_used": False, "fallback_reason": None}
    results["bc_student"] = run_rollout("bc_student", step_bc)

    # --- 6/7. zero / random ---
    def step_zero(env, tick, checker, c_hist, L, prev_action):
        return np.zeros(7, dtype=np.float32), {"proposed_action": [0.0]*7, "screened_action": [0.0]*7, "fallback_used": False, "fallback_reason": None}
    results["zero_action"] = run_rollout("zero_action", step_zero)

    def step_random(env, tick, checker, c_hist, L, prev_action):
        a = env.action_space.sample().astype(np.float32)
        return a, {"proposed_action": a.tolist(), "screened_action": a.tolist(), "fallback_used": False, "fallback_reason": None}
    results["random_feasible"] = run_rollout("random_feasible", step_random, n_trials=5)

    # --- training-procedure deviation confirmation ---
    training_deviation = {
        "claim": "Section 4's single-task training used `select_training_action` (raw actor sample, acceleration-clipped, "
                 "single-step-feasibility-screened, UNVERIFIED zero-hold fallback) for every training-time action -- "
                 "the full multi-candidate `ConstrainedMPPIPlanner` was never invoked during training data collection.",
        "verified_by": "direct reading of phase5b_constrained_tdmpc2/scripts/section9_train_campaign.py:select_training_action "
                        "(source confirms: one stochastic actor sample, not a planning/sampling procedure) and absence of any "
                        "ConstrainedMPPIPlanner import/construction in that file (original Section 1.3 finding, re-confirmed here).",
        "deviation_from_official_tdmpc2_procedure": "The official TD-MPC2 online procedure (Hansen et al.) plans with MPPI/CEM "
                        "(multiple sampled candidates, latent rollout, iterative elite refinement) for EVERY action during online "
                        "data collection, not a single raw policy sample. This codebase used the raw policy sample (plus a safety "
                        "screen) during training, reserving the full planner for evaluation only.",
        "causal_status": "This is a confirmed, disclosed STRUCTURAL DIFFERENCE from the reference procedure. Whether it "
                        "CONTRIBUTES to the ranking failure Section 6 demonstrated is NOT established by this fact alone -- "
                        "Section 6's finding (reward/value miscalibration even at a single step) was measured independently, "
                        "via direct oracle comparison, and does not depend on this training/eval procedural difference for its "
                        "validity. Both are reported as separate, independently-supported findings, not as cause and effect.",
        "additional_screen_vs_planner_fallback_difference_found_in_this_audit": "The training screen's zero-hold fallback "
                        "(select_training_action, 'return np.zeros(7), True') is UNVERIFIED -- it substitutes zero without "
                        "independently checking that zero itself is feasible at that state. The full planner's own fallback "
                        "chain (constrained_planner.py) DOES independently verify zero's feasibility before using it, with a "
                        "further explicit 'infeasibility_termination' flag if even zero fails. This is a real, previously "
                        "undocumented asymmetry between the two screening mechanisms, found by direct comparison of their source "
                        "during this audit.",
    }

    summary = {
        "checkpoint": str(CHECKPOINT),
        "training_procedure_deviation": training_deviation,
        "matched_window_metrics_first_5_ticks": matched_window_metrics(results, 5),
        "matched_window_metrics_first_10_ticks": matched_window_metrics(results, 10),
        "matched_window_metrics_first_20_ticks": matched_window_metrics(results, 20),
        "full_length_summary": {
            name: {"n_trials": r["n_trials"],
                   "survival_rate": float(np.mean([t["truncated"] and not t["terminated"] for t in r["trials"]])),
                   "mean_tracking_error_mm": float(np.mean([t["mean_tracking_error_mm"] for t in r["trials"] if t["mean_tracking_error_mm"] is not None])),
                   "mean_final_tracking_error_mm": float(np.mean([t["final_tracking_error_mm"] for t in r["trials"] if t["final_tracking_error_mm"] is not None])),
                   "mean_n_ticks": float(np.mean([t["n_ticks"] for t in r["trials"]])),
                   "n_fallback_used_trial0": r["trials"][0]["n_fallback_used"],
                   "termination_reason_trial0": r["trials"][0]["termination_reason"]}
            for name, r in results.items()
        },
    }

    with open(OUT_DIR / "section3_controller_comparison.json", "w") as f:
        json.dump({"summary": summary, "full_results": results}, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved {OUT_DIR / 'section3_controller_comparison.json'}")


if __name__ == "__main__":
    main()
