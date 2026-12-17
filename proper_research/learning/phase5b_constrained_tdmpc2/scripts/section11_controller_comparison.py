"""Phase 5B Section 11 -- expanded controller comparison.

7 controllers, identical conditions, disclosed information advantages:
  1. zero                     -- lower-bound control, no information used
  2. random                   -- lower-bound control, no information used
  3. analytical_linearized_mpc -- PRIVILEGED: re-linearizes the REAL plant
                                   about the current state every decision
  4. model_b_predictive        -- learned one-step predictor (Phase 4C)
  5. policy_prior_alone        -- the trained actor, no planning ("trained actor alone")
  6. constrained_tdmpc2        -- Section 4/10's full constrained planner (NEW)
  7. scheduled_analytical_mpc  -- PRIVILEGED: the REAL, offline-schedule-driven
                                   `AnalyticalDelayAwareMPC` ("actual scheduled
                                   analytical MPC") -- the largest information
                                   advantage of any controller here (its
                                   schedule was built with knowledge of the
                                   very reference being tracked)

Genuinely distinct conditions (fixing the limitation found in Section 3/10,
see SECTION3_CORRECTED_COMPARISON.md Sec3.9 and SECTION10 Sec10.1): the
default file-backed rectangle reference's own `reset(seed=...)` does NOT
vary the starting state. Instead, 10 "episodes" per controller use 10
different `start_index` values spread across the reference's own 213-sample
length -- genuinely different starting insertion depths/targets -- while
keeping the SAME file-backed reference (required for controller #7, whose
`env.analytical` only exists for the file-backed path, not
`reference_override`). This also gives held-out evaluation, separate from
training: Section 9's training campaign used ONLY the Section 8 curriculum's
synthetic target references, never this file-backed rectangle reference at
all, so this is genuinely unseen during training for the learned controllers.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section11_controller_comparison
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline, PolicyPriorBaseline, RandomBaseline, ZeroBaseline,
)
from proper_research.learning.phase5a_tdmpc2.models.planner import PlannerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import actual_progress_fraction
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.controllers import (
    ConstrainedTDMPC2Controller, ScheduledAnalyticalMPCController,
)

CKPT = "proper_research/learning/runs/phase5b_constrained_tdmpc2_v1/world_model_pilot_seed1_pretrained.pt"
MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
N_STEPS_PER_EPISODE = 50
N_START_INDICES = 10
REFERENCE_SAMPLE_COUNT = 213
COMPLETION_TRACKING_THRESHOLD_MM = 8.0
FAILURE_COST_MM = 200.0

INFORMATION_ADVANTAGE = {
    "zero": "none",
    "random": "none",
    "analytical_linearized_mpc": "PRIVILEGED: re-linearizes the real nonlinear plant about the true current state every decision (not available to any learned controller)",
    "model_b_predictive": "trained offline on privileged simulation data, but uses only observation-equivalent inputs at inference",
    "policy_prior_alone": "none beyond what the RL agent itself observes",
    "constrained_tdmpc2": "none beyond what the RL agent itself observes, plus the SAME real DelayAccumulator state used for feasibility checking only (not for cost/reward)",
    "scheduled_analytical_mpc": "LARGEST ADVANTAGE: driven by an offline Jacobian schedule built with knowledge of the real plant AND the specific reference trajectory being tracked -- this is the real, currently-deployed component B, not a fair learned-controller comparison point",
}


def start_indices() -> list[int]:
    max_start = REFERENCE_SAMPLE_COUNT - 1 - N_STEPS_PER_EPISODE
    return [int(x) for x in np.linspace(0, max_start, N_START_INDICES)]


def build_controllers(model: WorldModel, plant: NonlinearFreeSpacePlant) -> dict:
    planner = ConstrainedMPPIPlanner(model, plant, PlannerConfig())
    return {
        "zero": ZeroBaseline(),
        "random": RandomBaseline(),
        "analytical_linearized_mpc": AnalyticalLinearizedMPCBaseline(horizon=5),
        "model_b_predictive": ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5),
        "policy_prior_alone": PolicyPriorBaseline(model),
        "constrained_tdmpc2": ConstrainedTDMPC2Controller(model, planner),
        "scheduled_analytical_mpc": ScheduledAnalyticalMPCController(),
    }


def run_controller(name: str, ctrl, starts: list[int]) -> dict:
    per_episode = []
    for start_index in starts:
        env = GuidewireTrackingEnv(max_steps=N_STEPS_PER_EPISODE, start_index=start_index)
        obs, info = env.reset(seed=0)
        ctrl.reset()
        tracking_errs_mm, decision_latencies_s = [], []
        terminated = truncated = False
        termination_reason = "none"
        final_insertion_m = info.get("true_insertion_m", None)
        n_steps = 0
        try:
            while not (terminated or truncated):
                t0 = time.perf_counter()
                a = ctrl.act(env)
                decision_latencies_s.append(time.perf_counter() - t0)
                obs, r, terminated, truncated, info = env.step(a)
                n_steps += 1
                err_mm = info.get("tracking_error_mm", None)
                if err_mm is not None:
                    tracking_errs_mm.append(float(err_mm))
                final_insertion_m = info.get("true_insertion_m", final_insertion_m)
                if info.get("termination_reason") not in (None, "none"):
                    termination_reason = info["termination_reason"]
            crashed = False
        except (ValueError, RuntimeError) as exc:
            crashed = True
            termination_reason = f"exception:{exc}"

        final_progress_frac = (actual_progress_fraction(final_insertion_m, DEFAULT_LIMITS)
                                if final_insertion_m is not None else 0.0)
        n_final = max(1, int(len(tracking_errs_mm) * 0.2))
        final_segment_mean_err_mm = float(np.mean(tracking_errs_mm[-n_final:])) if tracking_errs_mm else float("inf")
        mean_err_mm = float(np.mean(tracking_errs_mm)) if tracking_errs_mm else float("inf")
        survived_full_segment = bool(n_steps == N_STEPS_PER_EPISODE and not terminated and not crashed)
        tracking_success = bool(survived_full_segment and final_segment_mean_err_mm <= COMPLETION_TRACKING_THRESHOLD_MM)
        score_mm = mean_err_mm if (survived_full_segment and np.isfinite(mean_err_mm)) else FAILURE_COST_MM

        per_episode.append({
            "start_index": start_index, "n_steps": n_steps, "terminated": bool(terminated),
            "truncated": bool(truncated), "crashed": crashed, "termination_reason": termination_reason,
            "final_progress_fraction": final_progress_frac, "mean_tracking_error_mm": mean_err_mm,
            "final_segment_mean_tracking_error_mm": final_segment_mean_err_mm,
            "survived_full_segment": survived_full_segment, "tracking_success": tracking_success,
            "failure_inclusive_score_mm": score_mm,
            "latency_s": {"median": float(np.median(decision_latencies_s)) if decision_latencies_s else None,
                          "mean": float(np.mean(decision_latencies_s)) if decision_latencies_s else None},
        })
    return {"name": name, "episodes": per_episode}


def summarize(name: str, result: dict) -> dict:
    eps = result["episodes"]
    n = len(eps)
    return {
        "name": name,
        "n_episodes": n,
        "survival_rate": float(np.mean([e["survived_full_segment"] for e in eps])),
        "tracking_success_rate": float(np.mean([e["tracking_success"] for e in eps])),
        "mean_tracking_error_mm_survived_only": float(np.mean([e["mean_tracking_error_mm"] for e in eps if e["survived_full_segment"] and np.isfinite(e["mean_tracking_error_mm"])])) if any(e["survived_full_segment"] for e in eps) else None,
        "failure_inclusive_score_mm": float(np.mean([e["failure_inclusive_score_mm"] for e in eps])),
        "n_crashed": sum(1 for e in eps if e["crashed"]),
        "termination_reasons": {r: sum(1 for e in eps if e["termination_reason"] == r) for r in set(e["termination_reason"] for e in eps)},
        "information_advantage": INFORMATION_ADVANTAGE[name],
    }


def main():
    torch.manual_seed(0)
    model = WorldModel()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    starts = start_indices()
    print(f"start_index values: {starts}", flush=True)

    controllers = build_controllers(model, plant)
    all_results, all_summaries = {}, {}
    for name, ctrl in controllers.items():
        print(f"Running {name} ({len(starts)} episodes)...", flush=True)
        result = run_controller(name, ctrl, starts)
        all_results[name] = result
        all_summaries[name] = summarize(name, result)
        s = all_summaries[name]
        print(f"  survival={s['survival_rate']:.2f} tracking_success={s['tracking_success_rate']:.2f} "
              f"score_mm={s['failure_inclusive_score_mm']:.2f} crashed={s['n_crashed']}", flush=True)

    out = {"n_steps_per_episode": N_STEPS_PER_EPISODE, "start_indices": starts,
           "results": all_results, "summaries": all_summaries,
           "information_advantage": INFORMATION_ADVANTAGE}
    with open(OUT_DIR / "section11_controller_comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_DIR / 'section11_controller_comparison.json'}")


if __name__ == "__main__":
    main()
