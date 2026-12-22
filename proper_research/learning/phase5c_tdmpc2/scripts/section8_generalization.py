"""Phase 5C Section 8 -- generalization evaluation, scoped by Sections
4-6's findings (directive's own heading: "Evaluate generalisation ONLY
AFTER competency is demonstrated").

Sections 4-6 did NOT demonstrate reliable single-task competency for
TD-MPC2: single-task training showed only a small, early, non-durable
improvement that did not hold with more data (Section 4); even the best
checkpoint lost to zero-action and random-feasible baselines in closed-
loop evaluation (Section 5); and the planner's own candidate ranking was
shown statistically indistinguishable from random (Section 6). Running a
full 3-independent-seed TD-MPC2 retraining-and-generalization campaign
on top of that would be a large compute expenditure unlikely to produce
an interpretable signal, and risks implying more confidence in the
method than the evidence supports.

Scoping decision (disclosed, not silently applied): the METHODS that
showed genuine competence in Section 5 -- `analytical_mpc_teacher` and
`bc_student` -- are the ones "progressing to formal comparison" here,
and `bc_student` (cheap to retrain) gets the directive's 3-independent-
seed treatment. TD-MPC2's existing Section 4 checkpoint (ONE seed) is
still evaluated, explicitly as a bounded, disclosed, single-seed check,
not a formal comparison -- it costs nothing extra to include (no new
training) and is directly informative either way.

Held-out generalization: all 3 of Section 3's OTHER frozen benchmark
tasks (never used for any training or demonstration-collection in this
phase) -- straight_insertion_tracking, single_direction_lateral_bending,
smooth_combined_insertion_and_bending -- all within the established
25-90mm simulation-only insertion envelope (Section 3's frozen tasks).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.baselines import ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks
from proper_research.learning.phase5c_tdmpc2.scripts.section5_teacher_bc_comparison import (
    collect_teacher_demonstrations, train_bc_student, BCStudentController, TDMPC2ActorAloneController, MODEL_B_CKPT,
)

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v1")
SEGMENT_LEN = 30
TDMPC2_CKPT = OUT_DIR / "world_model_section4_budget10000_seed0.pt"
HELD_OUT_TASKS = ["straight_insertion_tracking", "single_direction_lateral_bending", "smooth_combined_insertion_and_bending"]
BC_SEEDS = [0, 1, 2]

_ALL_TASKS = build_benchmark_tasks(segment_len=SEGMENT_LEN)


def make_env(task_name: str) -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_ALL_TASKS[task_name]["reference"], max_steps=SEGMENT_LEN, reward_version="v2")


def evaluate_controller_on_task(ctrl, task_name: str, n_trials: int, seed: int = 0) -> dict:
    trials = []
    for i in range(n_trials):
        env = make_env(task_name)
        obs, _ = env.reset(seed=seed + i)
        ctrl.reset()
        terminated = truncated = False
        tracking_errs = []
        while not (terminated or truncated):
            a = ctrl.act(env)
            obs, r, terminated, truncated, info = env.step(a)
            if info.get("tracking_error_mm") is not None:
                tracking_errs.append(float(info["tracking_error_mm"]))
        trials.append({"terminated": bool(terminated), "truncated": bool(truncated),
                        "final_tracking_error_mm": float(tracking_errs[-1]) if tracking_errs else None,
                        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None})
    return {
        "n_trials": n_trials,
        "survival_rate": float(np.mean([t["truncated"] and not t["terminated"] for t in trials])),
        "mean_final_tracking_error_mm": float(np.mean([t["final_tracking_error_mm"] for t in trials if t["final_tracking_error_mm"] is not None])),
        "mean_tracking_error_mm": float(np.mean([t["mean_tracking_error_mm"] for t in trials if t["mean_tracking_error_mm"] is not None])),
    }


def main():
    print("Collecting teacher demonstrations (shared across all 3 BC seeds)...", flush=True)
    pairs = collect_teacher_demonstrations(n_episodes=8, perturb_ticks=3, perturb_scale=0.3, seed=0)
    print(f"Collected {len(pairs)} pairs.", flush=True)

    bc_models = []
    for seed in BC_SEEDS:
        print(f"Training BC student, seed={seed}...", flush=True)
        model, info = train_bc_student(pairs, epochs=300, seed=seed)
        bc_models.append(model)
        print(f"  final_loss={info['final_loss']:.5f}", flush=True)

    tdmpc2_model = WorldModel()
    tdmpc2_model.load_state_dict(torch.load(TDMPC2_CKPT, map_location="cpu"))

    results = {}
    for task_name in HELD_OUT_TASKS:
        print(f"\n=== Held-out task: {task_name} ===", flush=True)
        task_results = {}

        bc_trial_results = [evaluate_controller_on_task(BCStudentController(m), task_name, n_trials=1, seed=200)
                             for m in bc_models]
        task_results["bc_student_3seeds"] = {
            "per_seed": bc_trial_results,
            "mean_final_tracking_error_mm": float(np.mean([r["mean_final_tracking_error_mm"] for r in bc_trial_results])),
            "survival_rate": float(np.mean([r["survival_rate"] for r in bc_trial_results])),
        }

        task_results["analytical_mpc_teacher"] = evaluate_controller_on_task(
            AnalyticalLinearizedMPCBaseline(horizon=5), task_name, n_trials=1, seed=200)
        task_results["tdmpc2_from_scratch_single_seed"] = evaluate_controller_on_task(
            TDMPC2ActorAloneController(tdmpc2_model), task_name, n_trials=1, seed=200)
        task_results["model_b_predictive"] = evaluate_controller_on_task(
            ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5), task_name, n_trials=1, seed=200)
        task_results["random_feasible"] = evaluate_controller_on_task(RandomBaseline(), task_name, n_trials=5, seed=200)
        task_results["zero_action"] = evaluate_controller_on_task(ZeroBaseline(), task_name, n_trials=1, seed=200)

        for name, r in task_results.items():
            print(f"  {name:<32} {json.dumps({k: v for k, v in r.items() if k != 'per_seed'})}", flush=True)
        results[task_name] = task_results

    out = {"n_demo_pairs": len(pairs), "bc_seeds": BC_SEEDS, "held_out_tasks": HELD_OUT_TASKS, "results": results}
    with open(OUT_DIR / "section8_generalization.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {OUT_DIR / 'section8_generalization.json'}")


if __name__ == "__main__":
    main()
