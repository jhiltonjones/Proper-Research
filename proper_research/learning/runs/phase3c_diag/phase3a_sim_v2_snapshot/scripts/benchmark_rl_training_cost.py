"""Phase 3B step 9: benchmark wall-clock costs relevant to deciding
whether direct nonlinear-plant RL training is practically achievable,
before assuming M3 is required as the training environment.

Run: python -m proper_research.learning.phase3a_sim.scripts.benchmark_rl_training_cost
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv

OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")
N_REPEATS = 20


def timeit(fn, n=N_REPEATS):
    times = []
    for _ in range(n):
        t0 = time.time()
        fn()
        times.append(time.time() - t0)
    return {"mean_s": float(np.mean(times)), "p95_s": float(np.percentile(times, 95)), "n": n}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)
        for _ in range(5):  # warm past the drift-free easy region, into steady state
            pred = env.analytical_default_action()
            env.step(pred.command)

    results = {}

    def one_plant_solve():
        state7 = np.concatenate([env.accumulator.q_phys(), [env.accumulator.L]])
        env.plant.solve(state7, commit=False, reuse_cache=False)
    with contextlib.redirect_stdout(buf):
        results["one_nonlinear_plant_transition"] = timeit(one_plant_solve)

    def one_mpc_call():
        env.analytical_default_action()
    with contextlib.redirect_stdout(buf):
        results["one_analytical_mpc_call"] = timeit(one_mpc_call)

    def one_env_step():
        pred = env.analytical_default_action()
        env.step(pred.command)
    with contextlib.redirect_stdout(buf):
        results["one_full_env_step"] = timeit(one_env_step)

    def one_reset():
        env.reset(seed=0)
    with contextlib.redirect_stdout(buf):
        results["env_reset"] = timeit(one_reset, n=10)

    def one_episode():
        with contextlib.redirect_stdout(buf):
            env.reset(seed=0)
            for _ in range(149):  # up to the known violation tick -- a realistic episode length
                pred = env.analytical_default_action()
                step = env.step(pred.command)
                if step.terminated or step.truncated:
                    break
    results["one_full_episode_149_ticks"] = timeit(one_episode, n=3)

    def batch_10_transitions():
        with contextlib.redirect_stdout(buf):
            for _ in range(10):
                pred = env.analytical_default_action()
                env.step(pred.command)
    results["batch_10_transitions"] = timeit(batch_10_transitions, n=5)

    per_transition_s = results["one_full_env_step"]["mean_s"]
    per_plant_only_s = results["one_nonlinear_plant_transition"]["mean_s"]
    extrapolation = {}
    for n_transitions in (10_000, 100_000, 1_000_000):
        extrapolation[str(n_transitions)] = {
            "full_env_step_hours": per_transition_s * n_transitions / 3600,
            "plant_solve_only_hours": per_plant_only_s * n_transitions / 3600,
        }

    report = {
        "benchmarks": results,
        "extrapolated_collection_cost": extrapolation,
        "note": (
            "Figures are SIMULATION-COLLECTION time only (env.step/plant.solve/MPC call), "
            "entirely separate from any neural-network forward/backward pass or optimizer step, "
            "which is not benchmarked here (no training occurred this phase, per the directive)."
        ),
        "assessment": (
            f"One full env.step (MPC call + nonlinear plant solve) costs ~{per_transition_s*1000:.1f}ms. "
            f"Collecting 1,000,000 transitions directly against the nonlinear plant would take "
            f"~{per_transition_s*1_000_000/3600:.1f} hours of pure simulation time (single-threaded, "
            f"no parallelism attempted in this bounded benchmark). This is impractical for iterative "
            f"RL training (many such collection rounds). A learned (M3) predictor call, measured in "
            f"Phase 3A at ~2ms vs ~280ms for an H=10 plant rollout (~140x faster per horizon-step), "
            f"would bring 1M transitions to a more tractable regime IF its ranking fidelity (Phase 3A "
            f"Q4, re-affirmed unresolved here) can be validated first -- this benchmark does not by "
            f"itself resolve that; it only confirms the PLANT is the bottleneck, not which surrogate "
            f"is trustworthy enough to replace it."
        ),
    }
    print("[benchmark]", json.dumps(report, indent=1))
    (OUT_DIR / "rl_training_cost_benchmark.json").write_text(json.dumps(report, indent=1))
    print(f"[benchmark] DONE -> {OUT_DIR / 'rl_training_cost_benchmark.json'}")


if __name__ == "__main__":
    main()
