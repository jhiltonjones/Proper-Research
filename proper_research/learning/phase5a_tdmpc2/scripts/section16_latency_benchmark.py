"""Phase 5A Section 16 -- end-to-end real-time latency benchmark.

Three distinct timings, not conflated:
1. "network-only": a single forward pass through the policy prior alone
   (encode + pi) -- the minimal neural-network inference cost.
2. "planner-only": the full MPPI-style latent-space planning computation
   (Section 13) -- no real simulator call at all.
3. "full end-to-end": planner-only + the real environment's own physics
   step (the actual decision-to-actuation latency a deployed control
   loop would see).

Budgets checked against, per the directive's own figures: 100ms (the
real control period, `CONTROL_PERIOD_S` in `delay_model.py`) and 70ms
(a tighter sub-budget, leaving headroom for communication/actuation
overhead this benchmark does not itself measure).

Run: python -m proper_research.learning.phase5a_tdmpc2.scripts.section16_latency_benchmark
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, DELAY_WINDOW
from proper_research.learning.phase5a_tdmpc2.models.planner import MPPIPlanner, PlannerConfig

OUT_DIR = Path("proper_research/learning/runs/phase5a_tdmpc2_v1")
PILOT_CKPT = OUT_DIR / "world_model_pilot.pt"
N_TRIALS = 100
BUDGETS_MS = {"control_period_100ms": 100.0, "tight_sub_budget_70ms": 70.0}


def _stats_ms(samples_s: list[float]) -> dict:
    arr = np.array(samples_s) * 1000.0
    return {
        "median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)), "max_ms": float(np.max(arr)), "mean_ms": float(np.mean(arr)),
        "n": len(arr),
    }


def main():
    torch.manual_seed(0)
    model = WorldModel()
    if PILOT_CKPT.exists():
        model.load_state_dict(torch.load(PILOT_CKPT, map_location="cpu"))
    model.eval()
    planner = MPPIPlanner(model, PlannerConfig(horizon=4, num_samples=64, num_pi_trajs=8, num_elites=8, iterations=3))

    env = GuidewireTrackingEnv(max_steps=N_TRIALS + 5)
    obs, _ = env.reset(seed=0)
    hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)

    network_only, planner_only, full_end_to_end = [], [], []

    for _ in range(N_TRIALS):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            model.act(obs_t, deterministic=True)
        network_only.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        action, _diag = planner.plan(obs, hist)
        t_plan = time.perf_counter() - t0
        planner_only.append(t_plan)

        t0 = time.perf_counter()
        obs, r, term, trunc, info = env.step(action)
        t_env = time.perf_counter() - t0
        full_end_to_end.append(t_plan + t_env)
        hist = np.concatenate([hist[1:], action[None]], axis=0)
        if term or trunc:
            obs, _ = env.reset(seed=np.random.randint(10_000))
            hist = np.zeros((DELAY_WINDOW - 1, 7), dtype=np.float32)
            planner.reset()

    results = {
        "network_only": _stats_ms(network_only),
        "planner_only": _stats_ms(planner_only),
        "full_end_to_end": _stats_ms(full_end_to_end),
        "budgets_ms": BUDGETS_MS,
    }
    for key in ["network_only", "planner_only", "full_end_to_end"]:
        for budget_name, budget_ms in BUDGETS_MS.items():
            results[key][f"p99_within_{budget_name}"] = bool(results[key]["p99_ms"] <= budget_ms)
            results[key][f"max_within_{budget_name}"] = bool(results[key]["max_ms"] <= budget_ms)

    print(json.dumps(results, indent=2))
    with open(OUT_DIR / "section16_latency_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'section16_latency_benchmark.json'}")


if __name__ == "__main__":
    main()
