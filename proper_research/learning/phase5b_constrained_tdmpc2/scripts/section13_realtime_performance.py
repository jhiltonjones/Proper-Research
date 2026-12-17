"""Phase 5B Section 13 -- real-time performance, properly separated.

Measures 4 SEPARATE timing categories over >=1000 real decisions (not
simulator step time -- the directive explicitly warns against inferring
hardware deadlines from that):

  1. neural_inference        -- `model.encode` + one iteration's worth of
                                 latent rollout (`_latent_rollout_return`),
                                 isolated from any feasibility checking
  2. full_constrained_planner -- the COMPLETE `ConstrainedMPPIPlanner.plan()`
                                 call: candidate generation, acceleration
                                 clip, latent rollout, feasibility checking
                                 on every MPPI iteration, elite update,
                                 AND the final independent re-verification
                                 of the elite-averaged mean sequence
  3. nonlinear_env_propagation -- the REAL env.step() wall-clock time (the
                                 nonlinear beam solve) -- reported
                                 separately and explicitly NOT used as a
                                 proxy for any hardware deadline
  4. combined_loop            -- plan() + env.step() together, measured as
                                 one continuous span (not summed from 1+3
                                 separately, to include any real overhead
                                 between the two calls)

Horizon=4 (default `PlannerConfig`), the only horizon Section 10 found
anywhere near the stated deadlines. Same checkpoint as Sections 10-11
(`world_model_pilot_seed1_pretrained.pt`), same disclosed "best available,
not clearly superior" caveat from Section 9.10.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section13_realtime_performance
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.planner import PlannerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.controllers import ConstrainedTDMPC2Controller

CKPT = "proper_research/learning/runs/phase5b_constrained_tdmpc2_v1/world_model_pilot_seed1_pretrained.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
MIN_DECISIONS = 1000
DEADLINES_MS = [70.0, 100.0]


def percentile_report(samples_s: np.ndarray) -> dict:
    ms = samples_s * 1000.0
    report = {
        "n": int(len(ms)), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(np.max(ms)), "mean_ms": float(np.mean(ms)),
    }
    for d in DEADLINES_MS:
        report[f"miss_count_{d:.0f}ms"] = int(np.sum(ms > d))
        report[f"miss_fraction_{d:.0f}ms"] = float(np.mean(ms > d))
    return report


def main():
    torch.manual_seed(0)
    model = WorldModel()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    cfg = PlannerConfig(horizon=4)
    planner = ConstrainedMPPIPlanner(model, plant, cfg)
    ctrl = ConstrainedTDMPC2Controller(model, planner)

    neural_s, planner_s, env_s, combined_s = [], [], [], []
    seed0 = 5000
    i_episode = 0
    while len(combined_s) < MIN_DECISIONS:
        env = GuidewireTrackingEnv(max_steps=None)
        obs, info = env.reset(seed=seed0 + i_episode)
        ctrl.reset()
        i_episode += 1
        terminated = truncated = False
        while not (terminated or truncated) and len(combined_s) < MIN_DECISIONS:
            raw_env = env._env._env
            obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())

            t0 = time.perf_counter()
            action, diag = planner.plan(
                obs_flat, ctrl._history, raw_env.accumulator.c_hist, raw_env.accumulator.L, raw_env.previous_input,
            )
            t1 = time.perf_counter()
            obs, r, terminated, truncated, info = env.step(action)
            t2 = time.perf_counter()
            ctrl._history = np.concatenate([ctrl._history[1:], action[None]], axis=0)

            planner_s.append(t1 - t0)
            env_s.append(t2 - t1)
            combined_s.append(t2 - t0)

            # Isolated neural-inference-only timing (encode + one iteration's
            # worth of latent rollout, no feasibility checking at all) --
            # a SEPARATE measurement, same real obs, not part of the control
            # loop above.
            with torch.no_grad():
                t3 = time.perf_counter()
                obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
                obs_phys, task = split_obs(obs_t)
                z0 = model.encode(obs_phys)
                n_cand = cfg.num_samples + cfg.num_pi_trajs
                cand = torch.randn(n_cand, cfg.horizon, model.action_dim) * cfg.init_std
                cand = cand.clamp(-1.0, 1.0)
                hist_t = torch.as_tensor(ctrl._history, dtype=torch.float32)
                _ = planner._latent_rollout_return(z0, task, hist_t, cand)
                t4 = time.perf_counter()
            neural_s.append(t4 - t3)

    report = {
        "n_decisions": len(combined_s), "horizon": cfg.horizon,
        "neural_inference": percentile_report(np.array(neural_s)),
        "full_constrained_planner": percentile_report(np.array(planner_s)),
        "nonlinear_env_propagation": percentile_report(np.array(env_s)),
        "combined_loop": percentile_report(np.array(combined_s)),
    }
    with open(OUT_DIR / "section13_realtime_performance.json", "w") as f:
        json.dump(report, f, indent=2)
    for k, v in report.items():
        if isinstance(v, dict):
            print(k, v)
    print(f"Saved {OUT_DIR / 'section13_realtime_performance.json'}")


if __name__ == "__main__":
    main()
