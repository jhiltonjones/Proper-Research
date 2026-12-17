"""Phase 5A Sections 14-15 -- baseline comparison + insertion-band
evaluation suite, run together since they share the same episode loop.

Insertion bands reused unchanged from Phase 4D's own convention
(confirmed in that phase's own scripts): 25-40mm / 40-65mm / 65-90mm.

Run: python -m proper_research.learning.phase5a_tdmpc2.scripts.section14_15_baseline_comparison
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline,
    PolicyPriorBaseline, FullTDMPC2Baseline,
)

MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"
PILOT_CKPT = "proper_research/learning/runs/phase5a_tdmpc2_v1/world_model_pilot.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5a_tdmpc2_v1")
N_EVAL_EPISODES = 3
MAX_STEPS = None  # full reference-length episode (~212 steps) -- needed to reach the deeper insertion bands at all (see Section 15 report: confirmed by direct probe, max achievable insertion in one episode pushing the insertion rate at its limit the whole time is ~67mm, so the 65-90mm band is only reachable, if at all, right at an episode's very end)
INSERTION_BANDS = [("25-40mm", 0.025, 0.040), ("40-65mm", 0.040, 0.065), ("65-90mm", 0.065, 0.090)]


def band_of(insertion_m: float) -> str | None:
    for name, lo, hi in INSERTION_BANDS:
        if lo <= insertion_m < hi:
            return name
    return None


def run_controller(ctrl, n_episodes: int, max_steps: int, seed0: int = 1000) -> dict:
    per_episode = []
    band_errors = {name: [] for name, _, _ in INSERTION_BANDS}
    t0 = time.time()
    for i in range(n_episodes):
        env = GuidewireTrackingEnv(max_steps=max_steps)
        obs, info = env.reset(seed=seed0 + i)
        ctrl.reset()
        total_r, n_steps = 0.0, 0
        terminated = truncated = False
        tracking_errs = []
        while not (terminated or truncated):
            a = ctrl.act(env)
            obs, r, terminated, truncated, info = env.step(a)
            total_r += r
            n_steps += 1
            err_mm = info.get("tracking_error_mm", None)
            if err_mm is not None:
                tracking_errs.append(err_mm)
                b = band_of(info["true_insertion_m"])
                if b is not None:
                    band_errors[b].append(err_mm)
        per_episode.append({
            "episode": i, "total_reward": total_r, "n_steps": n_steps,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "completed_without_violation": bool(truncated and not terminated),
            "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        })
    wall = time.time() - t0
    summary = {
        "mean_reward": float(np.mean([e["total_reward"] for e in per_episode])),
        "std_reward": float(np.std([e["total_reward"] for e in per_episode])),
        "completion_rate": float(np.mean([e["completed_without_violation"] for e in per_episode])),
        "mean_tracking_error_mm": float(np.nanmean([e["mean_tracking_error_mm"] for e in per_episode if e["mean_tracking_error_mm"] is not None])),
        "wall_time_s": wall,
        "per_episode": per_episode,
        "band_mean_tracking_error_mm": {k: (float(np.mean(v)) if v else None) for k, v in band_errors.items()},
        "band_n_samples": {k: len(v) for k, v in band_errors.items()},
    }
    return summary


def main():
    torch.manual_seed(0)
    model = WorldModel()
    if Path(PILOT_CKPT).exists():
        model.load_state_dict(torch.load(PILOT_CKPT, map_location="cpu"))
        print(f"Loaded pilot checkpoint from {PILOT_CKPT}")
    else:
        print("WARNING: pilot checkpoint not found, using a randomly-initialized world model for the TD-MPC2 baselines")
    model.eval()

    controllers = {
        "zero": ZeroBaseline(),
        "random": RandomBaseline(),
        "analytical_linearized_mpc": AnalyticalLinearizedMPCBaseline(horizon=5),
        "model_b_predictive": ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5),
        "policy_prior_alone": PolicyPriorBaseline(model),
        "full_tdmpc2": FullTDMPC2Baseline(model),
    }

    results = {}
    for name, ctrl in controllers.items():
        print(f"Running {name} ({N_EVAL_EPISODES} episodes, max_steps={MAX_STEPS})...", flush=True)
        results[name] = run_controller(ctrl, N_EVAL_EPISODES, MAX_STEPS)
        s = results[name]
        print(f"  mean_reward={s['mean_reward']:.2f} completion_rate={s['completion_rate']:.2f} "
              f"mean_track_err_mm={s['mean_tracking_error_mm']:.2f} wall={s['wall_time_s']:.1f}s", flush=True)

    with open(OUT_DIR / "section14_15_baseline_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'section14_15_baseline_comparison.json'}")


if __name__ == "__main__":
    main()
