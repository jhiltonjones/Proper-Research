"""Phase 5B Section 10 -- prediction-horizon comparison (4, 7, 10, 15).

Uses the "best available" Phase 5B checkpoint per Section 9.10
(`world_model_pilot_seed1_pretrained.pt`, selected only because it has
the lowest last-20-episode tracking error across the 6 Section 9 runs
-- explicitly NOT a claim that this seed/condition is fundamentally
superior, since Section 9 found no consistent winner).

Disclosed train/inference mismatch (directive's explicit requirement):
this checkpoint was trained with `HORIZON=5` (`section9_train_campaign.py`).
None of the 4 tested horizons equal 5 -- 4 is one step SHORTER than
trained, 7/10/15 are 2-10 steps LONGER than ever trained. Any horizon
other than 5 is, by construction, evaluated outside the model's trained
rollout depth.

Part A: run `ConstrainedTDMPC2Controller` with each horizon, holding
every OTHER planner hyperparameter fixed (num_samples, num_pi_trajs,
num_elites, iterations, init_std -- all `PlannerConfig` defaults),
over the same 5 seeds on the default full rectangle reference.

Part B: independent of the planner's own configured horizon, measure
how the WORLD MODEL's own multi-step-ahead latent rollout error
(decoder-predicted tip vs. the real achieved tip that many ticks later,
using the REAL executed action sequence from an actual episode)
accumulates with rollout depth -- the most direct read on "prediction
error accumulation" the directive asks for, decoupled from which
horizon the MPPI planner itself happens to use.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section10_horizon_comparison
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.planner import PlannerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.controllers import ConstrainedTDMPC2Controller

CKPT = "proper_research/learning/runs/phase5b_constrained_tdmpc2_v1/world_model_pilot_seed1_pretrained.pt"
TRAINED_HORIZON = 5
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
HORIZONS = [4, 7, 10, 15]
N_EVAL_EPISODES = 5
SEED0 = 4000
MAX_STEPS = None


def run_horizon(model: WorldModel, plant: NonlinearFreeSpacePlant, horizon: int, n_episodes: int, seed0: int) -> dict:
    cfg = PlannerConfig(horizon=horizon)  # every OTHER field (num_samples, num_pi_trajs, num_elites, iterations, init_std) kept at default, fixed across horizons
    planner = ConstrainedMPPIPlanner(model, plant, cfg)
    ctrl = ConstrainedTDMPC2Controller(model, planner)

    per_episode = []
    decision_latencies_s = []
    feasibility_fracs = []
    for i in range(n_episodes):
        env = GuidewireTrackingEnv(max_steps=MAX_STEPS)
        obs, info = env.reset(seed=seed0 + i)
        ctrl.reset()
        terminated = truncated = False
        tracking_errs = []
        lateral_devs = []
        n_steps = 0
        termination_reason = "none"
        while not (terminated or truncated):
            t0 = time.perf_counter()
            a = ctrl.act(env)
            decision_latencies_s.append(time.perf_counter() - t0)
            diag = ctrl.last_diag
            if diag.get("num_candidates_proposed", 0):
                feasibility_fracs.append(diag.get("num_feasible_final_iter", 0) / diag["num_candidates_proposed"])
            obs, r, terminated, truncated, info = env.step(a)
            n_steps += 1
            if info.get("tracking_error_mm") is not None:
                tracking_errs.append(float(info["tracking_error_mm"]))
            tip = info.get("true_tip_rel_base_m")
            if tip is not None:
                lateral_devs.append(float(np.linalg.norm(tip[1:])))
            if info.get("termination_reason") not in (None, "none"):
                termination_reason = info["termination_reason"]
        per_episode.append({
            "seed": seed0 + i, "n_steps": n_steps, "terminated": bool(terminated), "truncated": bool(truncated),
            "termination_reason": termination_reason,
            "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
            "mean_lateral_deviation_mm": float(np.mean(lateral_devs) * 1000) if lateral_devs else None,
            "completed_without_violation": bool(truncated and not terminated),
        })

    lat = np.array(decision_latencies_s)
    return {
        "horizon": horizon,
        "per_episode": per_episode,
        "mean_tracking_error_mm": float(np.mean([e["mean_tracking_error_mm"] for e in per_episode if e["mean_tracking_error_mm"] is not None])),
        "completion_rate": float(np.mean([e["completed_without_violation"] for e in per_episode])),
        "mean_lateral_deviation_mm": float(np.mean([e["mean_lateral_deviation_mm"] for e in per_episode if e["mean_lateral_deviation_mm"] is not None])),
        "mean_candidate_feasible_fraction": float(np.mean(feasibility_fracs)) if feasibility_fracs else None,
        "latency_s": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)),
                       "max": float(np.max(lat)), "mean": float(np.mean(lat))},
        "termination_reasons": {r: sum(1 for e in per_episode if e["termination_reason"] == r) for r in
                                 set(e["termination_reason"] for e in per_episode)},
    }


def prediction_error_accumulation(model: WorldModel, max_depth: int = 15) -> dict:
    """Part B: run ONE real episode under the horizon=10 controller
    (any fixed, reasonable choice -- this measures the WORLD MODEL's
    own rollout error, not the planner's behavior) to get a real
    (obs, action, next_true_tip) sequence, then roll the dynamics model
    forward purely in latent space using the REAL executed actions and
    compare the decoder's predicted tip at each depth against the real
    achieved tip that many ticks later."""
    plant = NonlinearFreeSpacePlant()
    cfg = PlannerConfig(horizon=10)
    planner = ConstrainedMPPIPlanner(model, plant, cfg)
    ctrl = ConstrainedTDMPC2Controller(model, planner)
    env = GuidewireTrackingEnv(max_steps=None)
    obs, info = env.reset(seed=SEED0)
    ctrl.reset()

    obs_seq, action_seq, true_tip_seq = [obs], [], [info.get("true_tip_rel_base_m")]
    terminated = truncated = False
    while not (terminated or truncated) and len(action_seq) < 150:
        a = ctrl.act(env)
        obs, r, terminated, truncated, info = env.step(a)
        obs_seq.append(obs)
        action_seq.append(a)
        true_tip_seq.append(info.get("true_tip_rel_base_m"))

    n = len(action_seq)
    errors_by_depth = {d: [] for d in range(1, max_depth + 1)}
    delay_window = model.delay_window
    with torch.no_grad():
        for t0 in range(0, n - max_depth):
            obs_phys0, _task0 = split_obs(torch.as_tensor(obs_seq[t0]).unsqueeze(0))
            z = model.encode(obs_phys0)
            hist = np.zeros((delay_window - 1, 7), dtype=np.float32)
            for d in range(1, max_depth + 1):
                a_t = action_seq[t0 + d - 1]
                window = np.concatenate([hist, a_t[None]], axis=0).reshape(-1)
                hist = np.concatenate([hist[1:], a_t[None]], axis=0)
                z = model.dynamics(z, torch.as_tensor(window, dtype=torch.float32).unsqueeze(0))
                pred_tip = model.predicted_tip(z).squeeze(0).numpy()
                real_tip = true_tip_seq[t0 + d]
                if real_tip is not None:
                    errors_by_depth[d].append(float(np.linalg.norm(pred_tip - real_tip) * 1000))

    return {
        "episode_n_steps": n,
        "rmse_mm_by_depth": {d: (float(np.mean(v)) if v else None) for d, v in errors_by_depth.items()},
        "n_windows_by_depth": {d: len(v) for d, v in errors_by_depth.items()},
    }


def main():
    torch.manual_seed(0)
    model = WorldModel()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()

    results = {}
    for h in HORIZONS:
        print(f"Running horizon={h} ({N_EVAL_EPISODES} episodes)...", flush=True)
        results[h] = run_horizon(model, plant, h, N_EVAL_EPISODES, SEED0)
        r = results[h]
        print(f"  completion={r['completion_rate']:.2f} mean_track_mm={r['mean_tracking_error_mm']:.2f} "
              f"lateral_mm={r['mean_lateral_deviation_mm']:.2f} feas_frac={r['mean_candidate_feasible_fraction']} "
              f"latency_median_ms={r['latency_s']['median']*1000:.1f} latency_p95_ms={r['latency_s']['p95']*1000:.1f}", flush=True)

    print("Running Part B: prediction-error accumulation vs. rollout depth...", flush=True)
    accum = prediction_error_accumulation(model, max_depth=max(HORIZONS))

    out = {"trained_horizon": TRAINED_HORIZON, "tested_horizons": HORIZONS,
           "by_horizon": results, "prediction_error_accumulation": accum}
    with open(OUT_DIR / "section10_horizon_comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_DIR / 'section10_horizon_comparison.json'}")


if __name__ == "__main__":
    main()
