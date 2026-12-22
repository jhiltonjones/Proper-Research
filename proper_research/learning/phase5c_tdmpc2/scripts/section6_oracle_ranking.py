"""Phase 5C Section 6 -- offline oracle experiment: at several real
decision points from a trained checkpoint's own rollout, generate the
SAME candidate population the planner would consider, score it BOTH
with the planner's learned-model latent rollout (`_latent_rollout_return`,
used internally by `ConstrainedMPPIPlanner.plan()`) and by replaying the
identical candidates through the REAL, corrected nonlinear simulator
(save/restore, never mutating the persistent real env -- same convention
as Phase 5B's Section 12 candidate-ranking work). Compares the two
rankings to establish whether the planner's own dynamics/value model is
the bottleneck (present-but-mis-ranked) or whether favourable actions
are simply absent from the candidate population (a generation/
exploration problem instead).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import (
    ConstrainedMPPIPlanner, PlannerConfig, clip_candidates_to_acceleration_feasible,
)
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v1")
SEGMENT_LEN = 30
N_CANDIDATES = 40
HORIZON = 5
N_DECISION_POINTS = 5
CHECKPOINT = OUT_DIR / "world_model_section4_budget10000_seed0.pt"

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env() -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def oracle_rollout_cost(env: GuidewireTrackingEnv, snapshot: dict, action_seq: np.ndarray) -> dict:
    """Rolls ONE candidate through the REAL env from `snapshot`, restoring
    it immediately after -- real tracking SSE + a feasibility flag, same
    convention Section 12 used. Also returns the REAL first-step reward
    (t=0 only) for the single-step reward-prediction check below."""
    env.restore_state(snapshot)
    sse, n_violations = 0.0, 0
    terminated = truncated = False
    real_first_step_reward = None
    for k, a in enumerate(action_seq):
        obs, r, terminated, truncated, info = env.step(a)
        if k == 0:
            real_first_step_reward = float(r)
        err_mm = info.get("tracking_error_mm")
        if err_mm is not None:
            sse += err_mm ** 2
        if terminated:
            n_violations += 1
        if terminated:
            break
    env.restore_state(snapshot)
    return {"sse": sse, "terminated": bool(terminated), "n_ticks_survived": len(action_seq) if not terminated else None,
            "real_first_step_reward": real_first_step_reward}


def run_oracle_experiment() -> dict:
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    planner = ConstrainedMPPIPlanner(model, NonlinearFreeSpacePlant(), PlannerConfig(horizon=HORIZON))

    env = make_env()
    obs_flat, _ = env.reset(seed=0)
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)

    decision_points = []
    t = 0
    terminated = truncated = False
    while not (terminated or truncated) and len(decision_points) < N_DECISION_POINTS:
        raw_env = env._env._env
        snapshot = env.save_state()
        c_hist_real, L_real, prev_action_real = raw_env.accumulator.c_hist, raw_env.accumulator.L, raw_env.previous_input

        # Build the SAME kind of candidate population the planner itself
        # samples internally (zero-mean Gaussian in unit action space,
        # accel-clipped before scoring -- the planner's own `plan()` does
        # this too, just also adding policy-conditioned samples, omitted
        # here for a cleaner, purely-exploratory oracle check).
        rng = torch.Generator().manual_seed(1000 + t)
        candidates_unit = (torch.randn(N_CANDIDATES, HORIZON, 7, generator=rng) * 0.5).clamp(-1.0, 1.0)
        candidates_env_raw = (candidates_unit * torch.as_tensor(planner.limits_high())).numpy()
        candidates_env = clip_candidates_to_acceleration_feasible(candidates_env_raw, prev_action_real, DEFAULT_LIMITS)
        candidates_unit_clipped = torch.as_tensor(candidates_env / planner.limits_high(), dtype=torch.float32)

        obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
        obs_phys, task = split_obs(obs_t)
        z0 = model.encode(obs_phys)
        hist_t = torch.as_tensor(history, dtype=torch.float32)
        learned_returns = planner._latent_rollout_return(z0, task, hist_t, candidates_unit_clipped).numpy()

        oracle_results = [oracle_rollout_cost(env, snapshot, candidates_env[i]) for i in range(N_CANDIDATES)]
        oracle_costs = np.array([r["sse"] if not r["terminated"] else 1e6 for r in oracle_results])

        # Single-step reward-prediction check (decouples the reward head from
        # the multi-step dynamics/value pipeline): model-predicted reward at
        # t=0 for each candidate's FIRST action vs. the REAL first-step reward
        # actually observed during the oracle rollout above.
        z0_n = z0.expand(N_CANDIDATES, -1)
        task_n = task.expand(N_CANDIDATES, -1)
        a0_env = torch.as_tensor(candidates_env[:, 0], dtype=torch.float32)
        with torch.no_grad():
            predicted_r0 = model.predicted_reward(z0_n, a0_env, task_n).numpy()
        real_r0 = np.array([r["real_first_step_reward"] for r in oracle_results])
        reward_pred_corr = float(np.corrcoef(predicted_r0, real_r0)[0, 1])

        learned_rank = np.argsort(-learned_returns)   # best (highest return) first
        oracle_rank = np.argsort(oracle_costs)         # best (lowest cost) first
        spearman = float(np.corrcoef(
            np.argsort(np.argsort(-learned_returns)), np.argsort(np.argsort(oracle_costs)))[0, 1])

        learned_top1 = int(learned_rank[0])
        oracle_top1 = int(oracle_rank[0])
        learned_top1_oracle_rank = int(np.where(oracle_rank == learned_top1)[0][0])
        oracle_top1_learned_rank = int(np.where(learned_rank == oracle_top1)[0][0])
        n_oracle_feasible = int(np.sum(oracle_costs < 1e6))

        decision_points.append({
            "tick": t, "spearman_rank_correlation": spearman, "single_step_reward_pred_correlation": reward_pred_corr,
            "n_candidates": N_CANDIDATES, "n_oracle_feasible": n_oracle_feasible,
            "learned_top1_candidate_idx": learned_top1, "learned_top1_oracle_rank_out_of_n": learned_top1_oracle_rank,
            "oracle_top1_candidate_idx": oracle_top1, "oracle_top1_learned_rank_out_of_n": oracle_top1_learned_rank,
            "oracle_best_sse": float(oracle_costs[oracle_top1]), "oracle_sse_of_learned_choice": float(oracle_costs[learned_top1]),
        })

        env.restore_state(snapshot)
        action, diag = planner.plan(obs_flat, history, c_hist_real, L_real, prev_action_real)
        obs_flat, _r, terminated, truncated, _info = env.step(action)
        history = np.concatenate([history[1:], action[None]], axis=0)
        t += 1

    return {"checkpoint": str(CHECKPOINT), "decision_points": decision_points}


def main():
    out = run_oracle_experiment()
    for dp in out["decision_points"]:
        print(json.dumps(dp, indent=2), flush=True)
    spearmans = [dp["spearman_rank_correlation"] for dp in out["decision_points"]]
    print(f"\nMean Spearman rank correlation (learned vs oracle): {np.mean(spearmans):.3f}", flush=True)
    with open(OUT_DIR / "section6_oracle_ranking.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section6_oracle_ranking.json'}")


if __name__ == "__main__":
    main()
