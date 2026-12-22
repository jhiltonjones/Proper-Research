"""Phase 5C Section 4 -- single-task learning demonstration.

Trains the corrected TD-MPC2 implementation (same trainer/replay buffer
as Phase 5B's `section9_train_campaign.py`, reused via import, not
duplicated) on ONE FIXED, already-feasibility-verified task
(`fixed_target_regulation`, Section 3) -- chosen as the simplest of the
4 frozen benchmark tasks and the one with the best independent-controller
tracking performance (Section 3.3: 1.55mm final error). Reward V2 (now
wired in, Section 2) is used throughout.

Action selection during data collection reuses Phase 5B's single-step
screen (`select_training_action`) -- NOT the full `ConstrainedMPPIPlanner`
(same train/eval split disclosed as a limitation in Phase 5C Section
1.3). This script does not change that; it is reused here for budget
(cost) reasons already established in Phase 5B, same as before.

Staged budgets: 2,000 and 10,000 transitions, independent fresh runs (not
a continuation) -- 50,000 is run ONLY if 10,000 shows measurable
improvement over 2,000 (per the directive's explicit condition), decided
and disclosed in the Section 4 write-up, not pre-committed here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.replay_buffer import Episode, SequenceReplayBuffer
from proper_research.learning.phase5a_tdmpc2.models.tdmpc2_trainer import TDMPC2Trainer, TrainerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5b_constrained_tdmpc2.scripts.section9_train_campaign import select_training_action
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

WARMUP_STEPS = 200
UPDATES_PER_ENV_STEP = 0.5
HORIZON = 5
BATCH_SIZE = 32
TASK_NAME = "fixed_target_regulation"


_TASK_CACHE: dict = {}


def make_fixed_task_env(segment_len: int = 30) -> GuidewireTrackingEnv:
    """Builds the frozen task reference ONCE (cached) -- `build_benchmark_tasks`
    re-scans the real Phase 4C dataset shards from disk, which is cheap once
    but was, before this fix, being re-run on every single episode reset
    (confirmed directly: a live 2,000-step run's per-10-episode wall time grew
    from 67s to 175s as it progressed, dominated by repeated disk/IK-solve
    overhead from rebuilding the task from scratch every episode)."""
    if segment_len not in _TASK_CACHE:
        _TASK_CACHE[segment_len] = build_benchmark_tasks(segment_len=segment_len)[TASK_NAME]["reference"]
    return GuidewireTrackingEnv(reference_override=_TASK_CACHE[segment_len], max_steps=segment_len, reward_version="v2")


def run_episode(env: GuidewireTrackingEnv, model: WorldModel, checker: FullHorizonConstraintChecker, *,
                 random_action: bool, seed: int) -> tuple[Episode, dict]:
    obs_flat, _info = env.reset(seed=seed)
    ep = Episode()
    ep.obs.append(obs_flat.astype(np.float32))
    ep.true_tips.append(env.get_privileged_state().true_tip_rel_base_m.astype(np.float32))
    total_reward, n_steps, n_screened = 0.0, 0, 0
    terminated = truncated = False
    tracking_errs, action_mags, reward_term_sums = [], [], {}
    while not (terminated or truncated):
        action, was_screened = select_training_action(model, checker, env, obs_flat, random_action=random_action)
        n_screened += int(was_screened)
        obs_flat, reward, terminated, truncated, info = env.step(action)
        ep.actions.append(action)
        ep.rewards.append(float(reward))
        ep.obs.append(obs_flat.astype(np.float32))
        ep.true_tips.append(info["true_tip_rel_base_m"].astype(np.float32))
        total_reward += reward
        n_steps += 1
        action_mags.append(float(np.linalg.norm(action)))
        for k, v in info["reward_terms"].items():
            if np.isscalar(v):
                reward_term_sums[k] = reward_term_sums.get(k, 0.0) + float(v)
        if info.get("tracking_error_mm") is not None:
            tracking_errs.append(float(info["tracking_error_mm"]))
    ep.terminated_at_end = bool(terminated)
    summary = {
        "n_steps": n_steps, "total_reward": total_reward, "terminated": bool(terminated),
        "truncated": bool(truncated), "completed_without_violation": bool(truncated and not terminated),
        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        "final_tracking_error_mm": float(tracking_errs[-1]) if tracking_errs else None,
        "tracking_rmse_mm": float(np.sqrt(np.mean(np.square(tracking_errs)))) if tracking_errs else None,
        "n_actions_screened_infeasible": n_screened, "screened_frac": n_screened / max(1, n_steps),
        "mean_action_magnitude": float(np.mean(action_mags)) if action_mags else None,
        "reward_term_means": {k: v / max(1, n_steps) for k, v in reward_term_sums.items()},
    }
    return ep, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="proper_research/learning/runs/phase5c_tdmpc2_v1")
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = WorldModel()
    target = WorldModel(); target.load_state_dict(model.state_dict())
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buffer = SequenceReplayBuffer(max_episodes=300, horizon=HORIZON)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"budget{args.budget}_seed{args.seed}"

    log = {"config": {"task": TASK_NAME, "budget_steps": args.budget, "seed": args.seed,
                       "warmup_steps": WARMUP_STEPS, "horizon": HORIZON, "batch_size": BATCH_SIZE,
                       "reward_version": "v2"},
           "episodes": [], "updates": []}

    total_steps, episode_idx = 0, 0
    t_start = time.time()
    while total_steps < args.budget:
        env = make_fixed_task_env()
        random_action = total_steps < WARMUP_STEPS
        ep, summary = run_episode(env, model, checker, random_action=random_action, seed=args.seed + episode_idx)
        buffer.add_episode(ep)
        total_steps += summary["n_steps"]
        episode_idx += 1
        summary["step"] = total_steps
        log["episodes"].append(summary)

        n_updates = int(summary["n_steps"] * UPDATES_PER_ENV_STEP) if total_steps > WARMUP_STEPS else 0
        n_updates = min(n_updates, 20)
        if len(buffer) >= 2:
            for _ in range(n_updates):
                batch = buffer.sample(BATCH_SIZE)
                info = trainer.update(batch)
            if n_updates > 0:
                info["step"] = total_steps
                log["updates"].append(info)

        if episode_idx % 10 == 0:
            recent = log["episodes"][-20:]
            mean_r = np.mean([e["total_reward"] for e in recent])
            comp_rate = np.mean([e["completed_without_violation"] for e in recent])
            mean_final_err = np.mean([e["final_tracking_error_mm"] for e in recent if e["final_tracking_error_mm"] is not None])
            elapsed = time.time() - t_start
            print(f"[{total_steps}/{args.budget}] ep={episode_idx} mean_r(20)={mean_r:.2f} "
                  f"completion(20)={comp_rate:.2f} final_err_mm(20)={mean_final_err:.2f} elapsed={elapsed:.0f}s", flush=True)

    log["final"] = {
        "total_steps": total_steps, "total_episodes": episode_idx, "wall_time_s": time.time() - t_start,
    }
    torch.save(model.state_dict(), out_dir / f"world_model_section4_{tag}.pt")
    with open(out_dir / f"section4_training_log_{tag}.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"Done. {episode_idx} episodes, {total_steps} steps.")
    print(f"Checkpoint: {out_dir / f'world_model_section4_{tag}.pt'}")
    print(f"Log: {out_dir / f'section4_training_log_{tag}.json'}")


if __name__ == "__main__":
    main()
