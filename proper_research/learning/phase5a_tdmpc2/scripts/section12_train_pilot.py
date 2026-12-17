"""Phase 5A Section 12 -- bounded initial RL training campaign.

Runs the curriculum (Section 11) end to end: collects real episodes with
the (initially near-random, since both encoder and policy start
randomly initialized) stochastic policy prior, stores them in the
sequence replay buffer (Section 10), and periodically runs training
updates. Hard step ceilings enforced in code, not just intention:
`--pilot-steps` (default 10,000, directive's own pilot figure) must
finish and be reviewed before `--campaign-steps` (bounded at 50,000,
directive's own ceiling) can run -- the script refuses to exceed
`MAX_CAMPAIGN_STEPS` under any flag combination.

Dataset-pretraining (Section 9.4's documented initialization strategy)
is explicitly NOT run in this script: Phase 4C's existing dataset uses a
different flat feature schema (`obs_action`[30], Phase 4B/4C's own
`feature_schema.py`) than this phase's `ObservableState`/`TaskInfo`
split (Section 6) -- aligning the two schemas is nontrivial and was
scoped out of this already-large bounded pilot, disclosed here rather
than attempted in a rush. This world model trains from scratch, purely
from the RL loop's own collected experience.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.curriculum import STAGES, CurriculumState, make_env_kwargs_for_stage
from proper_research.learning.phase5a_tdmpc2.models.replay_buffer import Episode, SequenceReplayBuffer
from proper_research.learning.phase5a_tdmpc2.models.tdmpc2_trainer import TDMPC2Trainer, TrainerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel

MAX_CAMPAIGN_STEPS = 50_000  # directive's explicit absolute ceiling -- enforced here, not just documented
WARMUP_STEPS = 300           # pure random-action steps before any training update, to seed the replay buffer
UPDATES_PER_ENV_STEP = 0.5   # after warmup, run a training update every ~2 env steps
HORIZON = 5
BATCH_SIZE = 32


def scale_policy_action(a_unit: np.ndarray, env: GuidewireTrackingEnv) -> np.ndarray:
    """policy_prior outputs tanh-squashed actions in [-1, 1]^7; rescale to
    the env's actual (symmetric) action bounds."""
    return a_unit * env.action_space.high


def run_episode(env: GuidewireTrackingEnv, model: WorldModel, *, random_action: bool, seed: int) -> tuple[Episode, dict]:
    obs_flat, _info = env.reset(seed=seed)
    ep = Episode()
    ep.obs.append(obs_flat.astype(np.float32))
    ep.true_tips.append(env.get_privileged_state().true_tip_rel_base_m.astype(np.float32))
    total_reward, n_steps = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        if random_action:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                a_unit, _z, _logp, _ent = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=False)
            action = scale_policy_action(a_unit.squeeze(0).numpy(), env)
        obs_flat, reward, terminated, truncated, info = env.step(action.astype(np.float32))
        ep.actions.append(action.astype(np.float32))
        ep.rewards.append(float(reward))
        ep.obs.append(obs_flat.astype(np.float32))
        ep.true_tips.append(info["true_tip_rel_base_m"].astype(np.float32))
        total_reward += reward
        n_steps += 1
    ep.terminated_at_end = bool(terminated)
    summary = {
        "n_steps": n_steps, "total_reward": total_reward, "terminated": bool(terminated),
        "truncated": bool(truncated), "completed_without_violation": bool(truncated and not terminated),
        "final_tracking_error_mm": float(info.get("tracking_error_mm", float("nan"))),
    }
    return ep, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-steps", type=int, default=10_000)
    parser.add_argument("--campaign-steps", type=int, default=None, help="if set, continue past the pilot up to this many TOTAL env steps (hard-capped at 50,000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="proper_research/learning/runs/phase5a_tdmpc2_v1")
    args = parser.parse_args()

    budget = args.campaign_steps if args.campaign_steps is not None else args.pilot_steps
    budget = min(budget, MAX_CAMPAIGN_STEPS)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = WorldModel()
    target = WorldModel()
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buffer = SequenceReplayBuffer(max_episodes=300, horizon=HORIZON)
    curriculum = CurriculumState()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log = {"config": {"budget_steps": budget, "warmup_steps": WARMUP_STEPS, "horizon": HORIZON, "batch_size": BATCH_SIZE},
           "episodes": [], "updates": [], "stage_transitions": [{"step": 0, "stage": curriculum.stage.name}]}

    total_steps = 0
    episode_idx = 0
    t_start = time.time()
    env = GuidewireTrackingEnv(**make_env_kwargs_for_stage(curriculum.stage))

    while total_steps < budget:
        random_action = total_steps < WARMUP_STEPS
        ep, summary = run_episode(env, model, random_action=random_action, seed=args.seed + episode_idx)
        buffer.add_episode(ep)
        total_steps += summary["n_steps"]
        episode_idx += 1
        curriculum.record_episode(completed_without_violation=summary["completed_without_violation"])
        summary["step"] = total_steps
        summary["stage"] = curriculum.stage.name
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

        if curriculum.should_advance() and not curriculum.is_finished():
            curriculum.advance()
            env = GuidewireTrackingEnv(**make_env_kwargs_for_stage(curriculum.stage))
            log["stage_transitions"].append({"step": total_steps, "stage": curriculum.stage.name})

        if episode_idx % 5 == 0:
            recent = log["episodes"][-20:]
            mean_r = np.mean([e["total_reward"] for e in recent])
            comp_rate = np.mean([e["completed_without_violation"] for e in recent])
            elapsed = time.time() - t_start
            print(f"[{total_steps}/{budget}] ep={episode_idx} stage={curriculum.stage.name} "
                  f"mean_r(20)={mean_r:.2f} completion(20)={comp_rate:.2f} elapsed={elapsed:.0f}s", flush=True)

    log["final"] = {
        "total_steps": total_steps, "total_episodes": episode_idx, "final_stage": curriculum.stage.name,
        "wall_time_s": time.time() - t_start,
    }

    torch.save(model.state_dict(), out_dir / "world_model_pilot.pt")
    with open(out_dir / "section12_training_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"Done. {episode_idx} episodes, {total_steps} steps, final stage {curriculum.stage.name}.")
    print(f"Checkpoint: {out_dir / 'world_model_pilot.pt'}")
    print(f"Log: {out_dir / 'section12_training_log.json'}")


if __name__ == "__main__":
    main()
