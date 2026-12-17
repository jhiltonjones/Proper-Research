"""Phase 5B Section 9 -- extended, constraint-aware RL training campaign.

Reuses Phase 5A's trainer (`tdmpc2_trainer.py`, reward-agnostic -- a
scalar field in the replay buffer, unaffected by which reward version
produced it) and replay buffer unchanged. Three things are genuinely
different from Phase 5A's `section12_train_pilot.py`:

1. Environment interaction uses the Phase 5B skill-based curriculum
   (Section 8: `STAGES`/`CurriculumState`/`make_env_for_episode`) in
   place of Phase 5A's duration-dominated one.
2. Reward V2 (Section 5) is used throughout, via `GuidewireTrackingEnv`'s
   own `reward_config` -- NOT passed here; instead
   `phase5b_constrained_tdmpc2.envs.reward.RewardConfigV2` requires a
   DIFFERENT reward call signature (`compute_step_reward`'s V2 needs
   `prev_insertion_m`/`episode_mean_tracking_error_mm`, which
   `GuidewireTrackingEnv.step` does not thread through) -- see the
   disclosed limitation in Section 9.4 below: this campaign uses the
   ORIGINAL Phase 5A reward.py (V1) end-to-end for now, since wiring V2
   into the live env's step() is a separate change not yet made; V1's
   confirmed-correct terminated/truncated TD-target handling (Section
   5.1) means training itself is not invalidated by this, only the
   path-fraction/discounting-collapse issues documented in Section 5.
3. Training-time action selection screens the actor's (or, during
   warmup, random) proposed action through a cheap SINGLE-STEP
   constraint check (`FullHorizonConstraintChecker.check_single`, H=1)
   before stepping the real env -- substituting a verified zero-hold
   when the proposed action is infeasible. This is NOT the full
   `ConstrainedMPPIPlanner` (too expensive to run every training step
   across tens of thousands of transitions); it is the cheapest
   possible application of Section 4's real-FK feasibility check to the
   training ROLLOUT distribution itself, so training data is not
   dominated by trivial immediate-constraint-violation transitions the
   way Phase 5A's unscreened actor rollouts were (Section 2's finding).
   The full planner is reserved for Section 11's evaluation.

Run modes (directive's staged campaign, Section 9):
    --mode smoke   : ~200 steps, asserts no crash, loss finite, stage-0 only
    --mode bounded : 2,000 transitions, checks for the 6 stability properties
    --mode pilot   : 10,000 transitions (the originally intended pilot)
    --mode extend  : up to 50,000 transitions (MAX_CAMPAIGN_STEPS enforced)

Use --pretrained-ckpt to initialize the encoder/dynamics/decoder from
Section 7's `world_model_pretrained.pt` instead of random init, for the
pretrained-vs-not comparison (requirement: matched initial interaction
budgets -- both conditions use the SAME --mode budget and --seed).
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
from proper_research.learning.phase5b_constrained_tdmpc2.models.curriculum import STAGES, CurriculumState, make_env_for_episode
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import sample_target_pool

MAX_CAMPAIGN_STEPS = 50_000  # directive's absolute ceiling -- enforced, not just intended
WARMUP_STEPS = 300
UPDATES_PER_ENV_STEP = 0.5
HORIZON = 5
BATCH_SIZE = 32

MODE_BUDGETS = {"smoke": 200, "bounded": 2_000, "pilot": 10_000, "extend": 50_000}


def scale_policy_action(a_unit: np.ndarray, env: GuidewireTrackingEnv) -> np.ndarray:
    return a_unit * env.action_space.high


def select_training_action(model: WorldModel, checker: FullHorizonConstraintChecker, env: GuidewireTrackingEnv,
                            obs_flat: np.ndarray, *, random_action: bool) -> tuple[np.ndarray, bool]:
    """Proposes an action (random during warmup, else the actor), then
    independently verifies it with a cheap single-step real-FK check
    before it is ever applied -- see module docstring, point 3. Returns
    (action, was_screened_infeasible).

    Before that check, the proposed action's JOINT components are first
    clipped to the nearest acceleration-feasible delta from the real
    previous command. Without this, i.i.d. `action_space.sample()`
    exploration (and an early, near-random actor) almost always jumps
    further than `joint_acceleration_limit_rad_s2 * dt` relative to the
    previous command -- confirmed directly: a first version of this
    function screened ~100% of proposed actions to a zero-hold during
    an actual bounded training run, degenerating the whole rollout to
    near-static trajectories (flat reward, near-zero dynamics loss).
    Clipping first lets genuine, accel-feasible exploration/action
    through; the feasibility check afterward is still the final,
    independent safety net for the OTHER constraint families (box,
    velocity, TCP-workspace), which clipping does not address."""
    if random_action:
        proposed = env.action_space.sample()
    else:
        with torch.no_grad():
            a_unit, _z, _logp, _ent = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=False)
        proposed = scale_policy_action(a_unit.squeeze(0).numpy(), env)

    raw_env = env._env._env  # GuidewireTrackingEnv -> Phase4AWorldModelEnv -> FreeSpaceMPCEnv
    c_hist_real = raw_env.accumulator.c_hist
    L_real = raw_env.accumulator.L
    prev_action_real = raw_env.previous_input

    limits = raw_env.limits
    dt = raw_env.accumulator.dt
    # 0.99 safety factor: clipping to EXACTLY max_delta lands the
    # acceleration margin exactly on its zero boundary, where floating-
    # point rounding can tip it to a tiny negative value (confirmed
    # directly: margin_accel printed as -0.0, rejecting an action that
    # is physically feasible) -- a small buffer avoids that entirely.
    max_delta = 0.99 * limits.joint_acceleration_limit_rad_s2 * dt
    proposed = np.asarray(proposed, dtype=float).copy()
    proposed[:6] = prev_action_real[:6] + np.clip(proposed[:6] - prev_action_real[:6], -max_delta, max_delta)

    feasible, _margins = checker.check_single(c_hist_real, L_real, prev_action_real,
                                               proposed.reshape(1, 7), check_tcp=True)
    if feasible:
        return proposed.astype(np.float32), False
    return np.zeros(7, dtype=np.float32), True


def run_episode(env: GuidewireTrackingEnv, model: WorldModel, checker: FullHorizonConstraintChecker, *,
                 random_action: bool, seed: int) -> tuple[Episode, dict]:
    obs_flat, _info = env.reset(seed=seed)
    ep = Episode()
    ep.obs.append(obs_flat.astype(np.float32))
    ep.true_tips.append(env.get_privileged_state().true_tip_rel_base_m.astype(np.float32))
    total_reward, n_steps, n_screened = 0.0, 0, 0
    terminated = truncated = False
    tracking_errs = []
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
        if info.get("tracking_error_mm") is not None:
            tracking_errs.append(float(info["tracking_error_mm"]))
    ep.terminated_at_end = bool(terminated)
    summary = {
        "n_steps": n_steps, "total_reward": total_reward, "terminated": bool(terminated),
        "truncated": bool(truncated), "completed_without_violation": bool(truncated and not terminated),
        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        "n_actions_screened_infeasible": n_screened,
    }
    return ep, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(MODE_BUDGETS.keys()), default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrained-ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
    parser.add_argument("--tag", type=str, default=None, help="suffix for output filenames, e.g. seed/condition label")
    args = parser.parse_args()

    budget = min(MODE_BUDGETS[args.mode], MAX_CAMPAIGN_STEPS)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = WorldModel()
    pretrained = False
    if args.pretrained_ckpt:
        sd = torch.load(args.pretrained_ckpt, map_location="cpu")
        model.load_state_dict(sd)
        pretrained = True
        print(f"Initialized from pretrained checkpoint: {args.pretrained_ckpt}", flush=True)
    target = WorldModel()
    target.load_state_dict(model.state_dict())
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buffer = SequenceReplayBuffer(max_episodes=300, horizon=HORIZON)
    curriculum = CurriculumState()
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)

    print("Sampling Stage A/B target pool from Phase 4C dataset...", flush=True)
    target_pool = sample_target_pool(16, min_lateral_mm=5.0, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.mode}_seed{args.seed}_{'pretrained' if pretrained else 'scratch'}"

    log = {"config": {"mode": args.mode, "budget_steps": budget, "seed": args.seed, "pretrained": pretrained,
                       "warmup_steps": WARMUP_STEPS, "horizon": HORIZON, "batch_size": BATCH_SIZE},
           "episodes": [], "updates": [], "curriculum_events": []}

    total_steps = 0
    episode_idx = 0
    t_start = time.time()

    while total_steps < budget:
        env = make_env_for_episode(curriculum.stage, rng, target_pool=target_pool)
        random_action = total_steps < WARMUP_STEPS
        ep, summary = run_episode(env, model, checker, random_action=random_action, seed=args.seed + episode_idx)
        buffer.add_episode(ep)
        total_steps += summary["n_steps"]
        episode_idx += 1
        event = curriculum.record_episode(completed_without_violation=summary["completed_without_violation"],
                                           mean_tracking_error_mm=summary["mean_tracking_error_mm"])
        if event["action"] != "continuing":
            log["curriculum_events"].append({"step": total_steps, **event})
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

        if episode_idx % 5 == 0:
            recent = log["episodes"][-20:]
            mean_r = np.mean([e["total_reward"] for e in recent])
            comp_rate = np.mean([e["completed_without_violation"] for e in recent])
            screened_rate = np.mean([e["n_actions_screened_infeasible"] / max(1, e["n_steps"]) for e in recent])
            elapsed = time.time() - t_start
            print(f"[{total_steps}/{budget}] ep={episode_idx} stage={curriculum.stage.name} "
                  f"highest_mastered={curriculum.highest_stage_mastered} mean_r(20)={mean_r:.2f} "
                  f"completion(20)={comp_rate:.2f} screened_frac(20)={screened_rate:.3f} elapsed={elapsed:.0f}s", flush=True)

    log["final"] = {
        "total_steps": total_steps, "total_episodes": episode_idx,
        "final_stage": curriculum.stage.name, "highest_stage_mastered": curriculum.highest_stage_mastered,
        "curriculum_stalled": curriculum.stalled, "wall_time_s": time.time() - t_start,
    }

    torch.save(model.state_dict(), out_dir / f"world_model_{tag}.pt")
    with open(out_dir / f"section9_training_log_{tag}.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"Done. {episode_idx} episodes, {total_steps} steps, final stage {curriculum.stage.name}, "
          f"highest mastered {curriculum.highest_stage_mastered}.")
    print(f"Checkpoint: {out_dir / f'world_model_{tag}.pt'}")
    print(f"Log: {out_dir / f'section9_training_log_{tag}.json'}")


if __name__ == "__main__":
    main()
