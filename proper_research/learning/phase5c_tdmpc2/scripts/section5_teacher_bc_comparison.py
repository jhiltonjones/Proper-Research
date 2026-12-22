"""Phase 5C Section 5 -- analytical MPC teacher, behaviour-cloning
student, and a 7-controller comparison, all on the SAME frozen
`fixed_target_regulation` task (Section 3).

Controllers compared:
  1. analytical_mpc_teacher   -- AnalyticalLinearizedMPCBaseline (Phase 5A)
  2. bc_student                -- supervised MLP trained on teacher demos
  3. tdmpc2_from_scratch       -- Section 4's 10k-budget checkpoint, actor alone
  4. tdmpc2_demo_replay        -- Section 4's training loop, but the replay
                                   buffer is seeded with teacher demonstration
                                   episodes before online training starts
  5. model_b_predictive        -- existing memoryless learned predictor (Phase 5A)
  6. random_feasible           -- RandomBaseline
  7. zero_action               -- ZeroBaseline

Demonstration data (directive: "demonstration data is generated
EXCLUSIVELY from training conditions") is collected only from
`fixed_target_regulation` -- never from any other task.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation, FLAT_OBS_DIM
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline,
)
from proper_research.learning.phase5a_tdmpc2.models.replay_buffer import Episode, SequenceReplayBuffer
from proper_research.learning.phase5a_tdmpc2.models.tdmpc2_trainer import TDMPC2Trainer, TrainerConfig
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5b_constrained_tdmpc2.scripts.section9_train_campaign import select_training_action
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v1")
SEGMENT_LEN = 30
MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"
_ACTION_HIGH = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s], dtype=np.float32)

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env() -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


# ----------------------------------------------------------------- teacher demonstrations
def collect_teacher_demonstrations(n_episodes: int = 8, perturb_ticks: int = 3, perturb_scale: float = 0.3,
                                    seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """`perturb_ticks` random actions at episode start (genuine state-
    distribution diversity for the BC student to see -- a single
    deterministic teacher trajectory alone would give a BC student only
    ~29 near-duplicate samples along one path), THEN the real teacher
    takes over for the rest of the episode -- only the TEACHER's own
    (obs, action) pairs are recorded, never the random-perturbation
    ticks' actions."""
    rng = np.random.default_rng(seed)
    pairs = []
    for ep in range(n_episodes):
        env = make_env()
        obs, _ = env.reset(seed=seed + ep)
        teacher = AnalyticalLinearizedMPCBaseline(horizon=5)
        teacher.reset()
        terminated = truncated = False
        t = 0
        while not (terminated or truncated):
            if t < perturb_ticks:
                a = (rng.standard_normal(7) * perturb_scale).astype(np.float32) * _ACTION_HIGH
                obs, _r, terminated, truncated, _info = env.step(a)
                teacher._prev_action = a.copy()
            else:
                a = teacher.act(env)
                pairs.append((obs.copy(), a.copy()))
                obs, _r, terminated, truncated, _info = env.step(a)
            t += 1
    return pairs


class BCStudent(nn.Module):
    def __init__(self, obs_dim: int = FLAT_OBS_DIM, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 7), nn.Tanh())

    def forward(self, obs):
        return self.net(obs) * torch.as_tensor(_ACTION_HIGH)


def train_bc_student(pairs: list[tuple[np.ndarray, np.ndarray]], epochs: int = 300, lr: float = 1e-3, seed: int = 0) -> tuple[BCStudent, dict]:
    torch.manual_seed(seed)
    obs = torch.as_tensor(np.stack([p[0] for p in pairs]), dtype=torch.float32)
    act = torch.as_tensor(np.stack([p[1] for p in pairs]), dtype=torch.float32)
    model = BCStudent()
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        optim.zero_grad()
        pred = model(obs)
        loss = nn.functional.mse_loss(pred, act)
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
    return model, {"n_samples": len(pairs), "final_loss": losses[-1], "initial_loss": losses[0], "loss_curve_every_20": losses[::20]}


class BCStudentController:
    name = "bc_student"

    def __init__(self, model: BCStudent):
        self.model = model
        self.model.eval()

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a = self.model(torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        return a.astype(np.float32)

    def reset(self) -> None:
        pass


class TDMPC2ActorAloneController:
    name = "tdmpc2_actor_alone"

    def __init__(self, model: WorldModel):
        self.model = model

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a_unit, _z, _logp, _ent = self.model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        return (a_unit.squeeze(0).numpy() * _ACTION_HIGH).astype(np.float32)

    def reset(self) -> None:
        pass


# ----------------------------------------------------------------- demo-replay training variant
def train_with_demo_replay(demo_pairs_as_episode: Episode, budget: int, seed: int = 0) -> WorldModel:
    """Section 4's exact training loop, but the replay buffer is seeded
    with the teacher's demonstration episode BEFORE online interaction
    starts -- "demonstration-based... replay" (directive's explicit
    phrase), the simplest well-defined reading of it that needs no new
    trainer machinery."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = WorldModel()
    target = WorldModel(); target.load_state_dict(model.state_dict())
    trainer = TDMPC2Trainer(model, target, TrainerConfig())
    buffer = SequenceReplayBuffer(max_episodes=300, horizon=5)
    buffer.add_episode(demo_pairs_as_episode)  # seeded BEFORE any online step
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)

    total_steps, episode_idx = 0, 0
    while total_steps < budget:
        env = make_env()
        random_action = total_steps < 200
        obs_flat, _ = env.reset(seed=seed + episode_idx)
        ep = Episode()
        ep.obs.append(obs_flat.astype(np.float32))
        ep.true_tips.append(env.get_privileged_state().true_tip_rel_base_m.astype(np.float32))
        terminated = truncated = False
        n_steps = 0
        while not (terminated or truncated):
            action, _was_screened = select_training_action(model, checker, env, obs_flat, random_action=random_action)
            obs_flat, reward, terminated, truncated, info = env.step(action)
            ep.actions.append(action)
            ep.rewards.append(float(reward))
            ep.obs.append(obs_flat.astype(np.float32))
            ep.true_tips.append(info["true_tip_rel_base_m"].astype(np.float32))
            n_steps += 1
        ep.terminated_at_end = bool(terminated)
        buffer.add_episode(ep)
        total_steps += n_steps
        episode_idx += 1
        n_updates = min(int(n_steps * 0.5), 20) if total_steps > 200 else 0
        if len(buffer) >= 2:
            for _ in range(n_updates):
                batch = buffer.sample(32)
                trainer.update(batch)
    return model


def demo_pairs_to_episode(pairs: list[tuple[np.ndarray, np.ndarray]]) -> Episode:
    """Wraps the FIRST full teacher episode's (obs,action) pairs
    (post-perturbation ticks only) into a single `Episode` object for
    buffer seeding -- rewards/true_tips are not tracked by
    `collect_teacher_demonstrations`, so this helper re-runs the
    teacher once, cleanly, to build a fully-populated Episode."""
    env = make_env()
    obs, _ = env.reset(seed=999)
    teacher = AnalyticalLinearizedMPCBaseline(horizon=5)
    teacher.reset()
    ep = Episode()
    ep.obs.append(obs.astype(np.float32))
    ep.true_tips.append(env.get_privileged_state().true_tip_rel_base_m.astype(np.float32))
    terminated = truncated = False
    while not (terminated or truncated):
        a = teacher.act(env)
        obs, r, terminated, truncated, info = env.step(a)
        ep.actions.append(a.astype(np.float32))
        ep.rewards.append(float(r))
        ep.obs.append(obs.astype(np.float32))
        ep.true_tips.append(info["true_tip_rel_base_m"].astype(np.float32))
    ep.terminated_at_end = bool(terminated)
    return ep


# ----------------------------------------------------------------- evaluation
def evaluate_controller(ctrl, n_trials: int, seed: int = 0) -> dict:
    trials = []
    for i in range(n_trials):
        env = make_env()
        obs, _ = env.reset(seed=seed + i)
        ctrl.reset()
        terminated = truncated = False
        tracking_errs = []
        while not (terminated or truncated):
            a = ctrl.act(env)
            obs, r, terminated, truncated, info = env.step(a)
            if info.get("tracking_error_mm") is not None:
                tracking_errs.append(float(info["tracking_error_mm"]))
        trials.append({
            "terminated": bool(terminated), "truncated": bool(truncated),
            "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
            "final_tracking_error_mm": float(tracking_errs[-1]) if tracking_errs else None,
        })
    return {
        "n_trials": n_trials,
        "survival_rate": float(np.mean([t["truncated"] and not t["terminated"] for t in trials])),
        "mean_final_tracking_error_mm": float(np.mean([t["final_tracking_error_mm"] for t in trials if t["final_tracking_error_mm"] is not None])),
        "mean_tracking_error_mm": float(np.mean([t["mean_tracking_error_mm"] for t in trials if t["mean_tracking_error_mm"] is not None])),
        "trials": trials,
    }


def main():
    print("Collecting teacher demonstrations...", flush=True)
    pairs = collect_teacher_demonstrations(n_episodes=8, perturb_ticks=3, perturb_scale=0.3, seed=0)
    print(f"Collected {len(pairs)} (obs, action) demonstration pairs.", flush=True)

    print("Training BC student...", flush=True)
    bc_model, bc_train_info = train_bc_student(pairs, epochs=300, seed=0)
    print(json.dumps(bc_train_info, indent=2, default=str), flush=True)

    print("Loading tdmpc2_from_scratch checkpoint (Section 4, 10k budget)...", flush=True)
    scratch_model = WorldModel()
    scratch_model.load_state_dict(torch.load(OUT_DIR / "world_model_section4_budget10000_seed0.pt", map_location="cpu"))

    print("Training tdmpc2_demo_replay (same 10k budget, demo-seeded buffer)...", flush=True)
    demo_episode = demo_pairs_to_episode(pairs)
    demo_replay_model = train_with_demo_replay(demo_episode, budget=10000, seed=0)

    controllers = {
        "analytical_mpc_teacher": (AnalyticalLinearizedMPCBaseline(horizon=5), 1),
        "bc_student": (BCStudentController(bc_model), 1),
        "tdmpc2_from_scratch": (TDMPC2ActorAloneController(scratch_model), 1),
        "tdmpc2_demo_replay": (TDMPC2ActorAloneController(demo_replay_model), 1),
        "model_b_predictive": (ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5), 1),
        "random_feasible": (RandomBaseline(), 5),
        "zero_action": (ZeroBaseline(), 1),
    }

    results = {}
    for name, (ctrl, n_trials) in controllers.items():
        print(f"Evaluating {name} ({n_trials} trial(s))...", flush=True)
        results[name] = evaluate_controller(ctrl, n_trials=n_trials, seed=100)
        print(json.dumps({k: v for k, v in results[name].items() if k != "trials"}, indent=2), flush=True)

    out = {"demo_collection": {"n_pairs": len(pairs)}, "bc_train_info": bc_train_info, "controller_results": results}
    with open(OUT_DIR / "section5_teacher_bc_comparison.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {OUT_DIR / 'section5_teacher_bc_comparison.json'}")


if __name__ == "__main__":
    main()
