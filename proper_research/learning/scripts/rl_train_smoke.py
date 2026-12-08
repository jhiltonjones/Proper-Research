"""CLI: bounded RL smoke test + baseline comparison (step 7/8).

Trains a tiny REINFORCE Gaussian-MLP policy (``rl_policy.py``) on
``JointSpaceReachEnv`` (``rl_env.py``, nonlinear-model transitions, NOT
the learned Jacobian) for a short, bounded number of episodes, then
evaluates it against:

- a random policy (sanity floor),
- ``PinvJacobianController`` driven by the nonlinear solver's
  ground-truth Jacobian (``continuous_output_jacobian``) -- the
  "existing inverse-Jacobian" baseline,
- ``PinvJacobianController`` driven by a trained ``MLPJacobianModel``
  (if a checkpoint is given) -- isolates learned-Jacobian-driven CONTROL
  performance from learned-Jacobian ACCURACY (reported separately in
  ``evaluate.py``), per the task's explicit instruction to keep the two
  separate.

All policies are evaluated on the SAME fixed set of sampled targets
(shared seed) for a fair comparison, and every step's requested vs.
accepted action is available in each episode's logs (``StepLog``),
though only summary statistics are written to the results file to keep
it small.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.baselines import PinvJacobianController
from proper_research.learning.experiment_variants import build_xy_planar_context
from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    assemble_input_vector,
    expand_scale_vector,
    extract_features,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.learning.rl_env import ACTION_DIM, OBSERVATION_DIM, JointSpaceReachEnv, RLEnvConfig
from proper_research.learning.rl_policy import GaussianMLPPolicy


def collect_obs_stats(env: JointSpaceReachEnv, rng: np.random.Generator, n_steps: int = 200):
    obs_list = []
    obs = env.reset()
    for _ in range(n_steps):
        obs_list.append(obs)
        action = rng.uniform(-0.2, 0.2, size=ACTION_DIM)
        obs, _, done, _ = env.step(action)
        if done:
            obs = env.reset()
    X = np.stack(obs_list)
    return X.mean(axis=0), X.std(axis=0)


def run_episode(env: JointSpaceReachEnv, act_fn, target_base_m: np.ndarray, max_steps: int) -> dict:
    obs = env.reset(target_base_m=target_base_m)
    total_reward = 0.0
    final_dist = None
    reason = "running"
    for _ in range(max_steps):
        action = act_fn(obs, env)
        obs, reward, done, log = env.step(action)
        total_reward += reward
        final_dist = log.info.get("tip_to_target_distance_m", final_dist)
        if done:
            reason = log.termination_reason
            break
    return {"total_reward": total_reward, "final_distance_m": final_dist, "termination": reason}


def train_reinforce(
    env: JointSpaceReachEnv,
    policy: GaussianMLPPolicy,
    *,
    n_episodes: int,
    max_steps: int,
    lr: float,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    curve = []
    baseline_return = 0.0
    for episode in range(n_episodes):
        obs = env.reset()
        traj_obs, traj_actions, traj_rewards = [], [], []
        for _ in range(max_steps):
            action, _ = policy.act(obs, rng)
            obs2, reward, done, _log = env.step(action)
            traj_obs.append(obs)
            traj_actions.append(action)
            traj_rewards.append(reward)
            obs = obs2
            if done:
                break
        G = float(np.sum(traj_rewards))
        baseline_return = 0.9 * baseline_return + 0.1 * G
        advantage = np.full(len(traj_obs), G - baseline_return)
        policy.reinforce_update(np.stack(traj_obs), np.stack(traj_actions), advantage, lr)
        curve.append({"episode": episode, "return": G, "length": len(traj_rewards)})
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jacobian-checkpoint", type=Path, default=None)
    parser.add_argument("--n-train-episodes", type=int, default=150)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg, bundle, controller_pack, _out_root = build_xy_planar_context(plant_contact=False)
    model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    p0, p_min, p_max = controller_pack["p0"], controller_pack["p_min"], controller_pack["p_max"]

    env_cfg = RLEnvConfig(max_steps=args.max_steps)
    env = JointSpaceReachEnv(model=model, adapter=adapter, p0=p0, p_min=p_min, p_max=p_max, cfg=env_cfg, seed=args.seed)

    rng = np.random.default_rng(args.seed)
    obs_mean, obs_std = collect_obs_stats(env, rng)

    policy = GaussianMLPPolicy(obs_dim=OBSERVATION_DIM, action_dim=ACTION_DIM, seed=args.seed)
    policy.set_obs_normalization(obs_mean, obs_std)

    print("[rl_train_smoke] training REINFORCE policy...")
    curve = train_reinforce(
        env, policy, n_episodes=args.n_train_episodes, max_steps=args.max_steps, lr=args.lr, seed=args.seed
    )
    (args.output_dir / "rl_learning_curve.json").write_text(json.dumps(curve))

    # Fixed eval targets, shared across every policy for a fair comparison:
    # reset the env's own RNG state once per eval episode and record the
    # target it samples, so every policy below is evaluated against the
    # identical sequence of targets.
    env.rng = np.random.default_rng(args.seed + 1000)
    eval_targets = []
    for _ in range(args.n_eval_episodes):
        env.reset()
        eval_targets.append(env.target_base_m)

    def act_random(obs, env):
        return rng.uniform(-0.3, 0.3, size=ACTION_DIM)

    def act_reinforce(obs, env):
        action, _ = policy.act(obs, rng, deterministic=True)
        return action

    base_frame = BeamBaseFrame.from_model(model)

    def ground_truth_jacobian_fn(state7):
        return adapter.continuous_output_jacobian(state7)

    gt_controller = PinvJacobianController(jacobian_fn=ground_truth_jacobian_fn)

    def act_gt_pinv(obs, env):
        tip_to_target = obs[7:10]
        return gt_controller.act(env.state, tip_to_target)

    policies = {"random": act_random, "reinforce_smoke": act_reinforce, "ground_truth_pinv_jacobian": act_gt_pinv}

    if args.jacobian_checkpoint is not None and args.jacobian_checkpoint.exists():
        jmodel = MLPJacobianModel.load(args.jacobian_checkpoint)

        def learned_jacobian_fn(state7):
            solve_result = model.solve(state7, commit=True, reuse_cache=True)
            features = extract_features(
                state7=state7, model=model, adapter=adapter, solve_result=solve_result,
                base_frame=base_frame, source_moment_body_A_m2=model.m_body,
            )
            x_scaled = assemble_input_vector(features) / expand_scale_vector(features)
            return jmodel.predict_jacobian(x_scaled[None, :])[0]

        learned_controller = PinvJacobianController(jacobian_fn=learned_jacobian_fn)

        def act_learned_pinv(obs, env):
            tip_to_target = obs[7:10]
            return learned_controller.act(env.state, tip_to_target)

        policies["learned_jacobian_pinv"] = act_learned_pinv

    results = {}
    for name, act_fn in policies.items():
        episode_results = [
            run_episode(env, act_fn, eval_targets[i], args.max_steps) for i in range(args.n_eval_episodes)
        ]
        results[name] = {
            "mean_return": float(np.mean([r["total_reward"] for r in episode_results])),
            "mean_final_distance_m": float(
                np.mean([r["final_distance_m"] for r in episode_results if r["final_distance_m"] is not None])
            ),
            "success_rate": float(np.mean([r["termination"] == "success" for r in episode_results])),
            "episodes": episode_results,
        }
        print(f"[rl_train_smoke] {name}: mean_return={results[name]['mean_return']:.4f} "
              f"success_rate={results[name]['success_rate']:.2f}")

    (args.output_dir / "rl_eval_results.json").write_text(json.dumps(results, indent=2))
    print(f"[rl_train_smoke] wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
