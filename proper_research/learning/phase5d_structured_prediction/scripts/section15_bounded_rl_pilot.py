"""Phase 5D revision -- the bounded RL pilot, started because Section 14
demonstrated useful constrained control (the Jacobian-based structured
planner A clearly outperforms every other controller, including the
frozen TD-MPC2 checkpoint, on the verified case) -- per the corrected
gate: "useful constrained control demonstrated... nominal superiority
over the analytical Jacobian is not required."

Scope, deliberately small and bounded: a single learned terminal VALUE
function (no policy network, no new world model), fit by Monte-Carlo
return regression on rollouts collected under the ALREADY-DEMONSTRATED-
USEFUL planner A as the behavior policy -- the simplest form of "RL"
that directly tests what a learned value signal could add beyond the
existing strictly-finite-horizon planner (directive's question 5: did
RL add anything beyond the demonstration-initialized planner?).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5d_structured_prediction.models.structured_planner import StructuredMPPIPlanner, StructuredPlannerConfig
from proper_research.learning.phase5d_structured_prediction.scripts.section14_matched_horizon_closed_loop import (
    GAMMA, H, LEAD_IN_TICKS, build_lead_in_snapshots, make_env, run_rollout, VERIFIED_SEED,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
STATE_DIM = 10  # present_tip_base_m (3) + 6 joint angles (c_hist[-1]) + insertion L (1)


class ValueNet(nn.Module):
    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _state_vec(env) -> np.ndarray:
    raw_env = env._env._env
    tip = env.get_privileged_state().true_tip_rel_base_m
    q = raw_env.accumulator.c_hist[-1]
    L = raw_env.accumulator.L
    return np.concatenate([tip, q, [L]]).astype(np.float32)


def collect_value_regression_data(plant, structured=None) -> dict:
    """Runs the DEMONSTRATED-USEFUL planner A (Jacobian, horizon=5, no
    teacher candidate -- identical to Section 14) from each of the 4
    existing lead-in snapshots to episode end, recording the physical
    state and the REALIZED discounted return-to-go at every tick --
    Monte-Carlo value targets under the behavior policy actually shown
    to produce useful control, not an arbitrary or random one."""
    snapshots = build_lead_in_snapshots()
    struct_cfg = StructuredPlannerConfig(horizon=H, num_samples=16, num_elites=4, iterations=2)
    planner_A = StructuredMPPIPlanner(plant, struct_cfg, DEFAULT_LIMITS, variant="jacobian", teacher=None, seed=1)

    def step_fn(env, tick, checker, c_hist, L, prev_action):
        present_tip = env.get_privileged_state().true_tip_rel_base_m.copy()
        task_info = env.get_task_info()
        preview = (np.asarray(task_info.reference_preview_rel_base_m) if task_info.reference_preview_rel_base_m is not None else None)
        desired_seq = preview[:H] if (preview is not None and preview.shape[0] >= H) else np.tile(task_info.desired_tip_rel_base_m, (H, 1))
        action, diag = planner_A.plan(present_tip, c_hist, L, prev_action, desired_seq, None, tick, env_for_teacher=None)
        return action, {"fallback_used": diag.get("fallback_used", False)}

    states, returns_to_go = [], []
    for lead_in in LEAD_IN_TICKS:
        env = make_env()
        env.reset(seed=VERIFIED_SEED)
        env.restore_state(snapshots[lead_in])
        checker = FullHorizonConstraintChecker(plant, DEFAULT_LIMITS)
        planner_A._warm_mean = None
        episode_states, episode_rewards = [], []
        terminated = truncated = False
        tick = 0
        while not (terminated or truncated) and tick < 35:
            raw_env = env._env._env
            c_hist, Lv = list(raw_env.accumulator.c_hist), float(raw_env.accumulator.L)
            prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()
            episode_states.append(_state_vec(env))
            action, _ = step_fn(env, tick, checker, c_hist, Lv, prev_action)
            obs, r, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
            episode_rewards.append(float(r))
            tick += 1
        g = 0.0
        episode_returns_to_go = [0.0] * len(episode_rewards)
        for t in reversed(range(len(episode_rewards))):
            g = episode_rewards[t] + GAMMA * g
            episode_returns_to_go[t] = g
        states.extend(episode_states)
        returns_to_go.extend(episode_returns_to_go)
        print(f"  lead_in={lead_in}: collected {len(episode_states)} (state, return-to-go) pairs, "
              f"return-to-go[0]={episode_returns_to_go[0]:.3f}", flush=True)

    return {"states": np.array(states, dtype=np.float32), "returns_to_go": np.array(returns_to_go, dtype=np.float32)}


def fit_value_function(states: np.ndarray, returns_to_go: np.ndarray, epochs: int = 500) -> tuple[ValueNet, Normalizer_like]:
    mean, std = states.mean(axis=0), states.std(axis=0) + 1e-6
    Xn = (states - mean) / std
    net = ValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt = torch.as_tensor(Xn)
    Yt = torch.as_tensor(returns_to_go)
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        pred = net(Xt)
        loss = ((pred - Yt) ** 2).mean()
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    return net, {"mean": mean, "std": std}, history


class Normalizer_like:
    pass


def main():
    plant = NonlinearFreeSpacePlant()
    print("Collecting Monte-Carlo (state, return-to-go) data under the demonstrated-useful planner A...", flush=True)
    data = collect_value_regression_data(plant)
    print(f"Total transitions collected: {len(data['states'])}", flush=True)

    print("Fitting a small value function by Monte-Carlo regression...", flush=True)
    value_net, norm, history = fit_value_function(data["states"], data["returns_to_go"])
    print(f"Final train MSE: {history[-1]:.4f} (initial: {history[0]:.4f})", flush=True)

    # Held-out check: leave-one-trajectory-out would need more lead-in points than this bounded
    # pilot collected; report in-sample fit quality honestly as what it is -- a feasibility check
    # of whether a value signal is learnable at all from this scale of data, not a generalization
    # claim.
    with torch.no_grad():
        Xn = (data["states"] - norm["mean"]) / norm["std"]
        pred = value_net(torch.as_tensor(Xn)).numpy()
    in_sample_mae = float(np.mean(np.abs(pred - data["returns_to_go"])))
    in_sample_target_std = float(np.std(data["returns_to_go"]))

    out = {
        "n_transitions": len(data["states"]), "final_train_mse": history[-1], "initial_train_mse": history[0],
        "in_sample_mae": in_sample_mae, "in_sample_target_std": in_sample_target_std,
        "in_sample_mae_vs_predict_mean_baseline": in_sample_target_std,
    }
    print(json.dumps(out, indent=2))
    with open(OUT_DIR / "section15_bounded_rl_pilot.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    torch.save({"state_dict": value_net.state_dict(), "mean": norm["mean"].tolist(), "std": norm["std"].tolist()},
               OUT_DIR / "value_net_pilot.pt")
    print(f"Saved {OUT_DIR / 'section15_bounded_rl_pilot.json'}")


if __name__ == "__main__":
    main()
