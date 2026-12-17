"""Phase 5B Section 2 -- reproduce the frozen Phase 5A pilot checkpoint's
evaluation and log everything the directive asks for, per tick, for
every episode, before any Phase 5B code change is made. This uses
Phase 5A's OWN planner/baseline code UNCHANGED (imported from
phase5a_tdmpc2), since the point is to diagnose what Phase 5A actually
did, not what Phase 5B will do differently.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section2_diagnose_phase5a_failures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.constraints import joint_insertion_box_margin, tcp_workspace_margin_m, velocity_margin
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5a_tdmpc2.models.baselines import FullTDMPC2Baseline

PILOT_CKPT = "proper_research/learning/runs/phase5a_tdmpc2_v1/world_model_pilot.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
N_EPISODES = 5


def diagnose_episode(ctrl, seed: int) -> list[dict]:
    env = GuidewireTrackingEnv()
    obs, _ = env.reset(seed=seed)
    ctrl.reset()
    free_space_env = env._env._env  # FreeSpaceMPCEnv
    plant, acc = free_space_env.plant, free_space_env.accumulator

    log = []
    terminated = truncated = False
    tick = 0
    while not (terminated or truncated):
        task = env.get_task_info()

        q_cmd, q_cmd_prev = acc.q_cmd_pair()
        q_phys = acc.q_phys()
        L_true = acc.L
        pending_queue_depth = len(acc.c_hist)

        state7_true = np.concatenate([q_phys, [L_true]])
        sol = plant.solve(state7_true, commit=False, reuse_cache=True)

        margin_joint_insertion = joint_insertion_box_margin(state7_true, DEFAULT_LIMITS)
        margin_tcp_workspace = tcp_workspace_margin_m(sol.magnet_pos_r_m, DEFAULT_LIMITS)

        requested_action = ctrl.act(env).copy()
        margin_velocity_requested = velocity_margin(requested_action, DEFAULT_LIMITS)
        planner_diag = getattr(ctrl, "_last_diag", None)

        _, reward, terminated, truncated, info = env.step(requested_action)
        accepted_action = free_space_env.previous_input.copy()

        log.append({
            "tick": tick,
            "q_cmd_rad": q_cmd.tolist(), "q_cmd_prev_rad": q_cmd_prev.tolist(),
            "q_phys_delayed_rad": q_phys.tolist(),
            "pending_delayed_commands_in_queue": pending_queue_depth,
            "insertion_true_m": L_true,
            "magnet_pos_robot_frame_m": sol.magnet_pos_r_m.tolist(),
            "magnet_pos_base_frame_m": sol.magnet_pos_base_m.tolist(),
            "tcp_robot_frame_m": sol.magnet_pos_r_m.tolist(),
            "true_tip_base_m": sol.tip_base_m.tolist(),
            "reference_tip_base_m": task.desired_tip_rel_base_m.tolist(),
            "path_fraction_complete": task.path_fraction_complete,
            "margin_joint_insertion_box": margin_joint_insertion,
            "margin_tcp_workspace": margin_tcp_workspace,
            "margin_velocity_requested": margin_velocity_requested,
            "requested_action": requested_action.tolist(),
            "accepted_action": accepted_action.tolist(),
            "planner_diagnostics": planner_diag,
            "reward": float(reward),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "termination_reason": info.get("termination_reason"),
            "geometric_violation": info.get("geometric_violation"),
            "solver_success": info.get("solver_success"),
        })
        tick += 1
    return log


class _LoggingFullTDMPC2(FullTDMPC2Baseline):
    """Identical to Phase 5A's FullTDMPC2Baseline, only stashing the
    planner's own diagnostics dict for the logger above -- no behavior
    change."""

    def act(self, env):
        from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import _flatten_observation
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        action, diag = self.planner.plan(obs_flat, self._history)
        self._last_diag = diag
        self._history = np.concatenate([self._history[1:], action[None]], axis=0)
        return action


def main():
    torch.manual_seed(0)
    model = WorldModel()
    model.load_state_dict(torch.load(PILOT_CKPT, map_location="cpu"))
    model.eval()
    ctrl = _LoggingFullTDMPC2(model)

    all_episodes = {}
    summary_rows = []
    for i in range(N_EPISODES):
        seed = 2000 + i
        log = diagnose_episode(ctrl, seed)
        all_episodes[f"episode_seed{seed}"] = log
        last = log[-1]
        summary_rows.append({
            "seed": seed, "episode_length": len(log), "termination_reason": last["termination_reason"],
            "terminated": last["terminated"], "truncated": last["truncated"],
            "final_path_fraction": last["path_fraction_complete"],
            "final_margin_joint_insertion": last["margin_joint_insertion_box"],
            "final_margin_tcp_workspace": last["margin_tcp_workspace"],
        })
        print(f"seed={seed}: {len(log)} ticks, reason={last['termination_reason']}, "
              f"final_path_fraction={last['path_fraction_complete']:.3f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "section2_full_diagnostic_log.json", "w") as f:
        json.dump(all_episodes, f, indent=2)
    with open(OUT_DIR / "section2_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"Saved {OUT_DIR / 'section2_full_diagnostic_log.json'} and section2_summary.json")


if __name__ == "__main__":
    main()
