"""Analytical delay-aware MPC baseline (2026-12-13 Phase 3A directive,
step 8). Runs the REAL ``solve_delay_aware()`` controller closed-loop,
in simulation, against the genuinely contact-disabled
``rectangle_10x15mm_skipglobal_basecorrected_2026-11-03`` plan (see
``analytical_predictor.py``'s module docstring for why THIS plan, not
the originally-named Sept-12 one). This establishes the reference
performance future RL-assisted controllers are compared against.

Run: python -m proper_research.learning.phase3a_sim.scripts.run_mpc_baseline
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase3a_sim.reward import ConfigurableReward

OUT_DIR = Path("proper_research/learning/runs/phase3a_v1")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[mpc_baseline] constructing environment (plant + reference + Jacobian schedule)...")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
    reward_fn = ConfigurableReward(env.reference.path_coordinate_m)
    env.reward_fn = reward_fn

    with contextlib.redirect_stdout(buf):
        obs = env.reset(seed=0)
    reward_fn.reset()

    n_ticks = env.reference.sample_count - 1
    print(f"[mpc_baseline] running {n_ticks} ticks (dt={env.reference.sample_period_s}s)...")

    tip_errors_m = []
    tip_true = []
    tip_desired = []
    tip_predicted_1step = []  # the MPC's own +1 prediction, logged each tick for later comparison to what's realized
    commands = []
    accepted_commands = []
    mpc_solve_times = []
    rewards = []
    margins_log = []
    solver_successes = []
    t0_wall = time.time()

    for k in range(n_ticks):
        with contextlib.redirect_stdout(buf):
            pred = env.analytical_default_action()
            step = env.step(pred.command)
        tip_errors_m.append(float(np.linalg.norm(step.observation.measured_tip_r_m - step.observation.reference_preview_positions_m[0]))
                             if step.observation.reference_preview_positions_m.size else np.nan)
        tip_true.append(step.observation.measured_tip_r_m.copy())
        tip_desired.append(
            step.observation.reference_preview_positions_m[0].copy()
            if step.observation.reference_preview_positions_m.size else np.full(3, np.nan)
        )
        tip_predicted_1step.append(pred.predicted_beam_positions_m[0].copy())
        commands.append(pred.command.copy())
        accepted_commands.append(env.previous_input.copy())  # set inside step() to the applied action
        mpc_solve_times.append(pred.solve_time_s)
        rewards.append(step.reward)
        margins_log.append(dict(step.observation.constraint_margins))
        solver_successes.append(bool(pred.success))

        if step.terminated or step.truncated:
            print(f"[mpc_baseline] episode ended at tick {k}: terminated={step.terminated} truncated={step.truncated} "
                  f"reason={step.info.get('termination_reason')}")
            final_termination_reason = step.info.get("termination_reason", "none")
            break
    else:
        final_termination_reason = "none"

    wall_s = time.time() - t0_wall
    tip_errors_m = np.array(tip_errors_m)
    tip_errors_mm = tip_errors_m * 1000.0
    commands = np.array(commands)
    accepted_commands = np.array(accepted_commands)
    command_smoothness = np.linalg.norm(np.diff(accepted_commands, axis=0), axis=1) if len(accepted_commands) > 1 else np.array([0.0])

    n_completed = len(tip_errors_m)
    report = {
        "plan_dir": env.plan_dir,
        "final_termination_reason": final_termination_reason,
        "n_ticks_run": n_completed,
        "n_ticks_total": n_ticks,
        "path_completion_frac": n_completed / n_ticks,
        "tracking_rmse_mm": float(np.sqrt(np.mean(tip_errors_mm ** 2))),
        "tracking_mean_mm": float(np.mean(tip_errors_mm)),
        "tracking_max_mm": float(np.max(tip_errors_mm)),
        "tracking_final_mm": float(tip_errors_mm[-1]),
        "tracking_p95_mm": float(np.percentile(tip_errors_mm, 95)),
        "solver_infeasible_count": int(sum(1 for s in solver_successes if not s)),
        "solver_infeasible_frac": float(np.mean([not s for s in solver_successes])),
        "mpc_solve_time_ms": {
            "mean": float(np.mean(mpc_solve_times) * 1000), "max": float(np.max(mpc_solve_times) * 1000),
            "p95": float(np.percentile(mpc_solve_times, 95) * 1000),
        },
        "command_smoothness_rms": float(np.sqrt(np.mean(command_smoothness ** 2))),
        "min_tcp_workspace_margin_m": float(min(m["tcp_workspace_m"] for m in margins_log)),
        "min_joint_insertion_margin": float(min(m["joint_insertion_box_m_rad"] for m in margins_log)),
        "mean_reward": float(np.mean(rewards)),
        "wall_time_s": wall_s,
    }
    print("[mpc_baseline] report:", json.dumps(report, indent=1))

    (OUT_DIR / "mpc_baseline_report.json").write_text(json.dumps(report, indent=1))
    np.savez(
        OUT_DIR / "mpc_baseline_trajectories.npz",
        tip_true_m=np.array(tip_true), tip_desired_m=np.array(tip_desired),
        tip_predicted_1step_m=np.array(tip_predicted_1step), commands=commands,
        tip_errors_mm=tip_errors_mm,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    tip_true_arr = np.array(tip_true)
    tip_desired_arr = np.array(tip_desired)
    axes[0].plot(tip_desired_arr[:, 0] * 1000, tip_desired_arr[:, 1] * 1000, "k-", label="desired", lw=1.5)
    axes[0].plot(tip_true_arr[:, 0] * 1000, tip_true_arr[:, 1] * 1000, "r--", label="realized (plant)", lw=1.2)
    axes[0].set_xlabel("R.x (mm)"); axes[0].set_ylabel("R.y (mm)"); axes[0].legend(); axes[0].set_title("tip path, top view")
    axes[0].axis("equal")
    axes[1].plot(tip_errors_mm)
    axes[1].set_xlabel("tick"); axes[1].set_ylabel("tip tracking error (mm)"); axes[1].set_title("tracking error over the run")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mpc_baseline_trajectory.png", dpi=140)
    plt.close(fig)
    print(f"[mpc_baseline] DONE -> {OUT_DIR / 'mpc_baseline_report.json'}")


if __name__ == "__main__":
    main()
