"""Ad hoc visualization: reference tip path vs. actual tip path vs.
magnet position/orientation, for a chosen controller's rollout.

Run: python -m proper_research.learning.phase5a_tdmpc2.scripts.plot_trajectory [controller_name] [seed]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline,
    PolicyPriorBaseline, FullTDMPC2Baseline,
)

MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"
PILOT_CKPT = "proper_research/learning/runs/phase5a_tdmpc2_v1/world_model_pilot.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5a_tdmpc2_v1")


def make_controller(name: str, model: WorldModel):
    return {
        "zero": ZeroBaseline(),
        "random": RandomBaseline(),
        "analytical_linearized_mpc": AnalyticalLinearizedMPCBaseline(horizon=5),
        "model_b_predictive": ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5),
        "policy_prior_alone": PolicyPriorBaseline(model),
        "full_tdmpc2": FullTDMPC2Baseline(model),
    }[name]


def run_and_log(ctrl_name: str, model: WorldModel, seed: int, max_steps: int | None = None) -> dict:
    ctrl = make_controller(ctrl_name, model)
    env = GuidewireTrackingEnv(max_steps=max_steps)
    env.reset(seed=seed)
    ctrl.reset()

    true_tip, desired_tip, magnet_pos, dipole_dir = [], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        obs = env.get_observation()
        task = env.get_task_info()
        true_tip.append(env.get_privileged_state().true_tip_rel_base_m.copy())
        desired_tip.append(task.desired_tip_rel_base_m.copy())
        magnet_pos.append(obs.magnet_pos_rel_base_m.copy())
        dipole_dir.append(obs.dipole_dir_rel_base.copy())

        a = ctrl.act(env)
        _, _, terminated, truncated, info = env.step(a)

    return {
        "true_tip": np.array(true_tip), "desired_tip": np.array(desired_tip),
        "magnet_pos": np.array(magnet_pos), "dipole_dir": np.array(dipole_dir),
        "terminated": terminated, "truncated": truncated, "controller": ctrl_name,
    }


def plot_trajectory(data: dict, out_path: Path) -> None:
    """Tip path and magnet configuration are plotted in SEPARATE panels
    with their own scales, not overlaid in one frame: the magnet is the
    external actuator and sits tens of centimeters away from the
    beam-base-relative tip coordinates (confirmed by the raw numbers,
    not a units bug) -- overlaying them in one axes makes the tip path
    collapse to an invisible sliver next to the much larger magnet
    excursions."""
    tip, ref, mpos, mdir = data["true_tip"], data["desired_tip"], data["magnet_pos"], data["dipole_dir"]
    n = len(tip)
    sub = np.linspace(0, n - 1, min(15, n)).astype(int)  # subsample for quiver arrows
    steps = np.arange(n)
    arrow_len = 0.05 * max(np.ptp(mpos[:, 0]), np.ptp(mpos[:, 1]), 1e-6)

    fig = plt.figure(figsize=(15, 11))
    fig.suptitle(
        f"{data['controller']} -- {n} steps, terminated={data['terminated']}, truncated={data['truncated']}",
        fontsize=13, y=0.99,
    )

    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax3d.plot(ref[:, 0], ref[:, 1], ref[:, 2], "--", color="#4C72B0", label="reference tip", linewidth=2)
    ax3d.plot(tip[:, 0], tip[:, 1], tip[:, 2], "-", color="#C44E52", label="actual tip", linewidth=2)
    ax3d.scatter(*tip[0], color="green", s=50, label="start")
    ax3d.scatter(*tip[-1], color="black", s=50, label="end")
    ax3d.set_xlabel("X insertion (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z (m)")
    ax3d.set_title("Tip path: reference vs actual (beam-base frame)", fontsize=10)
    ax3d.legend(fontsize=8)

    ax_mag = fig.add_subplot(2, 2, 2)
    sc = ax_mag.scatter(mpos[:, 0], mpos[:, 1], c=steps, cmap="viridis", s=18)
    ax_mag.quiver(mpos[sub, 0], mpos[sub, 1], mdir[sub, 0] * arrow_len, mdir[sub, 1] * arrow_len,
                  color="#C44E52", angles="xy", scale_units="xy", scale=1, width=0.006, label="dipole direction")
    ax_mag.plot(mpos[0, 0], mpos[0, 1], "o", color="green", markersize=10, label="start")
    ax_mag.plot(mpos[-1, 0], mpos[-1, 1], "o", color="black", markersize=10, label="end")
    plt.colorbar(sc, ax=ax_mag, label="step")
    ax_mag.set_xlabel("magnet X (robot/base frame, m)"); ax_mag.set_ylabel("magnet Y (m)")
    ax_mag.set_title("Magnet position + dipole orientation over time\n(own frame/scale -- NOT the tip's frame)", fontsize=10)
    ax_mag.legend(fontsize=7); ax_mag.set_aspect("equal", adjustable="datalim")

    ax_x = fig.add_subplot(2, 2, 3)
    ax_x.plot(steps, ref[:, 0] * 1000, "--", color="#4C72B0", label="reference X (insertion)")
    ax_x.plot(steps, tip[:, 0] * 1000, "-", color="#C44E52", label="actual tip X (insertion)")
    ax_x.set_xlabel("step"); ax_x.set_ylabel("X position (mm)")
    ax_x.set_title("Axial (insertion) tracking over time", fontsize=10)
    ax_x.legend(fontsize=8)

    ax_err = fig.add_subplot(2, 2, 4)
    err_mm = np.linalg.norm(tip - ref, axis=1) * 1000.0
    lateral_err_mm = np.linalg.norm(tip[:, 1:] - ref[:, 1:], axis=1) * 1000.0
    ax_err.plot(steps, err_mm, color="#C44E52", label="total 3D tracking error")
    ax_err.plot(steps, lateral_err_mm, color="#55A868", label="lateral-only (Y,Z) error")
    ax_err.set_xlabel("step"); ax_err.set_ylabel("tracking error (mm)")
    ax_err.set_title("Tracking error over time", fontsize=10)
    ax_err.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=140)
    print(f"Saved {out_path}")


def main():
    ctrl_name = sys.argv[1] if len(sys.argv) > 1 else "full_tdmpc2"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    torch.manual_seed(0)
    model = WorldModel()
    if Path(PILOT_CKPT).exists():
        model.load_state_dict(torch.load(PILOT_CKPT, map_location="cpu"))
    model.eval()

    data = run_and_log(ctrl_name, model, seed)
    print(f"{ctrl_name}: {len(data['true_tip'])} steps, terminated={data['terminated']}, truncated={data['truncated']}")
    out_path = OUT_DIR / f"trajectory_{ctrl_name}_seed{seed}.png"
    plot_trajectory(data, out_path)


if __name__ == "__main__":
    main()
