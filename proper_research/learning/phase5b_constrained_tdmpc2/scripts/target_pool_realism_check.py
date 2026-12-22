"""Ad-hoc visualization: are the Section 8/12 curriculum targets
(`sample_target_pool`) realistic? Plots start/target tip positions in
the robot-frame lateral plane against the real TCP-workspace box, plus
the start->target displacement-magnitude distribution.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.target_pool_realism_check
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import (
    _base_to_robot_frame, sample_target_pool,
)

OUT_PATH = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1/figures/target_pool_realism_check.png")
N_TARGETS = 80


def main():
    plant = NonlinearFreeSpacePlant()
    base_frame = plant.base_frame
    examples = sample_target_pool(N_TARGETS, seed=7, max_shards=2)
    print(f"Sampled {len(examples)} targets")

    start_tips_r = []
    target_tips_r = []
    insertions_m = []
    for ex in examples:
        # NOTE: `plant.p7_from_state7(...)[0:3]` is the rigid MAGNET
        # position, not the (different) physically deflected beam-tip
        # position -- using it here first produced a bogus ~200mm
        # "displacement," caught by direct comparison against Section
        # 12's own numbers (12-33mm) before this figure was shown.
        # `linearize(...).tip0_base_m` performs the real nonlinear
        # equilibrium solve and returns the actual beam-tip position,
        # matching what Section 12 and the real reward/tracking-error
        # computations use.
        start_tip_r = _base_to_robot_frame(linearize(plant, ex.start_state7).tip0_base_m, base_frame)
        target_tip_r = _base_to_robot_frame(ex.target_tip_base_m, base_frame)
        start_tips_r.append(start_tip_r)
        target_tips_r.append(target_tip_r)
        insertions_m.append(ex.start_state7[6])
    start_tips_r = np.array(start_tips_r)
    target_tips_r = np.array(target_tips_r)
    insertions_m = np.array(insertions_m)
    displacement_mm = np.linalg.norm(target_tips_r - start_tips_r, axis=1) * 1000
    lateral_signs = np.array([ex.lateral_sign == "positive" for ex in examples])

    lo = np.asarray(DEFAULT_LIMITS.workspace_xyz_min_m)
    hi = np.asarray(DEFAULT_LIMITS.workspace_xyz_max_m)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (y, z) lateral plane with workspace box
    ax = axes[0, 0]
    box_y = [lo[1], hi[1], hi[1], lo[1], lo[1]]
    box_z = [lo[2], lo[2], hi[2], hi[2], lo[2]]
    ax.plot(box_y, box_z, "k--", label="TCP-workspace box (real hard limit)")
    ax.scatter(start_tips_r[:, 1], start_tips_r[:, 2], c="gray", s=20, label="start tip", alpha=0.6)
    pos = lateral_signs
    ax.scatter(target_tips_r[pos, 1], target_tips_r[pos, 2], c="#d62728", s=20, label="target (lateral+)", alpha=0.7)
    ax.scatter(target_tips_r[~pos, 1], target_tips_r[~pos, 2], c="#1f77b4", s=20, label="target (lateral-)", alpha=0.7)
    for i in range(len(examples)):
        ax.plot([start_tips_r[i, 1], target_tips_r[i, 1]], [start_tips_r[i, 2], target_tips_r[i, 2]],
                color="black", alpha=0.15, linewidth=0.8)
    ax.set_xlabel("y (m, robot frame)"); ax.set_ylabel("z (m, robot frame)")
    ax.set_title("Lateral (y-z) plane vs. real workspace box", fontsize=11)
    ax.legend(fontsize=8); ax.set_aspect("equal")

    # (x, y) axial-vs-lateral plane with workspace box
    ax = axes[0, 1]
    box_x = [lo[0], hi[0], hi[0], lo[0], lo[0]]
    box_y2 = [lo[1], lo[1], hi[1], hi[1], lo[1]]
    ax.plot(box_x, box_y2, "k--", label="TCP-workspace box")
    ax.scatter(start_tips_r[:, 0], start_tips_r[:, 1], c="gray", s=20, alpha=0.6, label="start tip")
    ax.scatter(target_tips_r[:, 0], target_tips_r[:, 1], c="#2ca02c", s=20, alpha=0.7, label="target tip")
    ax.set_xlabel("x (m, robot frame)"); ax.set_ylabel("y (m, robot frame)")
    ax.set_title("Axial (x) vs. lateral (y) plane vs. workspace box", fontsize=11)
    ax.legend(fontsize=8)

    # displacement magnitude histogram
    ax = axes[1, 0]
    ax.hist(displacement_mm, bins=20, color="#9467bd", edgecolor="black")
    ax.axvline(float(np.median(displacement_mm)), color="red", linestyle="--",
               label=f"median={np.median(displacement_mm):.1f}mm")
    ax.set_xlabel("start->target tip displacement (mm)"); ax.set_ylabel("count")
    ax.set_title(f"Displacement magnitude (n={len(examples)})", fontsize=11)
    ax.legend()

    # insertion depth of the start state used for these targets
    ax = axes[1, 1]
    ax.hist(insertions_m * 1000, bins=20, color="#8c564b", edgecolor="black")
    ax.axvline(DEFAULT_LIMITS.insertion_min_m * 1000, color="black", linestyle=":", label="insertion box limits")
    ax.axvline(DEFAULT_LIMITS.insertion_max_m * 1000, color="black", linestyle=":")
    ax.set_xlabel("start insertion depth (mm)"); ax.set_ylabel("count")
    ax.set_title("Start insertion depth vs. full hard-limit range", fontsize=11)
    ax.legend()

    fig.suptitle("Realism check: Section 8/12 curriculum target pool (sample_target_pool)\n"
                 "real, already-achieved Phase 4C tip positions", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_PATH, dpi=120)
    print(f"Saved {OUT_PATH}")
    print(f"displacement_mm: min={displacement_mm.min():.1f} median={np.median(displacement_mm):.1f} "
          f"max={displacement_mm.max():.1f}")
    print(f"start insertion_m: min={insertions_m.min():.4f} max={insertions_m.max():.4f}")


if __name__ == "__main__":
    main()
