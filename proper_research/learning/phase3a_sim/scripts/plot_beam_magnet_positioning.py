"""Visualize beam shape + magnet position (robot frame R) at key ticks
from the Phase 3B closed-loop diagnostic, against the TCP workspace
box, so the geometric drift/violation is visible directly rather than
only as summary numbers.

Run: python -m proper_research.learning.phase3a_sim.scripts.plot_beam_magnet_positioning
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase3a_sim.plant import point_base_to_r
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS

OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")
KEY_TICKS = [0, 79, 120, 149, 188]


def main() -> None:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)

    snapshots = {}
    max_tick = max(KEY_TICKS)
    with contextlib.redirect_stdout(buf):
        for k in range(max_tick + 1):
            if k in KEY_TICKS:
                solve = env._last_solve
                nodes_r = np.array([point_base_to_r(env.plant.base_frame, n) for n in solve.node_positions_base_m])
                snapshots[k] = {
                    "nodes_r": nodes_r,
                    "magnet_r": solve.magnet_pos_r_m.copy(),
                    "tip_r": solve.tip_r_m.copy(),
                    "desired_r": env.reference.desired_position_m[env.accumulator.tick].copy(),
                }
            pred = env.analytical_default_action()
            step = env.step(pred.command)
    # capture the final (max_tick) state too
    solve = env._last_solve
    nodes_r = np.array([point_base_to_r(env.plant.base_frame, n) for n in solve.node_positions_base_m])
    snapshots[max_tick] = {
        "nodes_r": nodes_r, "magnet_r": solve.magnet_pos_r_m.copy(), "tip_r": solve.tip_r_m.copy(),
        "desired_r": env.reference.desired_position_m[env.accumulator.tick].copy(),
    }

    lo = np.asarray(DEFAULT_LIMITS.workspace_xyz_min_m)
    hi = np.asarray(DEFAULT_LIMITS.workspace_xyz_max_m)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    colors = plt.cm.viridis(np.linspace(0, 1, len(KEY_TICKS)))
    labels = {0: "tick 0 (start)", 79: "tick 79 (drift onset)", 120: "tick 120 (mid-drift)",
              149: "tick 149 (first TCP violation)", 188: "tick 188 (worst violation)"}

    # --- TOP ROW: wide view, MAGNET position only, vs workspace box ---
    ax = axes[0, 0]
    ax.add_patch(plt.Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                                fill=False, edgecolor="red", linewidth=2, linestyle="--", label="TCP workspace box"))
    for i, k in enumerate(KEY_TICKS):
        s = snapshots[k]
        ax.plot(s["magnet_r"][0], s["magnet_r"][1], "^", color=colors[i], markersize=16,
                 markeredgecolor="black", zorder=5, label=labels[k])
    ax.set_xlabel("R.x (m)"); ax.set_ylabel("R.y (m)")
    ax.set_title("MAGNET position (top view, X-Y)", fontsize=11)
    ax.legend(fontsize=8, loc="best"); ax.set_aspect("equal", adjustable="box")

    ax = axes[0, 1]
    ax.add_patch(plt.Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2],
                                fill=False, edgecolor="red", linewidth=2, linestyle="--", label="TCP workspace box"))
    for i, k in enumerate(KEY_TICKS):
        s = snapshots[k]
        ax.plot(s["magnet_r"][0], s["magnet_r"][2], "^", color=colors[i], markersize=16,
                 markeredgecolor="black", zorder=5, label=labels[k])
    ax.set_xlabel("R.x (m)"); ax.set_ylabel("R.z (m)")
    ax.set_title("MAGNET position (side view, X-Z)", fontsize=11)
    ax.legend(fontsize=8, loc="best"); ax.set_aspect("equal", adjustable="box")

    # --- BOTTOM ROW: zoomed-in, BEAM shape only (beam is ~25-40mm, invisible at the box scale above) ---
    all_nodes = np.concatenate([snapshots[k]["nodes_r"] for k in KEY_TICKS], axis=0)
    cx, cy, cz = all_nodes[:, 0].mean(), all_nodes[:, 1].mean(), all_nodes[:, 2].mean()
    pad = 0.03

    ax = axes[1, 0]
    ref_xy = env.reference.desired_position_m[:, :2]
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], color="gray", lw=1, alpha=0.6, label="reference path (desired tip)")
    for i, k in enumerate(KEY_TICKS):
        s = snapshots[k]
        nodes = s["nodes_r"]
        ax.plot(nodes[:, 0], nodes[:, 1], "-o", color=colors[i], markersize=4, lw=2, label=labels[k])
    ax.set_xlim(cx - pad, cx + pad); ax.set_ylim(cy - pad, cy + pad)
    ax.set_xlabel("R.x (m)"); ax.set_ylabel("R.y (m)")
    ax.set_title("BEAM shape, zoomed ~6cm (top view, X-Y)", fontsize=11)
    ax.legend(fontsize=8, loc="best"); ax.set_aspect("equal", adjustable="box")

    ax = axes[1, 1]
    for i, k in enumerate(KEY_TICKS):
        s = snapshots[k]
        nodes = s["nodes_r"]
        ax.plot(nodes[:, 0], nodes[:, 2], "-o", color=colors[i], markersize=4, lw=2, label=labels[k])
    ax.set_xlim(cx - pad, cx + pad); ax.set_ylim(cz - pad, cz + pad)
    ax.set_xlabel("R.x (m)"); ax.set_ylabel("R.z (m)")
    ax.set_title("BEAM shape, zoomed ~6cm (side view, X-Z)", fontsize=11)
    ax.legend(fontsize=8, loc="best"); ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "Phase 3B: the magnet (TOP ROW) swings across almost the whole workspace box\n"
        "while the beam it steers (BOTTOM ROW, ~6cm zoom) barely moves at all",
        fontsize=13, y=0.985,
    )
    fig.subplots_adjust(top=0.90, hspace=0.35, wspace=0.3)
    out_path = OUT_DIR / "beam_magnet_positioning.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved -> {out_path}")

    for k in KEY_TICKS:
        s = snapshots[k]
        margin = float(min(np.min(s["magnet_r"] - lo), np.min(hi - s["magnet_r"])))
        print(f"tick {k}: magnet_r={np.round(s['magnet_r'],4)} tip_r={np.round(s['tip_r'],4)} "
              f"desired_r={np.round(s['desired_r'],4)} tcp_margin={margin:.4f}")


if __name__ == "__main__":
    main()
