"""Figures for dual_catheter_configurations.py and dual_catheter_mpc_modes.py, from their saved results.

Run: python3 plot_dual_catheter_modes.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

RUNS_DIR = Path("/Users/jackhilton-jones/Proper-Research/proper_research/learning/runs/phase8d_dual_catheter_overlap")
INNER, OUTER = "#0072B2", "#D55E00"
INK, MUTED, GRID = "#222222", "#6B6B6B", "#E4E4E4"
N_OVERLAP = 14                     # segments under the outer tube
N_LAP = 48                         # steps of the square; the runs then hold still
CONFIG_COLOR = {"current start": "#3D3D3D", "attract": "#009E73", "torque": "#E69F00", "repel": "#CC79A7"}
PREFERENCE_COLOR = {"none": "#3D3D3D", "attract": "#009E73", "repel": "#CC79A7", "stable": "#56B4E9"}
TIME = LinearSegmentedColormap.from_list("time", ["#C9C2DE", "#3B2A78"])      # early -> late
STIFF = LinearSegmentedColormap.from_list("stiff", ["#D9D9D9", "#1A1A1A"])    # soft -> stiff
PLANAR_RUNS = ["No preference", "Prefer attraction", "Prefer repulsion", "Prefer stability",
               "Start attracting, prefer attraction", "Start repelling, prefer repulsion",
               "Start attracting, prefer stability"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.dpi": 150})


def draw_magnet(ax, position, angle, color, body=True, length=26.0, width=2.2, zorder=4):
    """The external magnet (30 mm cylinder seen from the side) and its dipole arrow."""
    d, n = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    if body:
        corners = np.array([position + 15 * (a * d + b * n)
                            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))])
        ax.fill(*corners.T, color=color, alpha=0.18, lw=0, zorder=zorder - 1)
        ax.plot(*corners.T, color=color, lw=1.2, zorder=zorder - 1)
    ax.annotate("", position + 0.5 * length * d, position - 0.5 * length * d, zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, mutation_scale=13, shrinkA=0, shrinkB=0))


def draw_beam(ax, nodes, alpha=1.0, label=False):
    ax.plot(*nodes[:N_OVERLAP + 1].T, color=OUTER, lw=4.5, alpha=alpha, solid_capstyle="butt", zorder=3,
            label="outer catheter over inner" if label else None)
    ax.plot(*nodes[N_OVERLAP:].T, color=INNER, lw=2.4, alpha=alpha, zorder=3,
            label="inner catheter alone" if label else None)


def draw_scene(ax, keepout=150.0):
    t = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax.plot(keepout * np.cos(t), keepout * np.sin(t), color=MUTED, lw=1.0, ls=(0, (5, 4)), zorder=1)
    ax.plot(0, 0, "s", color=INK, ms=6, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("forward (mm)")
    ax.set_ylabel("lateral (mm)")


def boxed(**kwargs):
    return dict(bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=8, **kwargs)


# ---------------------------------------------------------------------------
def plot_configurations() -> Path:
    folder = RUNS_DIR / "configurations"
    data = json.loads((folder / "configurations.json").read_text())
    chosen = {d["name"]: d for d in data["chosen"]}
    every = np.array(data["all"])          # forward, lateral, dipole, L_inner, ratio, align in, align out, tip stiffness
    fig = plt.figure(figsize=(16.5, 13))
    top, bottom = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.24)
    left, right = top.subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.2)

    ax = fig.add_subplot(left)
    draw_scene(ax)
    order = np.argsort(every[:, 7])
    angle = np.radians(every[order, 2])
    q = ax.quiver(every[order, 0], every[order, 1], np.cos(angle), np.sin(angle), every[order, 7], cmap=STIFF,
                  norm=LogNorm(1e-3, 0.4), angles="xy", scale=1 / 8.5, scale_units="xy", width=0.0042, pivot="mid", zorder=2)
    bar = fig.colorbar(q, ax=ax, shrink=0.6, pad=0.02, ticks=[0.001, 0.01, 0.1, 0.4])
    bar.ax.set_yticklabels(["0.001", "0.01", "0.1", "0.4"])
    bar.ax.minorticks_off()
    bar.set_label("tip stiffness (N/m)")
    bar.outline.set_visible(False)
    route = np.array(data["route"])
    if len(route):
        ax.plot(route[:, 0], route[:, 1], color=CONFIG_COLOR["attract"], lw=1.8, ls="--", zorder=7,
                label="route, tip held still")
    draw_beam(ax, np.array(data["beam_mm"]), label=True)
    label_at = {"current start": (222, 4), "attract": (83, -46), "torque": (203, -24), "repel": (175, 66)}
    for name, d in chosen.items():
        position = np.array([d["magnet_forward_mm"], d["magnet_lateral_mm"]])
        draw_magnet(ax, position, np.radians(d["dipole_deg"]), CONFIG_COLOR[name], zorder=6)
        ax.annotate(f"{name}\n{d['tip_stiffness']:.3f} N/m", label_at[name], **boxed(fontsize=11, fontweight="bold", va="center"))
    ax.annotate("150 mm keep-out", (100, 117), fontsize=9.5, color=MUTED)
    ax.set_xlim(-12, 285)
    ax.set_ylim(-125, 125)
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("Every arrow is a magnet pose that holds the tip at the same point")

    ax = fig.add_subplot(right)
    ax.axvspan(-1.05, 0, color="#F6F1F4", zorder=0)
    ax.plot(every[:, 5], every[:, 7], "o", color="#9A9A9A", ms=6.5, mec="white", mew=0.8, zorder=2)
    offsets = {"current start": (0.05, 0.86), "attract": (-0.06, 1.0), "torque": (-0.06, 1.1), "repel": (0.05, 1.1)}
    for name, d in chosen.items():
        x, y = d["alignment_inner"], d["tip_stiffness"]
        ax.plot(x, y, "o", color=CONFIG_COLOR[name], ms=12, mec="white", mew=2, zorder=4)
        dx, factor = offsets[name]
        ax.annotate(name, (x + dx, y * factor), ha="left" if dx > 0 else "right", va="center",
                    **boxed(fontsize=11, fontweight="bold"))
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
    ax.set_xlim(-1.05, 1.08)
    ax.set_ylim(8e-4, 0.7)
    ax.text(-1.0, 0.52, "repelled", color=MUTED)
    ax.text(0.04, 0.52, "attracted", color=MUTED)
    ax.set_xlabel("alignment of the inner tip magnet with the field")
    ax.set_ylabel("tip stiffness (N/m, log scale)")
    ax.set_title("Only attraction gives a stiff tip, but not always")

    levels = [-25, -10, -5, -2, 0, 1, 2, 5, 10, 20, 50, 100, 300]
    colors = ["#C96A2B", "#DE9159", "#EDB78E", "#F8DDC8"] + [plt.cm.Blues(x) for x in np.linspace(0.03, 1.0, 8)]
    cmap, norm = LinearSegmentedColormap.from_list("energy", colors, N=len(colors)), BoundaryNorm(levels, len(colors))
    cells = bottom.subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.16)
    for i, (name, d) in enumerate(chosen.items()):
        ax = fig.add_subplot(cells[i])
        y, z, E = (np.array(d["map"][k], float) for k in ("lateral_mm", "out_of_plane_mm", "energy_uJ"))
        z, E = np.r_[-z[:0:-1], z], np.vstack([E[:0:-1], E])
        filled = ax.contourf(y, z, E, levels=levels, cmap=cmap, norm=norm)
        ax.contour(y, z, E, levels=levels, colors="white", linewidths=0.6)
        ax.plot(data["target_mm"][1], 0, "o", color=INK, ms=9, mec="white", mew=1.8, zorder=5)
        for other in d["other_shapes"]:
            ax.plot(other["lateral_mm"], other["out_of_plane_mm"], "D", color="white", ms=8, mec=INK, mew=1.8, zorder=5)
            ax.annotate("second\nstable shape", (other["lateral_mm"] + 1, 4), ha="right", fontsize=9.5)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlim(-35, 34)
        ax.set_ylim(-34, 34)
        ax.set_xticks([-30, -15, 0, 15, 30])
        ax.set_yticks([-30, -15, 0, 15, 30], [] if i else None)
        ax.set_xlabel("lateral tip position (mm)")
        if i == 0:
            ax.set_ylabel("out-of-plane tip position (mm)")
        turn = d["turn_before_snap_deg"][0]
        ax.set_title(name, pad=24)
        ax.text(0, 1.025, f"snaps after a {turn}° dipole turn", transform=ax.transAxes, fontsize=10.5, color=MUTED)
    cax = fig.add_subplot(cells[4])
    bar = fig.colorbar(filled, cax=cax, ticks=levels, spacing="uniform")
    bar.set_label("energy above the current shape (µJ)")
    bar.outline.set_visible(False)
    path = folder / "configurations.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
def load_runs():
    data = json.loads((RUNS_DIR / "mpc_modes" / "mpc_modes.json").read_text())
    p0, axes = np.array(data["p0"]), np.stack([data["forward"], data["lateral"], [0.0, 0.0, 1.0]])
    for log in data["runs"].values():
        for key in ("magnet", "nodes", "tips", "reference"):
            log[key] = 1e3 * (np.array(log[key]) - p0) @ axes.T
        log["dipole"] = np.array(log["dipole"]) @ axes.T
        for key in ("z", "error_mm", "tip_stiffness", "magnetic_uJ"):
            log[key] = np.array(log[key])
        lost = np.flatnonzero(log["error_mm"] > 5)
        log["snap"] = int(lost[0]) if len(lost) else None
    return data["runs"], data["keepout_mm"]


def style(log) -> dict:
    """Colour says what the MPC prefers, the line style where it starts."""
    return dict(color=PREFERENCE_COLOR[log["preference"]], lw=2.2,
                ls="-" if log["start"] == "current start" else (0, (4, 1.6)))


def draw_run(ax, log, values):
    """One line per run. After a snap the beam has another shape, so the line stops there with a cross."""
    end = log["snap"]
    ax.plot(values[:end], **style(log))
    if end is not None:
        ax.plot(end - 1, values[end - 1], "X", color=style(log)["color"], ms=11, mec="white", mew=1.2, zorder=6)


def mark_lap_end(ax, label=False):
    ax.axvline(N_LAP, color=MUTED, lw=1.0, ls=":")
    if label:
        ax.annotate("lap ends, tip held", (N_LAP + 0.5, 1), xycoords=ax.get_xaxis_transform(), fontsize=9.5,
                    color=MUTED, va="top")


def add_legend(fig):
    names = {"none": "no preference", "attract": "prefers attraction", "repel": "prefers repulsion",
             "stable": "prefers stability"}
    handles = [Line2D([], [], color=PREFERENCE_COLOR[k], lw=3, label=v) for k, v in names.items()]
    handles += [Line2D([], [], color=MUTED, lw=2.2, label="starts at the current pose"),
                Line2D([], [], color=MUTED, lw=2.2, ls=(0, (4, 1.6)), label="starts at the best attracting or repelling pose"),
                Line2D([], [], color=MUTED, ls="", marker="X", ms=9, label="snaps")]
    fig.legend(handles=handles, loc="upper center", ncol=7, fontsize=11, handlelength=2.6, columnspacing=1.6)


def plot_magnet_poses(runs, keepout) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 11.6), layout="constrained")
    for ax, name in zip(axes.flat, PLANAR_RUNS):
        log = runs[name]
        n = len(log["magnet"]) - 1
        draw_scene(ax, keepout)
        ax.plot(*log["reference"][:, :2].T, color=INK, lw=1.0, zorder=4)
        ax.plot(*log["magnet"][:, :2].T, color="#8E82B8", lw=1.4, zorder=3)
        for k in np.linspace(0, n, 9).astype(int):
            draw_magnet(ax, log["magnet"][k, :2], np.arctan2(log["dipole"][k, 1], log["dipole"][k, 0]), TIME(k / n),
                        body=k in (0, n), length=24, width=2.0, zorder=5 + k / n)
            draw_beam(ax, log["nodes"][k][:, :2], alpha=1.0 if k == n else 0.22, label=k == n)
        error, stiffness = log["error_mm"], [f"{k:.3f}" if k >= 0.001 else "<0.001" for k in log["tip_stiffness"]]
        last, outcome = f"{stiffness[-1]} N/m", f"tip error {error.mean():.2f} mean, {error.max():.2f} max mm"
        if log["snap"] is not None:
            last, outcome = f"{stiffness[log['snap'] - 1]} N/m just before", f"snaps at step {log['snap']} of {n}"
        ax.set_title(name, pad=42)
        ax.text(0, 1.015, f"{outcome}\ntip stiffness {stiffness[0]} → {last}", transform=ax.transAxes,
                fontsize=11, color=MUTED, va="bottom", linespacing=1.35)
        ax.set_xlim(-12, 238)
        ax.set_ylim(-88, 112)
    axes[0, 0].legend(loc="lower left", fontsize=10)
    axes[0, 0].annotate("keep-out", (97, 104), fontsize=9.5, color=MUTED, ha="right")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=TIME), ax=axes, shrink=0.3, pad=0.015, ticks=[0, 1])
    bar.ax.set_yticklabels(["start", "end"])
    bar.set_label("magnet and dipole over the run", labelpad=-14)
    bar.outline.set_visible(False)
    path = RUNS_DIR / "mpc_modes" / "magnet_poses.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_magnet_motion(runs) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.5), sharex=True)
    panels = [("Magnet forward (mm)", lambda r: r["magnet"][:, 0]), ("Magnet lateral (mm)", lambda r: r["magnet"][:, 1]),
              ("Magnet out of plane (mm)", lambda r: r["magnet"][:, 2]),
              ("Dipole angle from forward (deg)",
               lambda r: np.degrees(np.unwrap(np.arctan2(r["dipole"][:, 1], r["dipole"][:, 0])))),
              ("Inner catheter length (mm)", lambda r: 1e3 * r["z"][:, 6]),
              ("Outer catheter length (mm)", lambda r: 1e3 * r["z"][:, 7])]
    for ax, (title, value) in zip(axes.flat, panels):
        for name in PLANAR_RUNS:
            draw_run(ax, runs[name], value(runs[name]))
        ax.set_title(title)
        ax.set_xlim(0, len(runs[PLANAR_RUNS[0]]["z"]) - 1)
        mark_lap_end(ax)
    axes[1, 2].axhline(30, color=MUTED, lw=1.0, ls=":")
    axes[1, 2].annotate("shortest allowed", (0.5, 30.6), fontsize=9.5, color=MUTED, va="bottom")
    for ax in axes[1]:
        ax.set_xlabel("MPC step")
    add_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0, w_pad=2.0)
    path = RUNS_DIR / "mpc_modes" / "magnet_motion.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_stability(runs) -> Path:
    fig = plt.figure(figsize=(17.5, 12))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], left=0.07, right=0.985, top=0.92, bottom=0.055,
                            hspace=0.27, wspace=0.24)
    ax = fig.add_subplot(grid[0, :])
    ends, n = [], len(runs[PLANAR_RUNS[0]]["z"]) - 1
    mark_lap_end(ax, label=True)
    for name in PLANAR_RUNS:
        log = runs[name]
        y = log["tip_stiffness"]
        draw_run(ax, log, y)
        if log["snap"] is None:
            ends.append((np.log10(y[-1]), name))
        else:
            ax.annotate(name, (log["snap"] - 1, y[log["snap"] - 1]), xytext=(10, -4), textcoords="offset points",
                        fontsize=11)
    ends.sort()
    levels = np.array([level for level, _ in ends])
    for _ in range(200):                                             # push labels apart until none overlap
        for i in range(1, len(levels)):
            overlap = 0.2 - (levels[i] - levels[i - 1])
            if overlap > 0:
                levels[i - 1:i + 1] += [-overlap / 2, overlap / 2]
    for (end, name), level in zip(ends, levels):
        ax.plot([n + 0.15, n + 1.1], [10**end, 10**level], color=MUTED, lw=0.8)
        ax.annotate(name, (n + 1.3, 10**level), fontsize=11, va="center", annotation_clip=False)
    ax.set_yscale("log")
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1], ["0.0001", "0.001", "0.01", "0.1"])
    ax.set_ylim(5e-5, 1)
    ax.set_xlim(0, 1.22 * n)
    ax.set_xticks(range(0, n + 1, 6))
    ax.set_xlabel("MPC step")
    ax.set_ylabel("tip stiffness (N/m, log scale)")
    ax.set_title("Tip stiffness in its weakest direction (0 = snaps)")
    panels = [("error_mm", None, "Inner tip error", "mm, log scale"),
              ("magnetic_uJ", 0, "Magnetic energy of the inner tip magnet", "µJ"),
              ("magnetic_uJ", 1, "Magnetic energy of the outer tip magnet", "µJ")]
    for i, (key, column, title, ylabel) in enumerate(panels):
        ax = fig.add_subplot(grid[1, i])
        for name in PLANAR_RUNS:
            y = runs[name][key] if column is None else runs[name][key][:, column]
            draw_run(ax, runs[name], np.maximum(y, 1e-3) if column is None else y)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("MPC step")
        ax.set_xlim(0, n)
        mark_lap_end(ax)
        if column is None:
            ax.set_yscale("log")
            ax.set_yticks([1e-3, 1e-2, 1e-1, 1], ["0.001", "0.01", "0.1", "1"])
        else:
            ax.axhline(0, color=INK, lw=1.0)
            ax.annotate("above 0: repelled", (0.78, 0.985), xycoords="axes fraction", ha="right", va="top",
                        fontsize=10, color=MUTED)
            ax.annotate("below 0: attracted", (0.78, 0.015), xycoords="axes fraction", ha="right", va="bottom",
                        fontsize=10, color=MUTED)
    add_legend(fig)
    path = RUNS_DIR / "mpc_modes" / "stability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_3d(runs) -> Path:
    log = runs["3D loop"]
    n = len(log["magnet"]) - 1
    fig = plt.figure(figsize=(19.5, 7.2))
    ax = fig.add_axes([0.0, 0.0, 0.42, 0.93], projection="3d")
    for k in np.linspace(0, n, 9).astype(int):
        last, nodes, arrow = k == n, log["nodes"][k], log["dipole"][k]
        ax.plot(*nodes[:N_OVERLAP + 1].T, color=OUTER, lw=4, alpha=1 if last else 0.25)
        ax.plot(*nodes[N_OVERLAP:].T, color=INNER, lw=2.2, alpha=1 if last else 0.25)
        ax.quiver(*(log["magnet"][k] - 13 * arrow), *(26 * arrow), color=TIME(k / n), lw=2.2, arrow_length_ratio=0.35)
    ax.plot(*log["magnet"].T, color="#8E82B8", lw=1.5)
    ax.plot(*log["reference"].T, color=INK, lw=1.5)
    ax.scatter(0, 0, 0, marker="s", color=INK, s=30)
    ax.set_xlim(0, 180)
    ax.set_ylim(-60, 20)
    ax.set_zlim(-10, 30)
    ax.set_yticks([-60, -40, -20, 0, 20])
    ax.set_zticks([0, 20])
    ax.set_box_aspect((180, 80, 40), zoom=1.2)
    ax.view_init(26, -62)
    ax.set_xlabel("forward (mm)", labelpad=10)
    ax.set_ylabel("lateral (mm)", labelpad=6)
    ax.set_zlabel("out of plane (mm)", labelpad=2)
    fig.text(0.02, 0.94, "Beams, external magnet and dipole over the run", fontsize=13, fontweight="bold")

    ax = fig.add_axes([0.45, 0.03, 0.27, 0.86], projection="3d")
    ax.plot(*log["reference"].T, "o", color="#9A9A9A", ms=5, label="target")
    ax.plot(*log["tips"][:, 0].T, color=INNER, lw=2.2, label="inner tip")
    ax.set_box_aspect((1, 1, 1), zoom=0.9)
    ax.view_init(24, -62)
    ax.set_xlabel("forward (mm)", labelpad=6)
    ax.set_ylabel("lateral (mm)", labelpad=6)
    ax.set_zlabel("out of plane (mm)", labelpad=4)
    ax.set_xticks([92, 94, 96, 98])
    ax.set_yticks([-16, -14, -12, -10])
    ax.set_zticks([0, 2, 4, 6, 8])
    ax.legend(loc="upper left", fontsize=11)
    fig.text(0.46, 0.94, "Inner tip along six edges of an 8 mm cube", fontsize=13, fontweight="bold")

    ax = fig.add_axes([0.79, 0.12, 0.195, 0.76])
    error = log["error_mm"]
    ax.plot(error, color=INNER, lw=2.2)
    ax.set_xlabel("MPC step")
    ax.set_ylabel("inner tip error (mm)")
    ax.set_xlim(0, n)
    ax.set_ylim(0, None)
    fig.text(0.765, 0.94, f"Error: {error.mean():.3f} mean, {error.max():.3f} max mm", fontsize=13, fontweight="bold")
    path = RUNS_DIR / "mpc_modes" / "path_3d.png"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    runs, keepout = load_runs()
    for path in (plot_configurations(), plot_magnet_poses(runs, keepout), plot_magnet_motion(runs),
                 plot_stability(runs), plot_3d(runs)):
        print(path)
