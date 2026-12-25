"""Figures for the multi-solution and adaptive MPC, from the results of dual_catheter_multisolution_study.py and dual_catheter_equilibria.py.

Run: python3 plot_dual_catheter_multisolution.py [names of figures]
"""
from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D

import dual_catheter_multisolution_mpc as ms
from plot_dual_catheter_modes import GRID, INK, INNER, MUTED, N_OVERLAP, OUTER, RUNS_DIR
from plot_dual_catheter_multibranch import SKIN, cylinder, spread

FOLDER = RUNS_DIR / "multisolution"
HEAD = {"centre": np.array([100.0, 0.0, 0.0]), "semi_axes": np.array([110.0, 76.0, 97.0])}
MIN_RATIO, LOST_MM = 0.3, 1.0
CONTROLLERS = {"inverse Jacobian": "#3D3D3D", "linear MPC": "#D55E00", "stable linear MPC": "#E69F00", "one-start MPC": "#56B4E9", "multi-solution MPC": "#0B5FA5"}
CONTROLLER_NAME = {"inverse Jacobian": "Inverse-Jacobian QP", "linear MPC": "Linear MPC, tracking only", "stable linear MPC": "Linear MPC with stability cost",
                   "one-start MPC": "Nonlinear MPC, one solution", "multi-solution MPC": "Nonlinear MPC, several solutions"}
SOLUTIONS = {"+ side, attract": "#5CC2A0", "above, attract": "#E69F00", "- side, attract": "#00795A", "+ side, repel": "#8E6BB8", "above, repel": "#C65B9B",
             "- side, repel": "#8E6BB8", "local plan": "#3D3D3D"}
LEVELS = {"none": "#3D3D3D", "offset": "#D55E00", "offset + dJ": "#E69F00", "parameters + offset": "#0B5FA5", "all": "#56B4E9"}
LEVEL_NAME = {"none": "no learning", "offset": "tip offset", "offset + dJ": "tip offset + Jacobian", "parameters + offset": "beam parameters + tip offset",
              "all": "parameters + offset + Jacobian"}
ENERGY = LinearSegmentedColormap.from_list("energy", ["#F7FBFF", "#9CC3DF", "#2F6C9E", "#0B2E4F"])


def seconds(ax, end=None, dt=0.1):
    """The x axis counts MPC steps of 0.1 s; write it in seconds."""
    if end is not None:
        ax.set_xlim(0, end)
    ticks = np.arange(0, ax.get_xlim()[1] + 1, 50 if ax.get_xlim()[1] > 120 else 20)
    ax.set_xticks(ticks, [f"{dt * t:.0f}" for t in ticks])


def save(fig, name) -> Path:
    path = FOLDER / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def compare_runs() -> list[dict]:
    """The comparison's runs, except for starts that do not exist."""
    data = [json.loads(f.read_text()) for f in sorted((FOLDER / "compare").glob("*.json"))]
    return [d for d in data if "none" not in d]


def outcome(run) -> dict:
    """End stiffness (mN/m), largest tip error after the start (mm), and what went wrong."""
    if "failed" in run:
        return {"k": np.nan, "error": np.inf, "snaps": np.nan, "lost": True, "snapped": True}
    error = max(run["error_mm"][ms.SETTLED:])
    return {"k": 1e3 * run["k"][-1], "error": error, "snaps": len(run["snaps"]), "lost": error > LOST_MM, "snapped": len(run["snaps"]) > 0}


def draw_head(ax):
    c, a = HEAD["centre"], HEAD["semi_axes"]
    around, up = np.meshgrid(np.linspace(0, 2 * np.pi, 73), np.linspace(-np.pi / 4.5, np.pi / 2, 31))
    skin = [c[0] + a[0] * np.cos(up) * np.cos(around), c[1] + a[1] * np.cos(up) * np.sin(around), c[2] + a[2] * np.sin(up)]
    ax.plot_surface(*skin, color=SKIN, alpha=0.30, lw=0, rstride=1, cstride=1, zorder=2)
    for level in (0, 11, 21):
        ax.plot(*[s[level] for s in skin], color="#A98467", lw=0.9, alpha=0.8, zorder=2)
    for column in (0, 18):
        ax.plot(*[np.r_[s[:, column], s[::-1, column + 36]] for s in skin], color="#A98467", lw=0.9, alpha=0.8, zorder=2)


def scene(fig, where, view=(24, 28), zoom=1.2, label_x=0.0):
    ax = fig.add_axes(where, projection="3d", computed_zorder=False)
    draw_head(ax)
    ax.scatter(0, 0, 0, marker="s", color=INK, s=30, zorder=4)
    ax.set(xlim=(0, 240), ylim=(-120, 120), zlim=(-65, 125), xlabel="forward (mm)", ylabel="lateral (mm)")
    ax.set_xticks([0, 100, 200])
    ax.set_yticks([-100, 0, 100])
    ax.set_zticks([-50, 0, 50, 100])
    ax.set_box_aspect((240, 240, 190), zoom=zoom)
    ax.view_init(*view)
    ax.text2D(label_x, 0.40, "up (mm)", transform=ax.transAxes, rotation=90, va="center")
    return ax


def beam3d(ax, nodes, alpha=1.0):
    nodes = np.asarray(nodes)
    ax.plot(*nodes[:N_OVERLAP + 1].T, color=OUTER, lw=4.0, alpha=alpha, solid_capstyle="butt", zorder=4)
    ax.plot(*nodes[N_OVERLAP:].T, color=INNER, lw=2.4, alpha=alpha, zorder=4)


def minus(text) -> str:
    return text.replace("- side", "− side").replace("-", "−") if text.startswith("-") else text


# ---------------------------------------------------------------------------
# 0. The paths of the inner tip
# ---------------------------------------------------------------------------
def plot_paths() -> Path:
    """All tip paths: in the head, and close up from the side and from above."""
    import dual_catheter_multisolution_study as study
    colors = dict(zip([p.name for p in study.paths.DESIGNED], ("#0B5FA5", "#D55E00", "#00795A", "#C65B9B")))
    lines = {p.name: np.vstack([[0, 0, 0], 1e3 * p.point(np.linspace(0.0, p.length, 200))]) for p in study.PATHS.values()}
    fig = plt.figure(figsize=(18, 6.6))
    scene_ax = scene(fig, [-0.02, 0.05, 0.38, 0.93], zoom=1.15, label_x=0.035)
    flat = [fig.add_axes([0.42 + 0.29 * n, 0.17, 0.25, 0.72]) for n in range(2)]
    for name, line in lines.items():
        color = colors.get(name)
        style = dict(color=color or "#A8A8A8", lw=3.0 if color else 1.3, zorder=5 if color else 3)
        scene_ax.plot(*line.T, **{**style, "lw": 2.4 if color else 0.9})
        for ax, across in zip(flat, (2, 1)):
            ax.plot(line[:, 0], line[:, across], **style)
            if color:
                ax.plot(line[-1, 0], line[-1, across], "o", color=color, ms=10, mec="white", mew=1.4, zorder=6)
    for ax, across, label, title in zip(flat, (2, 1), ("up (mm)", "lateral (mm)"), ("b  From the side", "c  From above")):
        ends = [lines[n][-1, across] for n in colors]
        for name, end, level in zip(colors, ends, spread(ends, 4.5)) if ax is flat[-1] else ():
            x = lines[name][-1, 0]
            ax.plot([x, 121, 123], [end, level, level], color=colors[name], lw=1.2, clip_on=False, zorder=4)
            ax.annotate(name, (124, level), va="center", fontsize=12, annotation_clip=False)
        ax.set_aspect("equal")
        ax.set(xlabel="forward (mm)", ylabel=label, xlim=(62, 122), ylim=(-32, 30))
        ax.set_title(title, fontsize=13)
    scene_ax.text2D(0.08, 0.93, "a  In the head", transform=scene_ax.transAxes, fontsize=13, fontweight="bold")
    fig.legend(handles=[*(Line2D([], [], color=c, lw=3, label=n) for n, c in colors.items()), Line2D([], [], color="#A8A8A8", lw=1.3, label="16 random paths"),
                        Line2D([], [], color=INK, marker="s", ls="", ms=8, label="insertion point")], loc="lower center", ncol=6, fontsize=12)
    return save(fig, "paths")


# ---------------------------------------------------------------------------
# 1. The predictions: every path the MPC can choose from, with its energy
# ---------------------------------------------------------------------------
def plot_predictions(path_name="down") -> Path:
    data = [p for p in json.loads((FOLDER / "equilibria.json").read_text())["predictions"] if p["path"] == path_name]
    fig = plt.figure(figsize=(18, 13.6))
    ax = scene(fig, [0.0, 0.43, 0.50, 0.55])
    for n, p in enumerate(data):
        color, magnet = SOLUTIONS[p["name"]], np.array(p["magnet_mm"])
        ax.plot(*magnet.T, color=color, lw=3.0 if n == 0 else 2.0, zorder=5)
        ax.scatter(*magnet[-1], color=color, s=70, edgecolor="white", linewidth=1.2, zorder=7)
        ax.text(*(magnet[-1] + [6, 6, 9]), "ABCDEFG"[n], fontsize=14, fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    start = np.array(data[0]["magnet_mm"])[0]
    ax.scatter(*start, color=INK, s=70, edgecolor="white", linewidth=1.2, zorder=8)
    ax.text(*(start - [0, 6, 14]), "start", fontsize=12, ha="right", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    tip = np.array(data[0]["tip_mm"])
    ax.plot(*np.vstack([[0, 0, 0], tip[:1]]).T, color=INNER, lw=2.4, alpha=0.35, zorder=3)
    ax.plot(*tip.T, color=INK, lw=2.2, zorder=6)
    ax.text2D(0.02, 0.965, "a  Where the magnet could go", transform=ax.transAxes, fontsize=15, fontweight="bold")

    ax = fig.add_axes([0.575, 0.755, 0.40, 0.195])
    parts = {"stability": ("softness of the tip", "#0B5FA5"), "effort": ("speed of the robot", "#E69F00")}
    for n, p in enumerate(data):
        left = 0.0
        for k, (label, color) in parts.items():                            # the other parts are too small to see
            ax.barh(n, p["parts"][k], left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, label=label if n == 0 else None)
            left += p["parts"][k]
        ax.annotate(f"{p['cost']:.2f}", (left, n), xytext=(6, 0), textcoords="offset points", va="center", fontweight="bold" if n == 0 else "normal")
    ax.set_yticks(range(len(data)), [f"{'ABCDEFG'[n]}  {name}" for n, name in enumerate(solution_names(data))])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12 * max(p["cost"] for p in data))
    ax.grid(axis="y", visible=False)
    ax.set_title("b  What each one costs over the whole path", fontsize=13)
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(-0.02, -0.12), fontsize=11, handlelength=1.0, columnspacing=1.4)

    ax = fig.add_axes([0.575, 0.455, 0.40, 0.205])
    end = data[0]["steps"][-1]
    last = [1e3 * p["k"][-1] for p in data]
    for n, p in enumerate(data):
        ax.plot(p["steps"], 1e3 * np.array(p["k"]), color=SOLUTIONS[p["name"]], lw=3.0 if n == 0 else 2.0)
    top = 1.08 * max(1e3 * max(p["k"]) for p in data)
    for n, (v, level) in enumerate(zip(last, spread(last, 0.085 * top))):
        ax.plot([end, 1.02 * end, 1.04 * end], [v, level, level], color=SOLUTIONS[data[n]["name"]], lw=1.4, clip_on=False)
        ax.annotate(f"{'ABCDEFG'[n]}  {v:.0f}", (1.05 * end, level), va="center", annotation_clip=False)
    ax.set_ylim(0, top)
    ax.set_ylabel("mN/m")
    ax.set_xlabel("time ahead (s)")
    seconds(ax, end)
    ax.set_title("c  Predicted stiffness of the tip", fontsize=13)

    ax = fig.add_axes([0.785, 0.055, 0.17, 0.285])
    ends = []
    for n, p in enumerate(data):
        held = np.array([(s["strength"], 1e3 * s["k"]) for s in p["strength"] if "k" in s and s["strength"] <= 3.0])
        ax.plot(*held.T, color=SOLUTIONS[p["name"]], lw=3.0 if n == 0 else 2.0)
        ends.append(held[-1])
    top = 1.05 * max(e[1] for e in ends)
    for n, (e, level) in enumerate(zip(ends, spread([e[1] for e in ends], 0.075 * top))):
        ax.plot([e[0], 3.08, 3.14], [e[1], level, level], color=SOLUTIONS[data[n]["name"]], lw=1.4, clip_on=False)
        ax.annotate(f"{'ABCDEFG'[n]}  {e[1]:.0f}", (3.2, level), va="center", annotation_clip=False)
    ax.axvline(1, color=MUTED, lw=1.0, ls=":")
    ax.annotate("our magnet", (1.05, 0.98 * top), va="top", fontsize=10.5, color=MUTED)
    ax.set(xlim=(0, 3), ylim=(0, top), xlabel="strength of the external magnet", ylabel="mN/m")
    ax.set_xticks([0, 1, 2, 3], ["0", "×1", "×2", "×3"])
    fig.text(0.785, 0.375, "e  Stiffness at the end pose", fontsize=13, fontweight="bold")

    width = 0.72 / len(data)
    limit = 25
    for n, p in enumerate(data):
        ax = fig.add_axes([0.05 + n * width, 0.055, width - 0.028, 0.285])
        steps = np.array([q["step"] for q in p["places"]], float)
        push = np.linspace(-limit, limit, 101)
        energy = np.array([np.interp(push, q["push_mm"], q["energy_uJ"], left=np.nan, right=np.nan) for q in p["places"]])
        mesh = ax.pcolormesh(steps, push, energy.T, cmap=ENERGY, norm=PowerNorm(0.5, 0, 12), shading="gouraud", rasterized=True)
        lines = ax.contour(steps, push, energy.T, levels=[1, 3, 6], colors="white", linewidths=1.2)
        ax.clabel(lines, fmt=lambda v: f"{v:.0f} µJ", fontsize=9)
        ax.axhline(0, color=INK, lw=1.4)
        ax.grid(False)
        ax.set_title(f"{'ABCDEFG'[n]}  {holds(p)}", fontsize=12)
        ax.set_xlabel("time ahead (s)")
        ax.set_yticks([-20, 0, 20], ["−20", "0", "20"] if n == 0 else [])
        if n == 0:
            ax.set_ylabel("tip pushed aside by (mm)")
        seconds(ax, end)
    fig.text(0.05, 0.375, "d  Energy it takes to push the tip aside, along each prediction: a narrow valley holds the tip", fontsize=13, fontweight="bold")
    return save(fig, f"predictions_{path_name.replace(' ', '_')}")


def holds(p) -> str:
    """What the magnet does to the tip at the end of a plan."""
    a = p["alignment"][-1]
    return "attracts" if a >= 0.5 else "repels" if a <= -0.5 else "turns the tip"


def solution_names(plans) -> list[str]:
    """Where the plans really end, whatever they are called; and how they get there, where two of them end alike."""
    names = []
    for p in plans:
        end = p["magnet_mm"][-1]
        where = "above" if end[2] > 60 else ("+ side" if end[1] > 0 else "− side") if abs(end[1]) > 40 else "beyond the crown"
        names.append(f"{where}, {holds(p)}")
    way = ["round the side" if np.abs(np.array(p["magnet_mm"])[:, 1]).max() > 50 else "straight over" for p in plans]
    return [f"{name}\n({w})" if names.count(name) > 1 else name for name, w in zip(names, way)]


# ---------------------------------------------------------------------------
# 2. One start: what each controller really does
# ---------------------------------------------------------------------------
def plot_driven(name="side branch 3 0") -> Path:
    data = json.loads((FOLDER / "compare" / f"{name}.json").read_text())
    runs = {c: r for c, r in data["runs"].items() if "failed" not in r}
    fig = plt.figure(figsize=(18, 10.2))
    ax = scene(fig, [-0.01, 0.03, 0.52, 0.94])
    order = [c for c in CONTROLLERS if c in runs]
    for c in order:
        magnet, last = np.array(runs[c]["magnet_mm"]), c == "multi-solution MPC"
        ax.plot(*magnet.T, color=CONTROLLERS[c], lw=3.2 if last else 2.0, zorder=6 if last else 5)
        ax.scatter(*magnet[-1], color=CONTROLLERS[c], s=70, edgecolor="white", linewidth=1.2, zorder=7)
    best = runs["multi-solution MPC"]
    cylinder(ax, np.array(best["magnet_mm"][-1]), np.array(best["dipole"][-1]), CONTROLLERS["multi-solution MPC"])
    start = np.array(best["magnet_mm"][0])
    ax.scatter(*start, color=INK, s=80, edgecolor="white", linewidth=1.2, zorder=8)
    ax.text(*(start + [0, 10, 5]), "start", fontsize=12, zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    beam3d(ax, best["beam_mm"][0], 0.35)
    beam3d(ax, best["beam_mm"][-1])
    ax.plot(*np.array(best["tip_mm"]).T, color=INK, lw=2.0, zorder=6)
    ax.text2D(0.03, 0.93, "a  Path of the external magnet around the head", transform=ax.transAxes, fontsize=13, fontweight="bold")

    panels = (("error_mm", 1.0, "b  Tip error (mm)", (0.001, 60)), ("k", 1e3, "c  Stiffness of the tip (mN/m)", (0.3, 200)),
              ("stiffness_ratio", 1.0, "d  Stiffness ratio: 1 without magnets, 0 at a snap", (0, 1)))
    end = len(best["k"]) - 1
    for i, (key, scale, title, limits) in enumerate(panels):
        ax = fig.add_axes([0.575, 0.70 - 0.315 * i, 0.31, 0.225])
        last = []
        for c in order:
            y = np.maximum(scale * np.array(runs[c][key], float), limits[0])
            ax.plot(y, color=CONTROLLERS[c], lw=3.0 if c == "multi-solution MPC" else 1.8, zorder=4 if c == "multi-solution MPC" else 3)
            steps = [s["step"] + 1 for s in runs[c]["snaps"]]
            ax.plot(steps, y[steps], "x", color=CONTROLLERS[c], ms=8, mew=2.0, zorder=5)
            last.append(y[-1])
        if i < 2:
            ax.set_yscale("log")
            ticks = [0.001, 0.01, 0.1, 1, 10] if i == 0 else [1, 10, 100]
            ax.set_yticks(ticks, [f"{'≤ ' * (v == 0.001)}{v:g}" for v in ticks])
            ax.minorticks_off()
        ax.set_ylim(*limits)
        ax.set_title(title, fontsize=13)
        seconds(ax, end)
        ax.axvline(best["path_steps"], color=MUTED, lw=1.0, ls=":")
        if i == 1:
            levels = 10 ** spread(np.log10(last), 0.16 * np.log10(limits[1] / limits[0]) * 0.55)
            for c, v, level in zip(order, last, levels):
                ax.plot([end, 1.02 * end, 1.05 * end], [v, level, level], color=CONTROLLERS[c], lw=1.4, clip_on=False)
                ax.annotate(f"{v:.0f}" if v >= 9.5 else f"{v:.1f}", (1.065 * end, level), va="center", annotation_clip=False,
                            fontweight="bold" if c == "multi-solution MPC" else "normal")
        if i == 2:
            ax.axhline(MIN_RATIO, color=MUTED, lw=1.2, ls=(0, (5, 3)))
            ax.annotate("limit in the MPCs", (0.99 * end, MIN_RATIO - 0.02), ha="right", va="top", fontsize=10, color=MUTED)
            ax.set_xlabel("time (s); the tip holds still after the dotted line")
    handles = [Line2D([], [], color=CONTROLLERS[c], lw=3, label=CONTROLLER_NAME[c]) for c in order]
    handles += [Line2D([], [], color=MUTED, marker="x", ls="", ms=8, mew=2, label="the beam snaps")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.055), ncol=6, fontsize=12)
    return save(fig, f"driven_{name.replace(' ', '_')}")


def plot_snaps() -> Path:
    """The first snap of a driven path: every shape that the beam could take, and the energy that keeps it where it is."""
    runs = {r["controller"]: r for r in json.loads((FOLDER / "equilibria.json").read_text())["runs"]}
    snapped, safe = runs["inverse Jacobian"], runs["multi-solution MPC"]
    dark, blue, ridge, other = CONTROLLERS["inverse Jacobian"], CONTROLLERS["multi-solution MPC"], "#D55E00", "#5CC2A0"
    first = snapped["snaps"][0]["step"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(18, 5.6), width_ratios=[1.25, 1, 1], layout="constrained")

    left.plot(np.array(snapped["tip_mm"])[:, 1], color=dark, lw=1.8)
    left.plot(np.array(safe["tip_mm"])[:, 1], color=blue, lw=3.0)
    left.axvspan(first - 10, first + 2, color=GRID, alpha=0.7, lw=0, zorder=0)
    left.annotate("b, c", (first - 4, 0.98), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=12)
    seconds(left, len(safe["k"]) - 1)
    left.set(xlabel="time (s)", ylabel="lateral position (mm)")
    left.set_title("a  The inner tip along the whole path", fontsize=13)
    left.legend(handles=[Line2D([], [], color=dark, lw=1.8, label=f"{CONTROLLER_NAME['inverse Jacobian']}: {len(snapped['snaps'])} snaps"),
                         Line2D([], [], color=blue, lw=3.0, label=f"{CONTROLLER_NAME['multi-solution MPC']}: none")], loc="lower left", fontsize=11)

    near = [e for e in snapped["places"] if first - 10 <= e["step"] <= first]
    low = lambda e: [s for s in e["saddles"] if s["energy_uJ"] < 5.0]      # not the beam folded back on itself
    side = lambda s: s["tip_mm"][1]
    middle.plot([e["step"] for e in near], [side(e["stable"][0]) for e in near], color=dark, lw=3.0, zorder=4)
    middle.annotate("", (first + 1, snapped["tip_mm"][first + 1][1]), (first, side(near[-1]["stable"][0])),
                    arrowprops=dict(arrowstyle="-|>", color=dark, lw=2.0, ls="--"), zorder=5)
    middle.annotate("snap", (first + 1.05, 13), fontsize=12)
    middle.plot(*np.array([(e["step"], side(s)) for e in near for s in e["stable"][1:]]).T, "o", color=other, ms=8, mec="white", mew=0.8, zorder=3)
    middle.plot(*np.array([(e["step"], side(s)) for e in near for s in low(e)]).T, "o", mfc="white", mec=ridge, mew=2.0, ms=7, zorder=3)
    middle.set(xlabel="time (s)", ylabel="lateral position (mm)", xlim=(first - 10, first + 2), ylim=(0, 28))
    middle.set_title("b  All shapes the beam can take", fontsize=13)
    middle.legend(handles=[Line2D([], [], color=dark, lw=3.0, label="the shape it has"),
                           Line2D([], [], color=other, marker="o", ls="", ms=8, label="another stable shape"),
                           Line2D([], [], mfc="white", mec=ridge, mew=2, marker="o", ls="", ms=7, label="the ridge between them")], loc="upper left", fontsize=11)

    wall = np.array([(e["step"], 1e3 * e["barrier_uJ"]) for e in near if e["barrier_uJ"] is not None])
    right.plot(*wall.T, "o-", color=ridge, lw=2.4, ms=7, mec="white", mew=0.8)
    for step, value in wall:
        label = f"{value:.0f}" if value >= 9.5 else f"{value:.1f}" if value >= 0.095 else f"{value:.2f}"
        right.annotate(label, (step, value), xytext=(7, 5), textcoords="offset points", fontsize=11)
    right.set_yscale("log")
    right.set(xlabel="time (s)", ylabel="energy barrier (nJ)", xlim=(first - 10, first + 2), ylim=(0.05, 100))
    right.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    right.minorticks_off()
    right.set_title("c  Energy that keeps the beam in its shape", fontsize=13)
    for ax in (middle, right):
        ticks = np.arange(first - 10, first + 3, 2)
        ax.set_xticks(ticks, [f"{0.1 * t:.1f}" for t in ticks])
    return save(fig, "snaps")


# ---------------------------------------------------------------------------
# 3. All starts and paths
# ---------------------------------------------------------------------------
def plot_controllers() -> Path:
    data = compare_runs()
    names = list(dict.fromkeys(d["path"] for d in data))
    results = {c: [(d, outcome(d["runs"][c])) for d in data] for c in CONTROLLERS}
    best = {name: max(o["k"] for c in CONTROLLERS for d, o in results[c] if d["path"] == name and not o["lost"]) for name in names}
    fig, (left, *bars) = plt.subplots(1, 3, figsize=(18, 5.6), width_ratios=[2.6, 1, 1], layout="constrained")
    rng = np.random.default_rng(0)
    for n, c in enumerate(CONTROLLERS):
        good = [o["k"] / best[d["path"]] for d, o in results[c] if not (o["lost"] or o["snapped"])]
        bad = [min(1.0, np.nan_to_num(o["k"] / best[d["path"]])) for d, o in results[c] if o["lost"] or o["snapped"]]
        left.plot(100 * np.array(good), n + rng.uniform(-0.32, 0.12, len(good)), "o", color=CONTROLLERS[c], ms=6.5, mec="white", mew=0.7, alpha=0.85)
        left.plot(100 * np.array(bad), n + rng.uniform(0.25, 0.35, len(bad)), "x", color=CONTROLLERS[c], ms=7, mew=1.8)    # apart, to be seen
        middle = 100 * np.median(good + bad)
        left.plot([middle, middle], [n - 0.4, n + 0.4], color=INK, lw=2.4)
    left.set_yticks(range(len(CONTROLLERS)), CONTROLLER_NAME.values())
    left.set_ylim(len(CONTROLLERS) - 0.4, -0.6)
    left.set_xlim(-2, 103)
    left.set_xlabel("stiffness of the tip at the end, % of the best found on the same path")
    left.grid(axis="y", visible=False)
    left.set_title(f"a  Every start: {len(data)} runs on {len(names)} paths", fontsize=13)
    left.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="", ms=7, label="tip held all the way"),
                         Line2D([], [], color=MUTED, marker="x", ls="", ms=7, mew=1.8, label="tip snapped, or was more than 1 mm off"),
                         Line2D([], [], color=INK, lw=2.4, label="median")], loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=3, fontsize=11)
    repelled = [d for d in data if "repel" in d["kind"]]
    counts = [[sum(o["lost"] or o["snapped"] for _, o in results[c]) for c in CONTROLLERS],
              [sum("failed" not in d["runs"][c] and d["runs"][c]["alignment"][-1] >= 0.5 for d in repelled) for c in CONTROLLERS]]
    titles = "b  Tip snapped or lost", "c  From repulsion to attraction"
    for ax, values, title, of in zip(bars, counts, titles, (f"of all {len(data)} runs", f"of the {len(repelled)} runs that start in repulsion")):
        ax.barh(range(len(CONTROLLERS)), values, height=0.6, color=list(CONTROLLERS.values()))
        for n, value in enumerate(values):
            ax.annotate(str(value), (value, n), xytext=(6, 0), textcoords="offset points", va="center")
        ax.set_yticks(range(len(CONTROLLERS)), [])
        ax.set_ylim(left.get_ylim())
        ax.set_xlim(0, 1.15 * max(values))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(of)
        ax.set_title(title, fontsize=13)
    return save(fig, "controllers")


# ---------------------------------------------------------------------------
# 4. A beam that is not the one in the model
# ---------------------------------------------------------------------------
def adapt_runs(group) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((FOLDER / "adapt").glob(f"{group} *.json"))]


def rms(run) -> float:
    """Tip error (mm) while the tip moves, without the first 1.6 s in which the robot brings the tip to its path."""
    if "failed" in run:
        return np.nan
    e = np.array(run["error_mm"][ms.SETTLED:run["path_steps"]])
    return float(np.sqrt(np.mean(e**2)))


ERRORS = {"parameters": "Beam parameters", "feed": "Slack at the groin", "walls": "Vessel walls, friction", "all errors": "All of these"}
LOST = 30.0                                              # mm, where a run is drawn that could not be finished


def plot_adaptation() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), layout="constrained")
    known = {False: "not in the model", True: "in the model"}
    designed, random = ([d for d in adapt_runs(s) if "level" in d] for s in ("designed", "random"))
    left = [(f"{ERRORS[e]}" + ("" if walls is None else f",\nwalls {known[walls]}"), [d for d in designed if d["truth_name"] == e and walls in (None, d["vessel_known"])])
            for e in ERRORS for walls in ((False, True) if e in ("walls", "all errors") else (None,))]
    right = [(f"walls\n{known[walls]}", [d for d in random if d["vessel_known"] == walls]) for walls in (False, True)]
    for ax, rows, wide in ((axes[0, 0], left, 0.15), (axes[0, 1], right, 0.17)):
        for n, (_, runs) in enumerate(rows):
            for m, level in enumerate(LEVELS):
                values = np.array([rms(d["run"]) for d in runs if d["level"] == level])
                y = n + wide * (m - 2)
                ax.plot(np.maximum(np.nan_to_num(values, nan=LOST), 0.06), [y] * len(values), "o", color=LEVELS[level], ms=8, mec="white", mew=0.8, alpha=0.85, zorder=3)
                if len(values):
                    middle = np.median(np.nan_to_num(values, nan=LOST))
                    ax.plot([middle] * 2, [y - 0.45 * wide, y + 0.45 * wide], color=INK, lw=2.4, zorder=4)
                    if ax is axes[0, 1]:
                        ax.annotate(f"{middle:.2f}" if middle < LOST else "lost", (0.058, y), va="center", fontsize=11.5)
        ax.set_yticks(range(len(rows)), [label for label, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for n in range(1, len(rows)):
            ax.axhline(n - 0.5, color=GRID, lw=1.0)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 40)
        low = [] if ax is axes[0, 1] else [0.06]
        ax.set_xticks([*low, 0.1, 0.3, 1, 3, 10], [*(f"≤ {x:g}" for x in low), "0.1", "0.3", "1", "3", "10"])
        ax.minorticks_off()
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_xlabel("tip error while moving (mm, rms); one mark per path, line: median")
    axes[0, 1].set_xlabel("tip error while moving (mm, rms); one mark per path, line and number: median")
    axes[0, 0].set_title("a  One kind of error at a time, and all together: 4 designed paths", fontsize=13)
    axes[0, 1].set_title(f"b  All errors at once, drawn at random: {len(right[0][1]) // len(LEVELS)} random paths", fontsize=13)

    ax = axes[1, 0]
    replays = [d for s in ("designed", "random", "softer") for d in adapt_runs(s) if "levels" in d]
    shown = [d["levels"] for d in replays if d["set"] == "random" and d["vessel_known"]]
    for level in LEVELS:
        per_run = np.array([np.nanmedian(np.array([p["error_mm"] for p in levels[level]["ahead"]], float), axis=0) for levels in shown])
        ax.plot(0.1 * np.array(replays[0]["ahead"]), np.median(per_run, axis=0), "o-", color=LEVELS[level], lw=2.4, ms=7, mec="white", mew=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.8], ["0.1", "0.2", "0.4", "0.8", "1.6", "3.2", "4.8"])
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("seconds ahead")
    ax.set_ylabel("error of the predicted tip (mm)")
    ax.set_title("c  Prediction ahead: random paths, walls in the model, same motions", fontsize=13)

    ax = axes[1, 1]
    free = ("parameters", "feed", "softer")                                 # no walls in the simulated vessel
    kinds = {"no walls": [d["levels"] for d in replays if d["truth_name"] in free],
             "walls\nnot in the model": [d["levels"] for d in replays if d["truth_name"] not in free and not d["vessel_known"]],
             "walls\nin the model": [d["levels"] for d in replays if d["vessel_known"]]}
    for n, runs in enumerate(kinds.values()):
        for m, level in enumerate(("offset", "parameters + offset")):
            poses = [levels[level]["elsewhere"] for levels in runs if levels[level]["elsewhere"]]
            off = [100 * np.median([abs(e["k"][0] / e["k"][1] - 1.0) for e in run]) for run in poses]
            y = n + 0.3 * (m - 0.5)
            ax.plot(np.clip(off, 0.5, 200), y + np.linspace(-0.07, 0.07, len(off)), "o", color=LEVELS[level], ms=8, mec="white", mew=0.8, alpha=0.85, zorder=3)
            if off:
                ax.plot([np.median(off)] * 2, [y - 0.13, y + 0.13], color=INK, lw=2.4, zorder=4)
                ax.annotate(f"{np.median(off):.0f} %", (0.24, y), va="center", fontsize=11.5)
    ax.set_yticks(range(len(kinds)), kinds)
    ax.set_ylim(len(kinds) - 0.5, -0.5)
    for n in range(1, len(kinds)):
        ax.axhline(n - 0.5, color=GRID, lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.22, 250)
    ax.set_xticks([0.5, 1, 3, 10, 30, 100], ["≤ 0.5", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("error of the predicted tip stiffness (%); one mark per run, line and number: median")
    ax.set_title("d  Solutions held in reserve, where the robot has never been", fontsize=13)
    every = [d for s in ("designed", "random", "softer") for d in adapt_runs(s) if "level" in d]
    lost = {k: [("failed" in d["run"]) or max(d["run"]["error_mm"][ms.SETTLED:]) > 5.0 for d in every if d["level"] == k] for k in LEVELS}
    handles = [Line2D([], [], color=LEVELS[k], marker="o", lw=2.4, ms=8, mec="white", label=f"{LEVEL_NAME[k]}: {sum(lost[k])}") for k in LEVELS]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=12,
               title=f"What the controller learns, and in how many of {len(lost['none'])} runs the tip was over 5 mm off its path")
    return save(fig, "adaptation")


FIGURES = {"paths": [plot_paths], "predictions": [partial(plot_predictions, p) for p in ("down", "side branch")],
           "driven": [partial(plot_driven, r) for r in ("down 4 0", "side branch 3 0", "S-bend 3 0")], "snaps": [plot_snaps],
           "controllers": [plot_controllers], "adaptation": [plot_adaptation]}


def main() -> None:
    for name in sys.argv[1:] or FIGURES:
        for draw in FIGURES[name]:
            print(draw())


if __name__ == "__main__":
    main()
